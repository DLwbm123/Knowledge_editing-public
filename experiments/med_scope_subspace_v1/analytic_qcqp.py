"""Standalone FP64 CPU reference. No model, data, optimizer or I/O side effects.

J[i]: ungrouped probe matrix for query i; g: *initial* KL gradients in z-space.
H = ridge*I + decay*F.T@F, F is grouped exactly as in Budget.__init__.
Make one Geometry per edit (outside the training loop). Pass the *raw* slack.
If a status is uncertified the returned direction is a labelled scalar fallback.
The caller MUST still check the FP32 stored step and actual, per-query KL.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import solve as spd_solve


def array(x, ndim):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != ndim or not np.all(np.isfinite(a)):
        raise ValueError('Wrong rank or nonfinite value')
    return a


def scalar_alpha(linear, quadratic, slack):
    """Exact scalar step for t*linear + t^2*quadratic <= slack, 0<=t<=1."""
    l, q, s = (array(v, 1) for v in (linear, quadratic, slack))
    if not (l.shape == q.shape == s.shape) or np.any(s < 0) or np.any(q < 0):
        raise ValueError('Inconsistent shapes, negative slack or curvature')
    t = 1.0
    for b, c, r in zip(l, q, s, strict=True):
        if b+c <= r:
            continue
        if r == 0 and b >= 0:
            return 0.0
        disc = np.hypot(b, 2*np.sqrt(c)*np.sqrt(r))
        # The violated branch ensures a positive denominator in each case.
        root = 2*r/(disc+b) if b >= 0 else (disc-b)/(2*c)
        t = min(t, float(root))
    return t


@dataclass
class Step:
    u: np.ndarray
    status: str
    dual: np.ndarray | None
    info: dict


def row_basis(rows):
    norms = np.linalg.norm(rows,axis=1)
    nz = norms>0
    rows = rows[nz]/norms[nz,None]
    if not len(rows):
        return np.zeros((rows.shape[1],0))
    _, sv, Vt = np.linalg.svd(rows,full_matrices=False)
    # Discard only numerical dependencies.
    basis = Vt[sv > np.finfo(float).eps*max(rows.shape)*sv[0]].T.copy()
    if np.max(np.linalg.norm(rows-(rows@basis)@basis.T,axis=1))>1e-10:
        raise ValueError('Subspace residual too large')
    return basis


class Geometry:
    def __init__(self, J, g, positive_count=5, decay=.1, ridge=None, *, metric_F=None):
        J, g = array(J, 3).copy(), array(g, 2).copy()
        m, r, p = J.shape
        if g.shape != (m, p) or not (0 < positive_count < m) or min(r, p) < 1:
            raise ValueError('Expected J[m,r,p], g[m,p] and two nonempty groups')
        n = positive_count
        if metric_F is None:
            F = np.vstack((J[:n].reshape(-1,p)/np.sqrt(n), J[n:].reshape(-1,p)/np.sqrt(m-n)))
        else:
            if ridge is None:
                raise ValueError('The original ridge is required with a fixed metric')
            F = array(metric_F,2).copy()
            if F.shape[1] != p:
                raise ValueError('Metric factor dimension differs')
        ridge = max(1e-5, .01*float(np.sum(F*F))) if ridge is None else float(ridge)
        if not (np.isfinite([decay,ridge]).all() and decay>=0 and ridge>0):
            raise ValueError('Bad metric')
        self.J, self.g, self.F, self.ridge, self.decay = J,g,F,ridge,decay
        self.m,self.p = m,p
        constraint_rows = np.vstack((J.reshape(-1,p), g))
        self.constraint_basis = row_basis(constraint_rows)
        self.Q = self.constraint_basis if metric_F is None else row_basis(np.vstack((constraint_rows,F)))
        self.k = self.Q.shape[1]
        self.R = J@self.Q
        self.M = self.R.transpose(0,2,1)@self.R
        self.G = g@self.Q
        fq = F@self.Q
        self.H = ridge*np.eye(self.k) + decay*(fq.T@fq)

    def _check(self, z, d, s):
        z,d,s = (array(v,1) for v in (z,d,s))
        if z.shape != (self.p,) or d.shape != z.shape or s.shape != (self.m,):
            raise ValueError('Shape mismatch')
        if np.min(s)<0:
            raise ValueError('Negative raw slack: handle FP32 overshoot at the caller, never enlarge the budget silently')
        return z,d,s

    def costs(self,z,u):
        """Original-space per-query proxy increments; independent of Q."""
        ju = self.J@u
        return self.g@u + np.sum((self.J@z)*ju,axis=1) + .5*np.sum(ju*ju,axis=1)

    def distance(self,d,u):
        e=u-d
        return .5*float(self.ridge*(e@e) + self.decay*np.sum((self.F@e)**2))

    def scalar_null(self,z,d,s, *, active=slice(None)):
        z,d,s=self._check(z,d,s)
        jd = self.J@d
        linear = self.g@d + np.sum((self.J@z)*jd,axis=1)
        alpha = scalar_alpha(linear[active],(.5*np.sum(jd*jd,axis=1))[active],s[active])
        b = alpha*d
        q = self.constraint_basis
        n = d-(1-alpha)*(q@(q.T@d))
        return b,n,alpha

    def direct(self,z,d,s,*,tol=1e-10,maxiter=100,active=slice(None)):
        z,d,s = self._check(z,d,s)
        if not 0<tol<=1e-9 or maxiter<1:
            raise ValueError('Bad numerical tolerances')
        if np.max((self.costs(z,d)-s)[active])<=0:
            return Step(d.copy(),'feasible_adam',np.zeros(len(s[active])),{'iterations':0})
        b,n,alpha = self.scalar_null(z,d,s,active=active)
        def fail(reason, **info):
            return Step(b,'fallback_scalar',None,dict(reason=reason,alpha=alpha,**info))
        if self.k==0:
            return fail('inconsistent_zero_span')
        s = s[active]
        Q,H,M = self.Q,self.H,self.M[active]
        J,g,R = self.J[active],self.g[active],self.R[active]
        m = len(s)
        t = Q.T@d
        A = self.G[active] + np.einsum('mij,j->mi',M,Q.T@z)
        # Rows with a=0, s=0, J!=0 force J u=0. A finite multiplier may not exist.
        if np.any((s==0)&(np.linalg.norm(A,axis=1)==0)&(np.linalg.norm(R,axis=(1,2))>0)):
            return fail('singular_zero_radius')
        # Dimensionless dual variables y[i] = lambda[i]*scale[i]/value_scale.
        scale = np.maximum.reduce([np.abs(A@t), .5*np.sum((R@t)**2,axis=1),
                                   s,np.full(m,1e-14)])
        value_scale = max(.5*float(t@H@t),1e-24)
        def at(y, second=False):
            lam = y*value_scale/scale
            K = H + np.einsum('m,mij->ij',lam,M)
            x = spd_solve(K, H@t-A.T@lam,assume_a='pos',check_finite=True)
            mx = np.einsum('mij,j->mi',M,x)
            res = A@x+.5*(mx@x)-s
            e = x-t
            val = -(.5*(e@H@e)+lam@res)/value_scale
            grad = -res/scale
            if not second:
                return val,grad
            B = (A+mx)/scale[:,None]
            Hess = value_scale*B@spd_solve(K,B.T,assume_a='pos',check_finite=True)
            return val,grad,Hess,x,lam
        try:
            opt = minimize(at, np.zeros(m),jac=True,method='L-BFGS-B',
                           bounds=[(0,None)]*m,
                           options={'ftol':1e-15,'gtol':1e-12,'maxiter':maxiter,'maxls':35})
            y = np.maximum(0.,opt.x)
            # Polish the active set with damped Newton; convergence is judged by
            # original-space residuals, not the scipy optimizer's return string.
            for _ in range(10):
                val,grad,Hess,x,lam = at(y,True)
                pg = np.where(y>0,grad,np.minimum(grad,0.))
                if np.max(np.abs(pg))<2e-13:
                    break
                polish = (y>0)|(grad<0)
                step = np.zeros_like(y)
                step[polish] = np.linalg.lstsq(Hess[np.ix_(polish,polish)],-grad[polish],rcond=1e-13)[0]
                for j in range(20):
                    yp = np.maximum(0.,y+step*2.**(-j))
                    if at(yp)[0] <= val+1e-4*grad@(yp-y)+1e-14:
                        y = yp
                        break
                else:
                    break
            _,_,_,x,lam=at(y,True)
        except (np.linalg.LinAlgError,FloatingPointError,OverflowError) as exc:
            return fail('numerical_error',detail=str(exc))
        u = d + Q@(x-t)
        if not np.all(np.isfinite(u)) or not np.all(np.isfinite(lam)):
            return fail('nonfinite_solution')
        res = self.costs(z,u)[active]-s
        # Independent full-parameter check of stationarity and proxy optimality.
        e = u-d
        h_e = self.ridge*e+self.decay*self.F.T@(self.F@e)
        dual_force = g.T@lam + np.einsum('mrp,mr,m->p',J,J@(z+u),lam)
        stat = np.linalg.norm(h_e+dual_force)/max(np.linalg.norm(h_e)+np.linalg.norm(dual_force),1e-20)
        comp = np.sum(np.abs(lam*res))/value_scale
        obj = self.distance(d,u)
        err = (obj-min(self.distance(d,n),self.distance(d,b)))/value_scale
        info = dict(iterations=int(opt.nit),primal=float(max(0.,res.max())),stationarity=float(stat),
                    complementarity=float(comp),excess_vs_bn=float(err),scipy_success=bool(opt.success))
        if (not np.isfinite([*info.values()]).all() or info['primal']>tol or
                stat>1e-7 or comp>1e-7 or err>1e-7 or np.any(lam<0)):
            return fail('certificate_failure',**info)
        return Step(u,'qcqp_certified',lam,info)
