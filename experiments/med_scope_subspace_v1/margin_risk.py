"""Seven-column trust-region corrections. CPU only, no access to any panel."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import minimize, nnls, lsq_linear

MARGIN = math.log(99.)
PHI = math.e-2.
PENALTY = 1.e-4


def coordinates(common, extra, tasks):
    """All lengths in the originally normalized core coordinates. Rows of tasks are unit."""
    radius = float(np.linalg.norm(extra))
    assert radius>0 and 1<=len(tasks)<=6
    ray = extra/radius
    try:
        w = nnls(tasks.T,ray,maxiter=150)[0]
    except RuntimeError:
        w = lsq_linear(tasks.T,ray,bounds=(0,np.inf),method='bvls',tol=1.e-14).x
    err = float(np.linalg.norm(tasks.T@w-ray))
    assert err<1.e-7 and w.min()>=-1.e-14
    return np.column_stack([common,radius*tasks.T]),np.r_[1.,w],err


@dataclass
class Local:
    """Convex local model. Axes are the common write and normalized cone columns."""
    # Arrays on the 5 positive and 8 negative constraints, in admission order.
    gradient: np.ndarray
    hess: np.ndarray
    lines: list
    trust: np.ndarray
    slack: np.ndarray
    grams: np.ndarray
    metric: np.ndarray
    margins: np.ndarray
    response: np.ndarray
    ray: np.ndarray

    def __post_init__(self):
        n = len(self.ray)
        assert 2<=n<=7 and self.ray[0]==1. and self.ray.min()>=0
        assert self.gradient.shape==(5,n) and self.hess.shape==(13,n,n)
        assert len(self.lines)==8 and all(len(m) and m.shape[1]==n for m in self.lines)
        assert self.trust.shape==(8,n) and self.slack.shape==(13,) and min(self.slack)>=0
        assert self.grams.shape==self.metric.shape==(n,n)
        assert self.response.shape==(len(self.margins),n) and len(self.margins)
        for v in [self.gradient,self.hess,self.trust,self.slack,self.grams,
                  self.metric,self.margins,self.response,self.ray,*self.lines]:
            assert np.isfinite(v).all()
        assert (self.trust>=0).all()
        assert abs(self.ray@self.grams@self.ray-1.)<3.e-7
        self.saturated = bool(np.all(self.margins>=MARGIN))

    def objective(self,x):
        r = np.minimum(0.,self.margins+self.response@x-MARGIN)
        wx = self.metric@x
        return (float(r@r/len(r)+PENALTY*(x@wx)),
                2.*(r@self.response/len(r)+PENALTY*wx))

    def cost(self,x):
        qx = self.hess@x
        v = qx@x
        g = 2.*qx
        v[:5] += self.gradient@x
        g[:5] += self.gradient
        for k,m in enumerate(self.lines,5):
            vals = m@x
            v[k] += np.maximum(vals,0.).mean()
            g[k] += (vals>0)@m/len(m)
        return v,g

    def constraints(self,x):
        """Return dimensionless nonnegative slack with an analytic subgradient."""
        v,g = self.cost(x)
        a = self.grams@x
        scale = np.maximum(self.slack,1.e-7)
        return (np.r_[(self.slack-v)/scale,1.-self.trust@x,1.-x@a],
                -np.vstack((g/scale[:,None],self.trust,2.*a)))

    def radial(self,x):
        if min(self.constraints(x)[0])>=0.: return x.copy()
        lo,hi = 0.,1.
        for _ in range(54):
            t = (lo+hi)/2.
            if min(self.constraints(t*x)[0])>=0.: lo=t
            else: hi=t
        return lo*x

    def optimise(self,mat,seed):
        """Feasible candidates only; numerical failure returns a certified incumbent."""
        maxv = np.ones(mat.shape[1])
        if mat.shape[1]>2:
            # R has no coefficient-wise cap, only the norm of the added vector.
            maxv[1:] = np.inf
        def loss(y):
            v,g = self.objective(mat@y)
            return v,g@mat
        def con(y):
            return self.constraints(mat@y)[0]
        def jac(y):
            return self.constraints(mat@y)[1]@mat
        initial = self.radial(seed)
        # mat for the scalar case contains two independent rays.
        u = np.array([initial[0],0.]) if len(maxv)==2 else initial
        if len(maxv)==2:
            u[1]=float(mat[1:,1]@initial[1:]/(mat[1:,1]@mat[1:,1]))
        out = minimize(loss,u,method='SLSQP',jac=True,bounds=list(zip(np.zeros_like(maxv),maxv)),
                       constraints=dict(type='ineq',fun=con,jac=jac),
                       options=dict(maxiter=120,ftol=1.e-11))
        candidates=[initial,np.zeros_like(seed)]
        if np.isfinite(out.x).all():
            candidates.append(self.radial(mat@np.clip(out.x,0.,maxv)))
        vals=[self.objective(x)[0] for x in candidates]
        chosen=int(np.argmin(vals))
        x=candidates[chosen]
        assert x.min()>=0 and x[0]<=1. and min(self.constraints(x)[0])>=-1.e-8
        return x,dict(status=int(out.status),nit=int(out.nit),incumbent=chosen==0,
                      zero=not bool(np.any(x)),objective=vals[chosen])

    def solve(self,arm):
        assert arm in ('S','R')
        eye=np.eye(len(self.ray))
        common=eye[:,0]
        if self.saturated:
            x=self.radial(common)
            info=dict(saturated=True,used_ray=False)
        else:
            plane=np.column_stack((common,self.ray-common))
            start=min([self.radial(self.ray),self.radial(common),np.zeros_like(common)],
                      key=lambda q:self.objective(q)[0])
            fixed,ss=self.optimise(plane,start)
            x=fixed
            info=dict(saturated=False,fixed=ss,used_ray=True)
            if arm=='R':
                proposed,rs=self.optimise(eye,fixed)
                info['free']=rs
                if self.objective(proposed)[0]<self.objective(fixed)[0]-1.e-13:
                    x=proposed
                    info['used_ray']=False
                assert self.objective(x)[0]<=self.objective(fixed)[0]+1.e-12
        n2=max(0.,float(x@self.grams@x))
        align = float(x@self.grams@self.ray)
        off = math.sqrt(max(0.,n2-align*align))
        v=self.cost(x)[0]
        assert np.all(v<=self.slack+1.e-10) and min(self.constraints(x)[0])>=-1.e-7
        if arm=='S':
            assert off<1.e-3 and n2<=1.+1.e-8
        return x,dict(info,common=float(x[0]),relative=math.sqrt(n2),off_ray=off,
                      objective=self.objective(x)[0],cost=v.tolist(),trust=float(max(self.trust@x)),
                      gap=float(max(v-self.slack)),weak_count=len(self.margins),
                      weak_min=float(min(self.margins)),weak_below=int((self.margins<MARGIN).sum()))


def checks():
    """Algebraic and feasibility tests with a non-collinear feasible repair."""
    rng=np.random.default_rng(20261214)
    peak=err=0.
    for k in range(28):
        n=2+k%6
        labels=rng.normal(size=(n,17))
        normed=labels/np.linalg.norm(labels,axis=1)[:,None]
        mat,ray,dev=coordinates(normed[0],rng.random(n-1)@normed[1:],normed[1:])
        peak=max(peak,dev)
        radius=np.linalg.norm(mat[:,1])
        gs=mat.T@mat/radius**2
        gs[0,:]=gs[:,0]=0.
        h=rng.normal(size=(13,8,n))*.008
        q=Local(rng.normal(size=(5,n))*1.e-4,h.transpose(0,2,1)@h,
           [rng.normal(size=(9,n))*.0002 for _ in range(8)],rng.random((8,n)),
           rng.random(13)*5.e-4,gs,np.eye(n),
           np.full(7,8.) if not k else rng.normal(size=7),rng.normal(size=(7,n)),ray)
        x=rng.random(n)
        d=rng.normal(size=n)
        for f in (q.objective,q.constraints):
            a=(f(x+1.e-6*d)[0]-f(x-1.e-6*d)[0])/2.e-6
            b=f(x)[1]@d
            err=max(err,float(np.max(abs(a-b)/(1.+np.abs(b)))))
        s=q.solve('S')[0]
        r=q.solve('R')[0]
        assert q.objective(r)[0]<=q.objective(s)[0]+1.e-9
    assert err<2.e-6
    q=Local(np.zeros((5,3)),np.zeros((13,3,3)),[np.zeros((1,3)) for _ in range(8)],
            np.zeros((8,3)),np.ones(13)*1.e-4,np.diag([0.,1.,1.]),np.eye(3),
            np.array([3.8]),np.asarray([[0.,0.,1.]]),np.asarray([1.,1.,0.]))
    assert q.solve('S')[0][2]==0 and q.solve('R')[0][2]>.7
    return dict(trials=29,ray_error=peak,derivative_error=err)
