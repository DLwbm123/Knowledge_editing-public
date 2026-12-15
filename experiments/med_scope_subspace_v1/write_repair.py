"""Geometry for minimum-distance endpoint correction (numpy FP64)."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def as64(a):
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite input')
    return a


class Metric:
    """H = ridge I + decay F'F, where F is the original frozen factor."""

    def __init__(self, factor, ridge, decay):
        self.ridge = float(ridge)
        assert self.ridge > 0 and decay >= 0
        self.L = math.sqrt(decay)*as64(factor)
        self.chol = cho_factor(self.ridge*np.eye(len(self.L))+self.L@self.L.T)

    def inverse(self, rows):
        rows = as64(rows)
        update = cho_solve(self.chol, self.L@rows.T)
        return (rows-update.T@self.L)/self.ridge

    def product(self, vec):
        return self.ridge*vec + self.L.T@(self.L@vec)

    def norm(self, vec):
        return math.sqrt(self.ridge*float(vec@vec) + float(np.sum((self.L@vec)**2)))


def measurement(k_u, k_bv, grad, v, metric, tol=1.e-9):
    """Single half-space lower bound, separate from the actual multiconstraint solve."""
    grad, v = as64(grad), as64(v)
    cap = min(.0005, max(0., float(k_bv)))
    excess = float(k_u)-cap
    trigger = excess > tol
    r = metric.norm(v)
    norm = float(np.linalg.norm(grad))
    gv = float(grad@v)
    den = float(grad@metric.inverse(grad))
    lb, scalar, ratio = None, None, None
    if trigger and norm>1.e-12 and den>0.:
        lb = excess/math.sqrt(den)
        if gv>0. and r>0.:
            scalar = excess/gv
            ratio = (gv/r)**2/den
            assert 0.<=ratio<=1.+1.e-8
    viable = bool(trigger and lb is not None and r>0 and lb<=r*(1.+1.e-7))
    return dict(u=float(k_u), bv=float(k_bv), cap=cap, excess=excess,
                trigger=trigger, hard=float(k_u)>.0005+tol, grad=norm, gv=gv,
                dual_sq=den, lower=lb, radius=r, scalar_fraction=scalar,
                cost_ratio=ratio, viable=viable)


def screening(rows):
    """One row per source. The immutable missing path at index 9 prevents joint success."""
    flags=[]
    for rec in rows:
        active=[q for q in rec['questions'] if q['trigger']]
        viable=bool(active) and all(q['viable'] for q in active)
        flags.append(dict(index=rec['index'],valid=len(rec['questions']),triggered=len(active),
                          viable=viable,joint_possible=viable and rec['index']!=9))
    return dict(flags=flags, advance=sum(f['joint_possible'] for f in flags)>=2)


@dataclass
class Projection:
    step: object
    status: str
    diagnostics: dict


def minimum(metric, rows, rhs, radius):
    """Minimize d'Hd/2 given rows @ d <= rhs, in units of the trust radius.

    With each row normalized to unit dual norm, solve the small nonnegative
    dual. A candidate is accepted only after checking primal feasibility,
    dual signs, stationarity and complementarity in the original coordinates.
    The trust ball is centered at the uncorrected terminal point.
    """
    rows, rhs = as64(rows), as64(rhs)
    assert rows.ndim==2 and rhs.shape==(len(rows),) and radius>0.
    info=dict(n=len(rows))
    if np.all(rhs>=0):
        return Projection(np.zeros(rows.shape[1]),'zero',info)
    inv=metric.inverse(rows)
    lengths=np.sqrt(np.maximum(0.,np.einsum('ij,ij->i',rows,inv)))
    keep=lengths>1.e-16
    if np.any(rhs[~keep]<0):
        return Projection(None,'zero_normal',info)
    unit=rows[keep]/lengths[keep,None]
    inverse=inv[keep]/lengths[keep,None]
    b=rhs[keep]/(lengths[keep]*radius)
    if b.min() < -1.-1.e-7:
        return Projection(None,'lower_bound',dict(info,lower=float(-b.min())))
    # Constraints with b>1 are automatic inside the trust radius.
    mask=b<=1.+1.e-7
    unit, inverse, b = unit[mask],inverse[mask],b[mask]
    mat=unit@inverse.T
    mat=(mat+mat.T)*.5
    info['retained']=len(b)

    def verify(lam,kind):
        if not np.isfinite(lam).all() or np.min(lam)<-1.e-10:
            return None
        lam=np.maximum(lam,0.)
        x=-(lam@inverse)
        d=x*radius
        slack=rows@d-rhs
        gap=float((lam*b).sum()+x@metric.product(x))
        comp=float(np.max(np.abs(lam*(unit@x-b))))
        station=float(np.linalg.norm(metric.product(x)+lam@unit))
        scale=max(1.,float(np.linalg.norm(lam@unit)))
        rel=float(np.max(slack/(1.e-18+lengths*radius)))
        raw=float(np.max(slack))
        if (rel>1.e-7 or raw>1.e-8 or abs(gap)>2.e-7 or comp>1.e-7 or
                station>1.e-7*scale):
            return None
        size=metric.norm(d)/radius
        note=dict(info,solver=kind,active=int((lam>1.e-10).sum()),max_residual=raw,
                  relative=rel,gap=gap,complementarity=comp,stationarity=station,
                  radius_ratio=size)
        if size>1.+1.e-7:
            return Projection(None,'radius',note)
        return Projection(d,'optimal',note)

    # Solve small active faces directly. Dependent or cycling faces use
    # a separate bound-constrained dual solve and an active-face polish.
    lam=np.zeros(len(b))
    active=[]
    for _ in range(2*len(b)+4):
        residual=mat@lam+b
        if residual.min()>=-1.e-10:
            checked=verify(lam,'active')
            if checked is not None:
                return checked
            break
        k=int(np.argmin(residual))
        if k in active:
            break
        active.append(k)
        part=mat[np.ix_(active,active)]
        z=np.linalg.lstsq(part,-b[active],rcond=1.e-13)[0]
        if np.any(z < -1.e-11) or np.max(np.abs(part@z+b[active]))>1.e-9:
            break
        lam[active]=z

    def obj(w):
        v=mat@w
        return float(w@(.5*v+b)),v+b

    res=minimize(obj,np.maximum(lam,0.),method='L-BFGS-B',jac=True,
                 bounds=[(0.,None)]*len(b),
                 options=dict(ftol=1.e-15,gtol=1.e-12,maxiter=1000,maxls=50))
    if np.isfinite(res.x).all():
        for thresh in (1.e-9,1.e-12):
            face=np.flatnonzero(res.x>thresh)
            if not len(face):
                continue
            w=np.zeros(len(b))
            w[face]=np.linalg.lstsq(mat[np.ix_(face,face)],-b[face],rcond=1.e-13)[0]
            result=verify(w,'polished')
            if result is not None:
                return result
        result=verify(res.x,'dual')
        if result is not None:
            return result
    # An uncertified result is not a proof that the nonlinear problem
    # or even its current local approximation is infeasible.
    return Projection(None,'uncertified',info)
