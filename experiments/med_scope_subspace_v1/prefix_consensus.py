"""Equal-length joint margin directions in the protected orthogonal complement."""
from itertools import combinations
import numpy as np

from .analytic_qcqp import scalar_alpha


def closest(rows):
    """Nearest point to zero in a hull of at most six vectors, including rank defects."""
    assert 1 <= len(rows) <= 6 and rows.ndim==2 and np.isfinite(rows).all()
    gram = rows@rows.T
    count = len(rows)
    best = np.inf
    coeff = None
    for n in range(1,count+1):
        for face in combinations(range(count),n):
            block = gram[np.ix_(face,face)]
            mat = np.ones((n+1,n+1))
            mat[-1,-1] = 0.
            mat[:n,:n] = block
            rhs = np.zeros(n+1)
            rhs[-1]=1.
            w = np.linalg.lstsq(mat,rhs,rcond=None)[0][:-1]
            if min(w)<-1.e-11 or abs(w.sum()-1.)>1.e-10:
                continue
            w = w.clip(0.)
            w /= w.sum()
            value = w@block@w
            if value<best:
                best = value
                coeff = np.zeros(count)
                coeff[list(face)] = w
    assert coeff is not None
    point = coeff@rows
    gap = float(point@point-np.min(rows@point))
    assert gap<=1.e-8
    return point,coeff,gap


def consensus(Q,d,alpha,G,m):
    assert G.shape==(6,len(d)) and len(m)==6 and 0<=alpha<=1
    assert np.isfinite(d).all() and np.isfinite(m).all()
    active = m < 1.
    assert active.any()
    V = G[active].copy()
    norms = np.linalg.norm(V,axis=1)
    V /= np.where(norms>0,norms,1.)[:,None]
    rows = V-(V@Q)@Q.T
    point,w,gap = closest(rows)
    r = Q@(Q.T@d)
    n = d-r
    length = np.linalg.norm(n)
    radius = np.linalg.norm(point)
    degenerate = bool(radius<=1.e-8 or length==0.)
    h = n if degenerate else (length/radius)*point
    steps = dict(B=alpha*d,A=alpha*(r+h),N=alpha*r+n,T=alpha*r+h)
    if degenerate:
        steps['A'] = steps['B']
        steps['T'] = steps['N']
    if alpha==1.:
        steps['N'] = steps['B']
        steps['T'] = steps['A']
    sizes = {a:float(np.linalg.norm(u)) for a,u in steps.items()}
    length_gap = max(abs(sizes['B']-sizes['A']),abs(sizes['N']-sizes['T']))
    assert length_gap<=1.e-10
    cosine = float(n@h/length**2) if length else None
    if not degenerate:
        assert np.linalg.norm(Q.T@h)<1.e-9
        assert np.min(rows@h)>=np.min(rows@n)-1.e-8
    record = dict(alpha=float(alpha),rank=Q.shape[1],norm=float(np.linalg.norm(d)),
        length=float(length),radius=float(radius),degenerate=degenerate,cosine=cosine,
        active=int(active.sum()),weights=w.tolist(),gap=gap,length_gap=length_gap,sizes=sizes,
        worst={k:float((V@v).min()) for k,v in steps.items()},
        old_min=float((V@n).min()),new_min=float((V@h).min()))
    return steps,record


def directions(geo,d,room,G,m):
    assert room.shape==(11,) and np.min(room)>=-1.e-9
    slack = .9*room.clip(0.)
    alpha = scalar_alpha(geo.g@d,.5*np.sum((geo.J@d)**2,axis=1),slack)
    steps,record = consensus(geo.constraint_basis,d,alpha,G,m)
    delta = np.array([geo.costs(np.zeros_like(d),v) for v in steps.values()])
    err = float(np.max(np.abs(delta-delta[0])))
    assert err<=1.e-10 and np.all(delta<=slack+1.e-9)
    return steps,dict(record,proxy_gap=err)


def algebra_check():
    from scipy.optimize import minimize
    rng = np.random.default_rng(20261213)
    worst_gap = worst_ref = worst_length = 0.
    for j in range(60):
        rows = rng.normal(size=(1+j%6,19))
        if j%3==1:
            rows[-1] = -rows[0]
        elif j%3==2:
            rows[-1] = rows[0]
        if j%10==0:
            rows[0]=0.
        p,w,gap=closest(rows)
        m=len(rows)
        K=rows@rows.T
        result=minimize(lambda v:v@K@v,np.full(m,1./m),jac=lambda v:2*K@v,
            method='SLSQP',bounds=[(0.,1.)]*m,
            constraints={'type':'eq','fun':lambda v:v.sum()-1.,
                         'jac':lambda v:np.ones_like(v)},options={'ftol':1.e-13,'maxiter':300})
        assert result.success and min(w)>=0 and abs(w.sum()-1.)<1.e-10
        worst_ref=max(worst_ref,float(abs(p@p-result.fun)))
        worst_gap=max(worst_gap,abs(gap))
        Q=np.linalg.qr(rng.normal(size=(19,6)))[0]
        G=rng.normal(size=(6,19))
        if j%7==0:
            G[0]=0.
        d=rng.normal(size=19)
        a=(0.,.5,1.)[j%3]
        delta,rec=consensus(Q,d,a,G,np.zeros(6))
        for u in delta.values():
            assert np.linalg.norm(Q.T@(u-a*d))<1.e-9
        worst_length=max(worst_length,rec['length_gap'])
    assert worst_gap<1.e-8 and worst_ref<1.e-8 and worst_length<1.e-10
    return dict(trials=60,dual_gap=worst_gap,reference_error=worst_ref,length_gap=worst_length)
