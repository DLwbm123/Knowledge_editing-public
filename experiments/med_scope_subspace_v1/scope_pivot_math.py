"""Rank-constrained one-step distributions. None of the functions receives an answer."""
import torch
from .prefix_budget150 import C,project

LIMIT=.001
SCALARS=('L','V','R','T')


def kl(p,q):
    assert (p>0).all() and (q>0).all()
    z=(p*(p.log()-q.log())).sum().item()
    assert z>=-1.e-10 and z<float('inf')
    return max(0.,z)


def margin(p,y):
    competitors=p.clone()
    competitors[y]=0
    return float(p[y]-C*competitors.max())


def lift(base,start,y):
    """Optimize one logit, preserving the starting ratios of the other words."""
    others=start.clone()
    others[y]=0.
    others/=others.sum()
    level=C*others.max()
    y_mass=torch.maximum(base[y],level/(1.+level))
    q=(1.-y_mass)*others
    q[y]=y_mass
    return q


def segment(base,start,end,y):
    """Exact feasible segment for all constraints, followed by convex 1-D minimization."""
    d=end-start
    slack=start[y]-C*start
    step=d[y]-C*d
    slack[y]=step[y]=0.
    low=max(0.,float(torch.where(step>0,-slack/step,0.).max()))
    high=min(1.,float(torch.where(step<0,-slack/step,1.).min()))
    if low>high or ((step==0)&(slack<0)).any():
        return None
    def at(x):
        return (1.-x)*start+x*end
    def derivative(x):
        return -float((base*(d/at(x))).sum())
    if torch.equal(start,base) or derivative(low)>=0:
        return at(low)
    if derivative(high)<=0:
        return at(high)
    for _ in range(53):
        mid=(low+high)*.5
        if derivative(mid)<0:
            low=mid
        else:
            high=mid
    return at((low+high)*.5)


def solve(base,a,u):
    for z in (base,a,u):
        assert z.dtype==torch.float64 and z.ndim==1 and abs(float(z.sum())-1.)<1.e-9
        assert torch.isfinite(z).all() and (z>0).all()
    y=int(u.argmax())
    assert int(a.argmax())!=y
    best=project(base[None],torch.tensor([y],device=base.device))[0]
    candidates=dict(P=best,L=segment(base,a,u,y),V=segment(base,base,u,y),
                    R=lift(base,a,y),T=lift(base,base,y),E=u if margin(u,y)>=0 else None)
    before=kl(base,a)
    diff={}
    for name,q in candidates.items():
        if q is None:
            diff[name]=None
            continue
        assert abs(float(q.sum())-1.)<1.e-10 and int(q.argmax())==y and margin(q,y)>-1.e-12
        diff[name]=kl(base,q)-before
    key=min((k for k in SCALARS if diff[k] is not None),key=diff.get)
    diff['K']=diff[key]
    assert all(d is None or d>=diff['P']-1.e-9 for d in diff.values())
    ok={k:d is not None and d<=LIMIT for k,d in diff.items()}
    assert not ok['K'] or ok['P']
    return best,dict(before=before,delta=diff,best=key,ok=ok)
