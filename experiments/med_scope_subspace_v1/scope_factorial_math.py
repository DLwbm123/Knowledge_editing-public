"""Scalar comparator and exact projection for an arbitrary training target token."""
import torch
from .prefix_budget150 import project
from .scope_pivot_math import SCALARS,kl,lift,margin,segment


def scalar(base,a,u,y):
    # u need not win on a negative training view. Optimize for y, not argmax(u).
    values=dict(L=segment(base,a,u,y),V=segment(base,base,u,y),
                R=lift(base,a,y),T=lift(base,base,y))
    before=kl(base,a)
    costs={}
    for k,q in values.items():
        if q is None:
            costs[k]=None
        else:
            assert abs(float(q.sum())-1.)<1.e-10 and int(q.argmax())==y and margin(q,y)>-1.e-12
            costs[k]=kl(base,q)-before
    best=min((k for k in SCALARS if costs[k] is not None),key=costs.get)
    return values[best],costs[best],costs,best


def solve(base,a,u,y):
    k,dk,parts,best=scalar(base,a,u,y)
    p=project(base[None],torch.tensor([y],device=base.device))[0]
    dp=kl(base,p)-kl(base,a)
    assert dp<=dk+1.e-9
    return dict(K=k,P=p),dict(K=dk,P=dp),parts,best
