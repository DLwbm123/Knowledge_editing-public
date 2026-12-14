"""Directional logit responses at the beginning of a ten-step proposal."""
from contextlib import contextmanager
import math

import numpy as np
import torch

from .analytic_single_core import teacher, kl
from .margin_risk import coordinates, Local, PHI
from .qcqp_protocol import fp32_candidate
from .train_value import shifted_scores

FD = .001


@torch.no_grad()
def set_params(g, values):
    for p,v in zip(g.params,values,strict=True):
        p.copy_(v)


@contextmanager
def at(g, values):
    old = [p.detach().clone() for p in g.params]
    try:
        set_params(g,values)
        yield
    finally:
        set_params(g,old)


def probes(g,start,columns):
    tests=[]
    err=0.
    for v in columns.T:
        size = float(np.linalg.norm(v))
        if not size:
            tests.append((None,None,0.))
            continue
        d = v*(FD/size)
        hi,upper = fp32_candidate(start,g.scales,d)
        lo,lower = fp32_candidate(start,g.scales,-d)
        err=max(err,float(np.linalg.norm(.5*(upper-lower)-d)/FD))
        tests.append((hi,lo,size/(2*FD)))
    assert err<.003
    return tests,err


def sensitivity(g,tests,fn,z):
    h=[]
    for a,b,s in tests:
        if s==0.:
            h.append(torch.zeros_like(z))
            continue
        set_params(g,a)
        hi=fn()
        set_params(g,b)
        h.append((hi-fn())*s)
    r=torch.stack(h,-1)
    assert torch.isfinite(r).all()
    return r


def negative(g,tests,start,c):
    batch,ref,_ = c
    def fn():
        return teacher(g.runtime,batch,g.hook)[0].double()
    set_params(g,start)
    z=fn()
    h=sensitivity(g,tests,fn,z)
    base=ref.exp()
    prob=z.softmax(-1)
    linear=((prob-base).unsqueeze(-1)*h).sum(1)
    center=h-(prob.unsqueeze(-1)*h).sum(1,keepdim=True)
    trust=center.abs().amax((0,1))
    weighted=(center*prob.sqrt().unsqueeze(-1)).reshape(-1,h.shape[-1])
    fish=weighted.T@weighted/len(h)
    return linear.cpu().numpy(),trust.cpu().numpy(),fish.cpu().numpy(),z


def positive(g,tests,start,batch):
    set_params(g,start)
    g.hook.set_teacher_routing(batch['labels'])
    z,tok=shifted_scores(g.runtime,batch)
    assert tok[-1]==g.runtime.eos
    y=tok[:,None]
    alt=z.scatter(1,y,-torch.inf).argmax(-1,keepdim=True)
    m=(z.gather(1,y)-z.gather(1,alt)).squeeze(1)
    weak=[int(m.argmin())]
    missed=torch.where(m<=0.)[0]
    if len(missed) and int(missed[0])!=weak[0]:
        weak.append(int(missed[0]))
    def fn():
        a,_ = shifted_scores(g.runtime,batch)
        return (a.gather(1,y)-a.gather(1,alt)).squeeze(1)[weak].double()
    a=m[weak].double()
    return a.cpu().numpy(),sensitivity(g,tests,fn,a).cpu().numpy()


def local_problem(g,start,cols,ray,remaining):
    tests,fd_error=probes(g,start,cols)
    n=cols.shape[1]
    J=g.geo.J[:5]@cols
    hess=np.zeros((13,n,n))
    hess[:5]=.5*(J.transpose(0,2,1)@J)
    linear=g.geo.g[:5]@cols
    rows,trust,initial=[],[],[]
    gains,weak=[],[]
    for j,c in enumerate(g.constraints[5:]):
        line,lim,fish,z=negative(g,tests,start,c)
        rows.append(line)
        trust.append(lim)
        hess[j+5]=PHI*fish
        initial.append(z)
    for view in g.setup[0]:
        m,h=positive(g,tests,start,view.forward_kwargs())
        weak.extend(m)
        gains.extend(h)
    extra=cols[:,1:]/np.linalg.norm(cols[:,1])
    grams=np.zeros((n,n))
    grams[1:,1:]=extra.T@extra
    f=g.initial_metric
    fc=f.F@cols
    metric=f.ridge*(cols.T@cols)+f.decay*(fc.T@fc)
    metric/=max(float(ray@metric@ray),1.e-16)
    problem=Local(linear,hess,rows,np.asarray(trust),remaining,grams,metric,
                  np.array(weak),np.array(gains),ray)
    return problem,initial,fd_error


def decomposition(g,original):
    """Record the two exact and signed terms on identical training histories."""
    totals=[]
    for z,(batch,b,baseline) in zip(original,g.constraints[5:],strict=True):
        after=teacher(g.runtime,batch,g.hook)[0].double()
        logp=z.log_softmax(-1)
        cost=float(kl(after,b)-baseline)
        drift=(logp.exp()-b.exp())*(after-z)
        linear=float(drift.sum(-1).mean())
        movement=float(kl(after,logp))
        begin=float(kl(z,b)-baseline)
        err=abs(cost-begin-linear-movement)
        assert err<1.e-10
        totals.append(dict(start=begin,linear=linear,movement=movement,
                           positive=float(drift.sum(-1).clamp_min(0.).mean()),
                           delta=cost,error=err))
    return totals


@torch.no_grad()
def correct(g,start,remaining,arm):
    assert arm in ('R','S')
    endpoint=[p.detach().clone() for p in g.params]
    total=g.point().numpy()
    extra=g.added
    common=total-extra
    r=float(np.linalg.norm(extra))
    if r==0.:
        return dict(active=False,extra=0.,raw_extra=0.,written=float(np.linalg.norm(total)))
    cols,ray,err=coordinates(common,extra,g.A)
    assert np.linalg.norm(cols@ray-total)<1.e-7*r+1.e-13
    with torch.random.fork_rng(devices=[0]),at(g,start):
        prob,z,fd=local_problem(g,start,cols,ray,np.maximum(0.,remaining))
        coeff,meta=prob.solve(arm)
        set_params(g,endpoint)
        raw=decomposition(g,z)
        chosen,disp=fp32_candidate(start,g.scales,cols@coeff)
        _,base=fp32_candidate(start,g.scales,cols[:,0]*coeff[0])
        set_params(g,chosen)
        actual=decomposition(g,z)
        changed=float(np.linalg.norm(disp-base))
        residual=float(np.linalg.norm(disp-cols@coeff))
        assert np.allclose(g.point().numpy(),disp,rtol=1.e-10,atol=5.e-13)
    set_params(g,chosen)
    return dict(active=True,extra=changed,raw_extra=r,written=float(np.linalg.norm(disp)),
                reconstruction=err,finite_error=fd,stored_error=residual,proposal=raw,
                corrected=actual,coefficients=coeff.tolist(),solver=meta)
