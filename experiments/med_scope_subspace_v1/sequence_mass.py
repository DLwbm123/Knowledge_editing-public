"""One mass on a complete candidate, with an explicit probability ceiling.

All log probabilities, prefix masses and costs use FP64. No reference labels,
question roles, KL scores or evaluation flags enter the selection functions.
"""
from functools import wraps
import math

import torch
from torch.nn.functional import softplus

GAMMA = math.log1p(1e-4)


def log_path(logp, y):
    selected = logp.gather(1, y[:, None])
    return selected, torch.cat([selected.new_zeros(1,1), selected[:-1].cumsum(0)])


def requirement(logp, y):
    """Log minimum extra (unnormalized) mass for all conditional margins."""
    gold, prefix = log_path(logp, y)
    rival = logp.scatter(1, y[:,None], -torch.inf).amax(1, keepdim=True)
    gap = rival + GAMMA - gold
    # log(exp(rival+gamma)-exp(gold)) without cancellation. Zero becomes -infinity.
    needed = rival + GAMMA + (-torch.expm1(-gap.clamp_min(0))).log()
    return (prefix+needed).flatten().max(dim=0)


def modified(logp, y, log_tau):
    """Conditional distribution on a common history ending at or before a fork."""
    data, prefix = log_path(logp, y)
    w = log_tau-prefix
    raised = torch.logaddexp(data, w)
    return logp.scatter(1,y[:,None],raised) - softplus(w,threshold=50.)


def first_wrong(logp, y):
    picked = logp.argmax(1)
    errors = (picked!=y).nonzero()
    return int(errors[0,0]) if len(errors) else len(y)


def solve(bv, proposal, y, fork):
    """Check actual greedy eligibility beforehand. The cap does not use Base."""
    logp = bv.double().log_softmax(1)
    logu = proposal.double().log_softmax(1)
    assert len(y)>0 and logp.shape==logu.shape and len(logp)==len(y)
    assert 0<=fork<len(y)
    score = logp.gather(1,y[:,None]).sum()
    upper = logu.gather(1,y[:,None]).sum()
    tau, critical = requirement(logp,y)
    required = torch.logaddexp(score,tau) - softplus(tau,threshold=50.)
    top = logp[:fork+1].topk(2,dim=1).values
    best = logu.topk(2,dim=1).values
    tied = bool((best[:,0]==best[:,1]).any() or (top[:,0]==top[:,1]).any())
    valid = (not tied and first_wrong(logp,y)==fork and first_wrong(logu,y)==len(y)
             and math.isfinite(float(tau)))
    if valid:
        z = modified(logp,y,tau)
        low = (z.gather(1,y[:,None])-z.scatter(1,y[:,None],-torch.inf).amax(1,keepdim=True)).min()
        assert abs(float(low)-GAMMA)<1e-10 and first_wrong(z,y)==len(y)
        assert abs(float(z.gather(1,y[:,None]).sum()-required)) < 1e-8
    assert torch.isfinite(torch.stack([score,upper,required])).all()
    return dict(length=len(y),fork=fork,critical=int(critical),valid=valid,tied=tied,
                anchor=float(score),candidate=float(upper),required=float(required),
                log_tau=float(tau) if valid else None,accepted=bool(valid and required<=upper))


def local_cost(base, bv, continuation, y, log_tau):
    """Compute on actual non-EOS Base prefixes, including the first fork only."""
    b = base.double().log_softmax(-1)
    p = bv.double().log_softmax(-1)
    assert len(p)==len(b)==len(continuation)>0
    size = min(len(y),len(p))
    diff = (continuation[:size]!=y[:size]).nonzero()
    if len(diff):
        size = int(diff[0,0])+1
    y = y[:size]
    q = modified(p[:size],y,log_tau)
    old = (b.exp()*(b-p)).sum(-1)
    new = (b[:size].exp()*(b[:size]-q)).sum(-1)
    gold, prefix = log_path(p[:size],y)
    w = log_tau-prefix
    extra = softplus(w,threshold=50.) - b[:size].gather(1,y[:,None]).exp()*softplus(w-gold,threshold=50.)
    err = float((new-old[:size]-extra.flatten()).abs().max())
    assert err<1e-9 and float(q.logsumexp(1).abs().max())<1e-9
    return dict(shared=size,error=err,old=float(old.mean()),
                projected=float(torch.cat([new,old[size:]]).mean()))


def run_greedy(rt,row,expert,target,log_tau):
    """Adjust only live BV logits. Use the normal adapter, KV cache and EOS stop."""
    from .analytic_decision import decode
    model=rt.runtime.llava_model()
    forward=model.forward
    current=vars(model).get('forward')
    history=[]
    active=True
    log_prefix=0.
    @wraps(forward)
    def correction(*args,**kwargs):
        nonlocal active,log_prefix
        result=forward(*args,**kwargs)
        final=result.logits[:,-1,:]
        assert final.shape[0]==1
        k=len(history)
        if active and k<len(target):
            logp=final.double().log_softmax(-1)
            t=target[k]
            w=logp.new_tensor(log_tau-log_prefix)
            log_prefix+=float(logp[0,t])
            logp[0,t]=torch.logaddexp(logp[0,t],w)
            # Shift by the maximum before casting, preserving small greedy gaps.
            final.copy_((logp-logp.amax(1,keepdim=True)).to(final.dtype))
        chosen=int(final[0].argmax())
        history.append(chosen)
        active=active and k<len(target) and chosen==target[k]
        return result
    model.forward=correction
    try:
        value=decode(rt,row,expert)
    finally:
        if current is None:
            del model.forward
        else:
            model.forward=current
    assert value['tokens']==history
    return value
