"""Analytic forward-KL costs of a specified greedy decision, independent of data roles."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class OrderProjection:
    logp: torch.Tensor
    cost: torch.Tensor
    pooled: torch.Tensor


def kl_from(logb, logp):
    return (logb.exp()*(logb-logp)).sum(-1)


def order_projection(logb, winner, gap):
    """Minimise KL(b||p) for p[y] >= exp(gap)*p[j], all j != y.

    Inputs are normalized log-probabilities, token ids and nonnegative
    logit gaps, one per row. For gap zero the minimum is a weak-order
    lower bound, not an instruction to override a decoder's tie breaker.
    """
    if logb.ndim != 2 or logb.size(1) < 2 or logb.dtype != torch.float64:
        raise ValueError('Use a double-precision batch of log probabilities')
    if winner.shape != logb.shape[:1] or gap.shape != winner.shape:
        raise ValueError('Supply one winner and one gap per row')
    if not torch.isfinite(logb).all() or not ((gap>=0)&(gap<=50)).all():
        raise ValueError('Nonfinite distribution or invalid gap')
    if logb.logsumexp(1).abs().max()>1e-10:
        raise ValueError('Inputs must be normalized')
    y = winner[:,None]
    b = logb.exp()
    own = b.gather(1,y)
    ratio = gap.double().exp()[:,None]
    # KKT gives p[y]=ratio*t, p[j]=min(t,b[j]). With competitors
    # sorted descending, the running pool average rises only up to
    # the last active inequality. Zero out y before sorting.
    competitors = b.scatter(1,y,0.).sort(descending=True).values
    k = torch.arange(1,b.size(1),device=b.device,dtype=b.dtype)
    levels = (own+competitors[:,:-1].cumsum(1))/(ratio+k)
    t = torch.maximum(own/ratio,levels.amax(1,keepdim=True))
    logt = t.log()
    logp = torch.minimum(logb,logt).scatter(1,y,logt+gap.double()[:,None])
    feasible = logb.gather(1,y) >= logb.scatter(1,y,-torch.inf).amax(1,keepdim=True)+gap[:,None]
    logp = torch.where(feasible,logb,logp)
    if logp.logsumexp(1).abs().max()>2e-10:
        raise ArithmeticError('Projection normalization error')
    if (logp.scatter(1,y,-torch.inf).amax(1)+gap-logp.gather(1,y)[:,0]).max()>1e-10:
        raise ArithmeticError('Projection constraint violated')
    pooled = ((logb>logt).scatter(1,y,False)).sum(1)
    return OrderProjection(logp,kl_from(logb,logp),pooled)


def first_branch_bound(logb, base_tokens, end_tokens):
    """Necessary KL on the Base path to preserve one greedy candidate.

    Only common histories through the first differing token constrain the
    Base path. The first difference can be an early candidate EOS. The
    Base EOS prediction, like every position after divergence, is excluded.
    """
    if len(base_tokens)!=len(logb) or not end_tokens:
        raise ValueError('Check the answer boundaries')
    shared = min(len(base_tokens),len(end_tokens))
    proposed = torch.as_tensor(end_tokens[:shared],device=logb.device,dtype=torch.long)
    diff = (proposed!=base_tokens[:shared]).nonzero().flatten()
    stop = int(diff[0])+1 if len(diff) else shared
    projection = order_projection(logb[:stop],proposed[:stop],logb.new_zeros(stop))
    return dict(positions=stop,diverged=bool(len(diff)),floor=float(projection.cost.sum()/len(logb)),
                shared_top_mismatch=int((logb[:stop].argmax(1)!=base_tokens[:stop]).sum()))


def constrained_costs(logb, med, end, linear):
    """Separate the all-positions bound from the frozen-agreement comparison."""
    y = end.argmax(1)
    same = y==med.argmax(1)
    margins = end.double().topk(2,dim=1).values
    gap = (.5*(margins[:,0]-margins[:,1])).clamp_max(.1)
    logm = med.double().log_softmax(1)
    logl = linear.double().log_softmax(1)
    loge = end.double().log_softmax(1)
    km = kl_from(logb,logm)
    kl = kl_from(logb,logl)
    ke = kl_from(logb,loge)
    zero = order_projection(logb,y,torch.zeros_like(gap))
    with_margin = order_projection(logb,y,gap)
    # Use the previous method's exact agreement branch and decision ties.
    edit = ~same & (gap>0)
    frozen = torch.where(same,km,torch.where(edit,with_margin.cost,ke))
    winner = torch.where(same,med.argmax(1),torch.where(edit,with_margin.logp.argmax(1),y))
    flips = int((winner!=y).sum())
    if flips:
        raise ArithmeticError('The strict projected winner changed')
    if (zero.cost-with_margin.cost).max()>1e-9 or (with_margin.cost-ke).max()>1e-9:
        raise ArithmeticError('Infeasible lower bound')
    deviation = gap-(logl.gather(1,y[:,None])[:,0]-logl.scatter(1,y[:,None],-torch.inf).amax(1))
    if (frozen-kl).max()>1e-5:
        raise ArithmeticError('Check the rounded line projection')
    return dict(absolute_med=float(km.mean()),absolute_raw=float(ke.mean()),
                absolute_line=float(kl.mean()),absolute_pooled=float(frozen.mean()),
                absolute_all_weak=float(zero.cost.mean()),absolute_all_margin=float(with_margin.cost.mean()),
                winner_changes=flips,changed=int((~same).sum()),changed_ties=int((~same & ~edit).sum()),
                line_margin_shortfall=float(deviation[edit].clamp_min(0).max()) if edit.any() else 0.,
                pooled_max=int(with_margin.pooled.max()),positions=len(y))
