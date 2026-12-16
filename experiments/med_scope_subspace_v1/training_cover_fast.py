"""Constraint generation for *non-initial* iterations of the registered QP.

The optimization problem, FP32 writes and all nonlinear checks are unchanged.
Only positive inequalities with a strictly interior linearized witness can
have their full Jacobian rows replaced by a directional evaluation.
"""
import gc
import time
import numpy as np
import torch

from .write_repair import minimum
from .write_repair_correct import linear_limits
from .write_repair_measure import margins


def tangent(y, params, scales, vector):
    """J_y @ vector via d/dw <grad_params (w @ y), vector>."""
    assert y.ndim == 1 and len(params)==len(scales)
    directions=[]
    start=0
    for p,s in zip(params,scales,strict=True):
        stop=start+p.numel()
        directions.append(torch.as_tensor(vector[start:stop]*s,device=p.device,
                                          dtype=p.dtype).reshape_as(p))
        start=stop
    assert start==len(vector)
    w=torch.ones_like(y,requires_grad=True)
    vjp=torch.autograd.grad(y,params,grad_outputs=w,create_graph=True)
    speed,=torch.autograd.grad(vjp,w,grad_outputs=directions)
    return speed.detach().cpu().double().numpy()


def slack(floor, measured, change):
    # Linear inequality: floor-m + 0.1*max(floor-m,0) - J_m @ (d-point) <= 0
    error=floor-measured
    return change-error-.1*np.maximum(error,0.)


def interior(gap, speed):
    # This only controls the computing path. A small slack requires the full row.
    return gap > .05*(1.+np.abs(speed))


def diagnostic(stats):
    return {k:v for k,v in stats.items() if k in (
        'checked','disabled','error','full_seconds','trial_seconds','fallback','certified',
        'rows_skipped','jvps','explicit_rows','max_product_error','max_scaled_error',
        'max_step_error','min_interior','fp32_equal','full_residual','triggered')}


def dense(problem,point):
    j,b=problem.jacobian(point)
    return minimum(problem.metric,j,b,problem.radius),j,b


def reduced(problem,point,stats):
    case=problem.case
    guard=case.guard
    jac,defects=[],[]
    with case.attach():
        for constraint,cap in zip(guard.constraints,problem.caps,strict=True):
            v=guard.value(constraint)
            jac.append(guard.gradient(v).numpy())
            defects.append(float(v.detach())-cap)
    # Initially all negative and original-reference inequalities are explicit.
    # After the first sweep, any close positive inequalities also become explicit.
    explicit=set()
    for iteration in range(2):
        g=np.stack(jac)
        b=linear_limits(np.array(defects),g,point)
        answer=minimum(problem.metric,g,b,problem.radius)
        if answer.step is None:
            return None
        offset=answer.step-point
        need=[]
        all_speeds=[]
        smallest=None
        with case.attach() as hook:
            for row,(batch,floor) in enumerate(zip(case.pos,problem.floors,strict=True)):
                scores=margins(case.rt,hook,batch)
                values=scores.detach().cpu().numpy()
                stats['jvps']+=1
                guard.counters['budget_backwards']+=2
                speed=tangent(scores,guard.params,guard.scales,offset)
                if not np.isfinite(speed).all():
                    return None
                room=slack(floor,values,speed)
                all_speeds.append(speed)
                far=interior(room,speed)
                for j in range(len(speed)):
                    if (row,j) in explicit:
                        continue
                    if not far[j]:
                        need.append((row,j))
                    else:
                        smallest=float(room[j]) if smallest is None else min(smallest,float(room[j]))
                del scores
        if not need:
            return answer,np.concatenate(all_speeds),len(explicit),smallest
        if iteration:
            return None
        with case.attach() as hook:
            for row,(batch,floor) in enumerate(zip(case.pos,problem.floors,strict=True)):
                indexes=[j for r,j in need if r==row]
                if not indexes:
                    continue
                scores=margins(case.rt,hook,batch)
                for j in indexes:
                    defects.append(floor[j]-float(scores[j].detach()))
                    jac.append(-guard.gradient(scores[j],retain=j!=indexes[-1]).numpy())
                    explicit.add((row,j))
                del scores
    raise AssertionError()


@torch.no_grad()
def writes_equal(problem,a,b):
    offset=0
    for x,s in zip(problem.origin,problem.case.guard.scales,strict=True):
        size=x.numel()
        def rounded(d):
            y=torch.as_tensor(d[offset:offset+size],device=x.device).reshape_as(x)
            return (x+y*s).float()
        if not torch.equal(rounded(a),rounded(b)):
            return False
        offset+=size
    assert offset==len(a)==len(b)
    return True


def solve(problem,point,stats):
    if not np.any(point) or stats.get('disabled'):
        return dense(problem,point)[0]
    stats['triggered']=stats.get('triggered',0)+1
    for k in ('jvps','certified','fallback','explicit_rows','rows_skipped'):
        stats.setdefault(k,0)
    t0=time.monotonic()
    try:
        witness=reduced(problem,point,stats)
    except (RuntimeError,NotImplementedError) as exc:
        stats.update(disabled=True,error=type(exc).__name__)
        print('DIRECTIONAL_FALLBACK',type(exc).__name__,str(exc)[:150],flush=True)
        witness=None
    if witness is None:
        if stats.get('disabled'):
            gc.collect()
            torch.cuda.empty_cache()
        stats['fallback']+=1
        return dense(problem,point)[0]
    answer,speeds,explicit,least=witness
    if not stats.get('checked'):
        t1=time.monotonic()
        reference,j,b=dense(problem,point)
        t2=time.monotonic()
        direct=-(j[problem.ncalls:]@(answer.step-point))
        err=float(np.max(np.abs(speeds-direct)))
        relative=float(np.max(np.abs(speeds-direct)/(1.+np.abs(direct))))
        residual=float(np.max(j@answer.step-b))
        same=reference.step is not None and writes_equal(problem,reference.step,answer.step)
        stats.update(checked=True,trial_seconds=t1-t0,full_seconds=t2-t1,
                     max_product_error=err,max_scaled_error=relative,full_residual=residual,
                     fp32_equal=same,max_step_error=(None if reference.step is None else
                     float(np.max(np.abs(answer.step-reference.step)))))
        stats['disabled']=not (same and relative<=1.e-4 and residual<=1.e-8)
        print('PRODUCT_CHECK',same,relative,residual,round(t1-t0,2),round(t2-t1,2),flush=True)
        # This round always takes the direct answer, including on failure.
        return reference
    stats['certified']+=1
    stats['rows_skipped']+=len(speeds)-explicit
    stats['explicit_rows']+=explicit
    if least is not None:
        stats['min_interior']=min(least,stats.get('min_interior',least))
    return answer
