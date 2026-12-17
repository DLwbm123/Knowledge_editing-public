"""Conditional four-arm replay. Shard the complete roster by the 571 sealed policy units."""
import torch

from .amplitude_calibration_core import expert_for, logits, prepare, teacher_input
from .amplitude_calibration_decode import divergence
from .fact_completion_core import REG
from .fact_completion_run import guard, supervise
from .fact_completion_screen import completed, evaluate, frozen, inputs
from .first_response_run import Response, generate
from .path_search_screen import amplitude
from .prefix_budget150 import digest, read, save
from .scope_factorial_math import solve
from .scope_pivot_math import kl


def replay(rt, prep, e, step, old, selected):
    """Cost on the actual archived Base path. Match prefixes, not output offsets alone."""
    ids=old['base']['ids']
    batch=teacher_input(rt,prep,ids)
    b,a,u=[logits(rt,batch,*args).double().log_softmax(-1)
           for args in ((),(e,),(e,step['ratio']))]
    old_mean=float(divergence(b,a).mean())
    assert abs(old_mean-old['kl']['A'])<1.e-7
    values=dict(A=old_mean,D=old_mean,B=float(divergence(b,u).mean()))
    for k,p in selected.items():
        change=0.
        if p is not None:
            for s in p['steps']:
                j=s['at']
                if j<len(ids) and ids[:j]==p['answer']['ids'][:j]:
                    raw,initial,boost=(z[j].exp().cpu() for z in (b,a,u))
                    q,_,_,_=solve(raw,initial,boost,s['y'])
                    diff=kl(raw,q[k])-kl(raw,initial)
                    assert abs(diff-s[k])<.001
                    change+=diff
        values[k]=old_mean+change/len(ids)
    return values


def outcomes(rt,ctx,r,sid,old,step,t):
    original=old['arms']['A']
    act=t['kd']
    kd=old['arms']['Y' if act=='K' else act]
    local=old['kl'] is not None
    arms=dict(A=original,D=kd,B=kd,K=kd,P=kd)
    values=None
    if local:
        a=old['kl']['A']
        value=a+old['audit']['deltas']['K'] if act=='K' else old['kl'][act]
        values=dict(A=a,D=value,B=value,K=value,P=value)
    if t['reason']=='scan':
        assert act=='A'
        i=int(sid)
        rt.seed(rt.by_order[i]['seed'])
        prep=prepare(rt,r['prompt'])
        e=expert_for(rt,i)
        if r['source']=='legacy':
            arms['B']=amplitude(ctx,r,sid,original)
        else:
            w=Response(e,'B',prep[1][4].shape[1],ctx['bank'][i]['anchor'].to(rt.device))
            arms['B']=generate(rt,w,prep)
        selected={k:t['paths'][n] if n is not None else None for k,n in t['pick'].items()}
        for k,p in selected.items():
            if p is not None:
                arms[k]=p['answer']
        if local:
            values=replay(rt,prep,e,step,old,selected)
    return dict(base=old['base'],arms=arms,kl=values,reason=t['reason'],pick=t['pick'])


@torch.no_grad()
def complete(rt,ctx,k):
    root=ctx['root']
    if 'lookup' not in ctx:
        ctx['lookup']={j:n for n,j in enumerate(ctx['ids'],1)}
        ctx['sealed']=read(root/'decisions.json')['receipts']
    units=[]
    for j in range(k,len(ctx['rows'])+1,len(ctx['ids'])):
        r,prior,policy,reply=frozen(ctx,j)
        results={}
        for sid,old in reply['outcomes'].items():
            if j in ctx['lookup']:
                n=ctx['lookup'][j]
                t=read(root/'policy'/f'{n}.json')
                assert digest(t)==ctx['sealed'][n-1] and sid==str(policy['routes']['r0'])
            else:
                t=evaluate(rt,ctx,r,prior,policy,reply,sid)
            results[sid]=outcomes(rt,ctx,r,sid,old,prior['decisions'][sid],t)
        units.append(dict(index=j,arms=results,prior=digest(reply),routes=policy['routes']))
    return dict(binding=ctx['signature'],units=units)


def run_full(root):
    guard(root)
    assert read(root/'indicators.json')['decision']['advance']
    _,signature=inputs(root)
    if not (root/'decode.exit.json').exists():
        supervise(root,'decode')
    completed(root,'decode',571)
    seen,receipts=[],[]
    for k in range(1,572):
        shard=read(root/'decode'/f'{k}.json')
        assert shard['binding']==signature
        receipts.append(digest(shard))
        seen.extend(z['index'] for z in shard['units'])
    assert sorted(seen)==list(range(1,3279))
    save(root/'sealed.json',dict(reg=REG,lock=signature,receipts=receipts))
    print('FULL_SEALED',len(seen),flush=True)
