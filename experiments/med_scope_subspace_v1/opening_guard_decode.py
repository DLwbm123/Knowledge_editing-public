"""Only first-token substitutions. Compare full autoregressive trajectories after policy seal."""
import torch

from .amplitude_calibration_collect import check_output
from .amplitude_calibration_core import expert_for,logits,prepare,teacher_input
from .amplitude_calibration_decode import divergence,greedy
from .opening_guard_core import MOVES
from .opening_guard_policy import first
from .prefix_budget150 import digest,read
from .scope_free_decode import LOCAL,free
from .scope_pivot_decode import free_expert,with_head
from .scope_pivot_math import kl,lift,segment


def previous(ctx,r,j):
    old=read(ctx['prior']/'decode'/f'{j}.json')
    assert old['binding']==digest([ctx['previous']['lock'],r])
    assert digest(old)==ctx['past_outputs'][j-1] and old['decision']==ctx['past'][j-1]
    return old['outcomes']


def actual_deltas(b,a,u,q,z,base_full,orig_full,used):
    """Verify local costs on the long teacher batch, not just the one-token batch."""
    y=int(u.argmax())
    by=dict(P=q)
    for k in used:
        key=z['best'] if k=='K' else k
        if key not in by:
            t=a if key in ('L','R') else b
            by[key]=segment(b,t,u,y) if key in ('L','V') else lift(b,t,y)
        by[k]=by[key]
    ref=base_full[0].exp().cpu()
    raw=orig_full[0].exp().cpu()
    before=kl(ref,raw)
    result={}
    gaps=[]
    for k in used:
        v=by[k]
        assert int(v.argmax())==y and int(v.log().float().argmax())==y
        actual=kl(ref,v.log().float().double().softmax(0))-before
        gaps.append(abs(z['delta'][k]-actual))
        result[k]=actual/len(base_full)
    assert max(gaps)<.001
    return result,max(gaps)


@torch.no_grad()
def decode(rt,ctx,r,j,action):
    fresh=j>2732
    prior={} if fresh else previous(ctx,r,j)
    prompt=r['prompt']
    local=r['kind'] in LOCAL or r['kind'] in ('new_ind','direct_ind')
    prep=None
    out={}
    for sid,d in action['decisions'].items():
        i=None if sid=='None' else int(sid)
        used=sorted(set(d['choice'].values()).intersection(MOVES))
        work=[]
        if not fresh:
            past=prior[sid]
            a,m=past['arms']['A'],past['arms']['M']
            base=past['base']
            if local:
                ka,km=past['kl']['A'],past['kl']['M']
            work.append('old')
        else:
            base=d.get('base')
            if i is None:
                a=m=base=free(rt,prompt)
                work.append('off')
                ka=km=0.
        audit=dict(length=None,deltas={},roundoff=0.,suffix_observed=None,first_match=None)
        q=None
        if i is not None and (fresh or used):
            rt.seed(rt.by_order[i]['seed'])
            expert=expert_for(rt,i)
            anchor=ctx['bank'][i]['anchor'].to(rt.device)
            target=ctx['bank'][i]['y']+[rt.eos]
            geom=dict(d,a=d.get('a'),b=d.get('b'),scale=d['ratio'])
            if prep is None:
                prep=prepare(rt,prompt)
            if fresh:
                a=m=free_expert(rt,prompt,expert)
                work.append('A')
                if d['gate']['M']:
                    m=greedy(rt,prep,expert,anchor,dict(geom,scale=d['scale_m']),'P')
                    work.append('M')
                if local and base is None:
                    base=free(rt,prompt)
                    work.append('base')
            if used:
                av,u,q,z=first(rt,prep,expert,target[0],d['ratio'])
                assert z==d['score'] and int(u.argmax())==d['b0']==target[0]
                assert int(av.argmax())==d['a0']==a['ids'][0]
                _,revised=with_head(rt,lambda:greedy(rt,prep,expert,anchor,geom,'A'),0,d['a0'],q)
                assert revised['ids'][0]==target[0]
                audit['suffix_observed']=revised['ids']==target
                work.append('first')
                if local:
                    b=logits(rt,teacher_input(rt,prep,[target[0]]))[0].double().softmax(0).cpu()
            if local:
                check_output(base)
                teacher=teacher_input(rt,prep,base['ids'])
                base_full=logits(rt,teacher).double().log_softmax(1)
                orig_full=logits(rt,teacher,expert).double().log_softmax(1)
                observed=float(divergence(base_full,orig_full).mean())
                if fresh:
                    ka=km=observed
                    if d['gate']['M']:
                        changed=logits(rt,teacher,expert,d['scale_m']).double().log_softmax(1)
                        km=float(divergence(base_full,changed).mean())
                else:
                    assert abs(ka-observed)<1.e-7
                if used:
                    audit['deltas'],audit['roundoff']=actual_deltas(b,av,u,q,z,base_full,orig_full,used)
        if d.get('a0') is not None:
            audit['first_match']=d['a0']==a['ids'][0]
            if d['hard']:
                assert audit['first_match']
        cases=dict(A=a,M=m)
        if used:
            cases['P']=revised
        if not d['gate']['M']:
            assert a==m
        for x in cases.values():
            check_output(x)
        costs=None
        if local:
            check_output(base)
            audit['length']=len(base['ids'])
            if 'base' in d:
                assert base==d['base']
            costs=dict(A=ka,M=km)
            if used:
                # Representative rollout only. Every arm gets its own verified increment.
                costs['P']=ka+audit['deltas'].get('P',audit['deltas'][used[0]])
        out[sid]=dict(arms=cases,base=base if local else None,kl=costs,audit=audit,work=work)
    return dict(outcomes=out)
