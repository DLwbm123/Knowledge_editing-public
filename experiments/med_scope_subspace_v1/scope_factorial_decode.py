"""Greedy decoding after action lock, and actual protection costs on the Base path."""
import torch

from .amplitude_calibration_collect import check_output
from .amplitude_calibration_core import expert_for,logits,prepare,teacher_input
from .amplitude_calibration_decode import divergence,greedy
from .prefix_budget150 import digest,read
from .scope_free_decode import LOCAL,free
from .scope_pivot_decode import free_expert,with_head
from .scope_pivot_math import kl
from .scope_factorial_core import OLD
from .scope_factorial_math import solve
from .scope_factorial_policy import first


def saved(ctx,r,j,action):
    v=read(ctx['prev']/'decode'/f'{j}.json')
    assert digest(v)==ctx['outputs'][j-1]
    assert v['action']==ctx['history']['receipts'][j-1]
    assert v['binding']==digest([ctx['history']['lock'],r])
    assert action['history']==v['action'] and set(v['outcomes'])==set(action['decisions'])
    return v['outcomes']


def measured(rt,prep,base,e,d,prior,dist,used,has_B):
    """B affects internal states. A head replacement keeps all later KV states fixed."""
    batch=teacher_input(rt,prep,base['ids'])
    ref=logits(rt,batch).double().log_softmax(1)
    init=logits(rt,batch,e).double().log_softmax(1)
    path=divergence(ref,init)
    a=float(path.mean())
    if prior is not None:
        assert abs(a-prior)<1.e-7
    else:
        prior=a
    values=dict(A=prior)
    if has_B:
        shifted=logits(rt,batch,e,d['ratio']).double().log_softmax(1)
        values['B']=float(divergence(ref,shifted).mean())
    diff={}
    for k in used:
        q=dist[k].log().float().double().softmax(0)
        actual=kl(ref[0].exp().cpu(),q)-float(path[0])
        assert abs(actual-d['cost'][k])<.001
        diff[k]=actual/len(path)
    if used:
        values['Y']=prior+diff[used[0]]
    return values,diff


@torch.no_grad()
def decode(rt,ctx,r,j,action):
    fresh=j>OLD
    prev={} if fresh else saved(ctx,r,j,action)
    prompt=r['prompt']
    local=r['kind'] in LOCAL or r['kind'] in ('new_ind','direct_ind','extra_ind')
    outcomes={}
    prep=None
    for sid,d in action['decisions'].items():
        i=None if sid=='None' else int(sid)
        picked=set(d['choice'].values())
        has_B='B' in picked
        used=sorted(picked.intersection('KP'))
        work=[]
        cost=None
        base=None
        if not fresh:
            last=prev[sid]
            a=last['arms']['A']
            base=last['base']
            if local:
                cost=last['kl']['A']
            work.append('old_A')
        elif i is None:
            a=free(rt,prompt)
            if local:
                base=a
                cost=0.
            work.append('off')
        else:
            rt.seed(rt.by_order[i]['seed'])
            a=free_expert(rt,prompt,expert_for(rt,i))
            work.append('A')
            if local:
                base=free(rt,prompt)
                work.append('base')
        arms={'A':a}
        values=dict(A=cost) if local else None
        delta={}
        audit=dict(same_B=None,first=None,suffix=None)
        if d['hard']:
            assert a['ids'][0]==d['a0']!=d['b0']
        if i is not None and (used or has_B or (local and fresh)):
            rt.seed(rt.by_order[i]['seed'])
            expert=expert_for(rt,i)
            bank=ctx['bank'][i]
            anchor=bank['anchor'].to(rt.device)
            target=bank['y']+[rt.eos]
            if prep is None:
                prep=prepare(rt,prompt)
            dist={}
            if used or has_B:
                assert d['hard'] and d['suffix'] and d['b0']==target[0]
                geom=dict(a=d['a'],b=d['b'],scale=d['ratio'])
            if has_B:
                b=greedy(rt,prep,expert,anchor,geom,'P')
                assert b['ids'][0]==target[0]
                arms['B']=b
                work.append('B')
            if used:
                batch,av,u=first(rt,prep,expert,target[0],d['ratio'])
                p=logits(rt,batch)[0].double().softmax(0).cpu()
                dist,check,_,_=solve(p,av,u,target[0])
                assert all(abs(check[k]-d['cost'][k])<1.e-9 for k in 'KP')
                assert int(av.argmax())==d['a0'] and int(u.argmax())==d['b0']
                for k in used:
                    assert int(dist[k].log().float().argmax())==target[0]
                # Use K whenever K is present, including all full-scalar activations.
                _,y=with_head(rt,lambda:greedy(rt,prep,expert,anchor,geom,'A'),0,d['a0'],dist[used[0]])
                audit.update(first=y['ids'][0]==target[0],suffix=y['ids']==target)
                assert audit['first']
                if has_B:
                    audit['same_B']=b['ids']==y['ids']
                arms['Y']=y
                work.append('Y')
            if local:
                values,delta=measured(rt,prep,base,expert,d,cost,dist,used,has_B)
                work.append('path')
        for value in arms.values():
            check_output(value)
        if local:
            check_output(base)
            assert set(values)==set(arms) and values['A'] is not None
        audit.update(length=len(base['ids']) if local else None,deltas=delta)
        outcomes[sid]=dict(arms=arms,kl=values,base=base if local else None,audit=audit,work=work)
    return dict(outcomes=outcomes)
