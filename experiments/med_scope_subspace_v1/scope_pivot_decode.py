"""Evaluate one rank change on the A decoder. No test answers are read in this stage."""
import torch

from .amplitude_calibration_core import expert_for,logits,prepare,teacher_input
from .amplitude_calibration_collect import check_output
from .amplitude_calibration_decode import divergence,greedy
from .prefix_budget150 import digest
from .scope_free_decode import LOCAL,free
from .scope_pivot_math import kl,solve
from .scope_pivot_policy import retrieve


def archive(ctx,r,j,sid,step):
    old=retrieve(ctx,'old',j,'decode')
    choice=retrieve(ctx,'old',j)
    assert digest(choice)==old['step']
    assert old['binding']==choice['binding']==digest([ctx['prior'],r])
    v=old['outcomes'][sid]
    baseline=v['arms']['A']
    frozen_m=baseline
    b=None
    n=r['position']
    ka=km=v['kl']['A'] if v['kl'] is not None else None
    if r['source']=='legacy':
        first=retrieve(ctx,'first',n,'decode')
        assert first['policy']==ctx['receipts']['first']['receipts'][n-1]
        saved=first['experts'][sid]['arms']
        assert baseline==saved['A']
        b=saved['B']
        if step['gate']['M']:
            delta=retrieve(ctx,'margin',n,'decode')
            assert delta['past']==digest(first) and delta['binding']==ctx['receipts']['margin']['receipts'][n-1]
            t=delta['checks'][sid]
            frozen_m=t.get('new',saved['P'])
            assert ka is None
    else:
        prev=retrieve(ctx,'panel',n,'decode')
        assert prev['action']==ctx['receipts']['panel']['receipts'][n-1]
        assert prev['admit']==step['gate']['M'] and prev['arms']['A']==baseline
        frozen_m=prev['arms']['M']
        if ka is not None:
            assert prev['kl']['A']==ka and prev['base']==v['base']
            km=prev['kl']['M']
        if choice['decisions'][sid]['scale']>1:
            assert abs(choice['decisions'][sid]['scale']-step['ratio'])<1.e-7
            b=v['arms']['S']
        elif prev['admit']:
            b=prev['arms']['B']
    return baseline,frozen_m,b,v['base'],ka,km


def first_split(a,b):
    if b['cap'] or not b['eos'] or a['ids']==b['ids']:
        return None
    for i,(s,t) in enumerate(zip(a['ids'],b['ids'])):
        if s!=t:
            return i
    raise AssertionError('unexpected proper prefix')


def with_head(rt,run,position,expected,update=None):
    """Only the logits at one position are touched. The expert and KV cache stay on A."""
    seen=[]
    calls=0
    def intercept(module,args,output):
        nonlocal calls
        k=calls
        calls+=1
        if k!=position:
            return
        assert output.shape[0]==1 and output.ndim==3 and output.dtype==torch.float32
        old=output[0,-1]
        assert int(old.argmax())==expected
        seen.append(old.detach().double().softmax(0).cpu())
        if update is not None:
            replacement=update.log().to(old)
            assert int(replacement.argmax())==int(update.argmax())
            old.copy_(replacement)
    receipt=rt.model.get_output_embeddings().register_forward_hook(intercept)
    try:
        out=run()
    finally:
        receipt.remove()
    assert len(seen)==1 and calls==len(out['ids'])
    return seen[0],out


def joint_prefix(rt,prep,expert,anchor,step,a,b,j):
    """The shared predictor is evaluated without seeing later generated tokens."""
    batch=teacher_input(rt,prep,a['ids'][:j+1])
    def at(writer=None,scale=1.):
        return logits(rt,batch,writer,scale)[-1].double().softmax(0).cpu()
    base=at()
    values={}
    replay=0
    for tag,output,scale in [('A',a,1.),('B',b,step['ratio'])]:
        v=at(expert,scale)
        token=output['ids'][j]
        if int(v.argmax())!=token:
            # At a roundoff tie verify the original cached decoder before intervening.
            v,repeated=with_head(rt,lambda:greedy(rt,prep,expert,anchor,step,tag),j,token)
            assert repeated==output
            replay+=1
        values[tag]=v
    return base,values['A'],values['B'],replay


def pivot(rt,prep,expert,anchor,step,a,b,base_answer,dist):
    j=first_split(a,b)
    if j is None:
        return None,None
    base,p,u,repeated=joint_prefix(rt,prep,expert,anchor,step,a,b,j)
    winner=b['ids'][j]
    assert winner==int(u.argmax()) and p.argmax()!=winner
    q,record=solve(base,p,u)
    record.update(index=j,cached_rechecks=repeated)
    z=None
    if record['ok']['P']:
        def run():
            return greedy(rt,prep,expert,anchor,step,'A')
        _,z=with_head(rt,run,j,a['ids'][j],q)
        assert z['ids'][:j+1]==b['ids'][:j+1]
        # All other admitted distributions have the same argmax and share this rollout.
    if base_answer is not None:
        ref=base_answer['ids']
        on=j<len(ref) and ref[:j]==a['ids'][:j]
        check=0.
        if on:
            raw,md=dist
            bz=raw[j].exp().cpu()
            az=md[j].exp().cpu()
            full=kl(bz,q)-kl(bz,az)
            check=full-record['delta']['P']
            assert abs(check)<.001
        record.update(on_base=on,length=len(ref),full_path_roundoff=check,
                      effect={k:(d/len(ref) if on and record['ok'][k] else 0.)
                              for k,d in record['delta'].items()})
    return record,z


@torch.no_grad()
def decode(rt,ctx,row,j,action):
    prompt=row['prompt']
    prep=None
    fresh=row['source']=='fresh'
    local=row['kind'] in LOCAL or row['kind']=='new_ind'
    out={}
    for sid,step in action['decisions'].items():
        step=dict(step,scale=step['ratio'])
        aid=None if sid=='None' else int(sid)
        gate=step['gate']
        required=gate['Qtry'] or gate['Ntry']
        work=[]
        if fresh:
            a=m=b=base=ka=km=None
        else:
            a,m,b,base,ka,km=archive(ctx,row,j,sid,step)
        if aid is None:
            assert not required and not gate['M']
            if fresh:
                a=m=free(rt,prompt)
                work.append('off')
                if local:
                    base=a
                    ka=km=0.
        elif fresh or required:
            rt.seed(rt.by_order[aid]['seed'])
            expert=expert_for(rt,aid)
            anchor=ctx['weights'][0][aid]['anchor'].to(rt.device)
            if prep is None:
                prep=prepare(rt,prompt)
            if fresh:
                a=free_expert(rt,prompt,expert)
                work.append('A')
                m=a
                if gate['M']:
                    m=greedy(rt,prep,expert,anchor,dict(step,scale=step['scale_m']),'P')
                    work.append('M')
                if local:
                    base=free(rt,prompt)
                    work.append('base')
            if required:
                if b is None:
                    b=greedy(rt,prep,expert,anchor,step,'B')
                    work.append('B')
                else:
                    work.append('prior_B')
        guard=None
        dist=None
        if local:
            check_output(base)
            if aid is not None and (fresh or required):
                tf=teacher_input(rt,prep,base['ids'])
                raw=logits(rt,tf).double().log_softmax(1)
                ref=logits(rt,tf,expert).double().log_softmax(1)
                dist=raw,ref
                observed=float(divergence(raw,ref).mean())
                if fresh:
                    ka=observed
                    km=ka
                    if gate['M']:
                        km=float(divergence(raw,logits(rt,tf,expert,step['scale_m']).double().log_softmax(1)).mean())
                else:
                    assert abs(observed-ka)<1.e-7
                if required:
                    kb=float(divergence(raw,logits(rt,tf,expert,step['ratio']).double().log_softmax(1)).mean())
            guard=dict(A=ka,M=km,B=kb if required else ka)
            assert all(x is not None and x>=-1.e-7 for x in guard.values())
        cases=dict(A=a,M=m,B=b if required else a)
        rec=None
        if required:
            rec,changed=pivot(rt,prep,expert,anchor,step,a,b,base if local else None,dist)
            if rec is not None:
                work.append('split')
            if changed is not None:
                cases['P']=changed
                work.append('use')
        for result in cases.values():
            check_output(result)
        if not gate['M']:
            assert a==m
        out[sid]=dict(arms=cases,base=base,kl=guard,pivot=rec,work=work)
    return dict(outcomes=out)


def free_expert(rt,prompt,expert):
    ans=rt.generate(prompt,expert)
    return dict(ids=ans['tokens'],cap=ans['at_cap'],raw=ans['answer'],eos=ans['eos'])
