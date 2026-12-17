"""Compute decisions before reading any previous decoder trajectories or test references."""
from collections import Counter
import torch

from .amplitude_calibration_core import expert_for,logits,prepare,teacher_input
from .amplitude_calibration_collect import check_output
from .opening_guard_core import REG,PREVIOUS,SIZES,MOVES
from .opening_guard_fit import roster,training
from .opening_guard_rules import acceptable,choose,want_length
from .prefix_budget150 import digest,read,save
from .response_certificate_train import origin
from .scope_free_decode import free
from .scope_pivot_math import solve
from .scope_pivot_policy import context as prior_context,policy as earlier


def context(root,rt,phase):
    prior=origin(root)
    data,lock=roster(root)
    previous=prior_context(prior,rt,'policy')
    assert previous['lock']==data['previous'] and previous['rows']==data['rows'][:2732]
    _,fit=training(root)
    past=read(prior/'decisions.json')
    assert digest(past)==data['actions'] and past['lock']==data['previous']
    ctx=dict(previous=previous,prior=prior,lock=lock,rows=data['rows'],theta=fit['summary']['theta'],
             past=past['receipts'],bank=previous['weights'][0])
    if phase=='decode':
        sealed=read(prior/'sealed.json')
        action=read(root/'decisions.json')
        assert sealed['reg']==PREVIOUS and sealed['lock']==data['previous']
        assert action['reg']==REG and action['lock']==lock
        ctx.update(past_outputs=sealed['receipts'],actions=action['receipts'])
    return ctx


def first(rt,prep,expert,y,scale):
    # Same one-token teacher batch for each arm. No answer token is in the causal past.
    batch=teacher_input(rt,prep,[y])
    a=logits(rt,batch,expert)[0].double().softmax(0).cpu()
    u=logits(rt,batch,expert,scale)[0].double().softmax(0).cpu()
    if int(a.argmax())==int(u.argmax()) or int(u.argmax())!=y:
        return a,u,None,None
    b=logits(rt,batch)[0].double().softmax(0).cpu()
    q,score=solve(b,a,u)
    return a,u,q,score


@torch.no_grad()
def decide(rt,ctx,prompt,i,opening):
    d={k:opening[k] for k in ('gate','ratio','visual','scale_m')}
    d.update(hard=False,score=None,suffix=False,same=None,target=None,
             a=opening.get('a'),b=opening.get('b'))
    base=None
    if d['visual'] and d['ratio']>1:
        assert i is not None
        rt.seed(rt.by_order[i]['seed'])
        expert=expert_for(rt,i)
        t=ctx['bank'][i]
        target=t['y']+[rt.eos]
        prep=prepare(rt,prompt)
        a,u,_,score=first(rt,prep,expert,target[0],d['ratio'])
        d.update(same=int(a.argmax())==int(u.argmax()),target=int(u.argmax())==target[0],
                 a0=int(a.argmax()),b0=int(u.argmax()),original=int(a.argmax())==target[0],
                 hard=score is not None,score=score)
        if score is not None:
            batch=teacher_input(rt,prep,target)
            winners=logits(rt,batch,expert).argmax(1).tolist()
            d['suffix']=winners[1:]==target[1:]
            if want_length(d):
                base=free(rt,prompt)
                check_output(base)
                d['base_length']=len(base['ids'])
    d['choice']=choose(d,ctx['theta'])
    if base is not None:
        d['base']=base
    return d


def policy(rt,ctx,r,j,routes):
    if j<=2732:
        old=read(ctx['prior']/'policy'/f'{j}.json')
        assert digest(old)==ctx['past'][j-1]
        assert old['binding']==digest([ctx['previous']['lock'],r])
    else:
        assert r['source']=='direct'
        old=earlier(rt,ctx['previous'],dict(source='fresh',prompt=r['prompt']),j,routes)
    actions={}
    for sid,step in old['decisions'].items():
        idx=None if sid=='None' else int(sid)
        actions[sid]=decide(rt,ctx,r['prompt'],idx,step)
    return dict(routes=old['routes'],decisions=actions)


def seal(root,stage):
    data,lock=roster(root)
    receipt=read(root/(stage+'.exit.json'))
    assert receipt['code']=={'5':0,'6':0} and receipt['done']==receipt['all']==SIZES[stage]
    theta=read(root/'trained.json')['summary']['theta']
    if stage=='decode':
        decisions=read(root/'decisions.json')
        assert decisions['reg']==REG and decisions['lock']==lock
    units=[]
    stats=Counter()
    seen={}
    for j,r in enumerate(data['rows'],1):
        p=read(root/stage/f'{j}.json')
        assert p['binding']==digest([lock,r])
        if stage=='policy':
            assert set(p['decisions'])=={str(k) for k in p['routes'].values()}
            idx=p['routes']['r0']
            d=p['decisions'][str(idx)]
            for t in p['decisions'].values():
                assert choose(t,theta)==t['choice']
                if 'base' in t:
                    assert len(t['base']['ids'])==t['base_length']
            check=(idx,d)
            stats.update(dict(hard=int(d['hard']),suffix=int(d['suffix']),eligible=int(acceptable(d)),
                              length=int('base_length' in d)))
            stats.update(k+'_'+x for k,x in d['choice'].items())
        else:
            action=read(root/'policy'/f'{j}.json')
            assert p['action']==digest(action)==decisions['receipts'][j-1]
            assert set(p['outcomes'])==set(action['decisions'])
            for sid,v in p['outcomes'].items():
                d=action['decisions'][sid]
                for x in d['choice'].values():
                    assert ('P' if x in MOVES else x) in v['arms']
                stats.update(v['work'])
            v=p['outcomes'][str(action['routes']['r0'])]
            check={a:digest(x) for a,x in v['arms'].items()}
        q=r['prompt']
        k=q['image_sha256'],q['question']
        assert seen.setdefault(k,check)==check
        units.append(digest(p))
    save(root/('decisions.json' if stage=='policy' else 'sealed.json'),
         dict(reg=REG,lock=lock,receipts=units,report=dict(stats)))
    print('LOCKED',stage,len(units),stats,flush=True)
