"""Lock the decisions of every arm before any decoding or scoring."""
from collections import Counter
import torch

from .amplitude_calibration_core import expert_for,logits,prepare,read_response,teacher_input
from .opening_guard_fit import roster as previous_roster
from .prefix_budget150 import digest,norm,read,save
from .response_certificate_train import HALF,origin,score
from .scope_free_core import encode,representation
from .scope_free_policy import visual_match
from .scope_pivot_fit import scores
from .scope_pivot_policy import context as previous_context
from .scope_factorial_core import OLD,PREVIOUS,REG,SIZES,actions
from .scope_factorial_fit import roster,training
from .scope_factorial_math import solve


def context(root,rt,phase):
    prev=origin(root)
    data,lock=roster(root)
    _,fit=training(root)
    old,check=previous_roster(prev)
    assert data['rows'][:OLD]==old['rows'] and check==data['previous']
    parent=previous_context(origin(prev),rt,'policy')
    assert parent['lock']==old['previous'] and old['rows'][:2732]==parent['rows']
    history=read(prev/'decisions.json')
    assert history['reg']==PREVIOUS and history['lock']==check and digest(history)==data['actions']
    bank=parent['weights'][0]
    targets={i:norm(rt.by_order[i]['native']['reference']) for i in bank}
    rivals={i:[j for j in bank if bank[j]['source']==r['source'] and targets[j]!=targets[i]]
            for i,r in bank.items()}
    ctx=dict(rows=data['rows'],lock=lock,prev=prev,history=history,bank=bank,rivals=rivals,
             theta={k:s['theta'] for k,s in fit['summary'].items()},visual=parent['visual'],
             stats=parent['pack']['statistics'],model=parent['fit'])
    if phase=='decode':
        current=read(root/'decisions.json')
        past=read(prev/'sealed.json')
        assert current['lock']==lock and current['reg']==REG
        assert past['lock']==check and past['reg']==PREVIOUS
        ctx.update(actions=current['receipts'],outputs=past['receipts'])
    return ctx


def question(rt,ctx,i,text):
    view,=encode(rt,[text])
    f=ctx['model']
    val=scores(f,representation(view,ctx['stats']).mean(0))
    def peak(j):
        start=f['own'][j]
        return val[:,start:start+5].amax(1)
    pos=peak(i)
    neg=val[:,f['against'][i]].amax(1)
    peers=ctx['rivals'][i]
    other=max((float(peak(j)[1]) for j in peers),default=None)
    n,q=[bool(p>max(v,0.)) for p,v in zip(pos,neg)]
    return dict(N=n,Q=q,peer=other,own=float(pos[1]),rivals=len(peers),
                positive=pos.tolist(),negative=neg.tolist())


def first(rt,prep,e,y,scale):
    batch=teacher_input(rt,prep,[y])
    a=logits(rt,batch,e)[0].double().softmax(0).cpu()
    u=logits(rt,batch,e,scale)[0].double().softmax(0).cpu()
    return batch,a,u


@torch.no_grad()
def decide(rt,ctx,prompt,i,past):
    # Imported policy fields are train-derived features only. No legacy M/H flag enters.
    d=dict(visual=False,ratio=1.,hard=False,same=None,target=None,suffix=False,
           N=False,Q=False,C=False,own=None,peer=None,rivals=None,cost=None)
    if i is None:
        assert past is None or not past['visual']
        return d
    bank=ctx['bank'][i]
    rt.seed(rt.by_order[i]['seed'])
    target=bank['y']+[rt.eos]
    if past is None:
        prep=prepare(rt,prompt)
        d['visual']=visual_match(prep,ctx['visual'][i])
        if not d['visual']:
            return d
        expert=expert_for(rt,i)
        r=read_response(rt,expert,prep)
        a=float(r.double().norm())
        b=float(bank['anchor'].to(rt.device).double().norm())
        d.update(ratio=max(1.,b/a),a=a,b=b)
        if d['ratio']<=1.:
            return d
        batch,av,u=first(rt,prep,expert,target[0],d['ratio'])
        w,y=int(av.argmax()),int(u.argmax())
        d.update(a0=w,b0=y,same=w==y,target=y==target[0],hard=w!=y and y==target[0])
        if not d['hard']:
            return d
        base=logits(rt,batch)[0].double().softmax(0).cpu()
        _,cost,parts,best=solve(base,av,u,y)
        full=teacher_input(rt,prep,target)
        greedy=logits(rt,full,expert).argmax(1).tolist()
        d.update(cost=cost,parts=parts,best=best,suffix=greedy[1:]==target[1:])
    else:
        d.update({k:past[k] for k in ('visual','ratio','hard','same','target','suffix')})
        if not d['hard']:
            return d
        d.update({k:past[k] for k in ('a','b','a0','b0')})
        assert d['a0']!=d['b0']==target[0]
        z=past['score']
        d.update(cost={k:z['delta'][k] for k in 'KP'},best=z['best'],
                 parts={k:z['delta'][k] for k in 'LVRT'})
        if d['suffix']:
            prep=prepare(rt,prompt)
            expert=expert_for(rt,i)
            full=teacher_input(rt,prep,target)
    d.update(question(rt,ctx,i,prompt['question']))
    if past is not None:
        assert all(d[k]==past['gate'][k] for k in 'NQ')
    if d['suffix']:
        loss=score(rt,full,expert,d['ratio'])
        d.update(nll_B=loss,C=loss<HALF)
    return d


def policy(rt,ctx,r,j,routes):
    prompt=r['prompt']
    if j<=OLD:
        record=read(ctx['prev']/'policy'/f'{j}.json')
        assert digest(record)==ctx['history']['receipts'][j-1]
        assert record['binding']==digest([ctx['history']['lock'],r])
        selected=record['routes']
    else:
        assert r['source']=='extra'
        selected=dict(r0=routes[prompt['id']])
    choices={}
    for i in dict.fromkeys(selected.values()):
        sid=str(i)
        past=record['decisions'][sid] if j<=OLD else None
        d=decide(rt,ctx,prompt,i,past)
        d['choice']=actions(d,ctx['theta'])
        choices[sid]=d
    return dict(routes=selected,decisions=choices,
                history=ctx['history']['receipts'][j-1] if j<=OLD else None)


def seal(root,stage):
    data,lock=roster(root)
    exit_record=read(root/(stage+'.exit.json'))
    assert exit_record['code']=={'5':0,'6':0}
    assert exit_record['done']==exit_record['all']==SIZES[stage]==len(data['rows'])
    theta={x:v['theta'] for x,v in read(root/'trained.json')['summary'].items()}
    if stage=='decode':
        decisions=read(root/'decisions.json')
        assert decisions['reg']==REG and decisions['lock']==lock
    seen={}
    receipts=[]
    stats=Counter()
    for j,r in enumerate(data['rows'],1):
        entry=read(root/stage/f'{j}.json')
        assert entry['binding']==digest([lock,r])
        if stage=='policy':
            assert set(entry['decisions'])==set(map(str,entry['routes'].values()))
            for d in entry['decisions'].values():
                assert d['choice']==actions(d,theta)
            sid=str(entry['routes']['r0'])
            item=entry['decisions'][sid]
            check=(sid,item)
            stats.update(dict(hard=int(item['hard']),suffix=int(item['suffix'])))
            stats.update(k+'_'+x for k,x in item['choice'].items())
        else:
            action=read(root/'policy'/f'{j}.json')
            assert entry['action']==decisions['receipts'][j-1]==digest(action)
            assert set(action['decisions'])==set(entry['outcomes'])
            for sid,v in entry['outcomes'].items():
                stats.update(v['work'])
                for x in action['decisions'][sid]['choice'].values():
                    assert ('Y' if x in 'PK' else x) in v['arms']
            chosen=entry['outcomes'][str(action['routes']['r0'])]
            check={k:digest(a) for k,a in chosen['arms'].items()}
        p=r['prompt']
        key=(p['image_sha256'],p['question'])
        assert seen.setdefault(key,check)==check
        receipts.append(digest(entry))
    save(root/('decisions.json' if stage=='policy' else 'sealed.json'),
         dict(reg=REG,lock=lock,receipts=receipts,report=dict(stats)))
    print('LOCKED',stage,len(receipts),flush=True)
