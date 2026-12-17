"""Bind training and evaluation separately, never exposing judgement data to the decoder."""
import torch

from .amplitude_calibration_core import expert_for, prepare
from .fact_completion_core import REG, coverage, decision
from .fact_completion_run import guard
from .fact_completion_search import search
from .path_search_screen import frozen, selected, amplitude
from .prefix_budget150 import digest, read, save
from .response_certificate_train import origin
from .runtime import load
from .scope_direction_policy import roster as old_roster
from .scope_direction_run import REG as PARENT, train_context
from .scope_factorial_policy import context as setup
from .scope_free_fit import folders


def completed(root,stage,total):
    v=read(root/(stage+'.exit.json'))
    assert v['phase']==stage and v['done']==v['all']==total and v['code']=={'5':0,'6':0}
    indices=[]
    for slot in (5,6):
        end=read(root/f'{stage}.{slot}.end.json')
        assert end['reg']==REG and end['slot']==slot
        indices.extend(end['completed'])
    restored=root/(stage+'.restored.json')
    if restored.exists():
        indices.extend(read(restored)['indices'])
    assert sorted(indices)==list(range(1,total+1))


def lock_training(root):
    completed(root,'train',150)
    (bank,signature,neg,_),_history=train_context(origin(root))
    guard(root)
    items=[]
    for i in range(1,151):
        t=load(root/'train'/f'{i}.pt')
        assert t['reg']==REG and t['order']==i and t['train']==signature
        assert t['image']==bank[i]['source'] and len(t['views'])==2+bool(neg[i])
        items.append(t)
    assert sum(len(x['views']) for x in items)==442
    save(root/'trained.json',dict(reg=REG,rows=items))
    print('TRAIN_LOCKED',len(items),sum(len(x['views']) for x in items),flush=True)


def bind(root):
    prev=origin(root)
    train=read(root/'trained.json')
    assert train['reg']==REG
    meta,lock,_=old_roster(prev)
    assert meta['reg']==PARENT
    ids=[i for i,r in enumerate(meta['rows'],1) if r['kind']=='T2G']
    assert len(ids)==571 and len(meta['rows'])==3278
    body=dict(reg=REG,previous=lock,train=digest(train),rows=ids)
    save(root/'inputs.json',dict(body,lock=digest(body)))
    print('BOUND',len(ids),flush=True)


def inputs(root):
    data=read(root/'inputs.json')
    sig=data.pop('lock')
    assert data['reg']==REG and sig==digest(data)
    assert data['train']==digest(read(root/'trained.json'))
    return data,sig


def context(root,rt,stage):
    data,sig=inputs(root)
    prev=origin(root)
    src,old_sig,_=old_roster(prev)
    assert old_sig==data['previous'] and src['reg']==PARENT
    old=origin(prev)
    ctx=setup(old,rt,'policy')
    assert ctx['rows']==src['rows'] and ctx['lock']==src['previous']
    prior=read(old/'decisions.json')
    assert digest(prior)==src['parent_policy']
    hist=read(prev/'decisions.json')
    outputs=read(prev/'sealed.json')
    assert hist['reg']==outputs['reg']==PARENT and hist['lock']==outputs['lock']==old_sig
    first,_,_=folders(origin(origin(origin(old))))
    ledger=read(first/'sealed.json')
    ctx.update(root=root,ids=data['rows'],signature=sig,old_signature=old_sig,
               old_actions=prior['receipts'],prior=prev,old_root=old,choices=hist['receipts'],
               replies=outputs['receipts'],first=first,legacy=ledger['receipts'])
    return ctx


@torch.no_grad()
def evaluate(rt,ctx,r,prior,policy,reply,sid):
    step=prior['decisions'][sid]
    choice=policy['decisions'][sid]['choice']['KD']
    a=reply['outcomes'][sid]['arms']['A']
    i=None if sid=='None' else int(sid)
    if i is None:
        assert choice=='A'
        t=dict(reason='off',kd=choice,paths=[])
    else:
        t=selected(rt,ctx,i,r['prompt'],step,choice,a)
    t.update(pick=decision([]),different=False,parents=[])
    if t['reason']=='scan':
        target=rt.by_order[i]['native']['reference']
        v=coverage(target,a['raw'])
        t.update(original=v)
        if v['missing']==0:
            t['reason']='covered'
        else:
            rt.seed(rt.by_order[i]['seed'])
            if r['source']=='legacy':
                t['stable']=amplitude(ctx,r,sid,a)['ids']==a['ids']
            prep=prepare(rt,r['prompt'])
            expert=expert_for(rt,i)
            t.update(search(rt,prep,expert,step['ratio'],ctx['bank'][i]['y'],target,a))
    return t


def handle(rt,ctx,k,stage):
    if stage=='decode':
        from .fact_completion_full import complete
        return complete(rt,ctx,k)
    assert stage=='policy'
    j=ctx['ids'][k-1]
    r,prior,policy,reply=frozen(ctx,j)
    assert r['kind']=='T2G'
    sid=str(policy['routes']['r0'])
    t=evaluate(rt,ctx,r,prior,policy,reply,sid)
    return dict(t,index=j,binding=digest([ctx['signature'],j,policy['binding']]))


def seal(root):
    data,sig=inputs(root)
    completed(root,'policy',571)
    source,old_sig,_=old_roster(origin(root))
    assert old_sig==data['previous']
    receipts=[]
    for k,j in enumerate(data['rows'],1):
        t=read(root/'policy'/f'{k}.json')
        r=source['rows'][j-1]
        assert t['index']==j and t['binding']==digest([sig,j,digest([old_sig,r])])
        assert t['pick']==decision(t['paths'])
        assert len({tuple(v['answer']['ids']) for v in t['paths']})==len(t['paths'])
        receipts.append(digest(t))
    save(root/'decisions.json',dict(reg=REG,lock=sig,receipts=receipts))
    print('CANDIDATES_LOCKED',len(receipts),flush=True)
