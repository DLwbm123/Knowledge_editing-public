"""Common blinded proposals. No metric, gold answer or previous success bit is loaded."""
import torch

from .amplitude_calibration_core import expert_for,prepare
from .path_search_core import INTRO,KINDS,gate,ordered,add_path,opportunity
from .path_search_run import REG,WIDTH,intervention,distributions
from .prefix_budget150 import digest,read,save,norm
from .response_certificate_train import origin
from .runtime import load
from .scope_direction_policy import roster as old_roster
from .scope_direction_run import REG as PARENT,train_context
from .scope_factorial_policy import context as setup,question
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
    items=[]
    for i in range(1,151):
        t=load(root/'train'/f'{i}.pt')
        assert t['reg']==REG and t['order']==i and t['train']==signature
        assert t['image']==bank[i]['source'] and len(t['views'])==1+bool(neg[i])
        items.append(t)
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


def frozen(ctx,j):
    r=ctx['rows'][j-1]
    prev=ctx['prior']
    prior=read(ctx['old_root']/'policy'/f'{j}.json')
    assert prior['binding']==digest([ctx['lock'],r])
    policy=read(prev/'policy'/f'{j}.json')
    reply=read(prev/'decode'/f'{j}.json')
    assert policy['prior']==digest(prior)==ctx['old_actions'][j-1]
    assert policy['binding']==reply['binding']==digest([ctx['old_signature'],r])
    assert reply['action']==digest(policy)==ctx['choices'][j-1]
    assert digest(reply)==ctx['replies'][j-1] and policy['routes']==prior['routes']
    return r,prior,policy,reply


def amplitude(ctx,r,sid,answer):
    assert r['source']=='legacy'
    n=r['position']
    x=read(ctx['first']/'decode'/f'{n}.json')
    assert digest(x)==ctx['legacy'][n-1]
    terms=x['experts'][sid]['arms']
    assert terms['A']==answer
    return terms['B']


def selected(rt,ctx,i,prompt,step,choice,answer):
    val=dict(reason='frozen',kd=choice,paths=[])
    if choice!='A':
        return val
    val['visual']=step['visual']
    val['above']=step['ratio']>1.
    if not step['visual'] or step['ratio']<=1.:
        return dict(val,reason='visual_or_scale')
    native=rt.by_order[i]['native']['reference']
    if norm(answer['raw'])==norm(native):
        return dict(val,reason='already_target')
    text=question(rt,ctx,i,prompt['question'])
    won=text['peer'] is None or text['own']>text['peer']
    if step['hard']:
        assert all(text[k]==step[k] for k in ('N','Q','peer','own'))
    val.update(won=won,N=text['N'],Q=text['Q'],
               reason=gate(choice,True,step['ratio'],False,won,text['N'],text['Q']))
    return val


def proposals(rt,ctx,i,other):
    target=ctx['bank'][i]['y']
    yield 'native',target
    yield 'amplitude',other['ids']
    tok=rt.runtime.adapter.tokenizer
    ref=rt.by_order[i]['native']['reference']
    for tag,intro in zip(KINDS[2:6],INTRO,strict=True):
        yield tag,tok.encode(intro+ref,add_special_tokens=False)


@torch.no_grad()
def scan(rt,ctx,i,prompt,ratio,answer,other):
    rt.seed(rt.by_order[i]['seed'])
    e=expert_for(rt,i)
    prep=prepare(rt,prompt)
    paths,seen,cache={},set(),{}
    def cost(b,a,u,seq,j):
        key=tuple(seq[:j+1])
        if key not in cache:
            cache[key]=intervention(b[j],a[j],u[j],seq[j],j)
        return cache[key]
    for tag,ids in proposals(rt,ctx,i,other):
        seq=ids[:WIDTH]
        if rt.eos in seq:
            seq=seq[:seq.index(rt.eos)]
        if not seq or tuple(seq) in seen:
            continue
        seen.add(tuple(seq))
        b,a,u=distributions(rt,prep,e,ratio,seq)
        changes=[]
        for j,(w,y) in enumerate(zip(a.argmax(1).tolist(),seq,strict=True)):
            if w!=y:
                changes.append(cost(b,a,u,seq,j))
                add_path(paths,tag,seq[:j+1],changes)
                if len(changes)==2:
                    break
    # Include cached A prefixes even beyond the first A/B divergence.
    seq=answer['ids'][:WIDTH]
    b,a,u=distributions(rt,prep,e,ratio,seq)
    mismatched=[]
    for j,(y,v,z) in enumerate(zip(seq,a.argmax(1).tolist(),u.argmax(1).tolist(),strict=True)):
        if v!=y:
            mismatched.append(j)
        if z!=rt.eos and z!=v and z!=y:
            cand=seq[:j]+[z]
            add_path(paths,'alternate',cand,[cost(b,a,u,cand,j)])
    return ordered(paths),mismatched


def handle(rt,ctx,k,stage):
    assert stage=='policy'
    j=ctx['ids'][k-1]
    r,prior,policy,reply=frozen(ctx,j)
    assert r['kind']=='T2G'
    i=policy['routes']['r0']
    sid=str(i)
    step=prior['decisions'][sid]
    choice=policy['decisions'][sid]['choice']['KD']
    a=reply['outcomes'][sid]['arms']['A']
    rec=selected(rt,ctx,i,r['prompt'],step,choice,a)
    if rec['reason']=='scan':
        other=amplitude(ctx,r,sid,a)
        paths,mismatch=scan(rt,ctx,i,r['prompt'],step['ratio'],a,other)
        rec.update(paths=paths,cache_differences=mismatch,stable=a['ids']==other['ids'])
    return dict(rec,index=j,binding=digest([ctx['signature'],j,policy['binding']]),
                counts=opportunity(rec['paths']))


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
        assert t['counts']==opportunity(t['paths'])
        assert len({(tuple(p['prefix']),tuple(s['at']for s in p['steps']))for p in t['paths']})==len(t['paths'])
        receipts.append(digest(t))
    save(root/'decisions.json',dict(reg=REG,lock=sig,receipts=receipts))
    print('PATHS_LOCKED',len(receipts),flush=True)
