"""Bounded workers. Same D and R0 as §5.91. No held label access during inference."""
import os
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from . import amplitude_calibration_queue as queue
from .amplitude_calibration_core import verify_states
from .blind_scope_run import plan,decode
from .cf_decision import REG,parse,choose,evidence
from .first_response_binding import BoundBank
from .prefix_budget150 import read,digest,save
from .response_certificate_train import origin
from .runtime import FrozenRuntime
from .scope_direction_policy import roster
from .scope_factorial_policy import context
from .scope_free_core import encode,representation
from .scope_free_queue import stable_usage
from .scope_pivot_fit import scores


def inputs(folder):
    meta=read(folder/'inputs.json')
    lock=meta.pop('lock')
    train=read(folder/'trained.json')
    assert digest(meta)==lock and meta['reg']==REG and meta['training']==digest(train)
    return meta,lock,train


def unit(t):
    return F.normalize(t,dim=0)


def extract(rt,ctx,protos,i,text):
    native,*neg=protos[str(i)]
    pair=parse(text)
    pos=ctx['model']['own'][i]
    def own(v):
        return scores(ctx['model'],v.mean(0))[:,pos:pos+5].amax(1)
    def vectors(qs):
        return [representation(x,ctx['stats']) for x in encode(rt,qs)]
    if not pair:
        return dict(g=float(own(vectors([text])[0]).mean()),H=0.,S=0.)
    a,b,swap=pair
    neg=[q for q in neg if q.strip() not in (a,b)]
    va,vb,c,d,e,*n=vectors([a,b,text,swap,native]+neg[:1])
    m=unit(e.mean(0))
    if n:
        m=unit(m-unit(n[0].mean(0)))
    z=unit((c[-1]-d[-1])*m)
    g=own(va)-own(vb)
    assert torch.isfinite(z).all()
    return dict(x=torch.cat([g,z]).tolist(),missing=not n)


def one(rt,ctx,protos,train,model,row,i,folder,j,token):
    prompt=row['prompt']
    text=prompt['question']
    if row.get('fit'):
        item=extract(rt,ctx,protos,row['fit'],text)
        assert not item['missing']
        return item
    replay=row.get('replay')
    if replay:
        action=row['prior']
        i=action['i']
    else:
        action=plan(rt,ctx,train,prompt,i)
    pair=bool(parse(text))
    D=action['choice']['D']
    cost=action['d']['cost']['P'] if D!='A' else 0.
    ev=dict(g=0.,H=0.,S=0.)
    missing=False
    if i is not None and (pair or D!='A'):
        raw=extract(rt,ctx,protos,i,text)
        if pair:
            missing=raw['missing']
            if model:
                ev=evidence(raw['x'],model['w'])
            else:
                ev['g']=sum(raw['x'][:2])/2.
        else:
            ev=raw
    if model:
        arms=choose(D,action['choice']['E'],pair,ev,cost,model['rule'])
    else:
        arms=dict(A='A',D=D)
    policy=dict(i=i,pair=pair,ev=ev,missing=missing,cost=cost,choice=arms)
    if model is not None:
        d=action['d']
        policy['path']=[bool(d[k]) for k in ('visual','same','target','hard','suffix','N','Q','C')]
        policy['expanded']=bool(d['ratio']>1.)
    seal=folder/'actions'/f'{j}.json'
    receipt=dict(binding=token,**policy)
    if seal.exists():
        assert read(seal)==receipt
    else:
        save(seal,receipt)
    out=None
    if not replay:
        out=decode(rt,ctx,prompt,dict(action,choice=arms))
    return dict(policy=policy,out=out,action=digest(receipt))


@torch.no_grad()
def worker(root,cal):
    folder=root/'cal' if cal else root
    cfg=read(root/'clock.json')
    slot=int(os.environ['SLOT'])
    assert cfg['reg']==REG and slot in (5,6) and cfg['cards'][str(slot)]==os.environ['CUDA_VISIBLE_DEVICES']
    info,lock,train_meta=inputs(folder)
    protos=read(root/'proto.json')
    assert digest(protos)==train_meta['proto']
    model=None if cal else read(root/'fit.lock.json')
    if not cal:
        assert digest(model)==train_meta['model']
    parent=origin(root)
    meta,sig,train=roster(parent)
    assert info['parent']==sig
    pending=read(folder/'pending.json')
    start=time.time()
    rt=FrozenRuntime(root,dict(cfg,outputs=str(root.parent),memory_bytes=46*2**30,
           max_generations=3000,max_forwards=18000,deadline=cfg['deadline']-180))
    assert rt.model.model.layers[21].mlp.down_proj is rt.layer
    rt.cal_bank=BoundBank(root.parent)
    rt.verified_experts={}
    ctx=context(origin(parent),rt,'policy')
    assert ctx['rows']==meta['rows'] and ctx['lock']==meta['previous']
    print('READY',slot,flush=True)
    done=[]
    while True:
        rt.budget()
        batch=[]
        for _ in range(6):
            j=queue.take(folder,pending['indices'])
            if j is None:
                break
            batch.append(j)
        if not batch:
            break
        rows=[info['rows'][j-1] for j in batch]
        needed=[r['prompt'] for r in rows if not (r.get('fit') or r.get('replay'))]
        routes=rt.frozen_routes(needed) if needed else {}
        for j,row in zip(batch,rows,strict=True):
            path=folder/'policy'/f'{j}.json'
            assert not path.exists()
            token=digest([lock,row])
            result=one(rt,ctx,protos,train,model,row,routes.get(row['prompt']['id']),folder,j,token)
            save(path,dict(binding=token,**result))
            done.append(j)
            if len(done)==1 or len(done)%10==0:
                print('DONE',len(done),round(time.time()-start,2),flush=True)
    verify_states(rt)
    save(folder/f'policy.{slot}.end.json',dict(reg=REG,completed=done,slot=slot,
             seconds=time.time()-start,calls=rt.generations,forwards=rt.forwards,
             peak=torch.cuda.max_memory_allocated()))
    print('SEALED',len(done),flush=True)


def supervise(root,cal):
    folder=root/'cal' if cal else root
    assert not (folder/'sealed.json').exists()
    (folder/'actions').mkdir(exist_ok=True)
    queue.REG=REG
    queue.size=lambda _:stable_usage(root)
    queue.supervise(folder,'policy')
    info,lock,_=inputs(folder)
    receipts=[]
    base=[]
    for j,row in enumerate(info['rows'],1):
        x=read(folder/'policy'/f'{j}.json')
        assert x['binding']==digest([lock,row])
        if 'policy' in x:
            assert x['action']==digest(read(folder/'actions'/f'{j}.json'))==digest(
                    dict(binding=x['binding'],**x['policy']))
            if x['out']:
                assert set(x['out']['answers'])==set(x['policy']['choice'].values())
                base.append(x['out']['answers']['A'])
        receipts.append(digest(x))
    save(folder/'sealed.json',dict(reg=REG,lock=lock,receipts=receipts,base=digest(base)))
    print('LOCKED',len(receipts),len(base),flush=True)
