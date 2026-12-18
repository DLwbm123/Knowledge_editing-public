"""Frozen inference. The worker receives a question and image but never a review label."""
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import amplitude_calibration_queue as queue
from .amplitude_calibration_collect import check_output
from .amplitude_calibration_core import expert_for, logits, prepare, verify_states
from .amplitude_calibration_decode import greedy
from .blind_scope_core import select
from .blind_scope_review import REG,check_clock
from .first_response_binding import BoundBank
from .prefix_budget150 import digest,read,save
from .response_certificate_train import origin
from .runtime import FrozenRuntime
from .scope_direction_core import eligible
from .scope_direction_policy import roster
from .scope_direction_run import features
from .scope_factorial_decode import measured
from .scope_factorial_math import solve
from .scope_factorial_policy import context,decide,first
from .scope_free_decode import free
from .scope_free_queue import stable_usage
from .scope_pivot_decode import free_expert,with_head


def inputs(root):
    data=read(root/'inputs.json')
    lock=data.pop('lock')
    assert data['reg']==REG and digest(data)==lock
    return data,lock


def plan(rt,ctx,train,prompt,i):
    d=decide(rt,ctx,prompt,i,None)
    f=None
    if eligible(d):
        prep=prepare(rt,prompt)
        y=ctx['bank'][i]['y'][0]
        batch,a,u=first(rt,prep,expert_for(rt,i),y,d['ratio'])
        b=logits(rt,batch)[0].double().softmax(0).cpu()
        assert int(a.argmax())==d['a0'] and int(u.argmax())==d['b0']==y
        f,vec=features(b,a,u,y,dict(d['cost'],parts=d['parts'],best=d['best']))
        f['score']={}
        for k,m in train['models'].items():
            f['score'][k]=None if m is None else float(np.asarray(m[0],dtype=np.float64)@vec[k].numpy()+m[1])
    return dict(i=i,d=d,f=f,choice=select(d,f,train['training']))


def decode(rt,ctx,prompt,action):
    i=action['i']
    d=action['d']
    if i is None:
        assert set(action['choice'].values())=={'A'}
        a=free(rt,prompt)
    else:
        rt.seed(rt.by_order[i]['seed'])
        expert=expert_for(rt,i)
        a=free_expert(rt,prompt,expert)
    results={'A':a}
    delta={'A':0.}
    selected=set(action['choice'].values())-{'A'}
    before,base=None,None
    if selected:
        assert i is not None and d['hard'] and d['suffix']
        assert a['ids'][0]==d['a0']
        prep=prepare(rt,prompt)
        anchor=ctx['bank'][i]['anchor'].to(rt.device)
        geo=dict(a=d['a'],b=d['b'],scale=d['ratio'])
        y=ctx['bank'][i]['y'][0]
        assert y==d['b0']
        head=sorted(selected.intersection('KP'))
        dist={}
        if head:
            batch,av,u=first(rt,prep,expert,y,d['ratio'])
            b=logits(rt,batch)[0].double().softmax(0).cpu()
            dist,cost,_,_=solve(b,av,u,y)
            assert all(abs(cost[k]-d['cost'][k])<1.e-9 for k in 'KP')
            for k in head:
                _,ans=with_head(rt,lambda:greedy(rt,prep,expert,anchor,geo,'A'),0,d['a0'],dist[k])
                assert ans['ids'][0]==y
                results[k]=ans
        if 'B' in selected:
            results['B']=greedy(rt,prep,expert,anchor,geo,'P')
            assert results['B']['ids'][0]==y
        base=free(rt,prompt)
        check_output(base)
        values,changes=measured(rt,prep,base,expert,d,None,dist,head,'B' in selected)
        before=values['A']
        delta.update(changes)
        if 'B' in selected:
            delta['B']=values['B']-before
    assert set(results)==set(delta)=={'A'}|selected
    for ans in results.values():
        check_output(ans)
    return dict(answers=results,base=base,delta=delta,before=before)


@torch.no_grad()
def worker(root):
    cfg=check_clock(root)
    slot=int(os.environ['SLOT'])
    stage=os.environ['PHASE']
    assert slot in (5,6) and cfg['cards'][str(slot)]==os.environ['CUDA_VISIBLE_DEVICES']
    info,lock=inputs(root)
    parent=origin(root)
    meta,sig,train=roster(parent)
    assert sig==info['parent']
    old=read(parent/'decisions.json')
    assert digest(old)==info['actions']
    pending=read(root/'pending.json')
    assert stage==pending['stage'] and stage in ('policy','decode')
    if stage=='decode':
        sealed=read(root/'decisions.json')
        assert sealed['reg']==REG and sealed['lock']==lock
    start=time.time()
    rt=FrozenRuntime(root,dict(cfg,outputs=str(root.parent),memory_bytes=46*2**30,
         max_generations=2000,max_forwards=12000,deadline=cfg['deadline']-180))
    assert rt.model.model.layers[21].mlp.down_proj is rt.layer
    rt.cal_bank=BoundBank(root.parent)
    rt.verified_experts={}
    ctx=context(origin(parent),rt,'policy')
    assert ctx['rows']==meta['rows'] and ctx['lock']==meta['previous']
    print('READY',slot,stage,flush=True)
    done=[]
    while True:
        rt.budget()
        batch=[]
        for _ in range(8 if stage=='policy' else 1):
            j=queue.take(root,pending['indices'])
            if j is None:
                break
            batch.append(j)
        if not batch:
            break
        if stage=='policy':
            routes=rt.frozen_routes([info['rows'][j-1]['prompt'] for j in batch])
        for j in batch:
            path=root/stage/f'{j}.json'
            assert not path.exists()
            row=info['rows'][j-1]
            prompt=row['prompt']
            binding=digest([lock,row])
            if stage=='policy':
                result=plan(rt,ctx,train,prompt,routes[prompt['id']])
                if row['old'] is not None:
                    ix=row['old']
                    past=read(parent/'policy'/f'{ix}.json')
                    assert digest(past)==old['receipts'][ix-1]
                    assert meta['rows'][ix-1]['prompt']==prompt
                    assert past['routes']['r0']==result['i']
                    assert past['decisions'][str(result['i'])]['choice']['KD']==result['choice']['C']=='A'
                    assert result['choice']['B']=='B'
            else:
                action=read(root/'policy'/path.name)
                assert action['binding']==binding and digest(action)==sealed['receipts'][j-1]
                result=decode(rt,ctx,prompt,action)
                result['action']=digest(action)
            save(path,dict(binding=binding,**result))
            done.append(j)
            if len(done)==1 or len(done)%10==0:
                print('DONE',len(done),round(time.time()-start,2),flush=True)
    verify_states(rt)
    save(root/f'{stage}.{slot}.end.json',dict(reg=REG,completed=done,slot=slot,
            seconds=time.time()-start,calls=rt.generations,forwards=rt.forwards,
            peak=torch.cuda.max_memory_allocated()))
    print('SEALED',len(done),flush=True)


def seal(root,stage,name):
    info,lock=inputs(root)
    state=read(root/(stage+'.exit.json'))
    assert state['done']==state['all']==len(info['rows']) and state['code']=={'5':0,'6':0}
    _,_,train=roster(origin(root))
    if stage=='decode':
        choices=read(root/'decisions.json')
        assert choices['lock']==lock
    receipts=[]
    for j,row in enumerate(info['rows'],1):
        item=read(root/stage/f'{j}.json')
        assert item['binding']==digest([lock,row])
        if stage=='policy':
            assert item['choice']==select(item['d'],item['f'],train['training'])
        else:
            action=read(root/'policy'/f'{j}.json')
            assert item['action']==choices['receipts'][j-1]==digest(action)
            assert set(item['answers'])==set(item['delta'])==set(action['choice'].values())
        receipts.append(digest(item))
    save(root/name,dict(reg=REG,lock=lock,receipts=receipts))
    print('LOCKED',stage,len(receipts),flush=True)


def supervise(root):
    assert root==Path.cwd()
    queue.REG=REG
    queue.size=stable_usage
    for stage,name in (('policy','decisions.json'),('decode','sealed.json')):
        check_clock(root)
        if (root/name).exists():
            continue
        receipt=root/(stage+'.exit.json')
        if not receipt.exists() or read(receipt)['code']!={'5':0,'6':0}:
            queue.supervise(root,stage)
        seal(root,stage,name)
