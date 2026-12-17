"""Dependency-ordered training-side calibration, policy and greedy decode using two bounded slots."""
import os
import time

from . import amplitude_calibration_queue as parent
from .scope_factorial_core import REG,SIZES
from .scope_factorial_fit import assemble,freeze,guard,roster,train_context,train_one
from .prefix_budget150 import digest,read,save
from .scope_free_queue import stable_usage


def supervise(root,stage):
    guard(root)
    parent.REG=REG
    parent.size=stable_usage
    parent.supervise(root,stage)
    if stage=='train':
        freeze(root)
        assemble(root)
    else:
        from .scope_factorial_policy import seal
        seal(root,stage)


def worker(root):
    import torch
    from .first_response_binding import BoundBank
    from .amplitude_calibration_core import verify_states
    from .runtime import FrozenRuntime
    slot=int(os.environ['SLOT'])
    phase=os.environ['PHASE']
    clock=guard(root)
    assert slot in (5,6) and os.environ['CUDA_VISIBLE_DEVICES']==clock['cards'][str(slot)]
    pending=read(root/'pending.json')
    assert pending['stage']==phase and phase in SIZES
    start=time.time()
    rt=FrozenRuntime(root,dict(clock,outputs=str(root.parent),memory_bytes=46*2**30,
                               max_forwards=75000,max_generations=20000,deadline=clock['deadline']-180))
    assert rt.model.model.layers[21].mlp.down_proj is rt.layer
    rt.cal_bank=BoundBank(root.parent)
    rt.verified_experts={}
    if phase=='train':
        ctx=train_context(root)
    else:
        from .scope_factorial_policy import context,policy
        ctx=context(root,rt,phase)
        if phase=='decode':
            from .scope_factorial_decode import decode
    print('READY',slot,len(pending['indices']),flush=True)
    done=[]
    while True:
        rt.budget()
        batch=[]
        for _ in range(8 if phase=='policy' else 1):
            j=parent.take(root,pending['indices'])
            if j is None:
                break
            batch.append(j)
        if not batch:
            break
        routes={}
        if phase=='policy':
            fresh=[ctx['rows'][j-1]['prompt'] for j in batch if j>3005]
            if fresh:
                routes=rt.frozen_routes(fresh)
        for i in batch:
            if phase=='train':
                path=root/phase/f'{i}.pt'
                assert not path.exists()
                result=train_one(rt,ctx,i)
                tmp=path.with_suffix('.tmp')
                torch.save(result,tmp)
                tmp.replace(path)
            else:
                row=ctx['rows'][i-1]
                path=root/phase/f'{i}.json'
                assert not path.exists()
                if phase=='policy':
                    result=policy(rt,ctx,row,i,routes)
                else:
                    action=read(root/'policy'/path.name)
                    assert digest(action)==ctx['actions'][i-1]
                    result=decode(rt,ctx,row,i,action)
                    result['action']=digest(action)
                save(path,dict(binding=digest([ctx['lock'],row]),**result))
            done.append(i)
            if len(done)==1 or len(done)%(5 if phase=='train' else 40)==0:
                print('DONE',len(done),round(time.time()-start,2),flush=True)
    verify_states(rt)
    save(root/f'{phase}.{slot}.end.json',dict(reg=REG,completed=done,
            elapsed=time.time()-start,slot=slot,gen=rt.generations,
            forwards=rt.forwards,peak=torch.cuda.max_memory_allocated()))
    print('SEALED',len(done),flush=True)
