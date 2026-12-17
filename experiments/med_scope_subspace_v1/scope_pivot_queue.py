"""Two slots and two phases. Restart only missing units under one immutable clock."""
import os
import time
from . import amplitude_calibration_queue as parent
from .prefix_budget150 import digest,read,save
from .scope_free_queue import stable_usage
from .scope_pivot_fit import REG,guard,roster
from .scope_pivot_policy import context,policy,seal


def supervise(root,phase):
    assert phase in ('policy','decode')
    guard(root)
    parent.REG=REG
    parent.size=stable_usage
    parent.supervise(root,phase)
    seal(root,phase)


def worker(root):
    import torch
    from .first_response_binding import BoundBank
    from .runtime import FrozenRuntime
    from .amplitude_calibration_core import verify_states
    slot=int(os.environ['SLOT'])
    phase=os.environ['PHASE']
    clock=guard(root)
    assert slot in (5,6) and os.environ['CUDA_VISIBLE_DEVICES']==clock['cards'][str(slot)]
    pending=read(root/'pending.json')
    assert pending['stage']==phase
    start=time.time()
    rt=FrozenRuntime(root,dict(clock,outputs=str(root.parent),memory_bytes=46*2**30,
                               max_forwards=75000,max_generations=20000,deadline=clock['deadline']-180))
    assert rt.model.model.layers[21].mlp.down_proj is rt.layer
    rt.cal_bank=BoundBank(root.parent)
    rt.verified_experts={}
    ctx=context(root,rt,phase)
    if phase=='decode':
        from .scope_pivot_decode import decode
    print('READY',slot,len(pending['indices']),flush=True)
    done=[]
    while True:
        jobs=[]
        rt.budget()
        for _ in range(10 if phase=='policy' else 1):
            i=parent.take(root,pending['indices'])
            if i is None:
                break
            jobs.append(i)
        if not jobs:
            break
        routes={}
        if phase=='policy':
            fresh=[ctx['rows'][i-1]['prompt'] for i in jobs if ctx['rows'][i-1]['source']=='fresh']
            if fresh:
                routes=rt.frozen_routes(fresh)
        for i in jobs:
            row=ctx['rows'][i-1]
            binding=digest([ctx['lock'],row])
            dest=root/phase/f'{i}.json'
            assert not dest.exists()
            if phase=='policy':
                result=policy(rt,ctx,row,i,routes)
            else:
                action=read(root/'policy'/dest.name)
                assert digest(action)==ctx['choices'][i-1] and action['binding']==binding
                result=decode(rt,ctx,row,i,action)
                result['decision']=digest(action)
            save(dest,dict(binding=binding,**result))
            done.append(i)
            if len(done)==1 or len(done)%25==0:
                print('DONE',len(done),round(time.time()-start,2),flush=True)
    verify_states(rt)
    save(root/f'{phase}.{slot}.end.json',dict(reg=REG,completed=done,
            elapsed=time.time()-start,slot=slot,gen=rt.generations,
            forwards=rt.forwards,peak=torch.cuda.max_memory_allocated()))
    print('SEALED',len(done),flush=True)
