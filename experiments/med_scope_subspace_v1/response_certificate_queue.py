"""Reuse the bounded supervisor. Load only the requested stage in each worker."""
import os
import time

from . import amplitude_calibration_queue as parent

REG = 'f64c826f09623e0c1b4ddefa7be19bd817534395'


def supervise(root,stage):
    parent.REG=REG
    parent.supervise(root,stage)


def worker(root):
    import torch
    from .response_certificate_train import make_runtime, fit_one, origin, validated
    from .amplitude_calibration_core import verify_states
    stage = os.environ['PHASE']
    slot=int(os.environ['SLOT'])
    pending=parent.read(root/'pending.json')
    assert pending['stage']==stage
    t0=time.time()
    rt=make_runtime(root)
    if stage=='train':
        context=validated(origin(root))
    else:
        from .response_certificate_policy import setup, execute
        context=setup(rt,root,stage)
    completed=[]
    while True:
        rt.budget()
        i=parent.take(root,pending['indices'])
        if i is None:
            break
        if stage=='train':
            dest=root/stage/f'{i}.pt'
            assert not dest.exists()
            state=fit_one(rt,context,i)
            torch.save(state,dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').replace(dest)
        else:
            dest=root/stage/f'{i}.json'
            assert not dest.exists()
            result=execute(rt,context,i,stage)
            parent.save(dest,**result)
        completed.append(i)
        if len(completed)==1 or len(completed)%25==0:
            print('DONE',len(completed),round(time.time()-t0,1),flush=True)
    verify_states(rt)
    parent.save(root/f'{stage}.{slot}.end.json',completed=completed,slot=slot,elapsed=time.time()-t0,
                peak=torch.cuda.max_memory_allocated(),gen=rt.generations,reg=REG)
    print('SEALED',len(completed),flush=True)
