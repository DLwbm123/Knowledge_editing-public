"""Same two bounded device slots, three ordered phases, one wall clock."""
import os
import time

from . import amplitude_calibration_queue as parent
from .scope_free_core import REG


def stable_usage(root):
    """A worker atomically renames N.tmp to N.json while du is traversing."""
    import subprocess
    import shutil
    assert os.stat(root).st_dev==os.stat('/data').st_dev
    assert shutil.disk_usage(root).free>9*2**30
    for trial in range(4):
        p=subprocess.run(['du','-s','--block-size=1','.'],cwd=root,
                         env=dict(os.environ,LC_ALL='C'),capture_output=True,text=True)
        if p.returncode==0:
            size=int(p.stdout.split()[0])
            assert size<1950000000
            return size
        errors=p.stderr.splitlines()
        if trial==3 or not errors or not all('.tmp' in e and 'No such file or directory' in e for e in errors):
            p.check_returncode()
        time.sleep(.1)


def inventory(root):
    """Bind completed atomic units before resuming. No reference or label access."""
    from .scope_free_policy import roster
    from .prefix_budget150 import digest
    rows,lock=roster(root)
    locked=parent.read(root/'decisions.json')
    assert locked['lock']==lock and locked['reg']==REG
    previous={}
    for path in (root/'decode').glob('*.json'):
        j=int(path.stem)
        step=parent.read(root/'policy'/path.name)
        out=parent.read(path)
        assert digest([lock,rows['rows'][j-1]])==step['binding']==out['binding']
        assert out['step']==locked['receipts'][j-1]==digest(step)
        assert set(out['outcomes'])==set(step['decisions'])
        assert all(set(arm['arms'])==set('ASCF') for arm in out['outcomes'].values())
        previous[path.stem]=digest(out)
    live=parent.read(root/'live.json')
    assert live['phase']=='decode' and not (root/'sealed.json').exists()
    parent.save(root/'recovered.json',reg=REG,previous=previous,prior_seconds=live['seconds'])
    print('verified',len(previous),'pending',len(rows['rows'])-len(previous),flush=True)


def supervise(root,stage):
    parent.REG=REG
    parent.size=stable_usage
    parent.supervise(root,stage)
    if stage=='train':
        from .scope_free_fit import seal_fit
        seal_fit(root)
    else:
        from .scope_free_policy import seal
        seal(root,stage)


def runtime(root):
    from .first_response_binding import BoundBank
    from .runtime import FrozenRuntime
    clock=parent.read(root/'clock.json')
    assert clock['reg']==REG
    assert os.environ['CUDA_VISIBLE_DEVICES']==clock['cards'][os.environ['SLOT']]
    rt=FrozenRuntime(root,dict(clock,outputs=str(root.parent),memory_bytes=46*2**30,
                     max_forwards=50000,max_generations=16000,deadline=clock['deadline']-180))
    assert rt.model.model.layers[21].mlp.down_proj is rt.layer
    rt.cal_bank=BoundBank(root.parent)
    rt.verified_experts={}
    return rt


def worker(root):
    import torch
    from .amplitude_calibration_core import verify_states
    from .scope_free_fit import fit_context,fit_one
    stage=os.environ['PHASE']
    slot=int(os.environ['SLOT'])
    pending=parent.read(root/'pending.json')
    assert pending['stage']==stage and slot in (5,6)
    start=time.time()
    rt=runtime(root)
    if stage=='train':
        ctx=fit_context(root)
    else:
        from .scope_free_policy import context,execute
        ctx=context(root,rt,stage)
    completed=[]
    while True:
        rt.budget()
        items=[]
        for _ in range(10 if stage=='policy' else 1):
            j=parent.take(root,pending['indices'])
            if j is None:
                break
            items.append(j)
        if not items:
            break
        routes={}
        if stage=='policy':
            routes=rt.frozen_routes([ctx['rows'][j-1]['prompt'] for j in items])
        for j in items:
            if stage=='train':
                dest=root/stage/f'{j}.pt'
                assert not dest.exists()
                state=fit_one(rt,ctx,j)
                torch.save(state,dest.with_suffix('.tmp'))
                dest.with_suffix('.tmp').replace(dest)
            else:
                dest=root/stage/f'{j}.json'
                assert not dest.exists()
                result=execute(rt,ctx,j,stage,routes)
                parent.save(dest,**result)
            completed.append(j)
            if len(completed)==1 or len(completed)%20==0:
                print('DONE',len(completed),round(time.time()-start,1),flush=True)
    verify_states(rt)
    parent.save(root/f'{stage}.{slot}.end.json',completed=completed,slot=slot,elapsed=time.time()-start,
                peak=torch.cuda.max_memory_allocated(),gen=rt.generations,reg=REG)
    print('SEALED',len(completed),flush=True)
