"""One shared wall clock, two leased devices, atomic resumable units and locks."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from .first_response_guard import info, save

REG = 'bfe4411b319be89f2dd1d6416e6ce078b0d53761'
STAGES = ('train','policy','decode')


def read(path):
    return json.loads(path.read_text())


def size(root):
    assert os.stat(root).st_dev == os.stat('/data').st_dev and shutil.disk_usage(root).free > 9*2**30
    used = int(subprocess.check_output(['du','-s','--block-size=1','.']).split()[0])
    assert used < 1950000000
    return used


def supervise(root,stage):
    assert stage in STAGES
    fd = (root/'process.lock').open('a')
    fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
    if stage!='train':
        assert (root/'trained.json').is_file() and (root/'inputs.json').is_file()
    if stage=='decode':
        assert (root/'decisions.json').is_file()
    slots = (5,6)
    path = root/'clock.json'
    if not path.exists():
        now=time.time()
        save(path, reg=REG,started=now,deadline=now+43200,initial_bytes=size(root),
             cards={s:info(s)[0] for s in slots},expected_bytes=500000000)
    cfg=read(path)
    assert cfg['reg']==REG
    start=time.time()
    total=150 if stage=='train' else len(read(root/'inputs.json')['rows'])
    (root/stage).mkdir(exist_ok=True)
    suffix='.pt' if stage=='train' else '.json'
    tasks=[i for i in range(1,total+1) if not (root/stage/(str(i)+suffix)).exists()]
    if stage!='train':
        from random import Random
        Random(20261216).shuffle(tasks)
    save(root/'pending.json',stage=stage,indices=tasks)
    (root/'cursor').write_text('0')
    def abort(*args):
        raise TimeoutError()
    signal.signal(signal.SIGTERM,abort)
    running,ended={},{}
    try:
        while len(ended)<2:
            if time.time()>=cfg['deadline']-100:
                abort()
            used=size(root)
            for s in slots:
                if s in ended:
                    continue
                if s in running:
                    code=running[s].poll()
                    if code is not None:
                        ended[s]=code
                    continue
                uid,free=info(s)
                assert uid==cfg['cards'][str(s)]
                if free>=52000:
                    with (root/'work.in').open('rb') as source,(root/f'{stage}.{s}.log').open('ab') as output:
                        running[s]=subprocess.Popen(['python','-u','-'],stdin=source,stdout=output,stderr=subprocess.STDOUT,
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,SLOT=str(s),PHASE=stage))
                    print('BEGIN',stage,s,running[s].pid,free,flush=True)
            done=len(list((root/stage).glob('*'+suffix)))
            now=time.time()
            status=dict(phase=stage,done=done,all=total,code=ended,pids={k:p.pid for k,p in running.items()},
                        supervisor=os.getpid(),used=used,elapsed=now-cfg['started'],seconds=now-start)
            save(root/'live.json',**status)
            if len(ended)<2:
                time.sleep(6)
        save(root/f'{stage}.exit.json',**status)
        if any(ended.values()) or done!=total:
            raise SystemExit(1)
        print('COMPLETE',stage,done,flush=True)
    finally:
        for proc in running.values():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def take(root,tasks):
    with (root/'cursor').open('r+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        pos=int(f.read())
        if pos>=len(tasks):
            return None
        f.seek(0)
        f.write(str(pos+1))
        f.truncate()
        f.flush()
        return tasks[pos]


def worker(root):
    import torch
    from .amplitude_calibration_core import make_runtime,fit_one,fit_setup,verify_states
    stage = os.environ['PHASE']
    slot=int(os.environ['SLOT'])
    pending=read(root/'pending.json')
    assert pending['stage']==stage
    t0=time.time()
    rt=make_runtime(root)
    if stage=='train':
        context=fit_setup(root)
    else:
        from .amplitude_calibration_eval import setup, execute
        context=setup(rt,root,stage)
    completed=[]
    while True:
        rt.budget()
        i=take(root,pending['indices'])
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
            save(dest,**result)
        completed.append(i)
        if len(completed)==1 or len(completed)%10==0:
            print('DONE',len(completed),round(time.time()-t0,1),flush=True)
    verify_states(rt)
    save(root/f'{stage}.{slot}.end.json',completed=completed,slot=slot,elapsed=time.time()-t0,
         peak=torch.cuda.max_memory_allocated(),gen=rt.generations,reg=REG)
    print('SEALED',len(completed),flush=True)
