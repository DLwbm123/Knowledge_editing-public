"""Small two-worker supervisor. Workers read their entry point from stdin."""
from pathlib import Path
import fcntl
import json
import os
import shutil
import subprocess
import time
import signal
import sys


def save(path, **data):
    t = path.with_suffix('.tmp')
    t.write_text(json.dumps(data))
    t.replace(path)


def info(slot):
    line = subprocess.check_output(['nvidia-smi','-i',str(slot),
           '--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip()
    uid,free = line.split(',')
    return uid,int(free)


def check(root):
    assert os.stat(root).st_dev==os.stat('/data').st_dev
    used = int(subprocess.check_output(['du','-s','--block-size=1','.']).split()[0])
    assert used<10**9 and shutil.disk_usage(root).free>=9*2**30
    return used


def guard(root):
    fd = (root/'lock').open('a')
    fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
    (root/'supervisor.pid').write_text(str(os.getpid()))
    now=time.time()
    job=root/'job.json'
    slots=(5,6)
    if not job.exists():
        gpu = {str(s):info(s) for s in slots}
        save(job,started=now, deadline=now+6*3600, gpu=gpu, outputs=str(root.parent),
             memory_bytes=46*2**30, initial=check(root), expected_bytes=500000000)
    cfg=json.loads(job.read_text())
    def abort(*args):
        raise TimeoutError('terminated')
    signal.signal(signal.SIGTERM,abort)
    running = {}
    ended = {}
    try:
        while len(ended)<2:
            if time.time()>cfg['deadline']-90:
                abort()
            size=check(root)
            for s in slots:
                if s in ended:
                    continue
                receipt=root/f'{s}.lock.json'
                if s in running:
                    ret = running[s].poll()
                    if ret is None:
                        continue
                    ended[s]=ret if ret or receipt.is_file() else 2
                    save(root/f'{s}.exit.json',code=ended[s],elapsed=time.time()-now,storage=size)
                    if ended[s]:
                        print('ERROR',s,ended[s],flush=True)
                    continue
                if receipt.exists():
                    ended[s]=0
                    continue
                uid,free=info(s)
                assert uid==cfg['gpu'][str(s)][0]
                if free>=52000:
                    with open('2.in','rb') as f,open(f'{s}.log','ab') as log:
                        running[s]=subprocess.Popen(['python','-u','-'],stdin=f,stdout=log,
                            stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,SLOT=str(s)))
                    print('START',s,running[s].pid,free,flush=True)
            save(root/'live.json',pids={k:v.pid for k,v in running.items()},codes=ended,
                 bytes=size,elapsed=time.time()-cfg['started'])
            if len(ended)<2:
                time.sleep(8)
        save(root/'exit.json',codes=ended,elapsed=time.time()-cfg['started'],storage=check(root))
        if any(ended.values()):
            sys.exit(1)
    finally:
        for p in running.values():
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
