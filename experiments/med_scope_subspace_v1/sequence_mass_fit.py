"""Recover only needed endpoints, verifying against the archived content hashes."""
from pathlib import Path
import time
import torch

from . import task_cone20_train as original
from .analytic_adam_rejection import runtime_for
from .sequence_mass_data import bound, freeze, digest, read
from .task_cone20_data import inputs
from .runtime import load


def setup(root):
    cfg, old, indices = bound(root)
    _, panel = inputs(old)
    ref = read(old/'fits.lock.json')
    assert ref['train'] == digest(old/'train.lock.json')
    assert len(ref['records'])==40 and ref['generations']==0
    return cfg, old, panel, indices, {(r['index'],r['arm']):r for r in ref['records']}


def verify(root, old, i, ref, pair):
    assert read(root/f'metric{i}.json') == read(old/f'metric{i}.json')
    assert [r['arm'] for r in pair]==list(original.ARMS)
    for x in pair:
        a=x['arm']
        assert x['index']==i and x['fingerprint']==ref[i,a]['fingerprint'],(i,a,'terminal state')
        assert x['metric']==ref[i,a]['metric']
    return pair


def fit(root):
    start=time.time()
    cfg, old, panel, indices, ref=setup(root)
    assert Path(original.__file__).resolve().is_relative_to(root.resolve())
    print('RESTORE',[i+1 for i in indices],torch.__version__,torch.version.cuda,flush=True)
    rt=runtime_for(root,cfg,500000,0)
    checks=[]
    for i in indices:
        result=original.train_source(root,rt,i,panel[i])
        checks.extend(verify(root,old,i,ref,result))
        print('VERIFIED',i+1,len(checks),round(time.time()-start,1),flush=True)
    assert len(checks)==2*len(indices) and rt.generations==0
    freeze(root/'fits.lock.json',dict(inputs=digest(root/'train.lock.json'),
           records=checks,forwards=rt.forwards,generations=rt.generations,
           peak=torch.cuda.max_memory_reserved(),elapsed=time.time()-start))
    print('LOCKED',len(checks),flush=True)


def locked(root):
    cfg, old, panel, indices, ref=setup(root)
    seal=read(root/'fits.lock.json')
    assert seal['inputs']==digest(root/'train.lock.json') and not seal['generations']
    out=[]
    for i in indices:
        pair=original.check_pair(root,i,panel[i])
        out.extend(verify(root,old,i,ref,pair))
    assert out==seal['records']
    return cfg,old,panel,indices,ref
