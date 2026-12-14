"""Recover the registered U and BV endpoints without loading any evaluation episodes."""
from pathlib import Path
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .c21_hard_data import IDS, selection
from .runtime import load
from .sequence_mass_data import digest, freeze, read
from .sequence_mass_fit import setup, verify
from . import task_cone20_train as original

REG = '1792747493b1b7794c0a49c6d09fdda15b987cf5'


def inputs(root):
    cfg = read(root / 'job.json')
    assert cfg['prereg'] == REG and cfg['deadline']-cfg['started'] <= 8*3600
    previous = Path(cfg['previous'])
    (_, first, extra, old, panel, bank, data), near = selection(previous)
    _, past, training, indices, ref = setup(extra)
    assert old == past and training == panel and indices == IDS
    assert read(previous / 'check_exit.json')['code'] == 0
    assert all(read(d / 'exit.json')['code'] == 0 for d in (first, extra, old, previous))
    for i in IDS:
        group = data[str(i)]
        r = panel[i]
        b = r['bundle']
        assert group['prompts'] == [b['native'], *b['fit'], r['hard'], *b['train_ind'], *r['extra']]
        assert len(group['background']) == len(near[str(i)]) == 4
        assert len({q['image_sha256'] for q in [*group['background'], *near[str(i)]]}) == 8
    binding = dict(job=digest(root/'job.json'), manifest=digest(first/'inputs.lock.json'),
                   near=digest(previous/'near.lock.json'), sources=IDS,
                   archive=digest(old/'fits.lock.json'), train=digest(old/'train.lock.json'))
    freeze(root / 'training.lock.json', binding)
    return cfg, panel, ref, data, near, extra, old, bank


def replay(root):
    start = time.time()
    cfg, panel, ref, _, _, _, old, _ = inputs(root)
    assert Path(original.__file__).resolve().is_relative_to(root.resolve())
    print('INPUTS',len(IDS),torch.__version__,torch.version.cuda,flush=True)
    rt = runtime_for(root,cfg,48000,1)
    assert torch.cuda.device_count()==1
    # Only a training request. Validate the restored overlay and the generation cap.
    anchor = panel[IDS[0]]
    b = anchor['bundle']
    state = rt.checkpoint('MED',b['owner'])
    assert rt.state_digest(state)==anchor['initial']
    check = root / 'preflight.pt'
    torch.save(state,check)
    loaded = load(check)
    assert rt.state_digest(loaded) == anchor['initial']
    model = rt.expert(b['owner'],loaded).requires_grad_(False)
    raw = decode(rt,b['native'],model)
    assert raw['eos'] and 1<=len(raw['tokens'])<128
    print('READY',len(raw['tokens']),flush=True)
    del model, loaded, state, raw
    checks = []
    for i in IDS:
        rows = original.train_source(root,rt,i,panel[i])
        checks.extend(verify(root,old,i,ref,rows))
        print('RESTORED',i+1,len(checks),rt.forwards,round(time.time()-start,1),flush=True)
    assert len(checks) == 2*len(IDS) and rt.generations == 1
    freeze(root / 'fits.lock.json',dict(training=digest(root/'training.lock.json'),
           records=checks,forwards=rt.forwards,generations=rt.generations,
           peak=torch.cuda.max_memory_reserved(),elapsed=time.time()-start))
    print('LOCKED',len(checks),flush=True)


def locked(root):
    bound = inputs(root)
    _, panel, ref, _, _, _, old, _ = bound
    records = []
    seal = read(root / 'fits.lock.json')
    assert seal['training'] == digest(root / 'training.lock.json')
    for i in IDS:
        pair = original.check_pair(root,i,panel[i])
        records.extend(verify(root,old,i,ref,pair))
    assert records == seal['records']
    return bound
