"""Rebuild the uncorrected pair once per image without a held question."""
import time

import torch

from .analytic_adam_rejection import runtime_for
from .directional_views_data import prefix
from .task_cone20_train import train_source, check_pair
from .training_cover_data import digest, read, freeze
from .write_repair_fit import prefix_check

REG = '6fd9691edc25cfc3010ff72f469ca4791ca8b68c'


def sealed_inputs(root):
    cfg = read(root/'job.json')
    lock = read(root/'input.lock.json')
    assert cfg['prereg'] == lock['prereg'] == REG
    assert cfg['deadline']-cfg['started'] <= 79200 and cfg['memory_bytes'] <= 46*2**30
    assert lock['job'] == digest(root/'job.json')
    for k in ('input.private', 'groups.private', 'ledger', 'probe.private'):
        assert digest(root/(k+'.json')) == lock[k]
    return cfg, read(root/'input.private.json'), read(root/'groups.private.json')


def fit(root):
    cfg, items, groups = sealed_inputs(root)
    start = time.time()
    print('AUDITED', len(items), len(groups), torch.__version__, flush=True)
    rt = runtime_for(root, cfg, 80000, 12)
    if not (root/'train.lock.json').exists():
        checks = []
        for i, (item, g) in enumerate(zip(items, groups, strict=True)):
            b = item['bundle']
            assert rt.state_digest(rt.checkpoint('MED', b['owner'])) == item['initial']
            item['extra'] = [prefix(rt, root, r) if 'base_tokens' not in r else r for r in item['extra']]
            rows = b['train_ind'] + item['extra'] + [v for q in g['candidates'].values() for v in q]
            report = [prefix_check(rt, r) for r in rows]
            checks.append(report)
            print('PREFIX', i+1, len(rows), sum(not q['ok'] for q in report),
                  rt.generations, round(time.time()-start), flush=True)
        assert sum(map(len, checks)) == 168
        freeze(root/'train.private.json', items)
        freeze(root/'train.lock.json', dict(inputs=digest(root/'input.lock.json'), checks=checks,
               training=digest(root/'train.private.json')))
    cfg, panel, _ = training(root)
    locks = []
    for i, item in enumerate(panel):
        locks.extend(train_source(root, rt, i, item))
        print('PAIR', i+1, rt.forwards, rt.generations, round(time.time()-start), flush=True)
    assert len(locks) == 16
    rt.budget()
    freeze(root/'fits.lock.json', dict(train=digest(root/'train.lock.json'), records=locks,
           forwards=rt.forwards, generations=rt.generations, peak=torch.cuda.max_memory_reserved(),
           elapsed=time.time()-start))
    print('LOCKED', len(locks), flush=True)


def training(root):
    cfg, _, groups = sealed_inputs(root)
    lock = read(root/'train.lock.json')
    assert lock['inputs'] == digest(root/'input.lock.json')
    assert lock['training'] == digest(root/'train.private.json')
    assert all(q['ok'] for v in lock['checks'] for q in v), 'unverified path'
    return cfg, read(root/'train.private.json'), groups


def locked(root):
    cfg, panel, groups = training(root)
    seal = read(root/'fits.lock.json')
    assert seal['train'] == digest(root/'train.lock.json')
    assert seal['records'] == [row for i, v in enumerate(panel) for row in check_pair(root, i, v)]
    return cfg, panel, groups
