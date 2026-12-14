"""Training-only binding for the four-arm, five-image development comparison."""
from pathlib import Path
import time

import torch

from .analytic_adam_rejection import runtime_for
from .directional_views_data import norm, prefix, verify_prefix
from .g0_t1g import read, digest
from .reader_geometry_run import TRAIN
from .scope_transfer import once
from .task_cone20_data import PREREG as PREVIOUS

PREREG = 'be0154bcd17ad2b99cb3d946f2f5eb7086a3a3dd'
TRAINING = 'd90554eadfe27719efcf9e84e8338724b24adc54b19bf0aac8e0bea682c9cf45'
ARMS = ('BV', 'U', 'S', 'R')
METHODS = ('med', 'mdu', *ARMS)
CAPS = [.001]*5 + [.0005]*8


def panel(root):
    job = read(root/'job.json')
    old = Path(job['previous'])
    assert job['prereg'] == PREREG and read(old/'job.json')['prereg'] == PREVIOUS
    assert read(old/'exit.json')['code'] == 0
    assert read(old/'train.lock.json')['training'] == digest(old/'train.private.json') == TRAINING
    rows = read(old/'train.private.json')
    assert len(rows) == 20 and len({q['bundle']['owner'] for q in rows}) == 20
    return job, rows[:5]


def framed(item, index, frame):
    b = item['bundle']
    assert 'hold_ind' not in b and 'held' not in b
    assert len(b['fit'])==4 and len(b['train_ind'])==2
    assert frame in (2,3)
    def phrased(r, k):
        q = TRAIN[frame].format(q=r['question'].strip())
        row = dict(r,question=q,id=f'frame-{frame}-{index}-{k}')
        row.pop('base_tokens',None)
        if k:
            assert row['role']=='train_ind' and row['relation']=='independent'
            row['answer']=''
        else:
            row.update(role='train_eq',family=f'frame{frame}')
        return row
    return [phrased(r,k) for k,r in enumerate([b['native'],*b['train_ind']])]


def bind(root):
    start = time.time()
    job, rows = panel(root)
    rt = runtime_for(root,job,300,10)
    checks = []
    for i,item in enumerate(rows):
        b = item['bundle']
        assert len(item['extra']) == 4
        assert rt.state_digest(rt.checkpoint('MED',b['owner'])) == item['initial']
        requests = framed(item,i,2)
        old = [b['native'],*b['fit'],item['hard'],*b['train_ind'],*item['extra']]
        assert len({norm(r['question']) for r in old+requests})==15
        assert all(r['owner']==b['owner'] and r['image_sha256']==b['native']['image_sha256']
                   for r in old+requests)
        assert requests[0]['answer'].strip()==item['hard']['answer'].strip()
        item['twin'] = requests[0]
        item['extra'].extend(prefix(rt,root,r) for r in requests[1:])
        negatives = b['train_ind'] + item['extra']
        assert all(r['role']=='train_ind' and r['relation']=='independent' for r in negatives)
        counts = [verify_prefix(rt,r) for r in negatives]
        assert counts[:6] == read(Path(job['previous'])/'train.lock.json')['checks'][i]
        assert counts[-2:]==[0,0]
        checks.append(counts)
        print('BOUND',i+1,counts,flush=True)
    once(root/'train.private.json',rows)
    once(root/'train.lock.json',dict(source=TRAINING,prereg=PREREG,checks=checks,
        training=digest(root/'train.private.json'),forwards=rt.forwards,generations=rt.generations,
        elapsed=time.time()-start,peak=torch.cuda.max_memory_reserved()))
    print('READY',len(rows),flush=True)


def inputs(root):
    job,old = panel(root)
    lock=read(root/'train.lock.json')
    assert lock['prereg']==PREREG and lock['source']==TRAINING
    assert lock['training']==digest(root/'train.private.json')
    current=read(root/'train.private.json')
    for i,(item,first) in enumerate(zip(current,old,strict=True)):
        assert dict(first,extra=item['extra'],twin=item['twin'])==item
        assert first['extra']==item['extra'][:4] and len(item['extra'])==6
        r=framed(first,i,2)
        assert item['twin']==r[0] and all(a==dict(b,base_tokens=a['base_tokens'])
               for a,b in zip(item['extra'][4:],r[1:],strict=True))
    return job,current
