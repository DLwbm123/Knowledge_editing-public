"""Restore the common scalar anchor without training on held-out data."""
from pathlib import Path
import torch

from .null_multiview import fit_arm, check_file, prepare, runtime_for
from .g0_t1g import read, save, digest
from .scope_transfer import once
from .directional_views_prefix import frozen_prefix, parity
from .train_value import mounted
from .runtime import FrozenRuntime, load
from .prefix_direction import algebra_check

PARENT = '6a49e7bca3d49761bd764b3ef2c7b01516c556e8'
PREREG = '7834ee15a63f1fa6ab947d074b4a2bca4d92d0f6'
PROMPTS = dict(train='fb701f30bb75f7b46600a3ba6d540e89b3d64a3ca48645263261b7af57b8a083',
               test='87acc3ba4ab2655bacb0fb83ec970f5c13c0046397fb86fcf0dd50070fc3f5c0',
               neg='af74f6aa67587bda25a6768efb48b4cc141c4890ac207d76c467a992f4663401')
ARMS = ('B','N','C','R','VB','VR')
DEPLOY = ('med','mdu','BV',*ARMS)
TARGETS = [(i,a) for i in range(5) for a in ('BV',*ARMS)]


def inputs(root):
    job = read(root/'job.json')
    assert job['prereg']==PREREG
    previous = Path(job['previous'])
    assert read(previous/'job.json')['prereg']==PARENT and read(previous/'exit.json')['code']==0
    hist = read(previous/'inputs.lock.json')
    assert hist['prereg']==PARENT
    assert digest(previous/'inputs.lock.json')==read(previous/'weights.lock.json')['inputs']
    assert hist['panel']==digest(previous/'panel.private.json')
    inputs = read(previous/'panel.private.json')
    assert len(inputs)==len(hist['links'])==5
    assert len({q['bundle']['native']['image_sha256'] for q in inputs})==5
    for i,q in enumerate(inputs):
        b = q['bundle']
        assert 'hold_ind' not in b and 'held' not in b and len(b['train_ind'])==8
        assert all(n['role']=='train_ind' and n['relation']=='independent'
                   and n['base_tokens'] for n in b['train_ind'])
        assert not set(b.keys()) & {'test','official','eval'}
        assert len(b['fit'])==4
        item = next(v for v in read(previous/'weights.lock.json')['fits']
                    if v['index']==i and v['arm']=='BV')
        assert digest(previous/f'fit{i}.BV.json')==item['trace']
    files = {k:digest(root/(k+'.private.json')) for k in PROMPTS}
    assert files==PROMPTS
    once(root/'bound.json',dict(prereg=PREREG,panel=hist['panel'],prompts=files,
                               source=digest(previous/'weights.lock.json')))
    return job,previous,inputs,hist['links']


def audit(rt,root,previous,i,fit):
    ref = read(previous/f'fit{i}.BV.json')
    assert all(fit[k]==ref[k] for k in ('initial','first_step','fixed_metric','baseline',
               'terminal_task','terminal_kl','train_caps'))
    keys = ('start','fraction','passed','measured')
    for a,b in zip(fit['attempts'],ref['attempts'],strict=True):
        assert all(a[k]==b[k] for k in keys)
    state = root/f's{i}.BV.pt'
    code = rt.state_digest(load(state))
    # Training-only native event binds the decoded expert to historical state.
    pos = sum(19 if j==0 else 20 for j in range(i))
    saved = previous/f'e{i}-0.private.json'
    assert digest(saved)==read(previous/'answers.lock.json')['files'][pos]
    rec = read(saved)
    assert rec['event']['role']=='native' and rec['states']['BV']==code
    return dict(state=fit['state'],fingerprint=code,trace=digest(root/f'fit{i}.BV.json'),
                attempts=len(fit['attempts']),seconds=fit['seconds'])


def restore(root):
    job,previous,panel,links = inputs(root)
    cpu = algebra_check()
    print('ALGEBRA',cpu,flush=True)
    rt = runtime_for(root,job,60000,0)
    records = []
    for i,item in enumerate(panel):
        print('RESTORING',i+1,flush=True)
        if not (root/f'fit{i}.BV.json').exists():
            setup = prepare(rt,item)
            with frozen_prefix(rt,setup) as stats:
                owner = item['bundle']['owner']
                expert = rt.expert(owner,rt.checkpoint('MED',owner)).requires_grad_(True)
                with mounted(rt,expert) as hook:
                    for batch in (setup[3][0],setup[3][10]):
                        parity(rt,batch,expert,hook)
                del expert
                fit_arm(rt,root,i,'BV',item,setup,links[i])
            save(root/f'cache{i}.json',stats)
            del setup
        fit = check_file(root,i,'BV',item,links[i])
        records.append(audit(rt,root,previous,i,fit))
        print('VERIFIED',i+1,records[-1]['attempts'],flush=True)
    assert not rt.generations
    once(root/'anchor.lock.json',dict(bound=digest(root/'bound.json'),states=records,cpu=cpu,
         peak=torch.cuda.max_memory_reserved(),forwards=rt.forwards))
    print('ANCHORS_LOCKED',flush=True)
