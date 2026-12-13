"""Bind the preselected twenty sources. This module only reads training content."""
from pathlib import Path
from collections import Counter
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_qcqp_scale import file_for, image
from .directional_views_data import norm, prefix, verify_prefix
from .g0_t1g import digest, read
from .reader_geometry_run import TRAIN
from .scope_transfer import once

PREREG = 'de407974e8a1a8ce18ce14751e11e1b82abe67a8'
COHORT = '450cb141ad12df9562214c9e0d08c54bd553ede8d1a5fc04dd21131534aef689'
TRAINING = '0940c12e66c8c32794d581b866f8f2c2595d194a19e89459f731ee61833a949a'
CATALOG = 'ee977ba69a99828fb880d56c47a85c8b92cfdc72b903d15adb9ec8aa39bf4c27'
FILES = {'forms':'f3c11edcc66deb4cc0092290d50a76dd12b5c6f7f75f7c3aae9534e1f34f9128',
         'prompts':'2d6b54c2feda74876eae8051cbfbbfd35e0a6b6919438253eaf0b04d0c255064',
         'frames':'4d7d892ad24297cdc4762d19f437e574a89bd3247945dce9e2bf150ce7d8b27e'}


def contracts(root):
    cfg = read(root/'job.json')
    assert cfg['prereg'] == PREREG
    previous = Path(cfg['previous'])
    p = previous/'1'
    assert digest(p/'panel.json') == COHORT
    lock = read(p/'panel.json')
    assert lock['train'] == TRAINING and lock['eval'] == CATALOG
    assert lock['n'] == len(set(lock['selected'])) == len(lock['selected']) == 20
    old_job = read(previous/'job.json')
    assert lock['prereg'] == old_job['prereg']
    d = Path(old_job['catalog'])
    panel = read(d/'panel.json')
    assert panel['eval'] == CATALOG
    sizes = [panel['counts'][i] for i in lock['selected']]
    assert all((r['fit_ind'],r['hold_ind'],r['held']) == (2,1,2) for r in sizes)
    assert Counter(r['official'] for r in sizes)=={3:2,4:18}
    assert all(digest(root/(k+'.private.json'))==v for k,v in FILES.items())
    return cfg,p,d,lock,old_job


def training_views(item, i, forms):
    bundle=item['bundle']
    orig = bundle['train_ind']
    native = bundle['native']
    assert not set(bundle)&{'held','hold_ind','eval','official'}
    assert len(orig)==len(forms)==2 and len(bundle['fit'])==4
    assert item['hard']['family']=='modal_train'
    assert item['hard']['answer'].strip()==native['answer'].strip()
    anchor = [native,*bundle['fit'],item['hard'],*orig]
    additions = []
    for j,row in enumerate(orig):
        assert row['relation']=='independent' and row['base_tokens'] and row['role']=='train_ind'
        for k,text in enumerate((forms[j],TRAIN[1].format(q=row['question'].strip()))):
            assert text and text.strip()==text
            q=dict(row,question=text,id=f'guard-{i}-{j}-{k}',answer='')
            q.pop('base_tokens')
            additions.append(q)
    rows=anchor+additions
    assert len({norm(q['question']) for q in rows})==len({q['id'] for q in rows})==12
    assert all(q['owner']==bundle['owner'] and q['image_sha256']==native['image_sha256'] for q in rows)
    return dict(item,extra=additions)


def bind(root):
    cfg,p,d,lock,old_job = contracts(root)
    source = read(file_for(p,'train'))
    roster = read(file_for(d,'train'))
    forms = read(root/'forms.private.json')
    prior = [Path(old_job[k]) for k in ('previous','pilot','pressure')]+[Path(cfg['later'])]
    avoid = {h for directory in prior for entry in read(file_for(directory,'train')) for h in image(entry)}
    images = set()
    cases = []
    for i,(item,idx,rows) in enumerate(zip(source,lock['selected'],forms,strict=True)):
        assert item['bundle']==roster[idx]['bundle'] and item['hard'] in roster[idx]['train']
        assert image(item).isdisjoint(avoid|images)
        images.update(image(item))
        cases.append(training_views(item,i,rows))
    assert len(cases)==len({x['bundle']['owner'] for x in cases})==20
    once(root/'input.private.json',cases)
    once(root/'input.lock.json',dict(prereg=PREREG,cohort=COHORT,files=FILES,
         training=digest(root/'input.private.json'),sources=20,overlap=0))
    return cases


def prepare_inputs(root):
    start = time.time()
    cases = bind(root)
    rt = runtime_for(root,read(root/'job.json'),500,80)
    checks=[]
    for i,item in enumerate(cases):
        b=item['bundle']
        assert rt.state_digest(rt.checkpoint('MED',b['owner']))==item['initial']
        item['extra']=[prefix(rt,root,r) for r in item['extra']]
        counts=[verify_prefix(rt,r) for r in b['train_ind']+item['extra']]
        assert not any(counts[2:]),(i,counts)
        checks.append(counts)
        print('BOUND',i+1,rt.generations,counts,flush=True)
    once(root/'train.private.json',cases)
    once(root/'train.lock.json',dict(inputs=digest(root/'input.lock.json'),checks=checks,
         training=digest(root/'train.private.json'),forwards=rt.forwards,generations=rt.generations,
         peak=torch.cuda.max_memory_reserved(),elapsed=time.time()-start))
    print('PREFIX_READY',len(cases),flush=True)


def inputs(root):
    cfg,_,_,_,_ = contracts(root)
    lock = read(root/'train.lock.json')
    binding = read(root/'input.lock.json')
    assert binding['prereg']==PREREG and binding['files']==FILES and binding['cohort']==COHORT
    assert lock['inputs']==digest(root/'input.lock.json')
    assert lock['training']==digest(root/'train.private.json')
    cases=read(root/'train.private.json')
    assert len(cases)==20 and not any(any(v[2:]) for v in lock['checks'])
    return cfg,cases
