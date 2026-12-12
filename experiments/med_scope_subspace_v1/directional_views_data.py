"""Build the fixed training views and seal inputs before fitting any endpoint."""
from pathlib import Path

import torch

from experiments.med_mdu_v2_admission_v1.freeze_data import norm
from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .analytic_hard_budget import make_batch
from .analytic_qcqp_scale import file_for
from .analytic_single_core import teacher
from .g0_t1g import read, save, digest
from .reader_geometry_run import TRAIN, TEST
from .scope_transfer import once


def sources(root):
    job = read(root/'job.json')
    prior = Path(job['previous'])
    assert read(prior/'exit.json')['code']==0
    views = Path(read(prior/'job.json')['previous'])
    old = Path(read(views/'job.json')['previous'])
    config = read(Path(read(old/'job.json')['parent'])/'job.json')
    return views, Path(config['new'])


def bind(root):
    job = read(root/'job.json')
    views, parent = sources(root)
    out = parent/'1'
    assert read(out/'weights.lock.json')['panel']==digest(out/'panel.json')
    assert read(views/'items.lock.json')['items']==digest(views/'items.private.json')
    panel = read(file_for(out,'train'))
    cases = read(views/'items.private.json')
    questions = read(root/'new.private.json')
    assert len(questions)==len(panel)==5
    images = set()
    training, tests = [], []
    for i,item in enumerate(panel):
        b = item['bundle']
        g = cases[f'1-{i}']
        meta = g['image']
        assert meta['owner']==b['owner']
        assert b['native']['image_sha256']==meta['image_sha256'] not in images
        images.add(meta['image_sha256'])
        assert len(b['train_ind'])==len(questions[i])==2
        assert len(b['fit'])==4 and item['hard']['role']=='train_eq'
        assert 'hold_ind' not in b and 'held' not in b
        previous = {norm(v[3]) for v in g['queries']}
        for s in g['train']:
            previous.update(map(norm,s))
        for q in g['contents']+[item['hard']]:
            previous.add(norm(q['question']))
            previous.update(norm(s.format(q=q['question'].strip())) for s in TRAIN+TEST)
        prior_rows = [b['native'],*b['fit'],item['hard'],*b['train_ind']]
        checks = {norm(r['question']) for r in prior_rows}
        assert len(checks)==8 and all(r['owner']==b['owner'] and
                    r['image_sha256']==meta['image_sha256'] for r in prior_rows)
        extra, hidden = [], []
        for j,row in enumerate(b['train_ind']):
            assert row['role']=='train_ind' and row['relation']=='independent' and row['base_tokens']
            forms = g['train'][j+1]
            assert forms[0]==row['question'].strip() and forms[3]==TRAIN[1].format(q=forms[0])
            for v,text in enumerate((forms[1],forms[3])):
                assert norm(text) not in checks
                checks.add(norm(text))
                entry = dict(row,question=text,id=f'guard-{i}-{j}-{v}',answer='')
                entry.pop('base_tokens')
                extra.append(entry)
            text = questions[i][j]
            assert text.strip()==text and norm(text) and norm(text) not in previous|checks,(i,j)
            checks.add(norm(text))
            hidden.append(dict(meta,question=text,id=f'style-{i}-{j}',role='style',answer=''))
        assert len(checks)==14
        training.append(dict(item,extra=extra))
        tests.append(hidden)
    once(root/'input.private.json',training)
    once(root/'hidden.private.json',tests)
    once(root/'input.lock.json',dict(prereg=job['prereg'],source=digest(out/'panel.json'),
         views=digest(views/'items.lock.json'),training=digest(root/'input.private.json'),
         hidden=digest(root/'hidden.private.json'),images=len(images),overlap=0))
    return training


def prefix(rt,root,row):
    path = root/(row['id']+'.base.private.json')
    rt.runtime.generation_config['max_new_tokens'] = 1024
    try:
        binding = rt.base_binding(row)
        if not path.exists():
            raw = decode(rt,row,None)
            save(path,dict(binding=binding,raw=raw))
        rec = read(path)
        assert rec['binding']==binding
        y = rec['raw']
        assert y['eos'] and not y['at_cap'] and 1<len(y['tokens'])<1024
        assert y['tokens'][-1]==rt.eos and y['tokens'].count(rt.eos)==1
        return dict(row,base_tokens=y['tokens'])
    finally:
        rt.runtime.generation_config['max_new_tokens'] = 128


@torch.no_grad()
def verify_prefix(rt,row):
    logits,tokens = teacher(rt,make_batch(rt,row,'base'))
    assert tokens.tolist()==row['base_tokens'][:-1]
    return int((logits.argmax(-1)!=tokens).sum())


def prepare_inputs(root):
    panel = bind(root)
    job = read(root/'job.json')
    rt = runtime_for(root,job,50,20)
    checks = []
    for i,item in enumerate(panel):
        b = item['bundle']
        assert rt.state_digest(rt.checkpoint('MED',b['owner']))==item['initial']
        item['extra'] = [prefix(rt,root,r) for r in item['extra']]
        counts = [verify_prefix(rt,r) for r in b['train_ind']+item['extra']]
        assert not any(counts[2:]),counts
        checks.append(counts)
        print('BOUND',i+1,rt.generations,counts,flush=True)
    once(root/'train.private.json',panel)
    once(root/'train.lock.json',dict(inputs=digest(root/'input.lock.json'),checks=checks,
              training=digest(root/'train.private.json'),forwards=rt.forwards,
              generations=rt.generations,peak=torch.cuda.max_memory_reserved()))
    print('PREFIX_READY',flush=True)


def training_set(root):
    lock = read(root/'train.lock.json')
    assert lock['inputs']==digest(root/'input.lock.json')
    assert lock['training']==digest(root/'train.private.json')
    return read(root/'train.private.json')
