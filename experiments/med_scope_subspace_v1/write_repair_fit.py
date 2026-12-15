"""Rebuild the preregistered pairs without consuming any evaluation outputs."""
import hashlib
import json
import time
from pathlib import Path

import torch

from experiments.med_mdu_v2_admission_v1.freeze_data import norm
from .analytic_adam_rejection import runtime_for
from .analytic_hard_budget import make_batch
from .directional_views_data import verify_prefix
from .sequence_mass_data import digest, freeze, read
from .sequence_mass_fit import verify
from .task_cone20_data import inputs
from . import task_cone20_train as original

REG = '937a7ea58f756e75a2b940fb1eeed2bb664104ac'
TRAIN = '44567ccc13e9095abe2dfbb9e527f8686f9dc647988ff0dd1a98dda47760bfdf'
FITS = '50596e852575582ea8189f2de18664177e01a8d76b041745a0d5bb52f4b10e11'
POOL = '4dc9623fcd4dbd40dc5405591fc8edb3a838da9e78d880f44fa840270912ed49'
IDS = (0, 4, 8, 9, 13, 14)  # zero based
LOW = (*IDS, 6)
CAPS = (.001,)*5 + (.0005,)*6
TOL = 1.e-9


def catalog(old):
    return Path(read(Path(read(old/'job.json')['previous'])/'job.json')['catalog'])


def bank_for(old):
    return Path(read(catalog(old)/'job.json')['bank'])


def candidates(panel, old):
    """Only originally committed training rows with two independent labels.

    The roster digest binds the pre-score, role-only collision audit. The
    evaluation questions and episodes are not opened in the fitting process.
    """
    manifest = Path(read(bank_for(old)/'layout.json')['expansion'])
    assert digest(manifest) == read(catalog(old)/'panel.json')['expansion']
    draft = read(manifest.parent/'expansion.private.json')['negatives']
    reviews = read(manifest.parent/'llm_review/results.private.json')['negative']['decisions']
    accepted = [r for r in draft if r['role']=='train' and r['label']=='independent'
                and reviews.get(r['review_id'])=='independent']
    raw, groups = {}, {}
    for i in sorted(LOW):
        item = panel[i]
        b = item['bundle']
        own, img = b['owner'], b['native']['image_sha256']
        originals = b['train_ind']
        ids = {r['id'] for r in originals}
        assert len(ids) == 2
        known = {norm(r['question']) for r in
                 [b['native'], *b['fit'], item['hard'], *originals, *item['extra']]}
        linked = [r for r in draft if r['owner']==own and f"{own}-{r['query_id']}" in ids]
        assert len(linked)==2
        configs = {r['base_continuation']['generation_config_sha256'] for r in linked}
        assert len(configs)==1
        matches = sorted([r for r in accepted if r['owner']==own and
                          f"{own}-{r['query_id']}" not in ids], key=lambda r:r['query_id'])
        assert len(matches) == (2 if i==8 else 0 if i==6 else 1)
        if not matches:
            continue
        out = []
        for r in matches:
            y = r['base_continuation']
            assert y['generation_config_sha256'] in configs
            assert r['image_sha256']==img and norm(r['question']) not in known
            assert r['attribute'] in ('plane','modality')
            known.add(norm(r['question']))
            raw.setdefault(str(i+1),[]).append(
                [own, r['query_id'], img, r['question'], y['raw_token_ids']])
            out.append(dict(originals[0], id=f"{own}-{r['query_id']}",
                            question=r['question'], answer='', base_tokens=y['raw_token_ids'],
                            attribute=r['attribute']))
        groups[i] = out
    encoded = json.dumps(raw, ensure_ascii=False, separators=(',',':'), sort_keys=True)
    assert hashlib.sha256(encoded.encode()).hexdigest()==POOL
    assert tuple(groups)==IDS
    return groups


def bind(root):
    cfg = read(root/'job.json')
    assert cfg['prereg']==REG and cfg['deadline']-cfg['started']<=43200
    old = Path(cfg['previous'])
    assert read(old/'exit.json')['code']==0
    assert digest(old/'train.lock.json')==TRAIN and digest(old/'fits.lock.json')==FITS
    _, panel = inputs(old)
    ref = read(old/'fits.lock.json')
    assert ref['train']==TRAIN and len(ref['records'])==40
    groups = candidates(panel,old)
    freeze(root/'guards.private.json', {str(k):v for k,v in groups.items()})
    freeze(root/'training.lock.json', dict(reg=REG,train=TRAIN,fits=FITS,pool=POOL,
           job=digest(root/'job.json'), guards=digest(root/'guards.private.json')))
    return cfg, old, panel, groups, {(r['index'],r['arm']):r for r in ref['records']}


@torch.no_grad()
def prefix_check(rt,r):
    seq = r['base_tokens']
    assert 1<len(seq)<1024 and seq[-1]==rt.eos and seq.count(rt.eos)==1
    diff = verify_prefix(rt,r)
    cache_diff = None
    if diff:
        batch=make_batch(rt,r,'base')
        start=int((batch['labels'][0]!=-100).nonzero()[0,0])
        assert start+len(seq)==batch['labels'].shape[1]
        cache,cache_diff=None,0
        for j,t in enumerate(seq):
            end=start+j
            pos=batch.get('position_ids')
            att=batch.get('attention_mask')
            rt.forwards+=1
            rt.budget()
            out=rt.model(inputs_embeds=batch['inputs_embeds'][:,end-1 if j else 0:end],
                         attention_mask=None if att is None else att[:,:end],
                         position_ids=None if pos is None else pos[:,end-1 if j else 0:end],
                         past_key_values=cache,use_cache=True,return_dict=True)
            cache=out.past_key_values
            assert cache is not None
            cache_diff+=int(out.logits[0,-1].argmax()!=t)
            del out
    return dict(tokens=len(seq),teacher=diff,cached=cache_diff,ok=not diff or not cache_diff)


def fit(root):
    start=time.time()
    cfg,old,panel,groups,ref=bind(root)
    assert Path(original.__file__).resolve().is_relative_to(root.resolve())
    print('BOUND',len(groups),sum(map(len,groups.values())),torch.__version__,flush=True)
    rt=runtime_for(root,cfg,55000,0)
    checks={}
    for i in IDS:
        own=panel[i]['bundle']['owner']
        assert rt.state_digest(rt.checkpoint('MED',own))==panel[i]['initial']
        checks[str(i)]=[prefix_check(rt,r) for r in groups[i]]
    freeze(root/'prefix.lock.json',dict(training=digest(root/'training.lock.json'),checks=checks))
    print('PREFIX', [sum(v['ok'] for v in g) for g in checks.values()], flush=True)
    verified=[]
    for i in IDS:
        records=original.train_source(root,rt,i,panel[i])
        verified.extend(verify(root,old,i,ref,records))
        print('VERIFIED',i+1,len(verified),rt.forwards,round(time.time()-start,2),flush=True)
    rt.budget()
    assert len(verified)==12 and rt.generations==0
    freeze(root/'fits.lock.json',dict(prefix=digest(root/'prefix.lock.json'),records=verified,
           forwards=rt.forwards,generations=rt.generations,peak=torch.cuda.max_memory_reserved(),
           elapsed=time.time()-start))
    print('LOCKED',len(verified),flush=True)


def locked(root):
    cfg,old,panel,groups,ref=bind(root)
    seal=read(root/'fits.lock.json')
    checks=read(root/'prefix.lock.json')
    assert checks['training']==digest(root/'training.lock.json')
    assert seal['prefix']==digest(root/'prefix.lock.json')
    records=[]
    for i in IDS:
        records.extend(verify(root,old,i,ref,original.check_pair(root,i,panel[i])))
    assert records==seal['records']
    valid={i:[r for r,c in zip(groups[i],checks['checks'][str(i)],strict=True) if c['ok']]
           for i in IDS}
    return cfg,old,panel,valid
