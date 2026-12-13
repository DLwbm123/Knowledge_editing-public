"""Audit the private ledger and release anonymous numeric evidence only."""
import json
import math
from pathlib import Path

from .directional_views_data import norm
from .g0_t1g import read, digest
from .prefix_direction_eval import locked
from .prefix_direction_restore import PREREG
from .prefix_direction_summary import (TRAINED,METHODS,POS,NEG,FAMILIES,report)
from .prefix_direction_train import CAPS

ALLOWED = set(METHODS) | set("""
prereg fit replay cpu runtime events steps stop arm index relative_start relative_med origin_kl
initial_kl terminal initial_paths final_paths forwards seconds budget_backwards size prefix chosen
margin minimum hinge start selected geometry grad attempts alpha radius length cosine error ridge mu
rank gap norm fraction stored status kl safe objective first candidates number family role arms cap
hit same delta new_change damaged passes group path matches generated_prefix peak historical stages
elapsed storage generations active interior worst tests replay_attempts
""".split())
LABELS = set(METHODS+POS+NEG+FAMILIES) | {PREREG,'modal_record_holdout','context_record_holdout',
          'accepted','zero','path','risk','satisfied','limit','no_step'}


def verify_schema(x):
    if type(x) is dict:
        assert set(x)<=ALLOWED,sorted(set(x)-ALLOWED)
        for v in x.values():
            verify_schema(v)
    elif type(x) is list:
        for v in x:
            verify_schema(v)
    elif type(x) is str:
        assert x in LABELS
    elif x is not None:
        assert type(x) in (float,int,bool) and math.isfinite(x)


def validate_raw(rec,q):
    raw = rec['raw']
    assert set(raw)==set(rec['event']['arms'])==set(METHODS)
    groups = {}
    for a,x in rec['event']['arms'].items():
        value = raw[a]
        seq = tuple(value['tokens'])
        assert seq and (value['eos'] or x['cap']) and x['cap']==(len(seq)>=128)
        assert groups.setdefault(seq,len(groups))==x['group']
        if x['hit'] is not None:
            text = norm(value['answer'])
            assert x['hit']==(not x['cap'] and bool(text) and text==norm(q['answer']))
        if x['same'] is not None:
            assert x['same']==(not x['cap'] and list(seq)==q['base_tokens'])


def export(root):
    root = Path(root)
    job,previous,panel = locked(root)
    end = read(root/'exit.json')
    stages = [read(root/(s+'.exit.json')) for s in 'abcd']
    assert all(r['code']==0 for r in [*stages,end])
    assert job['prereg']==PREREG and end['elapsed']<22*3600
    assert read(root/'results.lock.json')==dict(results=digest(root/'result.private.json'),
                                                 answers=digest(root/'answers.lock.json'))
    seal = read(root/'answers.lock.json')
    assert seal['questions']==digest(root/'evaluation.lock.json')
    assert read(root/'evaluation.lock.json')==dict(combined=digest(root/'combined.lock.json'),
                                                   questions=digest(root/'evaluation.private.json'))
    assert read(root/'combined.lock.json')==dict(fits=digest(root/'fits.lock.json'),
        questions=digest(root/'combined.private.json'),historical=digest(previous/'results.lock.json'))
    res = read(root/'result.private.json')
    assert res['prereg']==PREREG
    anchors = read(root/'anchor.lock.json')
    replay = []
    fit = []
    for i,item in enumerate(panel):
        original = read(root/f'fit{i}.BV.json')
        reference = read(previous/f'fit{i}.BV.json')
        assert original['terminal_kl']==reference['terminal_kl']
        assert original['terminal_task']==reference['terminal_task']
        assert len(original['attempts'])==len(reference['attempts'])==anchors['states'][i]['attempts']
        replay.append(dict(replay_attempts=len(original['attempts']),terminal=original['terminal_kl'],
                           seconds=original['seconds']))
        runs = []
        for a in TRAINED:
            r = read(root/f'fit{i}.{a}.json')
            expected = item['initial'] if not a.startswith('V') else anchors['states'][i]['fingerprint']
            assert r['origin']==expected
            if a.startswith('V'):
                assert r['initial_kl']==original['terminal_kl']
            assert len(r['initial_kl'])==len(CAPS)
            runs.append({k:v for k,v in r.items() if k not in
                         ('state','fingerprint','metric','screen','origin')})
        fit.append(runs)
    k = 0
    for i,group in enumerate(read(root/'evaluation.private.json')):
        for j,q in enumerate(group):
            path = root/f'e{i}-{j}.private.json'
            assert digest(path)==seal['files'][k]
            rec = read(path)
            assert rec['seal']==seal['questions'] and res['events'][k]==rec['event']
            assert rec['states']['BV']==anchors['states'][i]['fingerprint']
            assert rec['states']['med']==panel[i]['initial']
            for a in TRAINED:
                assert rec['states'][a]==read(root/f'fit{i}.{a}.json')['fingerprint']
            evt = rec['event']
            assert (i,q['role'],q['number'])==(evt['index'],evt['role'],evt['number'])
            validate_raw(rec,q['row'])
            k += 1
    assert k==len(seal['files'])==len(res['events'])==184
    runtime = res['runtime']
    runtime.update(stages=[{k:r[k] for k in ('elapsed','storage')} for r in stages],
                   elapsed=end['elapsed'],storage=end['storage'])
    runtime['peak'] = max(runtime['peak'],*(read(root/(f+'.lock.json'))['peak']
                                          for f in ('anchor','screen','fits')))
    result = dict(res,fit=fit,replay=replay,cpu=anchors['cpu'])
    verify_schema(result)
    report(result)
    json.dumps(result,allow_nan=False)
    return result
