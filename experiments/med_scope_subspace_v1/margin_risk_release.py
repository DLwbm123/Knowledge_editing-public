"""After all GPU consumers finish, bind raw records and create a numeric-only release."""
from pathlib import Path
import json
import math

from .directional_views_data import norm
from .g0_t1g import digest,read
from .margin_risk_summary import (ARMS,EXPECTED,FAMILIES,LEGACY,METHODS,PAIRS,
                                  PREREG,report)
from .margin_risk_train import locked
from .scope_transfer import once
from .task_cone20_release import FIELDS

PAIR_KEYS={a+'-'+b for a,b in PAIRS}
KEYS=FIELDS|PAIR_KEYS|set(METHODS)|set("""
cross parent form fixed own parts movement positive error linear delta local cone proxy
trials ray_error derivative_error first extra active raw_extra written reconstruction
finite_error stored_error proposal corrected coefficients solver common relative off_ray
objective cost trust gap weak_count weak_min weak_below saturated used_ray free
status nit incumbent zero metric training evaluation fingerprints corrected
""".split())
STRINGS={PREREG,*METHODS,*FAMILIES,*EXPECTED,*LEGACY}


def validate_schema(x):
    if type(x) is dict:
        assert set(x)<=KEYS,sorted(set(x)-KEYS)
        for y in x.values():
            validate_schema(y)
    elif type(x) is list:
        for y in x:
            validate_schema(y)
    elif type(x) is str:
        assert x in STRINGS
    elif x is not None:
        assert type(x) in (float,int,bool) and math.isfinite(x)


def compact(t):
    out={k:t[k] for k in ('index','arm','seconds','forwards','terminal','backwards',
                          'budget_backwards','relative_med')}
    out.update(terminal_loss=t['terminal_task']['mean'],baseline=t['baseline']['mean'],windows=[])
    for w in t['windows']:
        notes=w['notes']
        out['windows'].append(dict(first=w['first'],fraction=w['fraction'],passed=w['passed'],
            measured=w['measured'],tried=len(notes),triggered=sum(n['trigger'] for n in notes),
            proxy=max((n['proxy'] for n in notes),default=0.),proposal=w['proposal']))
    return out


def verify_event(rec,row):
    groups={}
    assert tuple(rec['raw'])==tuple(rec['event']['arms'])==METHODS
    for a in METHODS:
        r=rec['raw'][a]
        v=rec['event']['arms'][a]
        seq=tuple(r['tokens'])
        assert seq and (r['eos'] or v['cap']) and v['cap']==(len(seq)>=128)
        assert groups.setdefault(seq,len(groups))==v['group']
        if v['hit'] is not None:
            assert v['hit']==(not v['cap'] and bool(norm(r['answer'])) and
                              norm(r['answer'])==norm(row['answer']))
        if v['same'] is not None:
            assert v['same']==(not v['cap'] and list(seq)==row['base_tokens'])


def export(root):
    root=Path(root)
    job,items=locked(root)
    end=read(root/'exit.json')
    stages=[read(root/f'{j}.exit.json') for j in [2,3,4]]
    assert all(r['code']==0 for r in [*stages,end])
    assert end['elapsed']<72000 and end['storage']<10**9
    assert read(root/'results.lock.json')==dict(results=digest(root/'result.private.json'),
                                                answers=digest(root/'answers.lock.json'))
    fits=read(root/'fits.lock.json')
    train=read(root/'train.lock.json')
    seal=read(root/'answers.lock.json')
    assert seal['questions']==digest(root/'evaluation.lock.json')
    ev=read(root/'evaluation.lock.json')
    old=Path(job['previous'])
    assert ev['fits']==digest(root/'fits.lock.json')
    assert ev['questions']==digest(root/'evaluation.private.json')
    assert ev['source']==digest(old/'evaluation.private.json')
    groups=read(root/'evaluation.private.json')
    archive=read(old/'evaluation.private.json')
    payload=read(root/'result.private.json')
    assert payload['prereg']==PREREG and len(items)==len(groups)==5
    fit=[]
    k=0
    for i,(item,rows) in enumerate(zip(items,groups,strict=True)):
        assert rows[:-4]==archive[i]
        assert digest(root/f'cross{i}.json')==seal['cross'][i]
        pairs=read(root/f'cross{i}.json')
        assert pairs['seal']==seal['questions'] and pairs['values']==payload['cross'][i]
        trials=[read(root/f'fit{i}.{a}.json') for a in ARMS]
        assert pairs['states']['med']==item['initial']
        assert all(pairs['states'][t['arm']]==t['fingerprint'] for t in trials)
        fit.append([compact(t) for t in trials])
        for j,entry in enumerate(rows):
            q=entry['row']
            if entry['role']=='style':
                assert q['base_tokens']==read(root/(q['id']+'.base.private.json'))['raw']['tokens']
            f=root/f'e{i}-{j}.private.json'
            assert digest(f)==seal['files'][k]
            rec=read(f)
            assert rec['states']==pairs['states'] and rec['seal']==seal['questions']
            assert rec['event']==payload['events'][k]
            assert (rec['event']['index'],rec['event']['role'],rec['event']['number'])==(
                   i,entry['role'],entry['number'])
            verify_event(rec,q)
            k+=1
    assert k==len(payload['events'])==len(seal['files'])==169
    rt=payload['runtime']
    rt.update(elapsed=end['elapsed'],storage=end['storage'],stages=stages,
              peak=max(rt['peak'],train['peak'],fits['peak']),sources=5,paired_answers=k*6,
              training_prefixes=len(list(root.glob('frame-2-*.base.private.json'))),
              test_prefixes=len(list(root.glob('frame-3-*.base.private.json'))))
    assert rt['training_prefixes']==rt['test_prefixes']==10
    rt['interrupted']=[{k:read(f)[k] for k in ('code','elapsed','storage')}
                       for f in sorted(root.glob('*.try*.exit.json'))]
    public=dict(payload,fit=fit,cpu=fits['cpu'])
    validate_schema(public)
    result=report(public)
    json.dumps(public,allow_nan=False)
    once(root/'anonymous.json',public)
    once(root/'decision.json',dict(gate=result['gate'],qualified=result['qualified'],
                                   file=digest(root/'anonymous.json')))
    return result['gate']
