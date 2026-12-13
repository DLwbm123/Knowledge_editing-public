"""Audit the private ledger and release anonymous numeric evidence only."""
import json
import math
from pathlib import Path

from .directional_views_data import norm
from .g0_t1g import read, digest
from .task_cone_train import PREREG, locked
from .task_cone_eval import bind_questions
from .task_cone_summary import TRAINED,METHODS,POS,NEG,FAMILIES,report

ALLOWED = set(METHODS) | set("""
prereg fit cpu runtime events arm index relative_med terminal forwards seconds budget_backwards B
size prefix chosen margin minimum hinge start attempts alpha radius length cosine proposal_norm
rank norm fraction stored status kl first number family role arms cap hit same delta new_change
damaged passes group path matches generated_prefix peak historical stages elapsed storage generations
tests reference_error orth_error kkt notes step trigger applied paired added passed measured stop
view backwards terminal_loss baseline call loss proxy_gap restored_norm columns polar orth ratio
angle_effect stored_M stored_U stored_difference cones norms
""".split())
LABELS = set(METHODS+POS+NEG+FAMILIES) | {PREREG,'modal_record_holdout','context_record_holdout',
          'scalar','fallback_B','rejected_fp32'}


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


def reduce_trace(row,i,arm,shift):
    attempts = []
    fields = ('step','view','trigger','applied','norm','status','paired','added')
    for entry in row['attempts']:
        notes = [{k:s[k] for k in fields if k in s} for s in entry['notes']]
        attempts.append(dict(start=entry['start'],stop=entry['stop'],fraction=entry['fraction'],
                        measured=entry['measured'],passed=entry['passed'],notes=notes))
    audit = dict(row['first_trigger'])
    if arm=='BV':
        del audit['N']
    result = dict(arm=arm,index=i,first=audit,attempts=attempts,relative_med=shift,
          terminal=row['terminal_kl'],baseline=row['baseline']['mean'],
          terminal_loss=row['terminal_task']['mean'],cones=row.get('cones',[]))
    for k in ('budget_backwards','backwards','forwards','seconds'):
        result[k] = row[k]
    return result


def export(root):
    root = Path(root)
    job,previous,panel = locked(root)
    end = read(root/'exit.json')
    stages = [read(root/(s+'.exit.json')) for s in 'ab']
    assert all(r['code']==0 for r in [*stages,end])
    assert job['prereg']==PREREG and end['elapsed']<7*3600
    assert read(root/'results.lock.json')==dict(results=digest(root/'result.private.json'),
                                                answers=digest(root/'answers.lock.json'))
    seal = read(root/'answers.lock.json')
    assert seal['questions']==digest(root/'evaluation.lock.json')
    entries,original = bind_questions(root,previous)
    res = read(root/'result.private.json')
    assert res['prereg']==PREREG
    anchors = read(previous/'anchor.lock.json')
    fits = []
    for i in range(5):
        # The frozen warm-start control took zero steps. Its norm supplies the BV reference.
        warm = read(previous/f'fit{i}.VR.json')
        assert warm['fingerprint']==anchors['states'][i]['fingerprint'] and not warm['steps']
        hist = read(previous/f'fit{i}.BV.json')
        rows = [reduce_trace(hist,i,'BV',warm['relative_med'])]
        for a in TRAINED:
            row = read(root/f'fit{i}.{a}.json')
            rows.append(reduce_trace(row,i,a,row['relative_med']))
        fits.append(rows)
    k = 0
    for i,group in enumerate(entries):
        for j,q in enumerate(group):
            f = root/f'e{i}-{j}.private.json'
            assert digest(f)==seal['files'][k] and digest(previous/f.name)==original[k]
            rec = read(f)
            src = read(previous/f.name)
            assert rec['seal']==seal['questions'] and res['events'][k]==rec['event']
            assert src['states']['med']==panel[i]['initial']
            assert src['states']['BV']==anchors['states'][i]['fingerprint']
            for a in METHODS[:3]:
                assert rec['raw'][a]['tokens']==src['raw'][a]['tokens']
                for key,value in src['event']['arms'][a].items():
                    if key!='group':
                        assert rec['event']['arms'][a][key]==value
            for a in TRAINED:
                assert rec['states'][a]==read(root/f'fit{i}.{a}.json')['fingerprint']
            evt = rec['event']
            assert (i,q['role'],q['number'])==(evt['index'],evt['role'],evt['number'])
            validate_raw(rec,q['row'])
            k += 1
    assert k==len(seal['files'])==len(original)==len(res['events'])==184
    runtime = res['runtime']
    runtime.update(stages=[{k:r[k] for k in ('elapsed','storage')} for r in stages],
                   elapsed=end['elapsed'],storage=end['storage'])
    lock = read(root/'fits.lock.json')
    runtime['peak'] = max(runtime['peak'],lock['peak'])
    result = dict(res,fit=fits,cpu=lock['cpu'])
    verify_schema(result)
    report(result)
    json.dumps(result,allow_nan=False)
    return result
