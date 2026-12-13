"""Reconstruct the arm decisions, actual FP32 writes and image pairs from numbers."""
from collections import Counter
import json
from math import isclose
from pathlib import Path
from statistics import mean, median
import sys

from .prefix_direction_summary import (POS, TEST, OLD_NEG, NEW_NEG, NEG, FAMILIES, profile,
                                       compare, aggregate, safe)

TRAINED = ('M','U')
METHODS = ('med','mdu','BV',*TRAINED)
PAIRS = (('U','BV'),('U','M'),('M','BV'),('U','med'),('U','mdu'),('BV','med'),('BV','mdu'))


def accepted(record):
    """Audit every window, including retries and rejected windows."""
    t = record['attempts']
    steps = []
    pos = 0
    last = [0.]*11
    for start in range(1,161,10):
        for scale in (.9,.5,.25):
            row = t[pos]
            pos += 1
            assert row['start']==start and row['stop']==start+9 and row['fraction']==scale
            notes = row['notes']
            assert [z['step'] for z in notes]==list(range(start,start+len(notes)))
            assert 0<len(notes)<=10
            assert (len(notes)==10)==(row['measured'] is not None)
            assert row['passed']==(len(notes)==10 and safe(row['measured']))
            for z in notes:
                assert z['view']==(5 if z['step']%5==0 else 1+(z['step']-1)%4)
                if not z['trigger']:
                    continue
                item = z['paired']
                assert 0<=item['alpha']<=1. and 0<=item['proxy_gap']<=1.e-10
                if record['arm'] in TRAINED:
                    assert 0<=item['ratio']<=1.+1.e-8 and 0<=item['columns']<=6
                    assert max(item['orth'],item['polar'])<=1.e-8
                    assert abs(item['ratio']*item['radius']-item['length'])<=1.e-10
                    assert z['status'] in (record['arm'],'fallback_B','rejected_fp32')
                    actual = item['stored_'+record['arm']] if z['status']==record['arm'] else 0.
                    assert z['added']==actual
            if row['passed']:
                steps.extend(notes)
                last = row['measured']
                break
    assert pos==len(t) and safe(record['terminal']) and record['terminal']==last
    all_steps = [s for a in t for s in a['notes']]
    assert record['backwards']==len(all_steps)*2
    call = record['first']['call']
    assert next(i+1 for i,s in enumerate(all_steps) if s['trigger'])==call
    return steps


def work(record):
    rows = accepted(record)
    triggered = [r for r in rows if r['trigger']]
    extra = [r['paired'] for r in triggered if r.get('added',0.)>0]
    stats = dict(steps=len(rows),accepted=sum(t['applied'] for t in rows),
             triggered=len(triggered),attempts=len(record['attempts']),
             rollbacks=sum(not t['passed'] for t in record['attempts']),
             extra=len(extra),different=sum(t['stored_difference']>0 for t in extra),
             fallback=sum(t['status'] in ('fallback_B','rejected_fp32') for t in triggered),
             all_triggers=sum(t['trigger'] for a in record['attempts'] for t in a['notes']),
             relative=record['relative_med'],seconds=record['seconds'],
             peak=max(record['terminal'][5:]),loss=record['terminal_loss'])
    stats['median_ratio'] = median(t['ratio'] for t in extra) if extra else None
    stats['median_cosine'] = median(t['cosine'] for t in extra) if extra else None
    return stats


def validate(data):
    assert data['prereg']=='2335506da97b9c47aa4094b3345c680fd92aea84'
    assert len(data['fit'])==5 and len(data['events'])==184
    assert data['runtime']['historical']==184
    for i,records in enumerate(data['fit']):
        assert [r['arm'] for r in records]==['BV',*TRAINED]
        b,m,u=records
        assert m['first']==u['first']
        for k in ('start','B','call','alpha','rank'):
            assert b['first'][k]==u['first'][k]
        assert b['baseline']==m['baseline']==u['baseline']
        for r in records:
            assert r['index']==i and r['baseline']>=0 and r['terminal_loss']>=0
            accepted(r)
        group = [e for e in data['events'] if e['index']==i]
        counts = dict(native=1,fit=4,official=4 if i else 3,held=2,fresh=2,probe=8,
                      practice=6,style=2,hold=1,restyle=2,extra=2,new_same=2,new_cross=1)
        assert Counter(e['role'] for e in group)==counts
        for r,n in counts.items():
            assert sorted(e['number'] for e in group if e['role']==r)==list(range(n))
        for event in group:
            role,arms = event['role'],event['arms']
            assert set(arms)==set(METHODS)
            if role=='probe':
                assert event['family']==FAMILIES[event['number']//2]
            for a,x in arms.items():
                assert isinstance(x['group'],int) and 0<=x['group']<len(METHODS)
                assert type(x['cap']) is bool
                if role in POS:
                    assert type(x['hit']) is bool and not (x['hit'] and x['cap'])
                    p = x['path']
                    assert 0<=p['prefix']<=p['size'] and 0<=p['chosen']<p['size']
                    assert 0<=x['generated_prefix']<=p['size']
                    assert (p['prefix']==p['size'])==(p['minimum']>0)
                    continue
                assert isclose(x['kl']-arms['med']['kl'],x['delta'],abs_tol=1.e-12)
                assert type(x['same']) is bool and not (x['same'] and x['cap'])
                assert x['new_change']==(arms['med']['same'] and not x['same'])
                assert x['damaged']==(role=='hold' and (arms['med']['hit'] or arms['mdu']['hit'])
                                       and not x['hit'])
                assert x['passes']==(x['delta']<=.001 and not x['new_change'] and
                                     not x['cap'] and not x['damaged'])


def report(data):
    validate(data)
    cases = []
    for i,group in enumerate(data['fit']):
        events = [e for e in data['events'] if e['index']==i]
        profiles = {a:profile(events,a) for a in METHODS}
        for a in METHODS:
            sub = [e for e in events if e['role']=='practice']
            profiles[a]['hard'] = sum(e['arms'][a]['hit'] for e in sub if e['number']==0)
            profiles[a]['dev'] = sum(e['arms'][a]['hit'] for e in sub if e['number']>0)
        pairs = {f'{a} vs {b}':compare(events,a,b,profiles) for a,b in PAIRS}
        cases.append(dict(index=i+1,totals=profiles,pairs=pairs,
                          work={row['arm']:work(row) for row in group}))
    totals = {}
    for a in METHODS:
        v = [c['totals'][a] for c in cases]
        out = {k:sum(r[k] for r in v) for k in v[0] if k not in NEG}
        for k in NEG:
            out[k] = {f:sum(r[k][f] for r in v) for f in v[0][k] if f not in ('mean','peak')}
            out[k].update(mean=mean(r[k]['mean'] for r in v),peak=max(r[k]['peak'] for r in v))
        totals[a] = out
    pairs = {k:aggregate([c['pairs'][k] for c in cases]) for k in cases[0]['pairs']}
    def qualifies(other,count,which):
        record = pairs['U vs '+other]
        active = [i for i in record['gain'] if cases[i-1]['work']['U'][which]>0]
        record['qualified'] = active
        return (len(active)>=count and not record['loss'] and not record['harm']
                and totals['U']['reliable']==5)
    gate = dict(support=len(pairs['U vs BV']['failed'])>=2,primary=qualifies('BV',2,'extra'),
                direction=qualifies('M',1,'different'))
    return dict(gate=gate,attribution=all(gate.values()),totals=totals,cases=cases,pairs=pairs)


if __name__=='__main__':
    print(json.dumps(report(json.loads(Path(sys.argv[1]).read_text())),indent=2,allow_nan=False))
