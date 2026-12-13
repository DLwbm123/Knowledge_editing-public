"""Recompute every image decision from anonymous row-level records (standard library)."""
from collections import Counter
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys

from .null_multiview_summary import interval

TRAINED = ('B','N','C','R','VB','VR')
METHODS = ('med','mdu','BV',*TRAINED)
POS = ('native','fit','official','held','fresh','probe','practice')
TEST = ('official','held','fresh','probe')
OLD_NEG = ('style','hold','restyle','extra')
NEW_NEG = ('new_same','new_cross')
NEG = OLD_NEG+NEW_NEG
FAMILIES = ('inquiry','locate','uncertainty','report')
PAIRS = (('R','B'),('R','C'),('R','N'),('R','BV'),('R','med'),('R','mdu'),
         ('B','BV'),('B','med'),('C','B'),('N','B'),('VR','VB'),('VR','BV'),('VB','BV'))
CAPS = [.001]*5+[.0005]*6


def objective(paths):
    assert len(paths)==6
    return [sum(p['prefix']==p['size'] for p in paths),
            sum(p['prefix'] for p in paths),-sum(p['hinge'] for p in paths)/6.]


def safe(kl):
    return all(v<=c+1.e-9 for v,c in zip(kl,CAPS,strict=True))


def check_training(t):
    current = objective(t['initial_paths'])
    kl = t['initial_kl']
    assert safe(kl) and len(t['steps'])<=24
    tr = [j for j,row in enumerate(t['steps']) if row['geometry']['alpha']<1.]
    first = t['first']
    assert (first is None)==(not tr)
    if first is not None:
        assert first['index']==tr[0] and set(first['candidates'])==set(TRAINED[:4])
        for v in first['candidates'].values():
            assert v['safe']==safe(v['kl'])
    for j,row in enumerate(t['steps']):
        assert row['start']==current and len(row['selected'])==6
        g = row['geometry']
        assert 0<=g['alpha']<=1 and 0<=g['length']<=g['radius']+1.e-12
        assert g['gap']<=1.e-10 and g['error']['R']<=min(g['error']['C'],g['error']['B'])+1.e-8
        trials = row['attempts']
        assert 1<=len(trials)<=13
        for k,candidate in enumerate(trials):
            assert candidate['fraction']==2.**(-k)
            end = k+1==len(trials)
            label = candidate['status']
            if label=='zero':
                assert end and not candidate['stored']
                continue
            assert candidate['safe']==safe(candidate['kl']) and candidate['stored']>0
            if label=='accepted':
                assert end and candidate['safe'] and candidate['objective']>current
                current,kl = candidate['objective'],candidate['kl']
            elif label=='path':
                assert candidate['safe'] and candidate['objective']<=current
            else:
                assert label=='risk' and not candidate['safe']
        if trials[-1]['status']!='accepted':
            assert j+1==len(t['steps']) and t['stop']=='no_step'
            assert trials[-1]['status']=='zero' or len(trials)==13
    assert current==objective(t['final_paths']) and kl==t['terminal']
    if t['stop']=='limit':
        assert len(t['steps'])==24
    if t['stop']=='satisfied':
        assert min(p['minimum'] for p in t['final_paths'])>=1.


def validate(data):
    assert data['prereg']=='7834ee15a63f1fa6ab947d074b4a2bca4d92d0f6'
    assert len(data['fit'])==len(data['replay'])==5 and len(data['events'])==184
    assert data['runtime']['historical']==99
    for i,records in enumerate(data['fit']):
        assert [r['arm'] for r in records]==list(TRAINED)
        for row in records:
            assert row['index']==i
            check_training(row)
        for subset in (records[:4],records[4:]):
            for key in ('initial_kl','initial_paths','first'):
                assert all(r[key]==subset[0][key] for r in subset)
        group = [e for e in data['events'] if e['index']==i]
        counts = dict(native=1,fit=4,official=4 if i else 3,held=2,fresh=2,
                      probe=8,practice=6,style=2,hold=1,restyle=2,extra=2,new_same=2,new_cross=1)
        assert Counter(e['role'] for e in group)==counts
        for r,n in counts.items():
            assert sorted(e['number'] for e in group if e['role']==r)==list(range(n))
        for event in group:
            role,arms = event['role'],event['arms']
            assert set(arms)==set(METHODS)
            if role=='probe':
                assert event['family']==FAMILIES[event['number']//2]
            if role=='practice':
                for rec in records:
                    j = event['number']
                    init = 'BV' if rec['arm'].startswith('V') else 'med'
                    assert rec['initial_paths'][j]==arms[init]['path']
                    assert rec['final_paths'][j]==arms[rec['arm']]['path']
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


def work(t):
    rows = t['steps']
    flags = Counter(c['status'] for r in rows for c in r['attempts'])
    used = [r for r in rows if r['attempts'][-1]['status']=='accepted']
    moves = [r for r in used if r['geometry']['alpha']<1.]
    return dict(steps=len(rows),accepted=len(used),triggered=len(moves),attempts=sum(flags.values()),
                risk=flags['risk'],path=flags['path'],zero=flags['zero'],
                floor=sum(c['geometry']['alpha']==0 for c in moves),
                length=sum(c['attempts'][-1]['stored'] for c in used),
                peak=max(t['terminal'][5:]),relative=t['relative_start'],seconds=t['seconds'],
                proposals=sum(c['geometry']['alpha']<1. for c in rows))


def profile(events,a):
    def by_role(role):
        return [e['arms'][a] for e in events if e['role']==role]
    base = {r:sum(x['hit'] for x in by_role(r)) for r in POS}
    for fam in FAMILIES:
        base[fam] = sum(e['arms'][a]['hit'] for e in events if e['family']==fam)
    for kind in ('modal','context'):
        base[kind] = sum(e['arms'][a]['hit'] for e in events if e['role']=='held'
                         and e['family'].startswith(kind))
    for r in NEG:
        rows = by_role(r)
        base[r] = dict(n=len(rows),good=sum(x['passes'] for x in rows),
                       over=sum(x['delta']>.001 for x in rows),peak=max(x['delta'] for x in rows),
                       mean=mean(x['delta'] for x in rows),same=sum(x['same'] for x in rows),
                       change=sum(x['new_change'] for x in rows))
    base['old'] = sum(base[k]['good'] for k in OLD_NEG)
    base['new'] = sum(base[k]['good'] for k in NEW_NEG)
    base['local'] = base['old']+base['new']==10
    base['reliable'] = base['native']==1 and base['fit']==4
    base['caps'] = sum(e['arms'][a]['cap'] for e in events)
    base['probe_caps'] = sum(x['cap'] for x in by_role('probe'))
    base['probe_exact_path'] = sum(x['matches'] for x in by_role('probe'))
    base['probe_alignment'] = sum(x['path']['prefix']==x['generated_prefix'] for x in by_role('probe'))
    base['probe_path'] = sum(x['path']['prefix']==x['path']['size'] for x in by_role('probe'))
    base['med_wrong'] = sum(e['arms'][a]['hit'] for e in events if
                             e['role']=='probe' and not e['arms']['med']['hit'])
    base['legacy_loss'] = sum(e['arms']['mdu']['hit'] and not e['arms'][a]['hit']
                              for e in events if e['role'] in TEST)
    base['joint'] = base['local'] and base['reliable'] and not base['legacy_loss']
    return base


def compare(events,a,b,profiles):
    def pairs(which):
        return [(e['arms'][a],e['arms'][b]) for e in events if which(e)]
    def counts(records):
        return dict(n=len(records),gain=sum(x['hit'] and not y['hit'] for x,y in records),
                    loss=sum(y['hit'] and not x['hit'] for x,y in records),
                    both_fail=sum(not y['hit'] and not x['hit'] for x,y in records),
                    delta=mean(x['hit']-y['hit'] for x,y in records),
                    changed=sum(x['group']!=y['group'] for x,y in records))
    positive = {r:counts(pairs(lambda e:e['role']==r)) for r in POS}
    for k in FAMILIES:
        positive[k] = counts(pairs(lambda e:e['family']==k))
    negative = {}
    for r in NEG:
        relevant = [e['arms'] for e in events if e['role']==r]
        p = [(row[a],row[b]) for row in relevant]
        negative[r] = dict(gain=sum(x['passes'] and not y['passes'] for x,y in p),
                    loss=sum(y['passes'] and not x['passes'] for x,y in p),
                    new_over=sum(x['delta']>.001>=y['delta'] for x,y in p),
                    fixed=sum(y['delta']>.001>=x['delta'] for x,y in p),
                    lost_base=sum(y['same'] and not x['same'] for x,y in p),
                    lost_gold=sum(bool(y['hit']) and not x['hit'] for x,y in p),
                    lost_med=sum(z[a]['group']!=z[b]['group']==z['med']['group'] for z in relevant),
                    new_cap=sum(x['cap'] and not y['cap'] for x,y in p),
                    changed=sum(x['group']!=y['group'] for x,y in p),
                    delta=mean(x['delta']-y['delta'] for x,y in p))
    loss = any(positive[r]['loss'] for r in TEST)
    harm = any(negative[r][k] for r in NEG for k in
               ('new_over','lost_base','lost_gold','lost_med','new_cap','loss'))
    gain = positive['probe']['gain']>0 and profiles[a]['joint']
    return dict(positive=positive,negative=negative,loss=loss,harm=harm,
                gain=gain,failed=profiles[b]['probe']<8,
                joint=int(profiles[a]['joint'])-int(profiles[b]['joint']),
                local=int(profiles[a]['local'])-int(profiles[b]['local']))


def aggregate(rows):
    def reduce(records):
        return {k:interval([t[k] for t in records]) if k=='delta' else sum(t[k] for t in records)
                for k in records[0]}
    out = {k:[j+1 for j,v in enumerate(rows) if v[k]] for k in ('gain','failed','loss','harm')}
    for k in ('joint','local'):
        out[k] = interval([v[k] for v in rows])
    for k in ('positive','negative'):
        out[k] = {role:reduce([v[k][role] for v in rows]) for role in rows[0][k]}
    return out


def report(data):
    validate(data)
    cases = []
    for i,group in enumerate(data['fit']):
        events = [e for e in data['events'] if e['index']==i]
        profiles = {a:profile(events,a) for a in METHODS}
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
    reliable = totals['R']['reliable']==5
    def clears(p,n):
        return reliable and len(p['gain'])>=n and not p['loss'] and not p['harm']
    main = pairs['R vs B']
    gate = dict(support=len(main['failed'])>=2,primary=clears(main,2),
                direction=clears(pairs['R vs C'],1))
    return dict(gate=gate,attribution=all(gate.values()),cases=cases,totals=totals,pairs=pairs)


if __name__=='__main__':
    print(json.dumps(report(json.loads(Path(sys.argv[1]).read_text())),indent=2,allow_nan=False))
