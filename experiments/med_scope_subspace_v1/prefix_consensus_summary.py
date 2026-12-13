"""Recompute screening, validity and decisions using only an anonymous ledger."""
from collections import Counter
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys

from .prefix_direction_summary import aggregate, objective, safe, work

TRAINED = ('B','A','N','T')
METHODS = ('med','mdu',*TRAINED)
POS = ('native','fit','official','held','fresh','past','probe','practice')
TEST = ('official','held','fresh','past','probe')
OLD_NEG = ('style','hold','restyle','extra','new_same','new_cross')
NEW_NEG = ('outer_same','outer_cross')
NEG = OLD_NEG+NEW_NEG
FAMILIES = ('limited','form','dialogue','doubt')
PAIRS = (('T','B'),('T','N'),('A','B'),('T','A'),('N','B'),('T','med'),('T','mdu'),
         ('B','med'),('B','mdu'),('N','med'),('A','med'))


def review(data):
    assert data['prereg']=='cacf2f654685e97d2ed9965ee6d6f13030e8d2bd'
    assert len(data['screen'])==5
    points = []
    for group in data['screen']:
        rows = group['records']
        assert len(rows)==18
        wrong = []
        hits = []
        for j,row in enumerate(rows):
            p = row['path']
            metric = row['metric']
            assert 0<=p['prefix']<=p['size'] and 0<=p['chosen']<p['size']
            assert 0<=metric['generated_prefix']<=p['size']
            assert (p['prefix']<p['size'])==(p['minimum']<=0.)
            assert not (metric['hit'] and metric['cap'])
            if metric['hit']:
                hits.append(j)
            elif p['prefix']<p['size']:
                wrong.append(j)
        hits.sort(key=lambda k:(rows[k]['path']['minimum'],k))
        selected = (wrong[:4]+hits+wrong[4:])[:6]
        assert group['wrong']==wrong and group['selected']==selected
        points.append(dict(wrong=len(wrong),fresh=sum(k<12 for k in wrong),
             chosen=sum(k in wrong for k in selected),n=len(selected),hit=len(hits),
             capped=sum(v['metric']['cap'] for v in rows),
             nonpositive=sum(v['path']['minimum']<=0 for v in rows),
             aligned=sum(v['metric']['generated_prefix']==v['path']['prefix'] for v in rows)))
    eligible = all(p['n']==6 for p in points) and sum(p['wrong']>=2 for p in points)>=2
    assert eligible==data['support']
    return points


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
    assert (t['entry'] is None)==(not t['steps'])
    if t['entry']:
        assert t['entry']['index']==0 and set(t['entry']['candidates'])==set(TRAINED)
        for v in t['entry']['candidates'].values():
            assert v['safe']==safe(v['kl'])
    for j,row in enumerate(t['steps']):
        assert row['start']==current and len(row['selected'])==6
        g = row['geometry']
        assert 0<=g['alpha']<=1 and g['length']>=0 and g['radius']>=0
        assert g['gap']<=1.e-8 and g['length_gap']<=1.e-10 and g['proxy_gap']<=1.e-10
        assert g['active']==len(g['weights'])==sum(v<1. for v in row['selected'])
        assert min(g['weights'])>=0 and abs(sum(g['weights'])-1.)<=1.e-10
        assert g['new_min']>=g['old_min']-1.e-8
        for x,y in (('B','A'),('N','T')):
            assert abs(g['sizes'][x]-g['sizes'][y])<=1.e-10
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
    assert len(data['fit'])==5 and len(data['events'])==244
    assert data['runtime']['historical']==154
    for i,records in enumerate(data['fit']):
        assert [r['arm'] for r in records]==list(TRAINED)
        for row in records:
            assert row['index']==i
            check_training(row)
        for key in ('initial_kl','initial_paths','entry'):
            assert all(r[key]==records[0][key] for r in records)
        candidates = data['screen'][i]
        expected = [candidates['records'][j]['path'] for j in candidates['selected']]
        assert records[0]['initial_paths']==expected
        assert records[0]['first']==records[2]['first']
        assert records[1]['first']==records[3]['first']
        group = [e for e in data['events'] if e['index']==i]
        counts = dict(native=1,fit=4,official=4 if i else 3,held=2,fresh=2,
                      past=8,probe=8,practice=6,style=2,hold=1,restyle=2,extra=2,new_same=2,
                      new_cross=1,outer_same=2,outer_cross=2)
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
                    init = 'med'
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
    base['local'] = base['old']+base['new']==14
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


def report(data):
    screening = review(data)
    if not data['support']:
        assert not data.get('events') and not data.get('fit')
        return dict(screen=screening,gate=dict(training_support=False,primary=None))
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
    def clears(key,n,retained=False):
        arm = key.split()[0]
        pair = pairs[key]
        gains = pair['gain']
        if retained:
            gains = [i for i in gains if i in extra]
        return (totals[arm]['reliable']==5 and len(gains)>=n and
                not pair['loss'] and not pair['harm'])
    extra = []
    for i,records in enumerate(data['fit']):
        if any(s['geometry']['alpha']<1. and s['geometry']['length']>0.
               and s['attempts'][-1]['status']=='accepted' for s in records[3]['steps']):
            extra.append(i+1)
    gate = dict(training_support=True,support=len(pairs['T vs B']['failed'])>=2,
                primary=clears('T vs B',2),direction=clears('T vs N',1),
                equal_length=clears('A vs B',1),length=clears('T vs A',1,True))
    return dict(screen=screening,gate=gate,extra=extra,cases=cases,totals=totals,pairs=pairs)


if __name__=='__main__':
    print(json.dumps(report(json.loads(Path(sys.argv[1]).read_text())),indent=2,allow_nan=False))
