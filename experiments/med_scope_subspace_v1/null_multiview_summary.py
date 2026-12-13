"""Recompute all endpoints and image-paired decisions from the anonymous JSON."""
from collections import Counter
from functools import lru_cache
import json
from math import isfinite, isclose
from pathlib import Path
from random import Random
from statistics import mean, median
import sys

TRAINED = ('N0','N2','NV','BV','NV2','BV2')
ARMS = ('med','mdu',*TRAINED)
OLD_POS = ('native','fit','official','held')
OLD_NEG = ('style','hold')
POS = (*OLD_POS,'fresh')
NEG = (*OLD_NEG,'restyle','extra')
PAIRS = (('NV','N0'),('NV','BV'),('NV2','N2'),('NV2','NV'),('NV2','BV2'),
         ('N2','N0'),('BV2','BV'),('NV','mdu'),('N0','mdu'),('NV2','mdu'))
CAP = .001
TOL = 1e-9


@lru_cache(None)
def samples():
    rng = Random(20261213)
    return [tuple(rng.choices(range(5),k=5)) for _ in range(20000)]


@lru_cache(None)
def _interval(values):
    assert len(values)==5
    ordered = sorted(sum(values[k] for k in index)/5 for index in samples())
    def bound(p):
        x = (len(ordered)-1)*p
        i = int(x)
        return ordered[i]+(x-i)*(ordered[i+1]-ordered[i])
    return (mean(values),bound(.025),bound(.975))


def interval(values):
    return list(_interval(tuple(values)))


def validate_fit(row):
    method = row['arm']
    size = {'replay':7, 'N0':7, 'N2':9, 'NV':11, 'BV':11, 'NV2':13, 'BV2':13}[method]
    caps = row['caps']
    assert caps == [.001]*5+[.0005]*(size-5)
    current, attempt, first = [0.]*size, 0, 1
    for w in row['windows']:
        assert w['first'] == first and w['fraction'] == (.9,.5,.25)[attempt]
        assert 0 <= w['fallback'] <= w['trigger'] <= w['tried'] <= 10
        assert 0 <= w['triggered_applied'] <= w['applied'] <= w['tried']
        assert w['triggered_applied'] <= w['trigger']
        assert len(w['alpha']) == w['trigger'] and all(0 <= a <= 1 for a in w['alpha'])
        assert w.get('gap',0) <= 1e-10
        assert w.get('restored',0) <= w.get('proposed',0)+1e-10
        assert bool(w['measured'] is not None) == (w['tried']==10)
        if w['measured'] is not None:
            assert len(w['measured']) == len(w['proxy_error']) == size
            assert w['passed'] == all(v <= cap+TOL for v,cap in zip(w['measured'],caps,strict=True))
        else:
            assert not w['passed']
        if w['passed']:
            current = w['measured']
        if w['passed'] or attempt==2:
            attempt, first = 0, first+10
        else:
            attempt += 1
    assert first==161 and not attempt and row['terminal']==current
    assert row['backwards'] == 2*sum(w['tried'] for w in row['windows'])
    if method not in ('N0','N2'):
        audit = row['first_trigger']
        assert (audit is None) == (sum(w['trigger'] for w in row['windows'])==0)
        if audit:
            assert 1 <= audit['call'] <= row['backwards']//2
            assert audit['proxy_gap'] <= 1e-10 and 0<=audit['alpha']<=1
            assert all(len(audit[key]['kl'])==size for key in ('start','B','N'))


def validate(data):
    runs = data['runtime']
    assert runs['training']==0 and runs['history_flags']==266 and runs['history_kl']==50
    assert len(data['fit'])==5
    validate_fit(data['replay'])
    assert data['replay']['terminal'] == data['fit'][1][0]['terminal']
    for i, group in enumerate(data['fit']):
        assert tuple(row['arm'] for row in group) == TRAINED
        for row in group:
            validate_fit(row)
        assert len({r['before'] for r in group})==1
        assert group[2]['first_trigger']==group[3]['first_trigger']
        assert group[4]['first_trigger']==group[5]['first_trigger']
        subset = [e for e in data['events'] if e['index']==i]
        layout = dict(native=1,fit=4,official=3 if not i else 4,held=2,
                      style=2,hold=1,fresh=2,restyle=2,extra=2)
        assert Counter(e['role'] for e in subset)==layout
        for role,n in layout.items():
            assert sorted(e['number'] for e in subset if e['role']==role)==list(range(n))
        assert sorted(e['family'] for e in subset if e['role']=='held')==[
            'context_record_holdout','modal_record_holdout']
    assert len(data['events'])==99
    for event in data['events']:
        role, results = event['role'], event['arms']
        assert set(results)==set(ARMS)
        for r in results.values():
            assert type(r['cap']) is bool
            if role in POS:
                assert type(r['hit']) is bool and not (r['hit'] and r['cap'])
                continue
            assert type(r['same']) is bool and not (r['same'] and r['cap'])
            assert (r['hit'] is not None)==(role=='hold')
            assert isclose(r['kl']-results['med']['kl'],r['delta'],abs_tol=1e-12)
            assert r['new_change'] == (results['med']['same'] and not r['same'])
            assert r['damaged'] == (role=='hold' and (results['med']['hit'] or results['mdu']['hit'])
                                    and not r['hit'])
            assert r['passes'] == (r['delta']<=CAP and not r['new_change'] and
                                    not r['cap'] and not r['damaged'])


def training(row):
    windows = row['windows']
    keep = [w for w in windows if w['passed']]
    triggers = sum(w['trigger'] for w in windows)
    fallback = sum(w['fallback'] for w in windows)
    moved = sum(w['applied'] for w in keep)
    active = [a for w in keep for a in w['alpha']]
    sample = row['first_trigger']
    shadow = None
    if sample:
        s = sample['start']['loss']
        shadow = dict(call=sample['call'],alpha=sample['alpha'],gap=sample['proxy_gap'],
                      restored=sample['restored_norm']/sample['proposal_norm'],
                      improvement={k:s-sample[k]['loss'] for k in ('B','N')},
                      peak={k:max(sample[k]['kl'][5:]) for k in ('B','N')},
                      feasible={k:all(v<=cap+TOL for v,cap in zip(sample[k]['kl'],row['caps'],strict=True))
                                for k in ('B','N')})
    return dict(attempts=len(windows),kept=len(keep),first=sum(w['fraction']==.9 for w in keep),
                proposals=sum(w['tried'] for w in windows),moves=moved,triggers=triggers,
                actual_triggers=len(active),triggered_moves=sum(w['triggered_applied'] for w in keep),
                fallbacks=fallback,eligible=bool(moved and fallback/max(triggers,1)<=.05),
                alpha=median(active) if active else None,path=sum(w['length'] for w in keep),
                peak=max(row['terminal'][5:]),max_intermediate=max(
                    (max(w['measured'][5:]) for w in keep),default=0),
                before=row['before'],after=row['after'],reduction=row['before']-row['after'],
                seconds=row['seconds'],shadow=shadow)


def pos_change(events,a,b):
    gain = sum(e['arms'][a]['hit'] and not e['arms'][b]['hit'] for e in events)
    loss = sum(e['arms'][b]['hit'] and not e['arms'][a]['hit'] for e in events)
    return dict(gain=gain,loss=loss,n=len(events),rate=(gain-loss)/len(events))


def profile(events,arm):
    table = {r:[e for e in events if e['role']==r] for r in POS+NEG}
    out = {r:sum(e['arms'][arm]['hit'] for e in table[r]) for r in POS}
    out['caps'] = sum(e['arms'][arm]['cap'] for e in events)
    for label in ('modal','context'):
        out[label] = sum(e['arms'][arm]['hit'] for e in table['held'] if e['family'].startswith(label))
    old = pos_change(table['official']+table['held'],arm,'mdu')
    fresh = pos_change(table['fresh'],arm,'mdu')
    for role in NEG:
        rows = [e['arms'][arm] for e in table[role]]
        out[role] = dict(n=len(rows),good=sum(r['passes'] for r in rows),
                         same=sum(r['same'] for r in rows),changed=sum(r['new_change'] for r in rows),
                         damage=sum(r['damaged'] for r in rows), over=sum(r['delta']>CAP for r in rows),
                         peak=max(r['delta'] for r in rows),mean=mean(r['delta'] for r in rows),
                         all_good=all(r['passes'] for r in rows))
    reliable = out['native']==1 and out['fit']==4
    joint = reliable and not old['loss'] and all(out[r]['all_good'] for r in OLD_NEG)
    strict = joint and not fresh['loss'] and all(out[r]['all_good'] for r in ('restyle','extra'))
    out.update(joint=joint,strict=strict,repair=old['gain'],loss=old['loss'],
               protected_gain=bool(joint and old['gain']),fresh_repair=fresh['gain'],
               fresh_loss=fresh['loss'], strict_gain=bool(strict and (old['gain'] or fresh['gain'])))
    return out


def compare(events,a,b,profiles,work):
    positive = {r:pos_change([e for e in events if e['role']==r],a,b) for r in POS}
    negative = {}
    for r in NEG:
        pair = [(e['arms'][a],e['arms'][b]) for e in events if e['role']==r]
        negative[r] = dict(kl=mean(x['delta']-y['delta'] for x,y in pair),
                           gain=sum(x['passes'] and not y['passes'] for x,y in pair),
                           loss=sum(y['passes'] and not x['passes'] for x,y in pair),
                           new_over=sum(x['delta']>CAP>=y['delta'] for x,y in pair),
                           fixed_over=sum(y['delta']>CAP>=x['delta'] for x,y in pair),
                           lost_base=sum(y['same'] and not x['same'] for x,y in pair),
                           lost_gold=sum(y['hit'] and not x['hit'] for x,y in pair) if r=='hold' else 0,
                           new_cap=sum(x['cap'] and not y['cap'] for x,y in pair))
    def intact(roles):
        return not any(negative[r][k] for r in roles for k in
                       ('new_over','lost_base','lost_gold','new_cap','loss'))
    more = profiles[a]['joint'] and not profiles[b]['joint']
    less = profiles[b]['joint'] and not profiles[a]['joint']
    old_clean = not less and intact(OLD_NEG) and not any(positive[r]['loss'] for r in OLD_POS)
    new_clean = not positive['fresh']['loss'] and intact(('restyle','extra'))
    repair = sum(positive[r]['gain'] - positive[r]['loss'] for r in ('official','held')) > 0
    counts = work[a]['eligible'] and profiles[a]['joint'] and old_clean and (more or repair)
    return dict(positive=positive,negative=negative,more=more,less=less,gain=counts,
                old_clean=old_clean,new_clean=new_clean,
                strict=int(profiles[a]['strict'])-int(profiles[b]['strict']))

def aggregate(rows):
    gains = [i for i,v in enumerate(rows,1) if v['gain']]
    reverse = [i for i,v in enumerate(rows,1) if not v['old_clean']]
    fresh_bad = [i for i,v in enumerate(rows,1) if not v['new_clean']]
    def field(key,role,attr):
        return [v[key][role][attr] for v in rows]
    positive = {r:dict(gain=sum(field('positive',r,'gain')), loss=sum(field('positive',r,'loss')),
                       rate=interval(field('positive',r,'rate'))) for r in POS}
    negative = {r:dict({k:sum(field('negative',r,k)) for k in rows[0]['negative'][r] if k!='kl'},
                       kl=interval(field('negative',r,'kl'))) for r in NEG}
    return dict(gains=gains,reverse=reverse,new_reverse=fresh_bad,positive=positive,
                negative=negative,more=sum(z['more'] for z in rows),less=sum(z['less'] for z in rows),
                joint=interval([int(z['more'])-int(z['less']) for z in rows]),
                strict=interval([z['strict'] for z in rows]))


def report(data):
    validate(data)
    cases = []
    for i,group in enumerate(data['fit']):
        events = [e for e in data['events'] if e['index']==i]
        totals = {a:profile(events,a) for a in ARMS}
        work = {r['arm']:training(r) for r in group}
        pairs = {a+' vs '+b:compare(events,a,b,totals,work) for a,b in PAIRS}
        cases.append(dict(index=i+1,totals=totals,work=work,pairs=pairs))
    pairs = {name:aggregate([case['pairs'][name] for case in cases]) for name in cases[0]['pairs']}
    gate = {}
    for name,count in (('NV vs N0',2),('NV vs BV',1)):
        p = pairs[name]
        gate[name] = len(p['gains'])>=count and not p['reverse'] and not p['new_reverse']
    gate['training'] = all(c['work']['NV']['eligible'] for c in cases)
    totals = {}
    for a in ARMS:
        rows = [c['totals'][a] for c in cases]
        t = {k:sum(v[k] for v in rows) for k in rows[0] if k not in NEG}
        for r in NEG:
            t[r] = {k:sum(v[r][k] for v in rows) for k in rows[0][r] if k not in ('mean','peak')}
            t[r].update(mean=mean(v[r]['mean'] for v in rows),peak=max(v[r]['peak'] for v in rows))
        totals[a] = t
    train = {}
    for a in TRAINED:
        ww = [c['work'][a] for c in cases]
        t = {k:sum(v[k] for v in ww) for k in ('attempts','kept','first','proposals','moves',
             'triggers','actual_triggers','triggered_moves','fallbacks','eligible','seconds')}
        t.update(peak=max(v['peak'] for v in ww),max_intermediate=max(v['max_intermediate'] for v in ww),
                 improved=sum(v['reduction']>0 for v in ww))
        train[a] = t
    return dict(advance=all(gate.values()),gate=gate,totals=totals,training=train,cases=cases,pairs=pairs)


if __name__ == '__main__':
    print(json.dumps(report(json.loads(Path(sys.argv[1]).read_text())),indent=2,allow_nan=False))
