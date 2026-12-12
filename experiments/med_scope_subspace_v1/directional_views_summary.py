"""Public numeric report for matched directional projection. Python 3.10+."""
from collections import Counter
from functools import lru_cache
from math import isfinite, isclose
from pathlib import Path
from random import Random
from statistics import mean,median
import json
import sys

HISTORY = ('med','mdu','N0','D0')
METHODS = ('S','S+','V','V+')
ARMS = HISTORY+METHODS
MAIN = ('official','held')
POS = ('native','fit',*MAIN)
NEG = ('hold','style')
PAIRS = (('V+','V'),('V+','S+'),('S+','S'),('V','S'),('V+','S'),
         ('V+','D0'),('V+','N0'),('V+','mdu'),('D0','mdu'),('N0','mdu'))
CAP = .001
TOL = 1e-9


@lru_cache(None)
def bootstrap():
    rng = Random(20261212)
    return [tuple(rng.choices(range(5),k=5)) for _ in range(20000)]


def interval(xs):
    assert len(xs)==5
    vals = sorted(sum(xs[k] for k in chosen)/5 for chosen in bootstrap())
    def bound(p):
        q = (len(vals)-1)*p
        i = int(q)
        return vals[i]+(q-i)*(vals[i+1]-vals[i])
    return [mean(xs),bound(.025),bound(.975)]


def validate_fit(record):
    arm = record['arm']
    n = 7 if arm.startswith('S') else 11
    assert record['caps']==[.001]*5+[.0005]*(n-5)
    assert record['backwards']==320
    assert len(record['windows'])==16
    last = [0.]*n
    step = 0
    for j,w in enumerate(record['windows']):
        assert w['optimizer_start']==step and w['optimizer_end']==step+10
        step += 10*int(w['moved'])
        if j==0:
            assert w['raw_norm']>1e-12
        assert w['first']==10*j+1 and len(w['end'])==len(w['start'])==len(w['labels'])==n
        assert all(abs(x-y)<1e-9 for x,y in zip(w['start'],last,strict=True))
        assert all(v<=c+TOL for v,c in zip(w['end'],record['caps'],strict=True))
        assert 1<=len(w['tries'])<=11 and w['calibration_error']<=1.e-10
        assert w['moved']==w['tries'][-1]['passed']
        assert not any(a['passed'] for a in w['tries'][:-1])
        assert w['end']==(w['tries'][-1]['measured'] if w['moved'] else w['start'])
        for lab,raw,pred in zip(w['labels'],w['raw'],w['estimated'],strict=True):
            assert lab in (0,1,2) and isfinite(raw) and isfinite(pred)
            assert bool(lab)==(arm.endswith('+') and raw-pred>TOL)
        for i,a in enumerate(w['tries']):
            assert a['fraction']==(.9,.5,.25)[min(i,2)] and a['halved']==max(i-2,0)
            if a['measured'] is not None:
                assert a['gap']<=TOL and a['norm']>0
                assert a['passed']==all(y<=b+TOL for y,b in zip(a['measured'],record['caps'],strict=True))
            else:
                assert not a['passed']
        last = w['end']


def validate(data):
    assert len(data['fit'])==len(data['cache'])==5 and data['runtime']['training']==0
    assert Counter(e['role'] for e in data['events'])==dict(
        native=5,fit=20,official=19,held=10,hold=5,style=10)
    assert len({(e['index'],e['role'],e['number']) for e in data['events']})==69
    for i,items in enumerate(data['fit']):
        assert [a['arm'] for a in items]==list(METHODS)
        assert len({a['before'] for a in items})==1
        for rec in items:
            assert rec['index']==i
            validate_fit(rec)
        w = [a['windows'][0] for a in items]
        assert len({v['raw_norm'] for v in w})==1
        for key in ('raw','estimated'):
            assert w[0][key]==w[1][key] and w[2][key]==w[3][key]
            # Seven and eleven-row BLAS reductions can have different summation orders.
            if key=='estimated':
                assert all(isclose(a,b,rel_tol=1e-13,abs_tol=1e-15)
                           for a,b in zip(w[0][key],w[2][key][:7],strict=True))
            else:
                assert w[0][key]==w[2][key][:7]
        events = [e for e in data['events'] if e['index']==i]
        assert sorted(e['family'] for e in events if e['role']=='held')==[
            'context_record_holdout','modal_record_holdout']
        assert len([e for e in events if e['role']=='style'])==2
        assert len([e for e in events if e['role']=='hold'])==1
    for e in data['events']:
        obs = e['arms']
        assert set(obs)==set(ARMS)
        for r in obs.values():
            assert isinstance(r['cap'],bool)
            if e['role'] in POS:
                assert isinstance(r['hit'],bool) and not (r['hit'] and r['cap'])
                continue
            assert (r['hit'] is None)==(e['role']=='style')
            assert isclose(r['kl']-obs['med']['kl'],r['delta'],abs_tol=1e-12)
            assert r['new_change']==(obs['med']['same'] and not r['same'])
            assert r['damaged']==(e['role']=='hold' and (obs['med']['hit'] or obs['mdu']['hit'])
                                   and not r['hit'])
            assert r['passes']==(r['delta']<=CAP and not r['new_change'] and
                                 not r['cap'] and not r['damaged'])


def training(record):
    windows = record['windows']
    all_tries = [t for w in windows for t in w['tries']]
    solved = [t for t in all_tries if not t['halved']]
    triggers = [t for t in solved if t['status']!='feasible_adam' or t['fallback']]
    fallback = sum(t['fallback'] for t in triggers)
    active = sum(w['moved'] for w in windows)
    # At a zero trigger count there is no solver fallback.
    rate = fallback/max(1,len(triggers))
    first = [w['tries'][0] for w in windows]
    shortfall = [max(x-y for x,y in zip(t['measured'],t['predicted'],strict=True))
                 for t in first if t['measured'] is not None]
    correction = Counter(v for w in windows for v in w['labels'])
    return dict(steps=160,moved=active,passes_first=sum(v['passed'] for v in first),
                shrink=sum(w['moved'] and w['tries'][-1]['halved']>0 for w in windows),
                checks=len(all_tries),solves=len(solved),triggers=len(triggers),fallback=fallback,
                fallback_rate=rate,eligible=bool(active and rate<=.05),corrections=correction[1]+correction[2],
                residual_gradient=correction[1],metric_only=correction[2],raw_count=sum(correction.values()),
                max_fit_error=max(w['calibration_error'] for w in windows),
                worst=max(max(w['end']) for w in windows),
                worst_ind=max(max(w['end'][5:]) for w in windows),
                median_first_under=max(0.,median(shortfall)) if shortfall else None,
                first_measured=len(shortfall),seconds=record['seconds'],before=record['before'],
                after=record['after'],decrease=record['before']-record['after'])


def profile(events,arm):
    answers = [(e['role'],e['arms'][arm]) for e in events]
    result = {k:sum(r['hit'] for role,r in answers if role==k) for k in POS}
    for k in ('modal','context'):
        result[k] = sum(e['arms'][arm]['hit'] for e in events
                        if e['role']=='held' and e['family'].startswith(k))
    result['caps'] = sum(r['cap'] for _,r in answers)
    for k in NEG:
        selected = [r for role,r in answers if role==k]
        result[k] = dict(n=len(selected),good=sum(v['passes'] for v in selected),
                         same=sum(v['same'] for v in selected),changed=sum(v['new_change'] for v in selected),
                         damage=sum(v['damaged'] for v in selected),over=sum(v['delta']>CAP for v in selected),
                         max=max(v['delta'] for v in selected),mean=mean(v['delta'] for v in selected),
                         all_good=all(v['passes'] for v in selected))
    result['local'] = all(result[k]['all_good'] for k in NEG)
    result['reliability'] = result['native']==1 and result['fit']==4
    pos = [e['arms'] for e in events if e['role'] in MAIN]
    repair = sum(row[arm]['hit'] and not row['mdu']['hit'] for row in pos)
    loss = sum(not row[arm]['hit'] and row['mdu']['hit'] for row in pos)
    result.update(repair=repair,loss=loss,joint=bool(result['local'] and result['reliability'] and not loss))
    result['protected_gain'] = bool(result['joint'] and repair)
    return result


def change(events,a,b):
    gain = loss = 0
    for e in events:
        left,right = e['arms'][a],e['arms'][b]
        gain += left['hit'] and not right['hit']
        loss += not left['hit'] and right['hit']
    return dict(gain=gain,loss=loss,n=len(events),rate=(gain-loss)/len(events))


def compare(events,profile_a,profile_b,a,b,eligible):
    positive = {k:change([e for e in events if e['role']==k],a,b) for k in POS}
    negative = {}
    for k in NEG:
        selected = [(e['arms'][a],e['arms'][b]) for e in events if e['role']==k]
        negative[k] = dict(
            new_over=sum(x['delta']>CAP>=y['delta'] for x,y in selected),
            fixed_over=sum(y['delta']>CAP>=x['delta'] for x,y in selected),
            lost_base=sum(y['same'] and not x['same'] for x,y in selected),
            lost_gold=sum(y['hit'] and not x['hit'] for x,y in selected) if k=='hold' else 0,
            new_cap=sum(x['cap'] and not y['cap'] for x,y in selected),
            gain=sum(x['passes'] and not y['passes'] for x,y in selected),
            loss=sum(y['passes'] and not x['passes'] for x,y in selected),
            kl=mean(x['delta']-y['delta'] for x,y in selected))
    more = profile_a['joint'] and not profile_b['joint']
    less = profile_b['joint'] and not profile_a['joint']
    repaired = sum(positive[k]['gain']-positive[k]['loss'] for k in MAIN)>0
    clean = not (less or any(z['loss'] for z in positive.values()) or any(
        z['new_over'] or z['lost_base'] or z['lost_gold'] or z['new_cap'] or z['loss']
        for z in negative.values()))
    counts = eligible and profile_a['joint'] and (more or repaired) and clean
    return dict(positive=positive,negative=negative,more=more,less=less,clean=clean,eligible=eligible,
                gain=counts,joint_rate=int(more)-int(less))


def paired_report(cases,a,b):
    paired = [case['pairs'][a+' vs '+b] for case in cases]
    gains = [i+1 for i,r in enumerate(paired) if r['gain']]
    bad = [i+1 for i,r in enumerate(paired) if not r['clean']]
    def total(which,kind,field):
        return sum(v[which][kind][field] for v in paired)
    positive = {k:dict(gain=total('positive',k,'gain'),loss=total('positive',k,'loss'),
                       rate=interval([v['positive'][k]['rate'] for v in paired])) for k in POS}
    negative = {k:dict({q:total('negative',k,q) for q in
                  ('new_over','fixed_over','lost_base','lost_gold','new_cap','gain','loss')},
                  kl=interval([v['negative'][k]['kl'] for v in paired])) for k in NEG}
    return dict(gains=gains,reversals=bad,clean=not bad,passed=not bad and len(gains)>=2,
                more=sum(r['more'] for r in paired),less=sum(r['less'] for r in paired),
                joint=interval([v['joint_rate'] for v in paired]),positive=positive,negative=negative)


def report(data):
    validate(data)
    cases = []
    for i,records in enumerate(data['fit']):
        events = [e for e in data['events'] if e['index']==i]
        totals = {arm:profile(events,arm) for arm in ARMS}
        work = {r['arm']:training(r) for r in records}
        pairs = {a+' vs '+b:compare(events,totals[a],totals[b],a,b,
                  work[a]['eligible'] if a in work else False) for a,b in PAIRS}
        cases.append(dict(index=i+1,totals=totals,work=work,pairs=pairs))
    pairs = {a+' vs '+b:paired_report(cases,a,b) for a,b in PAIRS}
    advance = all(pairs['V+ vs '+a]['passed'] for a in ('V','S+','D0')) and pairs['V+ vs N0']['clean']
    totals = {}
    for arm in ARMS:
        t = [v['totals'][arm] for v in cases]
        group = {k:sum(v[k] for v in t) for k in
                 POS+('modal','context','caps','local','reliability','joint','repair','loss','protected_gain')}
        for k in NEG:
            group[k] = {q:sum(v[k][q] for v in t) for q in
                        ('n','good','same','changed','damage','over','all_good')}
            group[k].update(peak=max(v[k]['max'] for v in t),average=mean(v[k]['mean'] for v in t))
        totals[arm] = group
    return dict(advance=advance,pairs=pairs,totals=totals,cases=cases,training=training_diagnostics(data))


def training_diagnostics(data):
    """Secondary counts to separate feasible proposals, numerical fallbacks and real checks."""
    diagnostics = {}
    for name in METHODS:
        records = [q for arms in data['fit'] for q in arms if q['arm']==name]
        assert len(records)==5
        summaries = [training(row) for row in records]
        values = {k:sum(g[k] for g in summaries) for k in (
            'moved','passes_first','shrink','checks','solves','triggers','fallback',
            'corrections','residual_gradient','metric_only','raw_count','seconds','first_measured')}
        counts = Counter()
        for rec in records:
            for w in rec['windows']:
                first = w['tries'][0]
                if first['measured'] is not None:
                    counts['first_violation'] += int(not first['passed'])
                counts['halving_without_commit'] += int(not w['moved'])
                for j,(label,observed,pred,cap,stored) in enumerate(zip(
                        w['labels'],w['raw'],w['estimated'],rec['caps'],w['end'],strict=True)):
                    counts['raw_violation'] += int(observed>cap+TOL)
                    counts['false_safe'] += int(observed>cap+TOL and pred<=cap+TOL)
                    counts['within_tolerance_only'] += int(cap<stored<=cap+TOL)
                    if j>=5 and label:
                        counts['ind_corrections']+=1
                        counts['ind_gradient']+=int(label==1)
        values.update(counts)
        values.update(backwards=sum(s['budget_backwards'] for s in records),
                      forwards=sum(s['forwards'] for s in records),
                      worst_terminal=max(max(r['windows'][-1]['end'][5:]) for r in records),
                      worst_intermediate=max(g['worst_ind'] for g in summaries),
                      max_calibration_error=max(g['max_fit_error'] for g in summaries),
                      improved=sum(g['decrease']>0 for g in summaries))
        diagnostics[name] = values
    return diagnostics

if __name__=='__main__':
    print(json.dumps(report(json.loads(Path(sys.argv[1]).read_text())),indent=2,allow_nan=False))
