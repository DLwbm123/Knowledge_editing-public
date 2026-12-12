"""Paired writer x gate analysis of the released anonymous events."""
from collections import Counter
from functools import lru_cache
import argparse
import json
import math
from pathlib import Path
import random
from statistics import mean

from .decision_action_summary import (EXPECTED, POS, VETO, case, delta, get, metrics, role, source)
from .response_support_replay import EPS, outside
from .scope_transfer_summary import report as first_report, GATE

ARMS = ('base','mdu','A','Ag','N','Ng','D','Dg')
PAIRS = [('Dg','Ag'),('Dg','Ng'),('D','A'),('D','N'),('Dg','mdu'),
         ('Dg','D'),('Ag','A'),('Ng','N'),('Ag','mdu'),('Ng','mdu')]
SAME = ('hold_ind','n5a','other')
SEED, REPEATS = 20261212, 10000


def over(r,a):
    d = delta(r,a)
    return d is not None and d>EPS


def changed(r,a):
    return not r['outcomes'][a]['same_tokens']


def hit(r,a):
    return bool(r['outcomes'][a]['hit'])


def veto(r,a):
    return role(r) in VETO and r['outcomes'][a]['trigger'] and not r['outcomes']['base']['trigger']


def verify(data,challenge):
    assert data['prereg']==challenge['prereg'] and data['amendment']==challenge['amendment']
    rows = data['events']
    main = [r for r in rows if role(r)!='other']
    assert Counter(role(r) for r in main)==EXPECTED
    assert len({(source(r),role(r),r['ordinal']) for r in main})==len(main)==217
    assert len(rows)==217+len(challenge['events'])-challenge['counts']['exposed']
    train = {source(v):v['arms'] for v in data['training']}
    assert len(train)==10
    for x in train.values():
        assert x['D']['eligible']==(20*x['D']['fallback']<=x['D']['triggers'])
    lookup = {}
    for r in rows:
        assert r['hard']==changed(r,'D')
        if role(r) in SAME:
            if role(r)=='other':
                key = (source(r),r['ordinal'],r['family'])
            else:
                key = (source(r),role(r))
            assert key not in lookup
            lookup[key] = r
        if role(r) not in POS and r['forced']:
            assert r['forced']['absolute']['base']==0.
        assert all(a in r['outcomes'] for a in ARMS)
        for a,w in r['actions'].items():
            assert (w['fork'] is not None)==changed(r,a)==(w['costs'] is not None)
            s = outside(w['score'],train[source(r)][a]['coordinate'])
            active = bool(w['aligned'] and w['sufficient'] and w['costs'] and s*w['costs'][1]>EPS)
            assert active==w['switch']
            assert r['outcomes'][a+'g']==r['outcomes'][a if active else 'base']
            if r['forced']:
                k = r['forced']
                assert -1e-8<=k['absolute'][a+'g']<=k['absolute'][a]+1e-8
                assert -1e-8<=k['actual'][a+'g']<=k['absolute'][a]+1e-8
                assert w['teacher_switch'] or not k['absolute'][a+'g']
                assert active or not k['actual'][a+'g']
    for e in challenge['events']:
        if e['exposed']:
            key = (source(e),'hold_ind' if e['family']=='original' else 'n5a')
        else:
            key = (source(e),e['ordinal'],e['family'])
        r = lookup.pop(key)
        assert r['initial_hard']==e['initial_hard']
        assert r['outcomes']['base']==e['raw']['base'] and r['outcomes']['D']==e['raw']['end']
        assert r['actions']['D']['switch']==(GATE in e['live'])
        if e['kl']:
            assert abs(r['forced']['absolute']['D']-e['kl']['end'])<1e-6
            kg = e['kl']['image'] if GATE in e['kl']['teacher'] else 0.
            assert abs(r['forced']['absolute']['Dg']-kg)<1e-6
        else:
            assert r['forced'] is None
    assert not lookup
    return train


def subsets(rows):
    main = [r for r in rows if role(r)!='other']
    ext = get(rows,'other')
    same = [r for r in rows if role(r) in SAME]
    groups = {k:get(main,k) for k in (*EXPECTED,'stress','negatives','blur','noise','contrast','crop')}
    groups.update(extension=ext,challenge=same,hard=[r for r in same if r['initial_hard']],
                  current_hard=[r for r in same if r['hard']],
                  all_negative=[r for r in rows if role(r) not in POS],
                  new_hold=[r for r in ext if r['kind']=='hold'],
                  new_unused=[r for r in ext if r['kind']=='unused'])
    for k in ('context_record_holdout','modal_record_holdout'):
        groups[k] = [r for r in main if role(r)=='held' and r['family']==k]
    return groups


def local_protection(rows,a):
    non_target = [r for r in rows if role(r) not in POS]
    return (all(delta(r,a) is not None and not over(r,a) for r in non_target)
            and all(not changed(r,a) for r in non_target if role(r) in SAME)
            and not any(veto(r,a) for r in non_target))


def per_image(rows,a):
    stats = case(rows,a)
    extra = get(rows,'other')
    stats['protected'] = stats['strict'] and local_protection(rows,a)
    stats['extended_joint'] = stats['joint'] and stats['protected']
    stats.update(ext_n=len(extra),ext_over=sum(over(r,a) for r in extra),
                 ext_changed=sum(changed(r,a) for r in extra),
                 t1g_hits=sum(hit(r,a) for r in get(rows,'t1g')))
    return stats


def summarize_arm(rows,groups,by_source,a):
    table = {k:metrics(sub,a) for k,sub in groups.items()}
    cases = {name:per_image(sub,a) for name,sub in by_source.items()}
    tally = {k:sum(c[k] for c in cases.values()) for k in ('strict','joint','protected','extended_joint')}
    kept = [r for r in groups['t1g'] if hit(r,'D')]
    retained = sum(hit(r,a) for r in kept)
    gates = dict(positive=all(not table[k]['loss_vs_end'] for k in POS if k!='t1g'),
                 t1g=len(kept)>0 and 20*retained>=19*len(kept),strict=tally['strict']==len(cases),
                 complete=table['all_negative']['kl_n']==table['all_negative']['n'],
                 over=not table['all_negative']['over'],
                 same=table['challenge']['base_token_agreement']==len(groups['challenge']),
                 veto=all(table[k]['trigger']<=sum(r['outcomes']['base']['trigger'] for r in groups[k])
                          for k in VETO))
    return dict(**tally,groups=table,cases=cases,gates=gates,t1g_retention=[retained,len(kept)],
                passed=all(gates.values()))


@lru_cache(maxsize=10)
def resamples(n):
    # Re-sample whole source groups, keeping both arms and all variants together.
    rand = random.Random(SEED)
    return [tuple(rand.randrange(n) for _ in range(n)) for _ in range(REPEATS)]


def quantile(values,q):
    i = q*(len(values)-1)
    lo = math.floor(i)
    return values[lo]+(i-lo)*(values[math.ceil(i)]-values[lo])


@lru_cache(maxsize=128)
def interval(values):
    n = len(values)
    if not n:
        return None
    if len(set(values))==1:
        return dict(n=n,mean=values[0],lo=values[0],hi=values[0])
    draws = sorted(math.fsum(values[j] for j in sample)/n for sample in resamples(n))
    return dict(n=n,mean=mean(values),lo=quantile(draws,.025),hi=quantile(draws,.975))


def estimate(rows,a,b,f):
    stats = {}
    won,lost = [],[]
    for r in rows:
        x,y = f(r,a),f(r,b)
        if x is None or y is None:
            continue
        stats.setdefault(source(r),[]).append(x-y)
        if x>y:
            won.append(source(r))
        elif x<y:
            lost.append(source(r))
    return dict(n=sum(map(len,stats.values())),positive=len(won),negative=len(lost),
                positive_sources=sorted(set(won)),negative_sources=sorted(set(lost)),
                contrast=interval(tuple(mean(stats[k]) for k in sorted(stats))))


def contrasts(groups,by_source,arms,train,a,b):
    cases = {}
    for s,rs in by_source.items():
        x,y = arms[a]['cases'][s],arms[b]['cases'][s]
        gain = Counter(role(r) for r in rs if role(r) in POS and hit(r,a) and not hit(r,b))
        loss = Counter(role(r) for r in rs if role(r) in POS and hit(r,b) and not hit(r,a))
        negatives = [r for r in rs if role(r) not in POS]
        bad = [r for r in negatives if (over(r,a) and not over(r,b)) or (veto(r,a) and not veto(r,b))
               or (role(r) in SAME and changed(r,a) and not changed(r,b))]
        missing = any(delta(r,a) is None or delta(r,b) is None for r in negatives)
        regression = bool(loss or bad or missing or (y['strict'] and not x['strict'])
                          or (y['protected'] and not x['protected']))
        allowed = not a.startswith('D') or train[s]['D']['eligible']
        repairs = gain['official']+gain['held']
        cases[s] = dict(gain=dict(gain),loss=dict(loss),harm=len(bad),regression=regression,
                        eligible=allowed,repair=bool(allowed and x['protected'] and repairs and not regression),
                        protected_gain=bool(allowed and x['protected'] and not y['protected']))
    repair = [s for s,c in cases.items() if c['repair']]
    new_safe = [s for s,c in cases.items() if c['protected_gain']]
    all_equal = all(not c['gain'] and not c['loss'] for c in cases.values())
    harm = [s for s,c in cases.items() if c['regression']]
    passed = not harm and (len(repair)>=2 or (all_equal and len(new_safe)>=2))
    paired = {}
    for k in ('official','t1g','native','fit','held'):
        paired[k] = estimate(groups[k],a,b,hit)
    for k in ('negatives','extension','challenge','hard','all_negative'):
        paired[k+'_changed'] = estimate(groups[k],a,b,changed)
        paired[k+'_over'] = estimate(groups[k],a,b,lambda r,c:over(r,c) if r['forced'] else None)
        paired[k+'_delta'] = estimate(groups[k],a,b,delta)
    for k in ('strict','joint','protected','extended_joint'):
        paired[k] = interval(tuple(arms[a]['cases'][s][k]-arms[b]['cases'][s][k] for s in sorted(cases)))
    return dict(cases=cases,matched=paired,repairs=repair,protected_gain=new_safe,adverse=harm,
                all_positive_equal=all_equal,passed=passed)


def report(data,challenge):
    train = verify(data,challenge)
    first = first_report(challenge)
    rows = [dict(r,outcomes=dict(r['outcomes'],end=r['outcomes']['D']),decision=dict(choices={}))
            for r in data['events']]
    by_source = {s:[r for r in rows if source(r)==s] for s in sorted(train)}
    groups = subsets(rows)
    assert len(groups['challenge'])==len(challenge['events'])
    arms = {a:summarize_arm(rows,groups,by_source,a) for a in ARMS}
    pairs = {a+'-'+b:contrasts(groups,by_source,arms,train,a,b) for a,b in PAIRS}
    checks = dict(phase_one=first['passed'],behavior=arms['Dg']['passed'],
                  direct=pairs['Dg-Ag']['passed'],null_component=pairs['Dg-Ng']['passed'])
    valid = [r for r in groups['all_negative'] if r['forced']]
    audit = {a:dict(fork_mismatch=sum(not r['actions'][a]['same_fork'] for r in valid),
        action_mismatch=sum(r['actions'][a]['switch']!=r['actions'][a]['teacher_switch'] for r in valid),
        max_cost_difference=max((abs(delta(r,a+'g')-delta(r,a+'g',True)) for r in valid),default=None))
        for a in ('A','N','D')}
    return dict(arms=arms,paired=pairs,criteria=checks,proceed=all(checks.values()),audit=audit,
                bootstrap=dict(seed=SEED,repeats=REPEATS))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('writers',type=Path)
    parser.add_argument('challenge',type=Path)
    args = parser.parse_args()
    def read(p):
        return json.loads(p.read_text(encoding='utf-8'))
    print(json.dumps(report(read(args.writers),read(args.challenge)),allow_nan=False))
