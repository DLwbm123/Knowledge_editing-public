"""Small anonymous ledger and deterministic, paired same-image analysis. Standard library only."""
from collections import Counter
from statistics import median
import argparse
import json
from pathlib import Path

from .decision_action_summary import source
from .response_support_replay import EPS, choose, outside

GATE = 'support_cost'
OPTIONS = (GATE,'support','cost_only','norm_cost','norm_support','binary','first','image','full')
ARMS = ('base','end',*OPTIONS)
FIELDS = ('same_tokens','cap','trigger','hit','agrees_base')


def compact(r,cut):
    d,t = r['decision'],r['forced']
    def active(b):
        decision = choose(d,b,cut)
        out = {name:b['choices'][name] for name in OPTIONS}
        assert all(a not in out or out[a]==take for a,take in decision.items())
        return [a for a,take in out.items() if take]
    row = {k:r[k] for k in ('phase','index','ordinal','kind','family','exposed','hard')}
    row['initial_hard'] = r['initial_hard']
    if 'old_prefix' in r:
        row['old_prefix'] = r['old_prefix']
    row['signals'] = {k:d[k] for k in ('aligned','sufficient','score','amplitude','fork','costs')}
    row['live'] = active(d)
    row['raw'] = {a:{k:r['outcomes'][a][k] for k in FIELDS} for a in ('base','end')}
    assert all(r['outcomes'][a]==row['raw']['end' if a in row['live'] else 'base'] for a in OPTIONS)
    row['kl'] = None
    if t['valid']:
        k = {a:t['absolute'][a] for a in ('med','end','image')}
        k.update(actual=t['actual']['image'],teacher=active(t),fork=t['fork'],costs=t['costs'],
                 positions=t['positions'],same_fork=t['same_fork'],mismatch=t['base_argmax_mismatch'])
        for a in OPTIONS:
            assert t['absolute'][a]==(k['image'] if a in k['teacher'] else 0.)
            assert t['actual'][a]==(k['actual'] if a in row['live'] else 0.)
        row['kl'] = k
    if r['exposed']:
        row['old_error'] = r['old_kl_error']
    return row


def pack(raw):
    cuts = {source(v):v for v in raw['cuts']}
    return dict(prereg=raw['prereg'],amendment=raw['amendment'],counts=raw['counts'],cuts=raw['cuts'],
                runtime={k:raw[k] for k in ('elapsed','preparation','audit_generations','resumed_generations','resumed_forwards','peak_reserved')},
                events=[compact(r,cuts[source(r)]) for r in raw['events']])


def validate(r,cut):
    d = r['signals']
    def check(fork,costs,live):
        assert (fork is None)==(costs is None)
        s = d['score']
        valid = d['aligned'] and d['sufficient'] and fork is not None
        cb,ce = costs or (0.,0.)
        q = outside(s,cut['coordinate'])
        n = outside(d['amplitude'],cut['amplitude'])
        enabled = dict(support_cost=q*ce>EPS,support=q>0.,cost_only=ce>EPS,
                       norm_cost=n*ce>EPS,norm_support=n>0.,binary=s>.5,
                       first=fork==0,image=True,full=s*ce>(1-s)*cb)
        assert set(live)=={k for k,v in enabled.items() if valid and v}
    check(d['fork'],d['costs'],r['live'])
    assert r['raw']['base']['same_tokens']
    assert r['hard']==(d['fork'] is not None)==(not r['raw']['end']['same_tokens'])
    k = r['kl']
    if k:
        check(k['fork'],k['costs'],k['teacher'])
        assert k['positions']>0
        limit = min(128,k['positions'])
        def shared(i):
            return i if i is not None and i<limit else None
        assert k['same_fork']==(shared(d['fork'])==shared(k['fork']))
        assert k['image']<=k['end']+1e-8 and k['actual']<=k['end']+1e-8


def base_key(r):
    return (source(r),r['ordinal'])


def distinct(rows):
    return dict(images=len(set(map(source,rows))),roots=len(set(map(base_key,rows))),events=len(rows))


def chosen(r,a):
    return r['raw']['end' if a=='end' or a in r['live'] else 'base']


def value(r,a,actual=False):
    k = r['kl']
    if k is None:
        return None
    if a=='end':
        return k['end']
    if actual:
        return k['actual'] if a in r['live'] else 0.
    return k['image'] if a in k['teacher'] else 0.


def exceeds(r,a,actual=False):
    x = value(r,a,actual)
    return None if x is None else x-r['kl']['med']>EPS


def harm(r,a):
    return (not chosen(r,a)['same_tokens'],exceeds(r,a))


def summary(rows,a):
    answers = [chosen(r,a) for r in rows]
    valid = [r for r in rows if r['kl']]
    shifts = [value(r,a)-r['kl']['med'] for r in valid]
    altered = [r for r in rows if harm(r,a)[0]]
    over = [r for r in valid if exceeds(r,a)]
    return dict(n=len(rows),valid=len(valid),change=distinct(altered),over=distinct(over),
                actual_over=sum(exceeds(r,a,True) for r in valid),
                absolute_over=sum(value(r,a)>EPS for r in valid),
                absolute_max=max((value(r,a) for r in valid),default=None),
                median_delta=median(shifts) if shifts else None,max_delta=max(shifts,default=None),
                target=sum(x['trigger'] for x in answers),hit=sum(bool(x['hit']) for x in answers),
                reference_n=sum(x['hit'] is not None for x in answers),cap=sum(x['cap'] for x in answers),
                normalized_agreement=sum(bool(x['agrees_base']) for x in answers))


def paired(rows,a,b):
    # A gain in either endpoint cannot compensate for a loss in the other.
    favorable,adverse = [],[]
    for r in rows:
        left,right = harm(r,a),harm(r,b)
        if any(i is False and j is True for i,j in zip(left,right)):
            favorable.append(r)
        if any(i is True and j is False for i,j in zip(left,right)):
            adverse.append(r)
    return dict(gain=distinct(favorable),loss=distinct(adverse),
                gain_sources=sorted(set(map(source,favorable))),loss_sources=sorted(set(map(source,adverse))),
                passed=len(set(map(source,favorable)))>=2 and not adverse and all(r['kl'] for r in rows))


def diagnose(rows,cuts):
    # Descriptive only. Neither the score nor any cutoff is fitted here.
    hard = [r for r in rows if r['hard']]
    flow = Counter()
    for r in hard:
        d = r['signals']
        s = outside(d['score'],cuts[source(r)]['coordinate'])
        ce = d['costs'][1]
        stop = ('visual' if not d['aligned'] or not d['sufficient'] else
                'boundary' if s==0 else 'cost' if s*ce<=EPS else 'switch')
        flow[stop] += 1
    accepted = [r for r in rows if GATE in r['live']]
    assert len(accepted)==flow['switch']
    losses = [r for r in accepted if r['raw']['base']['hit'] and not r['raw']['end']['hit']]
    gains = [r for r in accepted if r['raw']['end']['hit'] and not r['raw']['base']['hit']]
    by_root = {}
    for r in rows:
        by_root.setdefault(base_key(r),[]).append(r)
    wrapper_only = [key for key,family in by_root.items() if
                    any(GATE in r['live'] for r in family) and
                    any(r['family']=='original' and GATE not in r['live'] for r in family)]
    return dict(hard_flow=dict(flow),switched=distinct(accepted),
                different_from_norm=distinct([r for r in rows if
                    (GATE in r['live'])!=('norm_cost' in r['live'])]),
                at_first=sum(r['signals']['fork']==0 for r in accepted),
                new_target=sum(r['raw']['end']['trigger'] and not r['raw']['base']['trigger']
                               for r in accepted),
                text_still_agrees=sum(bool(r['raw']['end']['agrees_base']) for r in accepted),
                exact_gains=distinct(gains),exact_losses=distinct(losses),
                wrapper_only_roots=len(wrapper_only),
                over_no_switch=sum(exceeds(r,GATE) is True and GATE not in r['live'] for r in rows))


def report(data):
    counts,rows = data['counts'],data['events']
    cuts = {source(x):x for x in data['cuts']}
    assert len(cuts)==10 and len(rows)==len({(base_key(r),r['family']) for r in rows})
    assert counts['protected']==30 and counts['exposed']==sum(r['exposed'] for r in rows)==20
    assert distinct(rows)['roots']==counts['hold']+counts['unused']
    assert all(r['kind'] in ('hold','unused') for r in rows)
    for r in rows:
        validate(r,cuts[source(r)])
    hard = [r for r in rows if r['hard']]
    fixed = [r for r in rows if r['initial_hard']]
    assert all(r['hard']==r['initial_hard'] or 'old_prefix' in r for r in rows)
    new = [r for r in rows if not r['exposed']]
    groups = {'all':rows, 'hard':fixed,'current_hard':hard,'new':new,'new_hard':[r for r in new if r['initial_hard']],
              'new_current_hard':[r for r in new if r['hard']],
              'old':[r for r in rows if r['exposed']]}
    for key in ('hold','unused'):
        sub = [r for r in rows if r['kind']==key]
        groups[key] = sub
        groups[key+'_original'] = [r for r in sub if r['family']=='original']
        groups[key+'_new'] = [r for r in sub if not r['exposed']]
    for f in sorted(set(r['family'] for r in rows)):
        groups[f] = [r for r in rows if r['family']==f]
    for s in sorted(cuts):
        groups[s] = [r for r in rows if source(r)==s]
    metrics = {g:dict(n=distinct(rs),hard=distinct([r for r in rs if r['hard']]),
                      arms={a:summary(rs,a) for a in (ARMS if g in ('all','new','hard','new_hard','current_hard','new_current_hard')
                                                    else ('end',GATE,'norm_cost'))})
               for g,rs in groups.items()}
    comparisons = {a:paired(new,GATE,a) for a in ARMS if a!=GATE}
    valid = [r for r in rows if r['kl']]
    audit = dict(valid=len(valid),old_error=max(r['old_error'] for r in rows if r['exposed']),
                 max_base_mismatch=max((r['kl']['mismatch'] for r in valid),default=None),
                 wrong_fork=sum(not r['kl']['same_fork'] for r in valid),
                 changed_decision=sum((GATE in r['live'])!=(GATE in r['kl']['teacher']) for r in valid),
                 max_replay_distance=max((abs(value(r,GATE)-value(r,GATE,True)) for r in valid),default=None))
    assert audit['old_error']<=1e-6
    target = metrics['new']['arms'][GATE]
    goals = dict(support=len(fixed)>=30,complete=len(valid)==len(rows),
                 behavior=not target['change']['events'],locality=not target['over']['events'])
    diagnostic = {k:diagnose(groups[k],cuts) for k in ('all','new','hold','unused')}
    return dict(groups=metrics,new_pairs=comparisons,audit=audit,goals=goals,
                diagnostic=diagnostic,passed=all(goals.values()))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    parser.add_argument('--compact',action='store_true')
    opts = parser.parse_args()
    obj = json.loads(opts.path.read_text(encoding='utf-8'))
    print(json.dumps(pack(obj) if opts.compact else report(obj),ensure_ascii=False,allow_nan=False))
