"""Recompute cross-fitted recognition and end-to-end behavior using anonymous flags."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean,median
import json
import math
import sys

from .decision_action_summary import source
from .scope_transfer_factorial import interval
from .response_support_replay import EPS

METHODS = ('words','response','inside','full','outside','style','joint')
WRITERS = ('mdu','D')


def pick(pair,arm,name):
    if name=='raw':
        return True,True
    return tuple(v[name]>.5 for v in pair[arm])


def grouped(records):
    buckets = defaultdict(list)
    for row in records:
        buckets[source(row)].append(row)
    return {k:buckets[k] for k in sorted(buckets)}


def check(data):
    assert data['inventory']==dict(roots=80,fit=320,pos=80,neg=60,folds=120)
    assert len(data['tests'])==len(data['checks'])==240 and len(data['events'])==140
    counts = grouped(data['tests'])
    assert len(counts)==10
    for label,items in counts.items():
        ids = {(i,j) for i in range(1,5) for j in range(1,3 if label[0]=='0' else 5)}
        assert Counter((r['fit'],r['negative'],r['style']) for r in items)==Counter(
            (i,j,k) for i,j in ids for k in range(2))
        assert Counter((r['fit'],r['negative'],r['writer']) for r in data['checks'] if source(r)==label)==Counter(
            (i,j,a) for i,j in ids for a in WRITERS)
        for entry in items:
            for a in WRITERS:
                for side in entry[a]:
                    assert set(side)==set(METHODS) and all(map(math.isfinite,side.values()))
            for name in ('words','full','style'):
                assert all(u[name]==v[name] for u,v in zip(entry['mdu'],entry['D'],strict=True))
    assert max(x['error'] for x in data['checks'])<=1e-7
    assert max(r['parity'] for r in data['events'])==0
    unique = {(source(v),v['style'],v['positive'],v['number']):v for v in data['events']}
    used = {(source(r),r['style'],side,r['fit' if side else 'negative'])
            for r in data['tests'] for side in (True,False)}
    assert len(unique)==140 and set(unique)==used and sum(k[2] for k in unique)==80
    assert all(v['answers']['base']['same_tokens'] for v in unique.values())


def recognition(records,a,k):
    labels = [pick(r,a,k) for r in records]
    wins = [p and not n for p,n in labels]
    return dict(n=len(records),joint=sum(wins),positive=sum(p for p,_ in labels),
                false_positive=sum(n for _,n in labels),
                ordering=sum(r[a][0][k]>r[a][1][k] for r in records) if k!='raw' else None)


def pair_compare(records,a,control):
    diff = []
    wins,losses = 0,0
    for tag,items in grouped(records).items():
        values = []
        for r in items:
            left,right = pick(r,a,'joint'),pick(r,a,control)
            d = (left==(True,False))-(right==(True,False))
            values.append(d)
            wins += d>0
            losses += d<0
        diff.append((tag,mean(values)))
    favorable = [k for k,v in diff if v>0]
    adverse = [k for k,v in diff if v<0]
    return dict(wins=wins,losses=losses,favorable=favorable,adverse=adverse,
                ci=interval(tuple(v for _,v in diff)),passed=len(favorable)>=2 and not adverse)


def decision_map(rows,writer,method):
    choices = defaultdict(list)
    for v in rows:
        p,n = pick(v,writer,method)
        choices[source(v),v['style'],True,v['fit']].append(p)
        choices[source(v),v['style'],False,v['negative']].append(n)
    return choices


def behavior(choices,events,writer):
    # Every physically distinct prompt has one pair of greedy answers. Assess
    # it under the least favorable decision among all folds in which it is held.
    tally = Counter()
    for r in events:
        k = (source(r),r['style'],r['positive'],r['number'])
        votes = choices[k]
        required = (2 if r['phase']=='0' else 4) if r['positive'] else 4
        assert len(votes)==required
        vals = r['answers']
        paths = [vals[writer if v else 'base'] for v in votes]
        tally['variable'] += min(votes)!=max(votes)
        if r['positive']:
            tally['pos_n'] += 1
            orig = vals[writer]['hit']
            exact = all(p['hit'] for p in paths)
            tally['exact'] += exact
            tally['raw_hits'] += orig
            tally['kept'] += exact and orig
            tally['recovered'] += exact and not orig
            tally['positive_all_on'] += all(votes)
            tally['pos_cap'] += any(p['cap'] for p in paths)
        else:
            tally['neg_n'] += 1
            tally['negative_any_on'] += any(votes)
            tally['changed'] += any(not p['same_tokens'] for p in paths)
            tally['target'] += any(p['trigger'] for p in paths)
            tally['new_target'] += any(p['trigger'] and not vals['base']['trigger'] for p in paths)
            tally['neg_cap'] += any(p['cap'] for p in paths)
            if r['kl'] is None:
                tally['missing'] += 1
                continue
            x = max(r['kl'][writer if v else 'base'] for v in votes)
            tally['absolute_over'] += x>EPS
            tally['over'] += x-r['kl']['med']>EPS
    assert tally['pos_n'] and tally['neg_n']
    return {k:tally[k] for k in ('pos_n','neg_n','exact','raw_hits','kept','recovered','positive_all_on',
            'negative_any_on','changed','target','new_target','over','absolute_over','missing','variable',
            'pos_cap','neg_cap')}


def per_arm(data,a,control):
    pairs,obs = data['tests'],data['events']
    choices = decision_map(pairs,a,control)
    summary = behavior(choices,obs,a)
    counts = grouped(obs)
    image = {tag:behavior(choices,items,a) for tag,items in counts.items()}
    by_source = {tag:recognition(items,a,control) for tag,items in grouped(pairs).items()}
    conf = {'joint':interval(tuple(r['joint']/r['n'] for r in by_source.values()))}
    for k in ('changed','over','exact'):
        n = 'pos_n' if k=='exact' else 'neg_n'
        conf[k] = interval(tuple(r[k]/r[n] for r in image.values()))
    by_style = []
    for style in (0,1):
        subset = [r for r in pairs if r['style']==style]
        endpoint = [r for r in obs if r['style']==style]
        by_style.append(dict(pairs=recognition(subset,a,control),behavior=behavior(choices,endpoint,a)))
    return dict(pairs=recognition(pairs,a,control),behavior=summary,by_style=by_style,
                source=image,source_pairs=by_source,ci=conf)


def result(data,a):
    arms = {k:per_arm(data,a,k) for k in ('raw',*METHODS)}
    paired = {k:pair_compare(data['tests'],a,k) for k in METHODS if k!='joint'}
    raw = arms['raw']['source']
    positive = [k for k,v in raw.items() if v['changed'] or v['over']]
    for name,arm in arms.items():
        g = arm['behavior']
        arm['passes'] = (len(positive)>=2 and g['raw_hits']>0 and 20*g['kept']>=19*g['raw_hits']
                         and not any(g[k] for k in ('missing','changed','new_target','over')))
        arm['vs_raw'] = {}
        for k in ('changed','over','exact'):
            denom = 'pos_n' if k=='exact' else 'neg_n'
            arm['vs_raw'][k] = interval(tuple((r[k]-raw[s][k])/r[denom]
                                              for s,r in arm['source'].items()))
    gates = dict(behavior=arms['joint']['passes'],
                 **{name:paired[name]['passed'] for name in ('full','outside','style')})
    return dict(arms=arms,paired=paired,evaluable=positive,criteria=gates,combined=all(gates.values()),
                beats_words=paired['words']['passed'])


def score_diagnostics(data,writer):
    """Descriptive only. Compare the locked actions, never search for a cut."""
    pairs = data['tests']
    folds = defaultdict(list)
    action_diff = Counter()
    for row in pairs:
        folds[source(row),row['fit'],row['negative']].append(row)
        for left,right in (('joint','style'),('outside','full'),('joint','full')):
            action_diff[left+'-'+right] += sum(x!=y for x,y in zip(
                pick(row,writer,left),pick(row,writer,right),strict=True))
    conflicts = []
    for (tag,i,j),rows in folds.items():
        assert sorted(r['style'] for r in rows)==[0,1]
        values = [[s['joint'] for s in r[writer]] for r in sorted(rows,key=lambda r:r['style'])]
        gap = min(pos for pos,_ in values)-max(neg for _,neg in values)
        if gap<=0:
            conflicts.append(dict(source=tag,fit=i,negative=j,scores=values,gap=gap))
    moves = Counter()
    for row in pairs:
        def label(k):
            p,n = pick(row,writer,k)
            return str(int(p))+str(int(n))
        moves[label('full')+'-'+label('joint')] += 1
    return dict(conflicts=conflicts,action_diff=action_diff,full_to_joint=moves,
                max_joint_style_change=max(abs(z['joint']-z['style']) for r in pairs for z in r[writer]))


def writer_difference(data,method,style):
    """Exploratory D minus original MDU. Not the matched direct-Adam contrast."""
    votes = {a:decision_map(data['tests'],a,method) for a in WRITERS}
    diffs = defaultdict(list)
    for r in data['events']:
        if not r['positive'] or (style is not None and r['style']!=style):
            continue
        key = (source(r),r['style'],True,r['number'])
        def hit(a):
            return all(r['answers'][a if v else 'base']['hit'] for v in votes[a][key])
        diffs[source(r)].append(hit('D')-hit('mdu'))
    tally = Counter(i for rows in diffs.values() for i in rows)
    return dict(gain=tally[1],loss=tally[-1],same=tally[0],net={s:sum(v) for s,v in diffs.items()},
                ci=interval(tuple(mean(diffs[s]) for s in sorted(diffs))))


def descriptive(data):
    return dict(scores={a:score_diagnostics(data,a) for a in WRITERS},
                writers={k:[writer_difference(data,k,st) for st in (0,1,None)]
                         for k in ('raw','joint')})


def report(data):
    check(data)
    checks = data['checks']
    summary = {a:result(data,a) for a in WRITERS}
    return dict(arms=summary,primary=summary['mdu']['combined'],posthoc=descriptive(data),
                max_error=max(t['error'] for t in checks),
                rejected=Counter(k for r in checks for k in r['rejected']),
                median_removed=median(r['rank']['joint'] for r in checks),
                bootstrap=dict(repeats=10000,seed=20261212))


if __name__=='__main__':
    print(json.dumps(report(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))),allow_nan=False))
