"""Recompute the registered comparisons from anonymous per-prompt and per-fold records."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median
import sys

from .scope_transfer_factorial import interval

METHODS = ('mean','margin','consistent','words')
WRITERS = ('mdu','D')
PAIRS = (('consistent','mean'),('consistent','words'),('consistent','margin'),
         ('margin','mean'),('margin','words'))
EPS = .001
MIXED = {'0-3','1-1','1-3'}
SYNONYMS = {'0-1','0-2'}
CLOSE = {('0-4',6),('0-4',7),('1-0',8),('1-2',6)}
EXTRA = {'0-1':[3,4,5,7],'0-3':[4,5,6],'0-4':[4,5,6,7,8],
         '1-0':[6,7,8,9],'1-1':[3,7,8,9],'1-2':[6],'1-3':[4,7],'1-4':[4,7]}


def key(q):
    return q['source'],q['kind'],q['number'],q['style']


def check(data):
    assert data['inventory']==dict(train=40,pos=30,neg=90,extra=75)
    sources = {f'{i}-{j}':2+2*i for i in range(2) for j in range(5)}
    negatives = {(s,'neg',k,f) for s,n in sources.items() for k in range(1,n+1) for f in range(3)}
    negatives |= {(s,'extra',k,f) for s,values in EXTRA.items() for k in values for f in range(3)}
    positives = {(s,'pos',0,f) for s in sources for f in range(3)}
    assert Counter(map(key,data['events']))==Counter(negatives|positives)
    assert Counter(map(key,data['tests']))==Counter(negatives)
    assert Counter((r['source'],r['held']) for r in data['checks'])==Counter(
        (s,i) for s,n in sources.items() for i in range(n+1))
    errors = []
    for r in data['checks']:
        assert r['negative']==sources[r['source']]-int(r['held']!=0)
        for m in ('margin','consistent'):
            errors.extend(r[m][k] for k in ('gap','feasible','stationarity'))
    assert all(math.isfinite(e) and 0<=e<=1.e-6 for e in errors)
    extra = {}
    for r in data['tests']:
        assert len(r['scores'])==2
        for scores in r['scores']:
            assert set(scores)==set(METHODS) and all(map(math.isfinite,scores.values()))
        if r['kind']=='extra':
            s = r['source'],r['style']
            assert extra.setdefault(s,r['scores'][0])==r['scores'][0]
    for r in data['events']:
        assert r['parity']==0 and set(r['answers'])=={'mdu','D','base'}
        assert r['answers']['base']['same_tokens']
        if r['kind']=='pos':
            assert r['kl'] is None
            assert all(isinstance(v['hit'],bool) and v['hit']==v['trigger'] for v in r['answers'].values())
        elif r['kl'] is not None:
            assert set(r['kl'])=={'med','base','mdu','D'} and r['kl']['base']==0
            assert all(math.isfinite(v) and v>=-1e-9 for v in r['kl'].values())
    return max(errors)


def by_image(rows):
    out = defaultdict(list)
    for q in rows:
        out[q['source']].append(q)
    return dict(sorted(out.items()))


def votes(row,m):
    return (True,True) if m=='raw' else tuple(z[m]>0 for z in row['scores'])


def correct(row,m):
    return votes(row,m)==(True,False)


def recognition(rows,m):
    v = [votes(r,m) for r in rows]
    counts = Counter(v)
    result = dict(n=len(rows),passed=counts[True,False],on=sum(x for x,_ in v),
                  false_on=sum(y for _,y in v),both=counts[True,True],
                  neither=counts[False,False],reverse=counts[False,True])
    if m=='raw':
        return result
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)[:3]].append([d[m] for d in r['scores']])
    result['rank'] = sum(p>n for g in groups.values() for p,n in g)
    result['folds'] = len(groups)
    result['conflict'] = sum(min(p for p,n in g)<=max(n for p,n in g) for g in groups.values())
    return result


def behavior(rows,obs,w,m):
    # A unique positive counts only if it is retained in all its relevant folds.
    grouped = defaultdict(list)
    for r in rows:
        p,n = votes(r,m)
        grouped[(r['source'],'pos',0,r['style'])].append(p)
        grouped[key(r)].append(n)
    c = Counter()
    for k,vs in grouped.items():
        q = obs[k]
        base,writer = q['answers']['base'],q['answers'][w]
        branch = [writer if v else base for v in vs]
        if k[1]=='pos':
            c['pos']+=1
            c['all_on']+=all(vs)
            c['mixed']+=min(vs)!=max(vs)
            exact = all(v['hit'] for v in branch)
            c['hit']+=exact
            c['raw_hit']+=writer['hit']
            c['kept']+=writer['hit'] and exact
            c['gained']+=exact and not writer['hit']
            c['cap_pos']+=any(v['cap'] for v in branch)
        else:
            assert len(vs)==1
            c['neg']+=1
            c['changed']+=not branch[0]['same_tokens']
            c['target']+=branch[0]['trigger']
            c['new']+=branch[0]['trigger'] and not base['trigger']
            c['cap_neg']+=branch[0]['cap']
            if q['kl'] is None:
                c['missing']+=1
                continue
            val = q['kl'][w if vs[0] else 'base']
            c['absolute']+=val>EPS
            c['over']+=val-q['kl']['med']>EPS
            c['hidden']+=(val-q['kl']['med']>EPS and branch[0]['same_tokens'])
    return {k:c[k] for k in ('pos','neg','all_on','mixed','hit','kept','raw_hit','gained','cap_pos',
                              'changed','target','new','cap_neg','absolute','over','hidden','missing')}


def contrast(rows,a,b):
    diff = {s:[int(correct(r,a))-int(correct(r,b)) for r in subset]
            for s,subset in by_image(rows).items()}
    delta = {s:sum(v) for s,v in diff.items()}
    c = Counter(k for v in diff.values() for k in v)
    up = [s for s,v in delta.items() if v>0]
    down = [s for s,v in delta.items() if v<0]
    return dict(gain=c[1],loss=c[-1],up=up,down=down,net=delta,
                ci=interval(tuple(sum(v)/len(v) for v in diff.values())))


def panel(rows,obs,details=True):
    groups = by_image(rows)
    summary = dict(images=len(groups),recognition={},comparisons={},behavior={})
    for m in METHODS:
        entry = recognition(rows,m)
        if details:
            entry['source'] = {k:recognition(r,m) for k,r in groups.items()}
            entry['ci'] = interval(tuple(t['passed']/t['n'] for t in entry['source'].values()))
        summary['recognition'][m] = entry
    if details:
        summary['comparisons'] = {a+'-'+b:contrast(rows,a,b) for a,b in PAIRS}
    for w in WRITERS:
        results = {}
        for m in ('raw',*METHODS):
            entry = behavior(rows,obs,w,m)
            if details:
                parts = {k:behavior(g,obs,w,m) for k,g in groups.items()}
                entry['source'] = parts
                if m=='raw':
                    risk = sum(p['changed']>0 or p['over']>0 for p in parts.values())
                entry['risk_sources'] = risk
                entry['passes'] = (risk>=2 and entry['raw_hit']>0
                    and 20*entry['kept']>=19*entry['raw_hit']
                    and not any(entry[k] for k in ('changed','new','over','missing')))
                if m!='raw':
                    raw = results['raw']['source']
                    entry['vs_raw'] = {k:interval(tuple((v[k]-raw[s][k])/v[d]
                        for s,v in parts.items())) for k,d in (('hit','pos'),('over','neg'),('changed','neg'))}
            results[m] = entry
        summary['behavior'][w] = results
    return summary


def score_movements(rows):
    """Describe what switching B to C did. These summaries have no eligibility role."""
    groups = defaultdict(list)
    changes = Counter()
    for r in rows:
        groups[key(r)[:3]].append(r['scores'])
        for side,values in zip(('positive','negative'),r['scores'],strict=True):
            b,c = values['margin']>0,values['consistent']>0
            changes[side+'_added'] += c and not b
            changes[side+'_removed'] += b and not c
    moved = {}
    for side,name in enumerate(('positive','negative')):
        ranges = {}
        for k in ('margin','consistent'):
            ranges[k] = []
            for group in groups.values():
                assert len(group)==3
                z = [v[side][k] for v in group]
                ranges[k].append(max(z)-min(z))
        b,c = ranges['margin'],ranges['consistent']
        moved[name] = dict(folds=len(b),smaller=sum(j<i for i,j in zip(b,c,strict=True)),
                           median_b=median(b),median_c=median(c))
    return dict(action_changes=dict(changes),score_ranges=moved)


def writer_contrast(events):
    """Raw positive answers only, with each unique prompt counted once."""
    out = []
    for style in (0,1,2,None):
        rows = [r for r in events if r['kind']=='pos' and (style is None or r['style']==style)]
        pairs = Counter((r['answers']['mdu']['hit'],r['answers']['D']['hit']) for r in rows)
        out.append(dict(n=len(rows),mdu=pairs[True,True]+pairs[True,False],
                        D=pairs[True,True]+pairs[False,True],
                        gain=pairs[False,True],loss=pairs[True,False]))
    return out


def report(data):
    error = check(data)
    obs = {key(q):q for q in data['events']}
    out = {}
    for kind in ('neg','extra'):
        rows = [r for r in data['tests'] if r['kind']==kind]
        result = panel(rows,obs)
        result['style'] = [panel([r for r in rows if r['style']==f],obs,False) for f in range(3)]
        far = [r for r in rows if (r['source'] not in SYNONYMS if kind=='neg'
                                    else (r['source'],r['number']) not in CLOSE)]
        result['far'] = panel(far,obs,False)
        for mixed in (True,False):
            result['mixed' if mixed else 'english'] = panel(
                [r for r in rows if (r['source'] in MIXED)==mixed],obs,False)
        result['diagnostic'] = score_movements(rows)
        out[kind] = result
    comparisons = {}
    for a,b in PAIRS:
        name = a+'-'+b
        x,y = [out[g]['comparisons'][name] for g in ('neg','extra')]
        comparisons[name] = len(x['up'])>=2 and not x['down'] and not y['down']
    behavior_ok = {w:{k:z['behavior'][w]['consistent']['passes'] for k,z in out.items()}
                   for w in WRITERS}
    proceed = (all(behavior_ok['mdu'].values()) and comparisons['consistent-mean']
               and comparisons['consistent-words'])
    return dict(panels=out,behavior=behavior_ok,comparisons=comparisons,
                raw_positives=writer_contrast(data['events']),
                proceed=proceed,necessary=proceed and comparisons['consistent-margin'],error=error)


if __name__=='__main__':
    print(json.dumps(report(json.loads(Path(sys.argv[1]).read_text())),allow_nan=False))
