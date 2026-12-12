"""Recompute Fisher risk ranking from the public numeric panel (standard library)."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
from math import isclose, isfinite
from pathlib import Path
from random import Random
from statistics import mean, median
import sys

SEED = 20261212
SIZE = 20000
EPS = .001
EXPECTED = {'0-1':4, '0-3':3, '0-4':5, '1-0':6, '1-1':6, '1-2':3, '1-3':4, '1-4':4}
NEAR = {('0-4',6),('0-4',7),('1-0',8),('1-2',6)}


def validate(data):
    records = data['events']
    assert Counter(r['group'] for r in records)==EXPECTED
    assert data['runtime']['generations']==0
    assert data['runtime']['backwards']==51*32
    assert set(data['groups'])==set(EXPECTED)
    rng = Random(SEED)
    for group,n in EXPECTED.items():
        g = data['groups'][group]
        assert sorted(r['position'] for r in records if r['group']==group)==list(range(2,n+2))
        assert sorted(rng.sample(range(n+2),2))==g['pair']['random']
        for i,j in g['pair'].values():
            assert 0<=i<j<n+2
        assert min(g['worst'].values())==g['worst']['fisher']
        for probes in ('8','32'):
            p = g['predictions'][probes]
            assert p['ridge']>=1e-5 and len(p['risk'])==n+2
            for raw,risk,ratio in zip(p['raw'],p['risk'],p['fraction'],strict=True):
                assert 0<risk<=raw and isclose(risk/raw,ratio,rel_tol=1e-12)
    assert sum(r['extension'] for r in records)==10
    assert sum(r['related'] for r in records)==len(NEAR)
    for r in records:
        assert ((r['group'],r['ordinal']) in NEAR)==r['related']
        assert len(r['responses'])==4
        for arm in ('D','N'):
            assert r['quadratic'][arm]>=0
            for v in r['responses']:
                assert v['length']>0 and v['initial']>=-1e-10
                z = v[arm]
                assert all(isfinite(x) for x in z.values()) and min(z['movement'],z['final'])>=-1e-10
                assert abs(z['final']-v['initial']-z['delta'])<1e-10
                assert abs(z['delta']-z['linear']-z['movement'])<1e-10


@lru_cache(None)
def draws(n):
    rng = Random(SEED)
    return tuple(tuple(rng.choices(range(n),k=n)) for _ in range(SIZE))


def interval(xs):
    samples = sorted(sum(xs[i] for i in sample)/len(xs) for sample in draws(len(xs)))
    def quantile(p):
        x = p*(len(samples)-1)
        i = int(x)
        return samples[i]+(x-i)*(samples[i+1]-samples[i])
    return [mean(xs),quantile(.025),quantile(.975)]


def compare(a,b):
    return int(a>b)-int(a<b)


def panel(data,arm):
    rows = []
    for r in data['events']:
        group = r['group']
        values = data['groups'][group]['predictions']
        i = r['position']
        orig,*alt = r['responses']
        d = [v[arm]['delta'] for v in alt]
        rows.append(dict(group=group,position=i,related=r['related'],
                     risk=values['32']['risk'][i],raw=values['32']['raw'][i],
                     fraction=values['32']['fraction'][i],eight=values['8']['risk'][i],
                     length=orig['length'],delta=orig[arm]['delta'],prior=orig['initial'],
                     quadratic=r['quadratic'][arm],motion=orig[arm]['movement'],
                     linear=orig[arm]['linear'],average=mean(d),worst=max(d),
                     direct=d[0],embedded=d[1],context=d[2],any_over=int(max(d)>EPS),
                     count_over=sum(y>EPS for y in d),original_over=int(orig[arm]['delta']>EPS),
                     movement=mean(v[arm]['movement'] for v in alt),
                     drift=mean(v[arm]['linear'] for v in alt)))
    return rows


def score(rows,key='risk',target='average'):
    groups = {}
    for tag in sorted({x['group'] for x in rows}):
        points = [r for r in rows if r['group']==tag]
        counts = Counter(compare(a[key],b[key])*compare(a[target],b[target])
                         for a,b in combinations(points,2))
        total = sum(counts.values())
        if total:
            groups[tag] = dict(value=(counts[1]+.5*counts[0])/total,correct=counts[1],
                               tied=counts[0],pairs=total,subjects=len(points))
    cs = [g['value'] for g in groups.values()]
    return dict(summary=interval(cs),above=sum(c>.5 for c in cs),groups=groups,
                pairs=sum(g['pairs'] for g in groups.values()),
                correct=sum(g['correct'] for g in groups.values()),
                ties=sum(g['tied'] for g in groups.values()))


def report(data):
    validate(data)
    out = {}
    for arm in ('D','N'):
        rows = panel(data,arm)
        table = {k:score(rows,k) for k in ('risk','raw','fraction','length','eight')}
        for target in ('direct','embedded','context','worst','delta','motion','movement','drift'):
            table[target] = score(rows,'risk',target)
        for key,target in [('quadratic','motion'),('quadratic','delta'),('linear','delta'),
                           ('motion','delta'),('movement','average'),('drift','average'),
                           ('delta','average'),('raw','risk'),('eight','risk')]:
            table[key+'_'+target] = score(rows,key,target)
        table['without_near'] = score([r for r in rows if not r['related']])
        for i in (0,1):
            table['phase'+str(i)] = score([r for r in rows if r['group'].startswith(str(i))])
        main = table['risk']
        comparisons = {}
        for key in ('raw','length','fraction','eight'):
            comparisons[key] = interval([g['value']-table[key]['groups'][t]['value']
                                         for t,g in main['groups'].items()])
        per_group = {}
        for tag in EXPECTED:
            group = [r for r in rows if r['group']==tag]
            per_group[tag] = dict(over=sum(r['count_over'] for r in group),
                                  original=sum(r['original_over'] for r in group),
                                  any_over=sum(r['any_over'] for r in group),
                                  worst=max(x['worst'] for x in group))
        result = main['summary'][0]>=.60 and main['summary'][1]>.50 and main['above']>=5
        out[arm] = dict(table=table,paired=comparisons,counts=per_group,
                        over=sum(r['count_over'] for r in rows),any_over=sum(r['any_over'] for r in rows),
                        original=sum(r['original_over'] for r in rows),
                        median=dict((k,median(r[k] for r in rows)) for k in
                                    ('average','delta','motion','movement','linear','drift','quadratic')),
                        negative_linear=sum(r['drift']<0 for r in rows),
                        criteria=result)
    out['train'] = out['D']['criteria']
    out['prefix_differences'] = sum(v['greedy_disagreements'] for r in data['events'] for v in r['responses'])
    return out


def overlap(data,previous):
    """Check shared prefixes. Old D is identical, but new D0 must not be compared with D2."""
    prior = {(v['source'],v['kind'],v['number'],v['style']):v['kl']
             for v in previous['events'] if v['kind'] in ('neg','extra')}
    differences = {'initial':[],'D':[]}
    for event in data['events']:
        family = 'neg' if event['extension'] else 'extra'
        for f,m in enumerate(event['responses'][1:]):
            ref = prior[event['group'],family,event['ordinal'],f]
            differences['initial'].append(abs(m['initial']-ref['med']))
            if event['group'].startswith('0-'):
                differences['D'].append(abs(m['D']['final']-ref['D']))
    assert len(differences['initial'])==105 and len(differences['D'])==36
    return {k:(len(v),max(v)) for k,v in differences.items()}


def diagnostic(data):
    """Descriptive paired checks. Never used by the training gate."""
    result = {}
    for arm in ('D','N'):
        rows = panel(data,arm)
        tags = sorted(EXPECTED)
        grouped = [[v for v in rows if v['group']==t] for t in tags]
        effects = [v['value'] for v in score(rows)['groups'].values()]
        drop = [mean(effects[:i]+effects[i+1:]) for i in range(len(effects))]
        a = score(rows,'risk','raw')
        movement = []
        for q in data['events']:
            for rec in q['responses']:
                observed = rec[arm]
                movement.append(abs(observed['delta']-observed['linear']-observed['movement']))
        reversed_pairs = [(x,y) for samples in grouped for x,y in combinations(samples,2)
                          if (x['risk']-y['risk'])*(x['raw']-y['raw'])<0]
        correct = sum((x['risk']-y['risk'])*(x['average']-y['average'])>0 for x,y in reversed_pairs)
        by_style = {f:sum(q['responses'][j][arm]['delta']>EPS for q in data['events'])
                    for j,f in enumerate(('original','direct','embedded','context'))}
        ratios = [r['fraction'] for r in rows]
        result[arm] = dict(drop_min=min(drop),drop_max=max(drop),
                           reversals=len(reversed_pairs),conditional_wins=correct,
                           unchanged=a['correct'],raw_ties=a['ties'],per_style=by_style,
                           residual_fraction=[min(ratios),median(ratios),max(ratios)],
                           identity_error=max(movement))
    return result

def paired_audit(data):
    """Descriptive counts on the same training-side rewrites. No gate decisions."""
    cells = Counter()
    shift = {}
    for tag,n in EXPECTED.items():
        cases = [q for q in data['events'] if q['group']==tag]
        for arm in ('D','N'):
            counts = Counter((q['responses'][0][arm]['delta']>EPS,
                              any(m[arm]['delta']>EPS for m in q['responses'][1:]))
                             for q in cases)
            cells[arm+'_new'] += counts[False,True]
            cells[arm+'_safe'] += counts[False,False]
            cells[arm+'_recovered'] += counts[True,False]
            cells[arm+'_both'] += counts[True,True]
        pairs = Counter((m['D']['delta']>EPS,m['N']['delta']>EPS)
                        for q in cases for m in q['responses'][1:])
        assert sum(pairs.values())==3*n
        cells['D_only'] += pairs[True,False]
        cells['N_only'] += pairs[False,True]
        cells['both'] += pairs[True,True]
        cells['neither'] += pairs[False,False]
        shift[tag] = (pairs[True,False]-pairs[False,True])/(3*n)
    similar = 0
    for g in data['groups'].values():
        raw = g['predictions']['32']['raw']
        top = sorted(range(len(raw)),key=lambda i:-raw[i])[:2]
        similar += sorted(top)==g['pair']['fisher']
    return dict(pairs=dict(cells),extra_rate=interval(list(shift.values())),
                by_image=shift,top2_same=similar)

if __name__=='__main__':
    data = json.loads(Path(sys.argv[1]).read_text())
    result = report(data)
    result.update(descriptive=diagnostic(data),paired=paired_audit(data))
    print(json.dumps(result,indent=2,allow_nan=False))
