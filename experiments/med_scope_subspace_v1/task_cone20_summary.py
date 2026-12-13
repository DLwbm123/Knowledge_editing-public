"""Recompute the frozen 20-source release gate using only anonymous data and stdlib."""
from collections import Counter
from functools import lru_cache
import json
from math import isclose, isfinite
from pathlib import Path
from random import Random
from statistics import mean, median
import sys

PREREG = 'de407974e8a1a8ce18ce14751e11e1b82abe67a8'
ARMS = ('BV','U')
METHODS = ('med','mdu',*ARMS)
CONTRASTS = (('U','BV'),('U','mdu'),('BV','mdu'),('U','med'),('BV','med'))
POS = ('native','fit','practice','held','official','probe')
HELD = ('held','official','probe')
NEG = ('hold','new_same','new_cross')
FAMILIES = ('inquiry','locate','uncertainty','report')
LEGACY = ('modal_record_holdout','context_record_holdout')
LIMITS = [.001]*5+[.0005]*6
PANEL = dict(native=20,fit=80,practice=20,held=40,official=78,probe=160,
             hold=20,new_same=120,new_cross=60)
DAMAGE = ('new_over','lost_base','lost_med','lost_gold','new_cap','loss')


@lru_cache(maxsize=1)
def resamples(n):
    rng=Random(20261213)
    return [tuple(rng.choices(range(n),k=n)) for _ in range(20000)]


@lru_cache(maxsize=1024)
def interval(values):
    """Paired, equal image weights. Use one draw of indices for every outcome."""
    n=len(values)
    assert n==20
    if len(set(values))==1:
        return (values[0],)*3
    draws=sorted(sum(values[k] for k in idx)/n for idx in resamples(n))
    def quantile(p):
        pos=p*(len(draws)-1)
        lo=int(pos)
        return draws[lo]+(pos-lo)*(draws[lo+1]-draws[lo])
    return mean(values),quantile(.025),quantile(.975)


def within(v):
    return len(v)==11 and all(isfinite(x) and x<=c+1.e-9 for x,c in zip(v,LIMITS))


def work(fit):
    """Check all 16 windows, retry priority and the actually retained added steps."""
    attempts=fit['windows']
    took=[]
    pos=0
    for start in range(1,161,10):
        for fraction in (.9,.5,.25):
            a=attempts[pos]
            pos+=1
            assert a['start']==start and a['fraction']==fraction
            assert 0<=a['added']<=a['triggered']<=a['tried']<=10
            assert 0<=a['changed']<=a['tried'] and 0<=a['fallback']<=a['triggered']
            assert (a['tried']==10)==(a['measured'] is not None)
            assert a['passed']==(a['tried']==10 and within(a['measured']))
            assert a['proxy_gap']<=1.e-10 and a['kkt']<=1.e-8
            if fit['arm']=='BV':
                assert a['added']==0
            if a['passed']:
                took.append(a)
                break
    assert pos==len(attempts) and within(fit['terminal'])
    if took:
        assert took[-1]['measured']==fit['terminal']
    assert fit['backwards']==2*sum(a['tried'] for a in attempts)
    assert len(fit['ratios'])==sum(a['added'] for a in took)
    assert all(0<=x<=1.+1.e-8 for x in fit['ratios'])
    assert fit['seconds']>0 and fit['baseline']>=0 and fit['terminal_loss']>=0
    return dict(total=len(attempts),accepted=len(took),retries=len(attempts)-16,
        tried=sum(a['tried'] for a in attempts),steps=len(took)*10,
        triggered=sum(a['triggered'] for a in took),applied=sum(a['changed'] for a in took),
        extra=sum(a['added'] for a in took),fallback=sum(a['fallback'] for a in took),
        ratio=median(fit['ratios']) if fit['ratios'] else None,
        before=fit['baseline'],after=fit['terminal_loss'],seconds=fit['seconds'],
        peak=max(fit['terminal'][5:]),positive_peak=max(fit['terminal'][:5]))


def validate_events(events):
    count=Counter(e['role'] for e in events)
    assert count['official'] in (3,4)
    assert count=={k:n//20 for k,n in PANEL.items() if k!='official'}|{'official':count['official']}
    for role,n in count.items():
        assert sorted(e['number'] for e in events if e['role']==role)==list(range(n))
    assert sorted(e['family'] for e in events if e['role']=='held')==sorted(LEGACY)
    for e in events:
        role=e['role']
        arms=e['arms']
        if role=='probe':
            assert e['family']==FAMILIES[e['number']//2]
        if role not in ('probe','held'):
            assert e['family'] is None
        assert set(arms)==set(METHODS)
        if 'archived_length' in e:
            assert role=='hold' and 0<e['teacher_errors']<=e['archived_length']<1023
            assert 0<=e['cache_errors']<=e['archived_length']
            assert isfinite(e['teacher_gap']) and isfinite(e['cache_gap'])
            assert min(e['teacher_gap'],e['cache_gap'])>=0
        for a,x in arms.items():
            assert type(x['cap']) is bool and type(x['group']) is int and 0<=x['group']<4
            if role in POS or role=='hold':
                assert type(x['hit']) is bool and not (x['cap'] and x['hit'])
            else:
                assert x['hit'] is None
            if role in POS:
                p=x['path']
                assert 0<=p['prefix']<=p['size'] and 0<=p['chosen']<p['size']
                assert 0<=x['generated_prefix']<=p['size']
                assert (p['prefix']==p['size'])==(p['minimum']>0.)
                continue
            assert type(x['same']) is bool and not (x['cap'] and x['same'])
            assert x['new_change']==(arms['med']['same'] and not x['same'])
            if 'base_count' in e:
                assert role in ('new_cross','new_same') and e['base_count'] in (1,1024)
                assert type(e['base_eos']) is bool
                assert x['delta'] is None and x['kl'] is None and x['passes'] is False
                assert not x['damaged']
                if e['base_count']==1:
                    assert e['base_eos'] and e['greedy_errors'] is None and x['observed_kl'] is None
                else:
                    assert not x['same'] and isfinite(x['observed_kl'])
                    assert 0<=e['greedy_errors']<=1024-int(e['base_eos'])
                continue
            assert 'observed_kl' not in x and isfinite(x['kl']) and isfinite(x['delta'])
            assert isclose(x['delta'],x['kl']-arms['med']['kl'],abs_tol=1.e-12)
            assert x['damaged']==(role=='hold' and (arms['med']['hit'] or arms['mdu']['hit'])
                                  and not x['hit'])
            assert x['passes']==(x['delta']<=.001 and not x['new_change']
                                  and not x['damaged'] and not x['cap'])


def groupings(events):
    positives={k:[e['arms'] for e in events if e['role']==k] for k in POS}
    positives.update({k:[e['arms'] for e in events if e['family']==k] for k in FAMILIES+LEGACY})
    positives['all']=[e['arms'] for e in events if e['role'] in HELD]
    negatives={k:[e['arms'] for e in events if e['role']==k] for k in NEG}
    negatives['cross']=negatives['hold']+negatives['new_cross']
    negatives['all']=[e['arms'] for e in events if e['role'] in NEG]
    return positives,negatives


def profile(pos,neg,a):
    hits={k:sum(row[a]['hit'] for row in group) for k,group in pos.items()}
    history=sum(r['mdu']['hit'] and not r[a]['hit'] for r in pos['all'])
    locality={}
    for k,group in neg.items():
        v=[r[a] for r in group]
        values=[x['delta'] for x in v if x['delta'] is not None]
        locality[k]=dict(n=len(v),valid=len(values),good=sum(x['passes'] for x in v),
             same=sum(x['same'] for x in v),change=sum(x['new_change'] for x in v),
             damaged=sum(x['damaged'] for x in v),over=sum(d>.001 for d in values),
             caps=sum(x['cap'] for x in v),peak=max(values,default=None),
             mean=mean(values) if values else None)
    reliable=hits['native']==1 and hits['fit']==4
    local=locality['all']['good']==10
    return dict(hits=hits,neg=locality,local=local,reliable=reliable,
         legacy_loss=history,joint=local and reliable and not history,
         caps=sum(r[a]['cap'] for r in pos['all']),
         gold=sum(r[a]['hit'] for r in neg['hold']),
         exact=sum(r[a]['matches'] for r in pos['probe']))


def compare(pos,neg,p,a,b):
    positive={}
    for k,rows in pos.items():
        pairs=[(r[a],r[b]) for r in rows]
        positive[k]=dict(n=len(rows),gain=sum(x['hit'] and not y['hit'] for x,y in pairs),
                 loss=sum(not x['hit'] and y['hit'] for x,y in pairs),
                 changed=sum(x['group']!=y['group'] for x,y in pairs),
                 delta=mean(x['hit']-y['hit'] for x,y in pairs))
    negative={}
    for k,rows in neg.items():
        pairs=[(r[a],r[b]) for r in rows]
        measured=[(x,y) for x,y in pairs if x['delta'] is not None and y['delta'] is not None]
        negative[k]=dict(n=len(rows),valid=len(measured),gain=sum(x['passes'] and not y['passes'] for x,y in pairs),
                 loss=sum(y['passes'] and not x['passes'] for x,y in pairs),
                 new_over=sum(x['delta']>.001>=y['delta'] for x,y in measured),
                 fixed=sum(y['delta']>.001>=x['delta'] for x,y in measured),
                 lost_base=sum(y['same'] and not x['same'] for x,y in pairs),
                 lost_med=sum(r[a]['group']!=r[b]['group']==r['med']['group'] for r in rows),
                 lost_gold=sum(bool(y['hit']) and not x['hit'] for x,y in pairs),
                 new_cap=sum(x['cap'] and not y['cap'] for x,y in pairs),
                 changed=sum(x['group']!=y['group'] for x,y in pairs),
                 higher=sum(x['delta']>y['delta'] for x,y in measured),
                 delta=mean(x['delta']-y['delta'] for x,y in measured) if measured else None)
    return dict(positive=positive,negative=negative,loss=positive['all']['loss']>0,
        harm=any(negative['all'][k] for k in DAMAGE),failed=p[b]['hits']['probe']<8,
        repaired=positive['probe']['gain']>0,gained=positive['probe']['gain']>0 and p[a]['joint'],
        local=int(p[a]['local'])-int(p[b]['local']),joint=int(p[a]['joint'])-int(p[b]['joint']))

def aggregate_profiles(cases,a):
    prof=[c['profiles'][a] for c in cases]
    total={k:sum(p[k] for p in prof) for k in prof[0] if k not in ('hits','neg')}
    total['hits']={k:sum(p['hits'][k] for p in prof) for k in prof[0]['hits']}
    total['neg']={}
    for k in prof[0]['neg']:
        rows=[p['neg'][k] for p in prof]
        total['neg'][k]={}
        for z in rows[0]:
            values=[r[z] for r in rows if r[z] is not None]
            # No interval or equal-image mean if a whole stratum has no observation.
            if not values or (z=='mean' and len(values)!=len(rows)):
                total['neg'][k][z]=None
            else:
                total['neg'][k][z]={'mean':mean,'peak':max}.get(z,sum)(values)
    return total


def aggregate_pairs(cases,key):
    pairs=[c['pairs'][key] for c in cases]
    out={k:[c['index'] for c,r in zip(cases,pairs) if r[k]]
         for k in ('loss','harm','failed','gained','repaired')}
    for k in ('local','joint'):
        out[k]=interval(tuple(r[k] for r in pairs))
    for k in ('positive','negative'):
        out[k]={}
        for field in pairs[0][k]:
            vals=[r[k][field] for r in pairs]
            out[k][field]={}
            for z in vals[0]:
                values=tuple(r[z] for r in vals)
                if z=='delta':
                    out[k][field][z]=None if None in values else interval(values)
                else:
                    out[k][field][z]=sum(values)
    return out


def decision(cases,pair):
    valid=[i for i in pair['gained'] if cases[i-1]['work']['U']['extra']>0]
    flags=dict(complete=all(c['profiles']['U']['neg']['all']['valid']==10 for c in cases),
               support=len(pair['failed'])>=2,multiple=len(valid)>=2,
               reliable=all(c['profiles']['U']['reliable'] for c in cases),
               loss_free=not pair['loss'],no_added_harm=not pair['harm'])
    return valid,dict(flags,advance=all(flags.values()))


def diagnostic(data):
    """Descriptive only, after fixing the gate. Each comparison uses one paired question."""
    events=data['events']
    out={}
    for family in ('probe','held','official','all'):
        rows=[r['arms'] for r in events
              if (r['role'] in HELD if family=='all' else r['role']==family)]
        missed=[(r['BV'],r['U']) for r in rows if not r['BV']['hit']]
        same=[(a['path'],b['path']) for a,b in missed
              if a['path']['prefix']==b['path']['prefix']<a['path']['size']]
        out[family]=dict(missed=len(missed),
            longer=sum(a['path']['prefix']<b['path']['prefix'] for a,b in missed),
            shorter=sum(a['path']['prefix']>b['path']['prefix'] for a,b in missed),
            same_error=len(same),better_gap=sum(a['margin']<b['margin'] for a,b in same),
            complete_token=sum(not a['matches'] and b['matches'] for a,b in missed),
            gain=sum(b['hit'] for a,b in missed),
            loss=sum(r['BV']['hit'] and not r['U']['hit'] for r in rows),
            equal_answers=sum(a['group']==b['group'] for a,b in missed))
    return out


def reference_audit(events):
    """Report a sensitivity check, without dropping rows from the frozen gate."""
    negative=[e for e in events if e['role'] in NEG]
    missing=[e for e in negative if 'base_count' in e]
    disputed=[e for e in negative if 'archived_length' in e]
    agreed=[e['arms'] for e in negative if 'base_count' not in e and 'archived_length' not in e]
    return dict(full=len(negative),incomplete=len(missing),archive_disagreement=len(disputed),
         compatible=len(agreed),good={a:sum(r[a]['passes'] for r in agreed) for a in METHODS},
         over={a:sum(r[a]['delta']>.001 for r in agreed) for a in METHODS},
         new_over=sum(r['U']['delta']>.001>=r['BV']['delta'] for r in agreed),
         removed_over=sum(r['BV']['delta']>.001>=r['U']['delta'] for r in agreed),
         new_failure=sum(r['BV']['passes'] and not r['U']['passes'] for r in agreed),
         repaired=sum(r['U']['passes'] and not r['BV']['passes'] for r in agreed))


def report(data):
    assert data['prereg']==PREREG and len(data['fit'])==20
    assert Counter(e['role'] for e in data['events'])==PANEL
    assert data['runtime']['sources']==20 and data['runtime']['paired_answers']==2392
    assert data['runtime']['training_prefixes']==80 and data['runtime']['test_prefixes']==180
    assert data['runtime']['elapsed']<43200
    cases=[]
    for i,records in enumerate(data['fit']):
        assert [r['arm'] for r in records]==list(ARMS)
        b,u=records
        assert b['baseline']==u['baseline'] and b['index']==u['index']==i
        assert b['first']==u['first']
        events=[e for e in data['events'] if e['index']==i]
        validate_events(events)
        pos,neg=groupings(events)
        profiles={a:profile(pos,neg,a) for a in METHODS}
        pairs={a+' vs '+b:compare(pos,neg,profiles,a,b) for a,b in CONTRASTS}
        cases.append(dict(index=i+1,profiles=profiles,pairs=pairs,
                    work={r['arm']:work(r) for r in records}))
    totals={a:aggregate_profiles(cases,a) for a in METHODS}
    pairs={a+' vs '+b:aggregate_pairs(cases,a+' vs '+b) for a,b in CONTRASTS}
    qualified,gate=decision(cases,pairs['U vs BV'])
    return dict(cases=cases,totals=totals,pairs=pairs,qualified=qualified,gate=gate,
                diagnostic=diagnostic(data),reference_audit=reference_audit(data['events']))


if __name__=='__main__':
    print(json.dumps(report(json.loads(Path(sys.argv[1]).read_text())),indent=2,allow_nan=False))
