"""Audit anonymous counterfactual evaluations and reproduce the registered gates.

Usage: python3 -m experiments.med_scope_subspace_v1.c21_hard_summary result.json prior.json
"""
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean, median
import json
import sys

from .counterfactual_read_summary import IDS, OTHER, MORE, POS, NEG, STRESS, N3, T1, GEN, SETS

REG='5126ea8f84e32ffa95fa4d671abfe30e3cc217b8'
ARMS=('OO','OH','HO','HH')
ALL=('base','med',*ARMS)
BASIC=('retained','probe','general','T1G','same','same_extra','stress','N3','cross_conflict')
TYPES=set("""
prereg cases train_forwards test_forwards generations elapsed peak selection overlap counts
source fit train_gap guards events cache_error forwards background shared prefix_fills prefix_hits
pool strict probes distinct eligible old_match new_match old_sim hard_sim pool_mean
dual_error ridge fit_max guard_max swap_max role target base_path pred parity
rechecked before after missing size error component cosine length values hit prefix nll kl
""".split()) | set(ALL+POS+NEG)


def safe(v):
    if isinstance(v,dict):
        assert set(v)<=TYPES
        for w in v.values():
            safe(w)
    elif isinstance(v,list):
        for w in v:
            safe(w)
    elif isinstance(v,str):
        assert v==REG or v in POS+NEG+('empty','cap')
    else:
        assert type(v) in (int,bool,float) and isfinite(v)


def validate_path(path,anchor):
    assert path['length']>=2 and set(path['values'])==set(ALL)
    assert path['length']<(128 if anchor=='med' else 1024)
    for arm,values in path['values'].items():
        assert 0<=values['prefix']<=path['length'] and type(values['hit']) is bool
        assert values['hit']==(values['prefix']==path['length'])
        assert values['kl']>=-1.e-9 and values['nll']>=0
        if arm==anchor:
            assert abs(values['kl'])<1.e-9


def validate(data,previous):
    safe(data)
    assert data['prereg']==REG and data['generations']==data['overlap']==0
    assert previous['prereg'].startswith('e8e9d07c') and previous['counts']==data['counts']
    assert data['selection']['pool']==330 and data['selection']['strict']==233
    assert data['selection']['probes']<=250 and 4<=data['selection']['distinct']<=28
    assert data['train_forwards']==777 and data['test_forwards']+data['train_forwards']<=12000
    assert sum(c['forwards'] for c in data['cases'])==data['test_forwards']
    events=[]
    for i,c,old in zip(IDS,data['cases'],previous['cases'],strict=True):
        s=c['selection']
        assert s['source']==c['source']==old['source']==i
        assert 4<=s['distinct']<=s['eligible'] and s['new_match']==4
        assert len(s['old_sim'])==len(s['hard_sim'])==4 and s['hard_sim']==sorted(s['hard_sim'],reverse=True)
        assert c['cache_error']==0 and c['train_gap']<1e-4
        assert set(c['fit'])==set(ARMS) and len(c['guards'])==6
        for row in c['fit'].values():
            assert row['ridge']>0 and row['dual_error']<1e-8
        for guard in c['guards']:
            validate_path(guard,'base')
        paths=len(c['guards'])
        for e,prior in zip(c['events'],old['events'],strict=True):
            role=e['role']
            assert role==prior['role'] and role in POS+NEG
            assert ('target' in e)==(role in POS+STRESS)
            assert int('base_path' in e)+int('missing' in e)==int(role in NEG)
            if 'target' in e:
                validate_path(e['target'],'med')
                paths+=1
            if 'base_path' in e:
                validate_path(e['base_path'],'base')
                paths+=1
            assert set(e['pred'])==set(ARMS)
            o=prior['pred']['C21']
            diff=max(abs(e['pred']['OO'][k]-o[k]) for k in ('size','error','cosine','component'))
            assert diff==e['parity']['after'] and diff<=5.e-4
            for key in ('size','error'):
                assert (e['pred']['OO'][key]<=.5)==(o[key]<=.5)
            assert all(v['size']>=0 and v['error']>=0 and abs(v['cosine'])<=1.000001 for v in e['pred'].values())
            events.append(e)
        assert c['prefix_hits']==5*paths and c['prefix_fills']==paths
        assert c['forwards']==6*paths+c['background']+2+sum(e['parity']['rechecked'] for e in c['events'])
    assert len(events)==335 and Counter(e['role'] for e in events)==data['counts']
    return events


def take(events,name):
    return [e for e in events if e['role'] in SETS[name]]


def first(e,a):
    return e['pred'][a]['error' if e['role'] in POS else 'size']


def passes(e,a):
    return first(e,a)<=.5


def match(e,a):
    return e['target']['values'][a]['hit']


def same(e,a):
    return e['base_path']['values'][a]['hit']


def delta(path,a):
    return path['values'][a]['kl']-path['values']['med']['kl']


def over(e,a):
    return delta(e['base_path'],a)>.001


def pair(rows,a,fun):
    pairs=[(fun(e,'OO'),fun(e,a)) for e in rows]
    return dict(n=len(rows),count=sum(y for x,y in pairs),gained=sum(y and not x for x,y in pairs),
                lost=sum(x and not y for x,y in pairs))


def score(rows,a):
    out=dict(n=len(rows))
    if not rows:
        return out
    if a in ARMS:
        out.update(screen=pair(rows,a,passes),median=median(first(e,a) for e in rows),
                   flipped=sum(e['pred'][a]['component']<0 for e in rows))
    if 'target' in rows[0]:
        assert all('target' in e for e in rows)
        out.update(target=pair(rows,a,match),
                   nll=mean(e['target']['values'][a]['nll'] for e in rows),
                   first_wrong=sum(e['target']['values'][a]['prefix']==0 for e in rows))
    if rows[0]['role'] in NEG:
        eligible=[e for e in rows if 'base_path' in e]
        out['valid']=len(eligible)
        if eligible:
            inc=[delta(e['base_path'],a) for e in eligible]
            out.update(excess=pair(eligible,a,over),base=pair(eligible,a,same),
                       absolute=mean(e['base_path']['values'][a]['kl'] for e in eligible),
                       delta=mean(inc),median_delta=median(inc),peak=max(inc))
    return out


def guard(cases,arm):
    target=[e['target']['values'][arm]['kl'] for c in cases for e in take(c['events'],'retained')]
    other=[delta(p,arm) for c in cases for p in c['guards']]
    return dict(pos_n=len(target),ind_n=len(other),pos_high=max(target),ind_high=max(other),
                pos_fail=sum(x>.001+1e-9 for x in target),ind_fail=sum(x>.0005+1e-9 for x in other))


def summary(data,previous):
    events=validate(data,previous)
    cases=data['cases']
    table={a:{k:score(take(events,k),a) for k in SETS} for a in ALL}
    sources={c['source']:{a:{k:score(take(c['events'],k),a) for k in BASIC} for a in ARMS}
             for c in cases}
    seals={a:guard(cases,a) for a in ARMS}
    gates={}
    for a in ARMS:
        x,b=table[a],table['OO']
        improved=[i for i,rows in sources.items() if
                  rows[a]['cross_conflict'].get('screen',{}).get('count',0)>
                  rows['OO']['cross_conflict'].get('screen',{}).get('count',0)]
        screen=dict(conflict=x['cross_conflict']['screen']['count']>=6 and
                    x['cross_conflict']['screen']['count']>b['cross_conflict']['screen']['count'],
                    sources=len(improved)>=2,retained=x['retained']['screen']['count']==35)
        for k in ('probe','general','T1G','same','same_extra'):
            screen[k]=x[k]['screen']['count']>=b[k]['screen']['count']
        paths=dict(conflict=x['cross_conflict']['target']['count']<b['cross_conflict']['target']['count'],
                   retained=x['retained']['target']['lost']==0,
                   train=seals[a]['pos_fail']==seals[a]['ind_fail']==0)
        for k in ('probe','general','T1G'):
            paths[k]=x[k]['target']['count']>=b[k]['target']['count']
        for k in ('same','same_extra'):
            paths[k]=x[k]['excess']['gained']==0
        gates[a]=dict(screen=screen,paths=paths,improved=improved,
                      passed=all(screen.values()) and all(paths.values()))
    return dict(table=table,sources=sources,guards=seals,gates=gates,passed=gates['OH']['passed'])


def historical(data,reference,extra):
    """Audit previously published measurements without changing the analysis set."""
    assert len(reference['events'])==598 and len(extra['extra'])==98
    goal,base,kl_gap=[],[],[]
    secondary={'repaired':[],'newly_over':[]}
    for case in data['cases']:
        i=case['source']-1
        main=[x for x in reference['events'] if x['index']==i]
        stress=[x for x in extra['extra'] if x['index']==i]
        assert len(stress)==14 and len(main)+len(stress)+4==len(case['events'])
        for e,r in zip(case['events'][:-4],main+stress,strict=True):
            assert e['role']==r['role']
            med=r['arms']['med']
            if 'target' in e:
                key='matches' if 'matches' in med else 'target'
                goal.append(med[key]==match(e,'med'))
            if 'base_path' in e:
                kl_gap.append(abs(med['kl']-e['base_path']['values']['med']['kl']))
                base.append(med['same']==same(e,'med'))
            u,b=r['arms']['U'],r['arms']['BV']
            if e['role']=='probe' and u['hit'] and not b['hit']:
                secondary['repaired'].append(e)
            if e['role'] in OTHER and b['delta'] is not None and u['delta']>.001>=b['delta']:
                secondary['newly_over'].append(e)
    assert len(secondary['repaired'])==5 and len(secondary['newly_over'])==19
    return dict(med_kl_max_gap=max(kl_gap),base_n=len(base),base_agreed=sum(base),
                target_n=len(goal),target_agreed=sum(goal),
                subsets={k:{a:score(v,a) for a in ('med',*ARMS)} for k,v in secondary.items()})


CHECK='7cc45c1984f4f418a8e3dd69d76b67618194243d'


def verification(qa,data):
    allowed=set(ARMS)|set("""
commit rows forwards generations peak elapsed source length embedding_gap med_error med_logits
base med dense arms prefix expected nll_gap start_ratio later_ratio start_component later_component
start_margin later_margin fork_ratio fork_component fork_margin base_margin med_margin
""".split())
    def verify(x):
        if type(x) is dict:
            assert set(x)<=allowed
            for v in x.values():
                verify(v)
        elif type(x) is list:
            for v in x:
                verify(v)
        else:
            assert x==CHECK or (type(x) in (int,float) and isfinite(x))
    verify(qa)
    assert qa['commit']==CHECK and qa['generations']==0 and qa['forwards']==105
    assert data['train_forwards']+data['test_forwards']+qa['forwards']<=12000
    checks=[]
    for r,c in zip(qa['rows'],data['cases'],strict=True):
        q=c['events'][0]['target']
        assert r['source']==c['source'] and r['length']==q['length']
        assert set(r['arms'])==set(ARMS) and r['embedding_gap']<1e-5 and r['med_error']<1.e-4
        for arm in ('base','med','dense',*ARMS):
            z=r['arms'][arm] if arm in ARMS else r[arm]
            assert z['expected']==q['values']['med' if arm=='dense' else arm]['prefix']
            checks.append(z)
    metrics={}
    for arm in ARMS:
        cases=[r['arms'][arm] for r in qa['rows']]
        keys=('start_ratio','later_ratio','start_component','later_component','fork_ratio',
              'fork_component','fork_margin','med_margin','base_margin')
        metrics[arm]={k:median(s[k] for s in cases if k in s) for k in keys if any(k in s for s in cases)}
        metrics[arm]['diverged']=sum('fork_ratio' in s for s in cases)
    return dict(checked=len(checks),same_prefix=sum(z['prefix']==z['expected'] for z in checks),
           max_nll_error=max(z['nll_gap'] for z in checks),
           max_med_error=max(r['med_error'] for r in qa['rows']),
           max_med_logits=max(r['med_logits'] for r in qa['rows']),metrics=metrics)


if __name__=='__main__':
    args=[json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
    result=summary(*args[:2])
    if len(args)>2:
        result['historical']=historical(args[0],*args[2:4])
    if len(args)>4:
        result['verification']=verification(args[4],args[0])
    print(json.dumps(result,allow_nan=False,indent=2))
