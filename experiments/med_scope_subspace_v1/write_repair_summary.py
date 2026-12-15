"""Public stdlib-only verification and paired counts, with no model or private inputs.

python3 -m experiments.med_scope_subspace_v1.write_repair_summary reports/med_scope_subspace_v1_20261128
"""
from collections import Counter
from functools import lru_cache
from math import isclose, sqrt
from pathlib import Path
from random import Random
from statistics import mean
import json
import sys

from .task_cone20_summary import (METHODS, PANEL, NEG, DAMAGE, validate_events, profile,
                                  compare, groupings, aggregate_profiles, within)

REG='937a7ea58f756e75a2b940fb1eeed2bb664104ac'
IDS=(0,4,8,9,13,14)
LOW=sorted((*IDS,6))
T1=('blur','contrast','crop','noise')
AUX=(*T1,'cross_conflict','cross_aligned','cross_nogold')
BASES=('A','BV','U','med','mdu')


def check_trigger(data,old):
    stage=data['measurements']
    eligible,possible,flags,details=[],[],[],[]
    for i,src,r in zip(IDS,data['training'],stage['rows'],strict=True):
        assert i==src['index']==r['index']
        prefix=src['prefix']
        assert len(prefix)==(2 if i==8 else 1)
        assert all(1<c['tokens']<1024 and c['ok']==(c['teacher']==0 or c['cached']==0)
                   for c in prefix)
        assert sum(c['ok'] for c in prefix)==len(r['questions'])
        assert len(r['min_margins'])==6 and min(r['min_margins'])>0
        for fit in src['fit']:
            arm=fit['arm']
            prev,=[z for z in old['fit'][i] if z['arm']==arm]
            assert fit['attempted']==len(prev['windows'])
            assert fit['accepted']==sum(w['passed'] for w in prev['windows'])
            values=r['verified'][arm]
            assert within(values['old']) and values['bound_error']<=1.e-10
            assert max(abs(u-v) for u,v in zip(values['old'],prev['terminal'],strict=True))<=1.e-10
        assert [a['arm'] for a in src['fit']]==['BV','U']
        active=0
        ok=True
        for j,q in enumerate(r['questions']):
            u,b=q['u'],q['bv']
            assert u==r['verified']['U']['new'][j] and b==r['verified']['BV']['new'][j]
            target=min(.0005,max(0.,b))
            excess=u-target
            radius=r['radius']
            assert q['radius']==radius and q['cap']==target and q['excess']==excess
            assert q['hard']==(u>.0005+1.e-9) and q['trigger']==(excess>1.e-9)
            lower=None
            if q['trigger'] and q['grad']>1.e-12 and q['dual_sq']>0:
                lower=excess/sqrt(q['dual_sq'])
                assert isclose(q['lower'],lower,rel_tol=1.e-10)
                if q['gv']>0 and radius>0:
                    assert isclose(q['scalar_fraction'],excess/q['gv'])
                    assert isclose(q['cost_ratio'],(q['gv']/radius)**2/q['dual_sq'])
                    assert q['cost_ratio']<=1+1.e-8
            else:
                assert q['lower'] is None
            feasible=lower is not None and radius>0 and lower<=radius*(1+1.e-7)
            assert feasible==q['viable']
            if q['trigger']:
                active+=1
                ok &= feasible
            details.append(dict(q,source=i+1))
        viable=active>0 and ok
        if viable:
            eligible.append(i+1)
            if i!=9:
                possible.append(i+1)
        flags.append(dict(index=i,valid=len(r['questions']),triggered=active,
                          viable=viable,joint_possible=viable and i!=9))
    assert flags==stage['flags'] and stage['advance']==(len(possible)>=2)
    assert data['runtime']['reason']==('completed' if stage['advance'] else 'stop_training_gate')
    return dict(n=len(details),triggered=sum(x['trigger'] for x in details),
                hard=sum(x['hard'] for x in details),eligible=eligible,possible=possible,
                advance=stage['advance'],details=details)


def check_choices(data):
    cases={}
    for row,t,f,i in zip(data['choices'],data['measurements']['rows'],
                         data['measurements']['flags'],IDS,strict=True):
        assert row['index']==i and set(row['arms'])=={'B','C'}
        eligible=True
        for arm,v in row['arms'].items():
            trials=v['trials']
            assert (v['status']=='accepted')==v['accepted']
            if not f['viable']:
                assert not trials and not v['accepted']
                assert v['status']==('unavailable' if not f['valid'] else
                                     'unreachable' if f['triggered'] else 'no_trigger')
            else:
                assert 0<len(trials)<=(65 if arm=='B' else 16)
                assert v['forwards']<=2000 and v['backwards']<=4096
            bounds=[.001]*5+[.0005]*6+[q['cap'] for q in t['questions']]
            for n,tr in enumerate(trials,1):
                assert tr['attempt']==n
                if arm=='B':
                    assert tr['alpha']==1-(n-1)/64.
                if 'values' not in tr:
                    assert arm=='C' and n==len(trials) and not v['accepted']
                    continue
                excess=max(a-b for a,b in zip(tr['values'],bounds,strict=True))
                assert abs(excess-tr['max_excess'])<=1.e-12
                assert tr['passed']==(excess<=1.e-9 and tr['gap']>=-1.e-5 and
                                     tr['radius_ratio']<=1+1.e-6)
                assert (tr.get('greedy_hits')==6)==(n==len(trials) and v['accepted'])
            eligible &= v['accepted']
        c=row['arms']['C']
        direction=eligible and c['trials'][-1]['movement']>0 and c['trials'][-1]['orthogonal']>1.e-6
        cases[i]=dict(arms=row['arms'],direction=direction,
                      failed=bool(f['triggered'] and not c['accepted']))
    return cases


def interval(v):
    """Image-weighted rates, paired percentile bootstrap."""
    if len(set(v))==1:
        return [v[0]]*3
    return _interval(tuple(v))


@lru_cache(maxsize=1)
def draws():
    rng=Random(20261215)
    return [tuple(rng.choices(range(20),k=20)) for _ in range(20000)]


@lru_cache(maxsize=128)
def _interval(values):
    assert len(values)==20
    obs=sorted(sum(values[k] for k in idx)/20 for idx in draws())
    def q(p):
        raw=p*(len(obs)-1)
        idx=int(raw)
        return obs[idx]+(obs[idx+1]-obs[idx])*(raw-idx)
    return [mean(values),q(.025),q(.975)]


def validate_news(r,src,role):
    assert isinstance(r['group'],int) and 0<=r['group']<6
    if role in NEG:
        assert r['new_change']==(src['med']['same'] and not r['same'])
        assert r['damaged']==(role=='hold' and (src['med']['hit'] or src['mdu']['hit'])
                               and not r['hit'])
        if src['med']['kl'] is not None:
            assert abs(r['delta']-(r['kl']-src['med']['kl']))<1.e-12
            assert r['passes']==(r['delta']<=.001 and not r['new_change']
                                 and not r['damaged'] and not r['cap'])
        else:
            assert r['kl'] is None and r['delta'] is None and not r['passes']
    for old in src.values():
        if old['group']==r['group']:
            assert all(old[k]==r[k] for k in ('hit','cap'))
            if role in NEG:
                assert old['same']==r['same']


def merged(data,old,choices):
    assert Counter(e['role'] for e in old['events'])==PANEL
    def key(e):
        return e['index'],e['role'],e['number']
    update={key(e):e['arms'] for e in data.get('main',[])}
    assert len(update)==len(data.get('main',[]))
    for i in range(20):
        previous=[e for e in old['events'] if e['index']==i]
        validate_events(previous)
        hard,=[e for e in previous if e['role']=='practice']
        weak=hard['arms']['med']['path']['minimum']<1
        assert weak==(i in LOW)
        changes=i in choices and any(v['accepted'] for v in choices[i]['arms'].values())
        events=[]
        for e in previous:
            a=e['arms']['U' if weak else 'BV']
            arms=dict(e['arms'],A=a)
            if choices:
                if changes:
                    new=update.pop(key(e))
                    for label in ('B','C'):
                        r=new[label]
                        validate_news(r,e['arms'],e['role'])
                        if not choices[i]['arms'][label]['accepted']:
                            assert r['group']==a['group'] and r['hit']==a['hit']
                            if e['role'] in NEG:
                                assert r['kl']==a['kl']
                        arms[label]=r
                else:
                    arms.update(B=a,C=a)
            events.append(dict(e,arms=arms))
        yield events
    assert not update


def aggregate(cases,name):
    items=[c['pairs'][name] for c in cases]
    result={k:[c['source'] for c,r in zip(cases,items,strict=True) if r[k]]
            for k in ('harm','loss','gained','repaired')}
    for k in ('probe','all','held','official'):
        v=[r['positive'][k] for r in items]
        result[k]={z:sum(x[z] for x in v) for z in ('gain','loss','changed')}
        if k in ('probe','all'):
            result[k]['interval']=interval([r['delta'] for r in v])
    for field in ('all','new_same','cross'):
        v=[r['negative'][field] for r in items]
        label='locality' if field=='all' else field
        result[label]={z:sum(x[z] for x in v) for z in (*DAMAGE,'fixed','gain','changed')}
        if field=='all':
            result[label]['strict_interval']=interval([(r['gain']-r['loss'])/r['n'] for r in v])
            result[label]['over_interval']=interval([(r['new_over']-r['fixed'])/r['valid'] for r in v])
    result['joint_interval']=interval([r['joint'] for r in items])
    return result


def auxiliary(data):
    group=data['aux']
    assert Counter(r['role'] for r in group)==dict(
        cross_conflict=5,cross_aligned=8,cross_nogold=5,**dict.fromkeys(T1,6))
    assert {(x['index'],x['number']) for x in group}=={(i,j) for i in IDS for j in range(7)}
    for i in IDS:
        assert sorted(x['role'] for x in group if x['index']==i and x['role'] in T1)==sorted(T1)
    out={}
    for group_name in ('T1G',*AUX):
        t1=group_name=='T1G'
        v=[row['arms'] for row in group if (row['role'] in T1 if t1 else row['role']==group_name)]
        label='hit' if t1 or group_name in T1 else 'target'
        out[group_name]=dict(n=len(v),**{arm:sum(x[arm][label] for x in v) for arm in ('BV','A','B','C')})
        out[group_name]['caps']={a:sum(x[a]['cap'] for x in v) for a in ('BV','A','B','C')}
    return out


def describe_transfer(panels,choices):
    """Post-hoc paired changes, calculated only after the registered decision."""
    from statistics import median
    active=[i for i,c in choices.items() if c['arms']['C']['accepted']]
    both=[i for i in active if choices[i]['arms']['B']['accepted']]
    fallback=[i for i in active if i not in both]
    result={}
    for group,indices in (('corrected',active),('both',both),('fallback',fallback)):
        rows=[e for i in indices for e in panels[i]]
        measured=[e['arms'] for e in rows if e['role'] in NEG and
                  e['arms']['med']['kl'] is not None]
        probes=[e for e in rows if e['role']=='probe']
        metrics=dict(sources=[i+1 for i in indices],valid=len(measured),n=len(probes))
        if measured:
            for arm in ('A','B','C'):
                values=[r[arm]['delta'] for r in measured]
                diff=[r['C']['delta']-r[arm]['delta'] for r in measured]
                metrics[arm]=dict(mean=mean(values),median=median(values),
                    over=sum(x>.001 for x in values),C_lower=sum(x<0 for x in diff),
                    C_higher=sum(x>0 for x in diff),C_median_diff=median(diff),
                    hits=sum(e['arms'][arm]['hit'] for e in probes))
        result[group]=metrics
    gains=[]
    exposed=[]
    same=0
    for source,events in enumerate(panels,1):
        for e in events:
            r=e['arms']
            same+=r['A']['group']==r['C']['group']
            if e['role']=='probe' and r['C']['hit'] and not r['B']['hit']:
                gains.append(dict(source=source,number=e['number'],family=e['family'],
                    hits={a:v['hit'] for a,v in r.items()}))
            if (e['role'] in NEG and r['A']['delta'] is not None and
                    r['A']['delta']>.001>=r['BV']['delta']):
                exposed.append(dict(source=source,role=e['role'],number=e['number'],
                    delta={a:r[a]['delta'] for a in ('BV','A','C')},
                    strict={a:r[a]['passes'] for a in ('BV','A','C')},
                    lost_base_from_med=r['med']['same'] and not r['C']['same']))
    return dict(result,same_A_C=same,C_B_gains=gains,prior_new_excess=exposed)


def report(data,old):
    assert data['prereg']==REG
    gate=check_trigger(data,old)
    advance=gate['advance']
    assert advance==all(k in data for k in ('main','aux','choices'))
    choices=check_choices(data) if advance else {}
    active=(*BASES,'B','C') if advance else BASES
    names=['A-BV','A-mdu','U-BV']
    if advance:
        names+=['B-BV','C-BV','C-B','C-A','B-A','C-mdu']
    cases=[]
    panels=list(merged(data,old,choices))
    for i,events in enumerate(panels):
        pos,neg=groupings(events)
        profiles={a:profile(pos,neg,a) for a in active}
        pairs={k:compare(pos,neg,profiles,*k.split('-')) for k in names}
        cases.append(dict(source=i+1,profiles=profiles,pairs=pairs))
    totals={a:aggregate_profiles(cases,a) for a in active}
    assert (totals['A']['hits']['probe'],totals['A']['hits']['all'],
            totals['A']['neg']['all']['over'],totals['A']['neg']['all']['good'])==(120,217,23,172)
    pairs={k:aggregate(cases,k) for k in names}
    result=dict(gate=gate,totals=totals,pairs=pairs,cases=cases)
    if not advance:
        result['decision']=dict(status='STOP_SUPPORT',proceed=False)
        return result
    result['aux']=auxiliary(data)
    direction=[i+1 for i,r in choices.items() if r['direction']]
    result['directions']=direction
    criteria={'all_corrections':not any(r['failed'] for r in choices.values()),
              'reliable':totals['C']['reliable']==20}
    for name in ('C-B','C-BV'):
        p=pairs[name]
        p['joint_repairs']=[i for i in p['gained'] if i in direction]
        criteria[name+'_multiple']=len(p['joint_repairs'])>=2
        criteria[name+'_loss_free']=not p['loss']
        criteria[name+'_harm_free']=not p['harm']
    ok=all(criteria.values())
    result['decision']=dict(status='INDEPENDENT_ONLY' if ok else 'STOP_CORRECTION',
                            proceed=ok,criteria=criteria)
    result['descriptive']=describe_transfer(panels,choices)
    return result


def load_all(folder):
    folder=Path(folder)
    return report(*[json.loads((folder/f'MDU_{name}_RESULTS.json').read_text())
                    for name in ('WRITE_REPAIR','TASK_CONE20')])


if __name__=='__main__':
    summary=load_all(sys.argv[1])
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'},indent=2,allow_nan=False))
