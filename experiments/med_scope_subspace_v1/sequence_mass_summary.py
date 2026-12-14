"""Anonymous full-denominator replay. Pure standard library, including paired intervals."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys

from .sequence_mass_data import read, PREREG
from .task_cone20_summary import groupings, profile, compare, HELD, NEG, DAMAGE, PANEL, work

BASE=('med','mdu','BV','U','same','vote','target')
FULL=BASE+('limited','mass')
MATCHED=('BV','U','target','limited','mass','mdu','alt_target','alt_limited','alt_mass')


@lru_cache(maxsize=8)
def samples(n):
    g=Random(20261214)
    return [g.choices(range(n),k=n) for _ in range(20000)]


@lru_cache(maxsize=512)
def paired(values):
    n=len(values)
    if n==0:
        return None
    if len(set(values))==1:
        return [float(values[0])]*3
    draws=sorted(sum(values[i] for i in js)/n for js in samples(n))
    def quantile(q):
        z=q*(len(draws)-1)
        i=int(z)
        return draws[i]+(z-i)*(draws[i+1]-draws[i])
    return [mean(values),quantile(.025),quantile(.975)]


def select(r,a,flags,info):
    """Choose one distribution per query. The lookup uses no correctness labels."""
    if a in ('med','mdu','BV','U'):
        return a,None
    if a in ('same','vote'):
        use=(not r['U']['cap'] and r['BV']['group']!=r['U']['group'] and
             (a=='same' or r['U']['group']==r['mdu']['group']))
        return ('U' if use else 'BV'),None
    key,arm=(a[4:],'mdu') if a.startswith('alt_') else (a,'U')
    assert key in ('target','limited','mass')
    if not flags[arm]:
        return 'BV',None
    if key=='target':
        return arm,None
    assert info is not None
    record=info['values'][arm]
    if not record['accepted']:
        return 'BV',None
    assert record['verified'] and record['valid']
    if key=='mass' and r[arm].get('kl') is not None:
        return arm,record['cost']['projected']
    return arm,None


def adapt(r,a,flags,info):
    choice,cost=select(r,a,flags,info)
    v=dict(r[choice])
    if cost is not None:
        assert r[choice]['kl'] is not None and cost>=-1e-10
        d=cost-r['med']['kl']
        v.update(kl=cost,delta=d,passes=bool(d<=.001 and not v['cap']
                      and not v['damaged'] and not v['new_change']))
    return v


def main_rows(old,audit,details,ids,methods):
    counts=Counter()
    out=[]
    for e,(i,j,u,m) in zip(old['events'],audit['switches'],strict=True):
        assert e['index']==i and counts[i]==j
        counts[i]+=1
        if i not in ids:
            continue
        r=e['arms']
        flags=dict(U=u,mdu=m)
        info=details.get(f'{i}-{j}')
        if info:
            assert set(info['values'])=={a for a in flags if flags[a]}
        arms={**r,**{a:adapt(r,a,flags,info) for a in methods}}
        out.append(dict(e,arms=arms))
    assert sum(counts.values())==598 and len(counts)==20
    return out


def table(events,methods):
    cases=[]
    for i in sorted({e['index'] for e in events}):
        rows=[e for e in events if e['index']==i]
        p,n=groupings(rows)
        sc={a:profile(p,n,a) for a in methods}
        def vs(a,b):
            return compare(p,n,sc,a,b)
        pairs={a:vs(a,'BV') for a in methods}
        cases.append(dict(index=i,sc=sc,pairs=pairs))
    totals={}
    for a in methods:
        profiles=[x['sc'][a] for x in cases]
        delta=[x['pairs'][a] for x in cases]
        def hit(name):
            return sum(s['hits'][name] for s in profiles)
        costs=[e['arms'][a] for e in events if e['role'] in NEG and e['arms'][a]['kl'] is not None]
        totals[a]=dict(
            hits={k:hit(k) for k in ('probe','all','held','official','fit','native','practice')},
            neg={k:sum(p['neg']['all'][k] for p in profiles)
                 for k in ('n','valid','good','change','over','same','damaged','caps')},
            negative_vs_bv={k:sum(r['negative']['all'][k] for r in delta)
                 for k in (*DAMAGE,'fixed','changed','gain')},
            positive_vs_bv={key:{k:sum(r['positive'][key][k] for r in delta)
                  for k in ('gain','loss','changed')} for key in ('all','probe')},
            kl=mean(s['kl'] for s in costs),increase=mean(s['delta'] for s in costs),
            joint=sum(p['joint'] for p in profiles),legacy_loss=sum(p['legacy_loss'] for p in profiles),
            reliable=all(p['reliable'] for p in profiles),
            eligible=[x['index'] for x in cases if x['pairs'][a]['gained']],
            paired_probe=paired(tuple(r['positive']['probe']['delta'] for r in delta)),
            paired_over=paired(tuple(r['negative']['all']['new_over']-r['negative']['all']['fixed'] for r in delta)),
            paired_kl=paired(tuple(r['negative']['all']['delta'] for r in delta)))
    return dict(totals=totals,cases=cases)


def without_model(old,audit):
    assert Counter(e['role'] for e in old['events'])==PANEL
    primary=audit['audits'][2]
    assert primary['panel']==67
    assert primary['all_active']==[[i,j] for i,j,u,m in audit['switches'] if u]
    by=Counter()
    for e,(i,j,u,m) in zip(old['events'],audit['switches'],strict=True):
        if e['role'] in NEG and u:
            assert [i,j] in primary['active']
            by['negative']+=1
        if u:
            by[e['role']]+=1
    assert by['negative']==len(primary['active'])
    result=table(main_rows(old,audit,{},range(20),BASE),BASE)
    result['by_role']=dict(by)
    return result


def cost_pairs(rows,a,b):
    gains=losses=0
    deltas=[]
    for r in rows:
        x,y=r['arms'][a],r['arms'][b]
        assert x['group']==y['group']
        if x['kl'] is None:
            assert y['kl'] is None
            continue
        gains+=x['delta']<=.001<y['delta']
        losses+=y['delta']<=.001<x['delta']
        deltas.append(x['kl']-y['kl'])
    return dict(fixed=gains,added=losses,n=len(deltas),
                mean=mean(deltas) if deltas else None)


def pressure(items):
    groups={}
    for e in items:
        r=e['arms']
        flags={a:a in e['info']['values'] for a in ('U','mdu')}
        assert flags=={a:(r[a]['target'] and not r['BV']['target']) for a in flags}
        event=dict(e,arms={**r,**{m:adapt(r,m,flags,e['info']) for m in MATCHED}})
        for k in (e['role'],'all'):
            groups.setdefault(k,[]).append(event)
    result={}
    for group,rows in groups.items():
        stats={}
        for name in MATCHED:
            v=[e['arms'][name] for e in rows]
            b=[e['arms']['BV'] for e in rows]
            valid=[r for r in v if r['kl'] is not None]
            pairs=[(x,y) for x,y in zip(v,b,strict=True) if x['kl'] is not None]
            stats[name]=dict(n=len(v),valid=len(valid),copies=sum(x['target'] for x in v),
                new_copy=sum(x['target'] and not y['target'] for x,y in zip(v,b)),
                over=sum(x['delta']>.001 for x in valid),
                new_over=sum(x['delta']>.001>=y['delta'] for x,y in pairs),
                fixed=sum(y['delta']>.001>=x['delta'] for x,y in pairs),
                loss=sum(y['passes'] and not x['passes'] for x,y in zip(v,b)),
                changed=sum(x['group']!=y['group'] for x,y in zip(v,b)),
                lost_base=sum(y['same'] and not x['same'] for x,y in zip(v,b)),
                lost_med=sum(e['arms']['med']['group']==y['group']!=x['group']
                             for e,x,y in zip(rows,v,b)),caps=sum(x['cap'] for x in v),
                kl=mean(x['kl'] for x in valid) if valid else None,
                delta=mean(x['delta'] for x in valid) if valid else None)
        result[group]=dict(stats=stats,vs_switch=cost_pairs(rows,'mass','limited'),
            alt_vs_switch=cost_pairs(rows,'alt_mass','alt_limited'),
            accepted=sum(e['info']['values'].get('U',{}).get('accepted',False) for e in rows))
    return result


def report(old,audit,output):
    assert output['prereg']==PREREG
    subset=output['indices']
    main=main_rows(old,audit,output['main'],range(20),FULL)
    t=table(main,FULL)
    matched=table(main_rows(old,audit,output['main'],subset,MATCHED),MATCHED)
    extra=pressure(output['extra'])
    diff=cost_pairs([v for v in main if v['role'] in NEG],'mass','limited')
    gains=t['totals']['mass']
    effects={i for i,items in enumerate(old['fit']) if work(items[1])['extra']>0}
    qualified=sorted(set(gains['eligible'])&effects)
    changes=[e for e in main if e['role']=='probe' and e['arms']['U']['hit'] and not e['arms']['BV']['hit']]
    assert len(changes)==5
    flags=dict(kept_five=all(e['arms']['mass']['hit'] for e in changes),
               no_loss=not gains['positive_vs_bv']['all']['loss'],original=gains['reliable'],
               multiple=len(qualified)>=2,no_harm=not any(gains['negative_vs_bv'][k] for k in DAMAGE),
               complete=gains['neg']['valid']==200,
               distribution_gain=bool(diff['fixed'] and not diff['added']))
    return dict(main=t,subset=matched,pressure=extra,vs_switch=diff,qualified=qualified,flags=flags,
                advance=False)


if __name__=='__main__':
    root=Path(sys.argv[1])
    src=read(root/'MDU_TASK_CONE20_RESULTS.json')
    audit=read(root/'MDU_SEQUENCE_MASS_AUDIT.json')
    target=root/'MDU_SEQUENCE_MASS_RESULTS.json'
    data=report(src,audit,read(target)) if target.exists() else {'main':without_model(src,audit)}
    print(json.dumps(data,ensure_ascii=False,allow_nan=False))
