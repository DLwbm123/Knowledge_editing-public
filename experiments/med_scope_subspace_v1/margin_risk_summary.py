"""Recompute the five-image decisions from the anonymous release with stdlib."""
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, median
import sys

from .task_cone20_summary import (FAMILIES,HELD,LEGACY,NEG,groupings,
                                  profile,compare,aggregate_profiles)

PREREG='be0154bcd17ad2b99cb3d946f2f5eb7086a3a3dd'
ARMS=('BV','U','S','R')
METHODS=('med','mdu',*ARMS)
EXPECTED=dict(native=5,fit=20,practice=5,held=10,official=19,probe=40,hold=5,
              new_same=30,new_cross=15,twin=5,reserve=5,style=10)
PAIRS=(('R','S'),('R','BV'),('R','U'),('U','BV'),('S','BV'))
LIMITS=[.001]*5+[.0005]*8


@lru_cache(maxsize=1)
def samples():
    rng=Random(20261214)
    return [rng.choices(range(5),k=5) for _ in range(20000)]


@lru_cache(maxsize=512)
def interval(v):
    assert len(v)==5
    if None in v:return None
    if len(set(v))==1:return [v[0]]*3
    draws=sorted(sum(v[k] for k in b)/5 for b in samples())
    def pct(p):
        z=p*(len(draws)-1)
        i=int(z)
        return draws[i]+(z-i)*(draws[i+1]-draws[i])
    return [mean(v),pct(.025),pct(.975)]


def validate(e):
    rows=e['arms']
    assert set(rows)==set(METHODS)
    if e['role']=='probe':
        assert e['family']==FAMILIES[e['number']//2]
    if e['role']=='held':
        assert e['family'] in LEGACY
    groups=set(v['group'] for v in rows.values())
    assert groups==set(range(len(groups)))
    for r in rows.values():
        assert type(r['cap']) is bool
        if e['role'] in NEG or e['role']=='style':
            if 'base_count' in e:
                assert r['kl'] is None and r['delta'] is None and not r['passes']
                continue
            assert abs(r['kl']-rows['med']['kl']-r['delta'])<1.e-12
            assert r['new_change']==(rows['med']['same'] and not r['same'])
            assert r['damaged']==(e['role']=='hold' and
                     (rows['med']['hit'] or rows['mdu']['hit']) and not r['hit'])
            assert r['passes']==(r['delta']<=.001 and not r['cap'] and
                                 not r['new_change'] and not r['damaged'])
        else:
            assert type(r['hit']) is bool and not (r['cap'] and r['hit'])
            p=r['path']
            assert 0<=p['prefix']<=p['size'] and (p['prefix']==p['size'])==(p['minimum']>0)
    if 'parts' in e:
        for a,b in PAIRS:
            c=e['parts'][a+'-'+b]
            assert c['movement']>=-1.e-10
            assert abs(c['linear']+c['movement']-rows[a]['delta']+rows[b]['delta'])<1.e-10


def within(v):
    return len(v)==13 and all(math.isfinite(x) and x<=cap+1.e-9 for x,cap in zip(v,LIMITS))


def work(d):
    ok=[]
    j=0
    w=d['windows']
    for first in range(1,161,10):
        for f in (.9,.5,.25):
            a=w[j]
            j+=1
            assert (first,f)==(a['first'],a['fraction'])
            assert 0<=a['triggered']<=a['tried']<=10 and a['proxy']<=1.e-10
            assert (a['tried']==10)==(a['measured'] is not None)
            assert a['passed']==(a['measured'] is not None and within(a['measured']))
            if a['passed']:
                ok.append(a)
                break
    assert j==len(w) and within(d['terminal'])
    assert d['backwards']==2*sum(a['tried'] for a in w)
    if ok:assert ok[-1]['measured']==d['terminal']
    if d['arm']=='BV':assert all(a['proposal']['extra']==0 for a in ok)
    active=[a['proposal'] for a in ok if a['proposal']['active']]
    actual=[a['proposal'] for a in ok if a['proposal']['extra']>0.]
    if d['arm'] in ('S','R'):
        for a in active:
            s=a['solver']
            assert -1.e-10<=s['common']<=1.+1.e-10 and s['relative']<=1.+1.e-7
            assert s['trust']<=1.+1.e-7 and s['gap']<1.e-9
            assert a['finite_error']<.003 and a['reconstruction']<1.e-7
            if not s['saturated'] and d['arm']=='R':
                assert s['objective']<=s['fixed']['objective']+1.e-11
            for pair in ('proposal','corrected'):
                assert len(a[pair])==8 and max(q['error'] for q in a[pair])<1.e-10
    return dict(before=d['baseline'],after=d['terminal_loss'],seconds=d['seconds'],
                displacement=d['relative_med'],retained=len(ok),attempts=len(w),
                skips=16-len(ok),active=len(active),extra=len(actual),
                nonzero=sum(a['proposal']['written']>0 for a in ok),
                saturated=sum(s.get('solver',{}).get('saturated',False) for s in active),
                free=sum(bool(s.get('solver',{}).get('free')) and not s['solver']['used_ray']
                         for s in actual),
                total_extra=sum(a['extra'] for a in actual),
                negative_peak=max(d['terminal'][5:]),positive_peak=max(d['terminal'][:5]))


def aggregate(cases,key):
    paired=[c['pairs'][key] for c in cases]
    out={z:[c['index'] for c,p in zip(cases,paired) if p[z]]
         for z in ('loss','harm','failed','gained','repaired')}
    for z in ('local','joint'):
        out[z]=interval(tuple(p[z] for p in paired))
    for scope in ('positive','negative'):
        out[scope]={}
        for field in paired[0][scope]:
            values=[p[scope][field] for p in paired]
            out[scope][field]={k:(interval(tuple(r[k] for r in values))
                                   if k=='delta' else sum(r[k] for r in values))
                               for k in values[0]}
    return out


def history(data):
    values=[r for group in data['cross'] for r in group]
    assert len(values)==40 and all(
        sorted((r['parent'],r['form']) for r in group)==[(j,k) for j in range(2) for k in range(4)]
        for group in data['cross'])
    s={}
    for arm in METHODS:
        s[arm]={}
        for h in ('own','fixed'):
            rows=[]
            for k in range(4):
                v=[r[h]['delta'][arm] for r in values if r['form']==k and r[h] is not None]
                rows.append(dict(n=len(v),mean=mean(v) if v else None,median=median(v) if v else None,
                                 peak=max(v,default=None),over=sum(x>.001 for x in v)))
            s[arm][h]=rows
    return s


def drift(data):
    """Use signed sums. A share is undefined when net movement cancels."""
    primary=[e for e in data['events'] if e['role'] in NEG and 'parts' in e]
    out={}
    for a,b in PAIRS:
        key=a+'-'+b
        added=[e for e in primary if e['arms'][a]['delta']>.001>=e['arms'][b]['delta']]
        parts={}
        for name,rows in [('all',primary),('added',added)]:
            if not rows:
                parts[name]=None
                continue
            linear=mean(e['parts'][key]['linear'] for e in rows)
            movement=mean(e['parts'][key]['movement'] for e in rows)
            parts[name]=dict(n=len(rows),linear=linear,movement=movement,
                             share=linear/(linear+movement) if linear+movement else None,
                             higher=sum(e['parts'][key]['linear']>0 for e in rows))
        out[key]=parts
    return out


def convergence(data):
    out={}
    for a in ('S','R'):
        paired=[(i,w) for i,group in enumerate(data['fit'],1) for t in group if t['arm']==a
                for w in t['windows'] if w['proposal'] and 'solver' in w['proposal']]
        for stage in (('fixed',) if a=='S' else ('fixed','free')):
            attempts=[(i,w['passed'],w['first'],w['proposal']['solver'][stage]['status'])
                       for i,w in paired if stage in w['proposal']['solver']]
            out[a+'_'+stage]=dict(all=dict(Counter(k[3] for k in attempts)),
                 accepted=dict(Counter(k[3] for k in attempts if k[1])),
                 exceptions=[(i,start,status) for i,ok,start,status in attempts if ok and status])
    return out


def pool_change(data,old):
    """Descriptive same-image comparison. Both positive rotation and guards changed."""
    assert old['prereg']=='de407974e8a1a8ce18ce14751e11e1b82abe67a8'
    def key(e):return (e['index'],e['role'],e['number'])
    b={key(e):e['arms'] for e in old['events'] if e['index']<5}
    now={key(e):e['arms'] for e in data['events'] if e['role'] not in ('twin','reserve','style')}
    assert set(b)==set(now) and len(b)==149
    out={}
    for a in ('BV','U'):
        stats={}
        for family,scope in [('probe',('probe',)),('held',HELD),('negative',NEG)]:
            rows=[(b[k][a],now[k][a]) for k in b if k[1] in scope]
            good=(lambda r:r['delta']>.001) if family=='negative' else (lambda r:r['hit'])
            stats[family]=dict(old=sum(good(x) for x,y in rows),new=sum(good(y) for x,y in rows),
                   added=sum(good(y) and not good(x) for x,y in rows),
                   removed=sum(good(x) and not good(y) for x,y in rows))
        out[a]=stats
    return out


def report(data):
    assert data['prereg']==PREREG and len(data['fit'])==len(data['cross'])==5
    assert Counter(e['role'] for e in data['events'])==EXPECTED
    assert data['runtime']['paired_answers']==1014
    cases=[]
    for i,rows in enumerate(data['fit']):
        assert len(rows)==4 and all(r['index']==i and r['arm']==a for r,a in zip(rows,ARMS))
        ev=[e for e in data['events'] if e['index']==i]
        for v in ev:validate(v)
        for k,n in EXPECTED.items():
            size=n//5 if k!='official' else (3 if i==2 else 4)
            assert sorted(e['number'] for e in ev if e['role']==k)==list(range(size))
        pos,neg=groupings(ev)
        for k in ('twin','reserve'):
            pos[k]=[e['arms'] for e in ev if e['role']==k]
        neg['style']=[e['arms'] for e in ev if e['role']=='style']
        p={a:profile(pos,neg,a) for a in METHODS}
        pairs={a+'-'+b:compare(pos,neg,p,a,b) for a,b in (*PAIRS,('S','U'))}
        cases.append(dict(index=i+1,profiles=p,pairs=pairs,
                          work={r['arm']:work(r) for r in rows}))
    pairs={key:aggregate(cases,key) for key in cases[0]['pairs']}
    totals={a:aggregate_profiles(cases,a) for a in METHODS}
    qualify={}
    flags=dict(complete=all(totals[a]['neg']['all']['valid']==50 for a in METHODS),
               reliable=totals['R']['reliable']==5)
    for key in ('R-S','R-BV'):
        pp=pairs[key]
        qualify[key]=[i for i in pp['gained'] if cases[i-1]['work']['R']['extra']>0]
        flags[key]=len(qualify[key])>=2 and not pp['loss'] and not pp['harm']
    flags['advance']=all(flags.values())
    return dict(cases=cases,totals=totals,pairs=pairs,gate=flags,qualified=qualify,
                history=history(data),drift=drift(data),convergence=convergence(data))


if __name__=='__main__':
    data=json.loads(Path(sys.argv[1]).read_text())
    value=report(data)
    if len(sys.argv)>2:
        value['pool_change']=pool_change(data,json.loads(Path(sys.argv[2]).read_text()))
    print(json.dumps(value,ensure_ascii=False,allow_nan=False))
