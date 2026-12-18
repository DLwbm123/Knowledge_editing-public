"""Recompute §5.92 from the public anonymous tables on CPU."""
from collections import defaultdict,Counter
from pathlib import Path
import json
import numpy as np

from .cf_decision import REG,SEED,ARMS,BUDGET,choose,calibrate,safe_score
from .blind_scope_core import select,paired
from .scope_direction_summary import group_records,SOURCES
from .scope_factorial_summary import LOCAL
from .distribution_summary import check_event


def boot(rows,diffs):
    if not rows:
        return None
    ids=[r['cluster'] for r in rows]
    _,idx=np.unique(ids,return_inverse=True)
    x=np.asarray(diffs,dtype=float)
    assert len(x)==len(rows) and np.isfinite(x).all()
    weights=np.bincount(idx)
    n=len(weights)
    sampled=np.random.default_rng(SEED).integers(n,size=(10000,n))
    draws=np.bincount(idx,weights=x)[sampled].sum(1)/weights[sampled].sum(1)
    return dict(mean=float(x.mean()),ci=np.quantile(draws,[.025,.975]).tolist(),
                plus=int((x>0).sum()),minus=int((x<0).sum()))


def macro(rows,marks):
    edits=defaultdict(list)
    for r,v in zip(rows,marks,strict=True):
        assert isinstance(v,bool)
        edits[r['edit']].append(v)
    return float(100*np.mean([np.mean(v) for v in edits.values()]))


def legacy(old,dist,cut):
    groups=group_records(*old)
    bounds=old[0]['training']
    past={r['index']:r for r in dist['records']}
    rows=groups['T2G']
    local=[r for tag in LOCAL for r in groups[tag]]
    assert (len(rows),len(groups['native']),len(local))==(571,150,1514)
    assert all(select(r['step'],r['feature'],bounds)['D']=='A' for r in local+groups['native'])
    plans=[]
    for r in rows:
        d=r['step']
        a=select(d,r['feature'],bounds)
        assert a['C']==r['choice']['KD']
        ev={}
        cost=0.
        if a['D']!='A':
            archive=past[r['index']]
            check_event(archive,r)
            assert archive['actions']['P']==a['D'] and all(
                       archive['answers'][k]['same_text'] for k in ('P','B'))
            ev=dict(g=sum(d['positive'])/2.)
            cost=d['cost']['P']
        plans.append(choose(a['D'],a['E'],False,ev,cost,cut))
    def col(k):
        acts=[p[k] for p in plans]
        marks=[r['arms']['A' if v=='A' else 'KD']['core'] for r,v in zip(rows,acts,strict=True)]
        kept=[i for i,(r,v) in enumerate(zip(rows,marks)) if not r['arms']['A']['core'] and v]
        hits=sum(r['arms']['A']['core'] and v for r,v in zip(rows,marks))
        return dict(right=sum(marks),macro=macro(rows,marks),kept=len(kept),right488=hits,
                    split=dict(Counter(acts[i] for i in kept)),actions=dict(Counter(acts)))
    arms={k:col(k) for k in ARMS}
    assert arms['D']['kept']==52 and arms['D']['right488']==488 and arms['E']['kept']==42
    t2l=groups['T2L']
    marks=[r['arms']['A']['core'] for r in t2l]
    return dict(arms=arms,t0=sum(r['arms']['A']['ok'] for r in groups['native']),
                protections=len(local),active=0,t2l=sum(marks),t2l_n=len(marks),macro=macro(t2l,marks))


def table(rows):
    def individual(k):
        x=[(r,r['arms']['A'],r['arms'][k]) for r in rows]
        return dict(on=sum(r['choice'][k]!='A' for r in rows),right=sum(b['ok'] for _,a,b in x),
                    gain=sum(b['ok'] and not a['ok'] for _,a,b in x),
                    loss=sum(a['ok'] and not b['ok'] for _,a,b in x),
                    verified=sum(r.get('audit')==1 and b['ok'] for r,a,b in x),
                    new_copy=sum(b['copy'] and not a['copy'] for _,a,b in x),
                    copy=sum(b['copy'] for _,a,b in x),
                    over=sum(b['delta']>BUDGET for _,a,b in x),
                    max_delta=max((b['delta'] for _,a,b in x),default=None),
                    actions=dict(Counter(r['choice'][k] for r in rows)),
                    cap=sum(b['cap'] for _,a,b in x))
    def within(key,metric):
        def value(r,m):
            b=r['arms'][m]
            if metric=='on':
                return int(r['choice'][m]!='A')
            if metric=='over':
                return int(b['delta']>BUDGET)
            return int(b[metric])
        return boot(rows,[value(r,key[0])-value(r,key[1]) for r in rows])
    return dict(n=len(rows),images=len({r['cluster'] for r in rows}),
                route=sum(r['source'] for r in rows),off=sum(r['off'] for r in rows),
                audit=dict(Counter(str(r.get('audit',0)) for r in rows)),
                arms={k:individual(k) for k in ARMS},
                diff={ab:{t:within(ab,t) for t in ('ok','on','over')} for ab in ('FA','FX','FD','FL')})


def pairs(rows):
    group=defaultdict(dict)
    for r in rows:
        k=r['unit']
        assert k is not None and r['pos'] not in group[k]
        group[k][r['pos']]=r
    units=[(u[True],u[False]) for u in group.values()]
    assert all(p['cluster']==n['cluster'] for p,n in units)
    def counts(strict):
        score={k:[int((p['arms'][k]['ok'] and n['arms'][k]['ok'] and
                       n['arms'][k]['delta']<=BUDGET) if strict else paired(p,n,k))
                    for p,n in units] for k in ARMS}
        return dict(counts={k:sum(col) for k,col in score.items()},
            diff={a+b:boot([p for p,n in units],np.subtract(score[a],score[b]))
                  for a,b in ('FA','FX','FD','FL')})
    return dict(n=len(units),success=counts(False),strict=counts(True))


def decision(rows):
    def get(r,k):
        return not r['off'] and r['ev'][k]>0
    def per(k):
        units=defaultdict(list)
        for r in rows:
            units[r['cluster']].append(r)
        assert all(len(g)==4 for g in units.values())
        return dict(correct=sum(get(r,k)==r['pos'] for r in rows),
                    fp=sum(not r['pos'] and get(r,k) for r in rows),
                    fn=sum(r['pos'] and not get(r,k) for r in rows),
                    perfect=sum(all(get(r,k)==r['pos'] for r in g) for g in units.values()),
                    interaction=float(np.mean([(1 if r['pos'] else -1)*r['ev'][k] for r in rows])))
    return dict(n=len(rows),missing=sum(r['missing'] for r in rows),
                arms={name:per(k) for name,k in zip('LHS',('g','H','S'))})


def bottleneck(r):
    visual,same,target,hard,suffix,n,q,c=r['gate_flags']
    if r['off']:
        return 'off'
    if not r['source']:
        return 'other'
    if not visual:
        return 'visual'
    if not r['expanded']:
        return 'amplitude'
    if not hard:
        return 'already_target_first' if same and target else 'no_switch'
    if not suffix:
        return 'suffix'
    if r['choice']['D']=='A':
        return 'prior_gate'
    if r['choice']['S']=='A':
        return 'selector'
    if r['choice']['R']=='A':
        return 'risk'
    return r['choice']['F']


def rebuild(folder):
    def load(k):
        return json.loads((folder/('MDU_'+k+'_EVENTS.json')).read_text())
    data=load('COUNTERFACTUAL')
    assert data['registration']==REG and (cut:=calibrate(data['cal']))==data['cut']
    assert len(data['cal'])==80 and sum(not r['pos'] for r in data['cal'])==32
    history=legacy([load(k) for k in SOURCES],load('DISTRIBUTION'),cut)
    old=load('BLIND_SCOPE')['records']
    assert len(old)==205
    archive=defaultdict(list)
    singles,grid=[],[]
    for j,r in enumerate(data['records'],1):
        assert r['index']==j
        c=r['choice']
        assert c==choose(c['D'],c['E'],r['pair'],r['ev'],r['cost'],cut)
        if j<=len(old):
            x=old[j-1]
            assert j==x['index'] and all(c[k]==x['choice'][k] for k in 'ADE')
            assert r['pair']==bool(x['pair']) and r['source']==(x['route']=='source')
            r.update(cluster=x['cluster'],unit=x['pair'],pos=x['positive'],
                     arms={k:x['arms']['A' if a=='A' else 'D'] for k,a in c.items()})
            archive[x['queue']].append(r)
        else:
            assert (r['cell'][0]==r['cell'][1])==r['pos']
            assert r['pair']==(r['cell'][0]!=2)
            assert r['flags']['A']['delta']==0. and set(c.values())==set(r['flags'])
            r['arms']={k:r['flags'][a] for k,a in c.items()}
            assert bool(r['audit'])==(r['pos'] and not r['arms']['A']['ok'])
            if r['pair']:
                r['unit']=(r['cluster'],r['cell'][0])
                grid.append(r)
            else:
                singles.append(r)
    assert len(grid)<=96 and len(grid)%4==0 and len(singles)<=89
    historic={}
    for q,items in archive.items():
        historic[q]=dict(negative=table([r for r in items if not r['pos']]))
        if q.startswith('selector'):
            historic[q].update(positive=table([r for r in items if r['pos']]),pairs=pairs(items))
    pos=[r for r in grid if r['pos']]
    neg=[r for r in grid if not r['pos']]
    allpos=singles+pos
    bad=[r for r in allpos if r['audit']==1]
    new=dict(single=table(singles),positive=table(pos),negative=table(neg),
             pooled=table(allpos),verified=table(bad),selector=decision(grid),pairs=pairs(grid),
             reasons=dict(Counter(bottleneck(r) for r in bad)),
             reasons_single=dict(Counter(bottleneck(r) for r in singles if r['audit']==1)),
             reasons_pair=dict(Counter(bottleneck(r) for r in pos if r['audit']==1)),
             base_caps=sum(r['base_cap'] for r in singles+grid))
    risks=data['cal']
    cal={}
    for group,subset in [('single',[r for r in risks if not r['pair']]),
                         ('positive',[r for r in risks if r['pair'] and r['pos']]),
                         ('negative',[r for r in risks if not r['pos']])]:
        cal[group]=dict(n=len(subset),acts=dict(Counter(r['D'] for r in subset)),
                   cap_a=sum(r['cap_a'] for r in subset),cap_d=sum(r['cap_d'] for r in subset),
                   a=sum(r['a'] for r in subset),d=sum(r['d'] for r in subset),
                   over=sum(r['delta']>BUDGET for r in subset),copy=sum(r['copy'] for r in subset),
                   loss=sum(r['loss'] for r in subset))
    negatives=[p['negative']['arms']['F'] for p in historic.values()]+[new['negative']['arms']['F']]
    f=history['arms']['F']
    net=lambda k:new['pooled']['arms'][k]['right']
    gates=dict(preserve=(f['kept'],f['right488'],history['t0'],history['active'])==(52,488,150,0),
        safe=not any(t[k] for t in negatives for k in ('on','over','loss','new_copy')),
        over_a=net('F')>net('A'),over_x=net('F')>net('X'),
        verified=new['verified']['arms']['F']['gain']>0,neg_support=new['negative']['arms']['A']['right']>0)
    # Descriptive decomposition only. No rule or admission is changed here.
    protected=[r for group in archive.values() for r in group if not r['pos']]
    def negatives(rows):
        acts={}
        for k in ARMS:
            pairs=[(r['arms']['A'],r['arms'][k]) for r in rows]
            acts[k]=dict(n=len(rows),on=sum(r['choice'][k]!='A' for r in rows),
                         copy=sum(b['copy'] for a,b in pairs),
                         new_copy=sum(b['copy'] and not a['copy'] for a,b in pairs),
                         loss=sum(a['ok'] and not b['ok'] for a,b in pairs),
                         over=sum(b['delta']>BUDGET for a,b in pairs))
        return acts
    def scaled(rows):
        scores=[(r['ev']['g'],safe_score(r['ev']['g'],r['cost'])) for r in rows
                if r['choice']['D']=='B']
        if not scores:
            return None
        g,u=zip(*scores)
        return dict(n=len(g),raw_median=float(np.median(g)),median=float(np.median(u)),
                    passed=sum(t>cut['limit'] for t in u) if cut['limit'] is not None else None)
    contrasts=dict(negative=negatives(protected+neg),old=scaled(protected),new=scaled(neg),
        cal_median=float(np.median([r['u'] for r in risks if not r['pos'] and r['D']=='B'])),
        different={k:sum(r['choice'][k]!=r['choice']['F'] for r in data['records']) for k in ARMS},
        verified_images=len({r['cluster'] for r in bad if r['arms']['F']['ok']}),
        correct_by_audit={str(code):sum(r['arms']['F']['ok'] and r['audit']==code for r in allpos)
                          for code in (1,2,3)},
        positive_over=dict(Counter(r['choice']['F'] for r in allpos if r['arms']['F']['delta']>BUDGET)))
    return dict(registration=REG,diagnostics=contrasts,cut=cut,cal=cal,history=history,stress=historic,new=new,
                gates=gates,advance=all(gates.values()),usage=data['usage'],elapsed=data['elapsed'],
                reviews=data['reviews'],missing=data['missing'],bytes=data['bytes'],inputs=data['inputs'])


if __name__=='__main__':
    base=Path(__file__).resolve().parents[2]/'reports'/'med_scope_subspace_v1_20261128'
    print(json.dumps(rebuild(base),ensure_ascii=False,allow_nan=False,indent=2))
