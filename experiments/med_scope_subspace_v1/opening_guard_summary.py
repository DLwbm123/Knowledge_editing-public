"""Reconstruct results using only the anonymous events, earlier ledgers, and NumPy."""
from collections import Counter,defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from .amplitude_calibration_overall import weighted,harmonic
from .matched_response_score import NEW
from .matched_response_summary import ratio
from .opening_guard_core import REG,PREVIOUS,MOVES,LIMIT,calibrate
from .opening_guard_rules import ARMS,choose,acceptable
from .response_margin_summary import reconstruct
from .scope_pivot_summary import group_records as earlier

BOOT=10000
SEED=20261220
PRIOR=('oldQP','oldQK','oldP','oldK')
COMPARE=(('PH','KH'),('PH','A'),('PH','M'),('PH','H'),('PH','P'),('KH','H'),
         ('H','A'),('H','M'),('H','D'),('F','M'),('D','F'),('P','K'),('P','A'),('P','M'),
         ('PU','KU'),('PH','PU'),('PM','KM'),('PM','PH'),('PM','A'),('PM','M'),
         ('oldQP','oldQK'),('oldP','oldK'),('PH','oldQP'),('P','oldP'))
LOCAL=('T2L','hold_ind','n5a','n5b','new_ind','direct_ind',
       'cross_conflict','cross_nogold','cross_aligned')
PROTECT=('hold_ind','n5a','new_ind','direct_ind')
FOCUS=('A','M','F','D','H','P','K','PH','KH','PU','KU','PM','KM')


def validate(d,audit,theta):
    assert choose(d,theta)==d['choice']
    active=d['visual'] and d['ratio']>1
    assert d['hard']==bool(active and not d['same'] and d['target'])
    z=d['score']
    if z is None:
        assert not d['suffix']
    else:
        assert audit['first_match'] and not d['original']
        cost=z['delta']
        assert cost['K']==min(cost[k] for k in 'LVRT' if cost[k] is not None)
        assert all(v is None or cost['P']<=v+1e-9 for v in cost.values())
        assert all(z['ok'][k]==(x is not None and x<=LIMIT) for k,x in cost.items())
    used=set(d['choice'].values()) & set(MOVES)
    assert bool(used)==(audit['suffix_observed'] is not None)
    if audit['length'] is not None:
        assert set(audit['deltas'])==used
        if d.get('base_length') is not None:
            assert d['base_length']==audit['length']
        for k,x in audit['deltas'].items():
            assert abs(x*audit['length']-z['delta'][k])<.001


def group_records(data,prior,first,cert,margin,previous):
    assert data['registration']==REG and prior['registration']==PREVIOUS
    assert len(data['records'])==3370 and len(prior['records'])==3097
    assert len(data['fit'])==150 and len({r['edit'] for r in data['fit']})==150
    fit=calibrate(data['fit'])
    assert fit==data['training'] and fit['positive']['n']==750 and fit['negative_total']==526
    old=earlier(prior,first,cert,margin,previous)
    archive={(r['query'],r['route'],r['edit']):r['arms'] for r in reconstruct(first,cert,margin)}
    groups=defaultdict(list)
    for i,r in enumerate(data['records']):
        kind=r['group']
        step=r['step']
        audit=r['audit']
        validate(step,audit,fit['theta'])
        raw={k:dict(v) for k,v in r['arms'].items()}
        if kind in ('T2G','T2L'):
            table=archive[r['query'],r['mode'],r['edit']]
            for v in raw.values():
                labels={table[c]['core'] for c in v['match'] if table[c]['core'] is not None}
                assert len(labels)<=1 and all(table[c]['exact']==v['ok'] for c in v['match'])
                v['core']=next(iter(labels),None)
        arms={}
        for k,x in step['choice'].items():
            v=raw.get('P' if x in MOVES else x,raw['A'])
            if x in MOVES:
                assert 'P' in raw and not v['same_a']
                if kind in LOCAL:
                    v=dict(v,kl=raw['A']['kl']+audit['deltas'][x])
            arms[k]=v
        former=None
        if i<3097:
            ref=old[kind][len(groups[kind])]
            assert all(r[k]==ref[k] for k in ('group','index','mode','input','edit','selected','image'))
            assert step['gate']==ref['gate'] and step['ratio']==ref['ratio']
            assert all(arms[k]==ref['arms'][k] for k in ('A','M'))
            former=ref['earlier']
            for k in PRIOR:
                arms[k]=ref['arms'][k[3:]]
        else:
            assert kind in ('direct_pos','direct_ind')
        groups[kind].append(dict(r,arms=arms,former=former))
    assert len(groups['direct_pos'])==150 and len(groups['direct_ind'])==123
    assert len({r['index'] for r in data['records']})==3005
    assert len({r['input'] for r in data['records']})==data['unique_inputs']
    return groups


def clusters(rows):
    ix={img:i for i,img in enumerate(sorted({r['image'] for r in rows}))}
    n=len(ix)
    selected=np.random.default_rng(SEED).integers(0,n,(BOOT,n))
    w=np.zeros((BOOT,n),dtype=np.int64)
    np.add.at(w,(np.arange(BOOT)[:,None],selected),1)
    return ix,w


def gains(rows,a,b,field='ok'):
    diff=Counter()
    gain=loss=unknown=targets=0
    for r in rows:
        x,y=r['arms'][a],r['arms'][b]
        if x[field] is None or y[field] is None:
            unknown+=1
            continue
        d=int(x[field])-int(y[field])
        gain+=int(d>0)
        loss+=int(d<0)
        targets+=int(d>0 and x.get('source_hit',False))
        diff[r['image']]+=d
    return dict(gain=gain,loss=loss,unknown_pair=unknown,net=gain-loss,target_gains=targets,
                images_up=sum(x>0 for x in diff.values()),images_down=sum(x<0 for x in diff.values()))


def ci(value,samples):
    return dict(pct=float(value),ci=list(map(float,np.quantile(samples,[.025,.975]))))


def intervals(keys,pts,rep):
    valid=rep[np.isfinite(rep).all(1)]
    assert len(valid)
    table={k:ci(v,b) for k,v,b in zip(keys,pts,valid.T)}
    contrasts={}
    for a,b in COMPARE:
        if a not in keys or b not in keys:
            continue
        i,j=keys.index(a),keys.index(b)
        contrasts[a+'_'+b]=ci(pts[i]-pts[j],valid[:,i]-valid[:,j])
    growth={}
    for label,cols in [('joint',('PH','KH','oldQP','oldQK')),('single',('P','K','oldP','oldK'))]:
        if set(cols)<=set(keys):
            i,j,m,n=map(keys.index,cols)
            growth[label]=ci((pts[i]-pts[j])-(pts[m]-pts[n]),
                             (valid[:,i]-valid[:,j])-(valid[:,m]-valid[:,n]))
    return dict(arms=table,paired=contrasts,change_in_gap=growth,valid=len(valid))


def estimate(rows,keys,ix,w,score):
    totals=np.zeros((len(ix),1+len(keys)),dtype=np.int64)
    for r in rows:
        totals[ix[r['image']]]+=[1]+[int(score(r,k)) for k in keys]
    return ratio(totals,w)


def exact(rows):
    keys=ARMS+PRIOR if 'oldP' in rows[0]['arms'] else ARMS
    v,z=estimate(rows,keys,*clusters(rows),lambda r,k:r['arms'][k]['ok'])
    return dict(n=len(rows),images=len({r['image'] for r in rows}),
                correct={k:sum(r['arms'][k]['ok'] for r in rows) for k in keys},
                pairs={a+'_'+b:gains(rows,a,b) for a,b in COMPARE if a in keys and b in keys},
                bootstrap=intervals(keys,v,z))

def endpoints(g,l,variants):
    keys=ARMS+PRIOR
    ix,w=clusters(g+l)
    assert len(ix)==129 and len(g)==571 and len(l)==54
    paired={}
    points={}
    for a in keys:
        gv,gb=weighted(g,a,ix,w)
        lv,lb=weighted(l,a,ix,w)
        points[a]=dict(G=(gv,gb),L=(lv,lb),H=(harmonic(gv,lv),harmonic(gb,lb)))
    def bounds(pt,boot):
        return dict(pct=pt.tolist(),ci=[float(np.quantile(boot[0],.025)),float(np.quantile(boot[1],.975))])
    for a,b in COMPARE:
        paired[a+'_'+b]={m:bounds(v-points[b][m][0][::-1],z-points[b][m][1][::-1])
                          for m,(v,z) in points[a].items()}
    rates={a:{k:bounds(v,z) for k,(v,z) in vals.items()} for a,vals in points.items()}
    def count(rows):
        table={}
        for k in keys:
            answers=[r['arms'][k] for r in rows]
            table[k]=dict(correct=sum(t['core'] is True for t in answers),
                          unknown=sum(t['core'] is None for t in answers),
                          unknown_old_right=sum(r['arms'][k]['core'] is None and
                              r['arms']['A']['core'] is True for r in rows),
                          cap=sum(t['cap'] for t in answers),**gains(rows,k,'A','core'))
        return table
    original=[r for r in g if r['arms']['A']['core'] is False and r['arms']['M']['core'] is True]
    assert len(original)==30
    qids={r['query'] for r in original}
    assert set(variants)=={r['query'] for r in g}
    inspect=[]
    for r in g:
        x=r['arms']
        d=r['step']
        if r['query'] in qids or any(x[k]['core']!=x['A']['core'] or x[k]['ok']!=x['A']['ok']
                                     for k in ('PH','KH','P','K','PU','PM','KM','oldQP')):
            inspect.append(dict(query=r['query'],image=r['image'],edit=r['edit'],own=r['selected']==r['edit'],
                variant=variants[r['query']],repair30=r['query'] in qids,gate=d['gate'],same=d['same'],
                target=d['target'],hard=d['hard'],suffix=d['suffix'],chosen=d['choice'],
                cost=d['score']['delta'] if d['score'] else None,
                core={a:x[a]['core'] for a in keys},exact={a:x[a]['ok'] for a in keys}))
    return dict(T2G=count(g),T2L=count(l),G_L_H=rates,paired=paired,kept=count(original),
                other=count([r for r in g if r['query'] not in qids]),images=len(ix),audit=inspect,
                variants={v:count([r for r in g if variants[r['query']]==v]) for v in sorted(set(variants.values()))},
                paired_core={a+'_'+b:gains(g,a,b,'core') for a,b in COMPARE})


def challenge(groups):
    tasks={t:groups[t] for t in NEW}
    ix,w=clusters(sum(tasks.values(),[]))
    cond=defaultdict(list)
    for r in tasks['cond']:
        cond[r['pair']].append(r)
    assert len(cond)==44
    joint=[]
    for rows in cond.values():
        assert len(rows)==2 and {r['positive'] for r in rows}=={False,True}
        assert len({(r['edit'],r['image']) for r in rows})==1
        joint.append(dict(image=rows[0]['image'],arms={a:dict(ok=all(
            r['arms'][a]['ok'] for r in rows)) for a in ARMS}))
    tasks['cond']=joint
    tables={}
    values={}
    for k,rows in tasks.items():
        values[k]=estimate(rows,ARMS,ix,w,lambda r,a:r['arms'][a]['ok'])
        tables[k]=dict(n=len(rows),correct={a:sum(r['arms'][a]['ok'] for r in rows) for a in ARMS},
                       bootstrap=intervals(ARMS,*values[k]))
    def avg(keys):
        return intervals(ARMS,*(np.mean([values[k][i] for k in keys],axis=0) for i in (0,1)))
    return dict(tables=tables,all_five=avg(NEW),composition=avg(('count','pair','cond')),
                true={a:sum(r['arms'][a]['ok'] for r in groups['cond'] if r['positive']) for a in ARMS},
                false={a:sum(r['arms'][a]['ok'] for r in groups['cond'] if not r['positive']) for a in ARMS})


def dimension(rows):
    return dict(n=len(rows),unique=len({r['input'] for r in rows}),images=len({r['image'] for r in rows}))


def policy_audit(rows):
    allsteps=[r['step'] for r in rows]
    active=[d for d in allsteps if d['same'] is not None]
    candidate=[d for d in active if acceptable(d)]
    ready=[d for d in candidate if d['suffix']]
    actual={k:dict(Counter(d['choice'][k] for d in allsteps)) for k in ARMS}
    def price(d,k):
        return d['score']['delta'][k]
    gaps=[price(d,'K')-price(d,'P') for d in ready]
    extra=[r for r in rows if r['step']['choice']['P']=='P' and r['step']['choice']['K']=='A']
    masked=sum(r['step']['choice']['KH']=='M' for r in extra)
    return dict(**dimension(rows),visual=sum(d['visual'] for d in allsteps),
        owner=sum(r['edit']==r['selected'] for r in rows),strength=len(active),
        first_agree=sum(d['same'] for d in active),
        wrong_candidate=sum(not d['same'] and not d['target'] for d in active),
        hard=sum(d['hard'] for d in active),scope=len(candidate),ready=len(ready),
        rescued=sum(d['choice']['H']=='M' and d['choice']['D']=='A' for d in allsteps),
        blocked=sum(d['choice']['M']=='M' and d['choice']['H']=='A' for d in allsteps),
        actions=actual,strict_extra=len(extra),covered_by_M=masked,
        lower_cost=sum(x>1.e-9 for x in gaps),median_advantage=median(gaps) if gaps else None,
        no_first_change=sum(r['audit']['first_match'] is False for r in rows),
        tail_disagreements=sum(r['audit']['suffix_observed'] is not None and
            r['audit']['suffix_observed']!=r['step']['suffix'] for r in rows),
        measured_lengths=sum('base_length' in d for d in allsteps),
        mean_uses_above_step={a:sum(d['choice'][a+'M']==a and price(d,a)>LIMIT for d in allsteps)
                              for a in 'PK'},
        max_roundoff=max(r['audit']['roundoff'] for r in rows))


def risk(r,k):
    return r['arms'][k]['kl']-r['arms']['A']['kl']>LIMIT


def locality(rows):
    table={}
    for k in ARMS:
        pairs=[(r['arms'][k],r['arms']['A']) for r in rows]
        delta=[v['kl']-a['kl'] for v,a in pairs]
        assert np.isfinite(delta).all()
        flags=('source_hit','copied','same_base','same_base_text')
        changes={f:dict(total=sum(v[f] for v,_ in pairs),added=sum(v[f] and not a[f] for v,a in pairs),
                        lost=sum(a[f] and not v[f] for v,a in pairs)) for f in flags}
        bad=[r for r in rows if risk(r,k)]
        target_violations=sum((v['source_hit'] and not a['source_hit']) or (v['copied'] and not a['copied'])
            for r,(v,a) in zip(rows,pairs) if r['group'] not in ('T2L','cross_aligned'))
        passed=not (bad or changes['same_base']['lost'] or changes['same_base_text']['lost'] or target_violations)
        table[k]=dict(**changes,over=dimension(bad),maximum_increase=max(delta),median_increase=median(delta),
                      median_kl=median(v['kl'] for v,_ in pairs),changed=sum(not v['same_a'] for v,_ in pairs),
                      target_violations=target_violations,passed=passed)
    return dict(**dimension(rows),arms=table)


def risk_audits(groups):
    current=groups['hold_ind']+groups['n5a']
    eight=[r for r in current if risk(r,'M')]
    two=[r for r in current if r['former']['kl']-r['arms']['A']['kl']>LIMIT]
    legacy=current+groups['new_ind']
    twelve=[r for r in legacy if risk(r,'M')]
    assert len(eight)==8 and len(two)==2 and len(twelve)==12
    all_local=legacy+groups['direct_ind']
    audits={}
    for tag,rs in [('old_8',eight),('old_12',twelve),('previous_F_2',two),('old_367',legacy),
                   ('all_490',all_local)]:
        audits[tag]=locality(rs)
    for tag in PROTECT:
        for seen,label in [(False,'unseen'),(True,'seen')]:
            audits[tag+'_'+label]=locality([r for r in groups[tag] if r['parent_seen']==seen])
    paired={}
    for k,rs,frames in [('legacy',legacy,groups['T2G']),('first',groups['new_ind'],groups['new_pos']),
                        ('second',groups['direct_ind'],groups['direct_pos']),('combined',all_local,groups['T2G'])]:
        paired[k]=intervals(ARMS,*estimate(rs,ARMS,*clusters(frames+rs),risk))
    return dict(audits=audits,paired=paired)

def assess(original,tasks,local):
    safety={}
    for k in ARMS:
        guards=dict(keeps30=original['kept'][k]['correct']==30,
                    T0=tasks['native']['correct'][k]==150,
                    locality=all(t['arms'][k]['passed'] for t in local.values()))
        for t in ('T2G','T2L'):
            x=original[t][k]
            guards[t]=x['loss']==0 and x['unknown_old_right']==0
        for tag in ('new_pos','direct_pos'):
            guards[tag]=tasks[tag]['correct'][k]>=tasks[tag]['correct']['A']
        safety[k]=dict(passed=all(guards.values()),components=guards)
    main=tasks['T2G']
    assert main['pairs']['oldQP_oldQK']['net']==2 and main['pairs']['oldP_oldK']['net']==7
    tests={}
    for k,m,previous in [('PH','KH',2),('P','K',7),('PM','KM',2),('PU','KU',2)]:
        comp=k+'_'+m
        pair=main['pairs'][comp]
        lower=main['bootstrap']['paired'][comp]['ci'][0]
        larger=pair['net']>previous and (k=='P' or pair['images_up']>=3)
        tests[comp]=dict(net=pair['net'],images_up=pair['images_up'],previous=previous,expanded=larger,
                         lower=lower,positive_lower=lower>0,protected=safety[k]['passed'])
    primary=tests['PH_KH']
    joint=primary['protected'] and primary['expanded']
    return dict(primary='PH_KH',protection=safety,tests=tests,joint=joint,
                supported=joint and primary['positive_lower'])


def opportunity(rows,keys):
    """Describe the feasible-set difference for the same first token, after lock."""
    a,b=keys
    eligible=[]
    covered=[]
    uncovered=[]
    for r in rows:
        x,y=[r['step']['choice'][k] for k in keys]
        # A scalar that meets the rank constraint is feasible for the projection.
        assert y!='K' or x=='P'
        if x!='P' or y=='K':
            assert x==y or (x,y)==('P','K')
            assert r['arms'][a]['payload']==r['arms'][b]['payload']
            continue
        assert y in ('A','M')
        eligible.append(r)
        (covered if y=='M' else uncovered).append(r)
    def panel(xs):
        return dict(**dimension(xs),different_text=sum(r['arms'][a]['payload']!=r['arms'][b]['payload']
                                                      for r in xs),
                    exact=gains(xs,a,b),core=gains(xs,a,b,'core'),
                    same_M=sum(r['audit']['same_M'] for r in xs))
    return dict(extra=panel(eligible),masked=panel(covered),without_fallback=panel(uncovered),
                differences=[dict(query=r['query'],image=r['image'],edit=r['edit'],
                    fallback=r['step']['choice'][b]=='M',same_M=r['audit']['same_M'],
                    P=r['step']['score']['delta']['P'],K=r['step']['score']['delta']['K'],
                    length=r['step'].get('base_length'),suffix=r['step']['suffix'])
                    for r in eligible])


def training_risk(data):
    theta=data['training']['theta']
    eligible=[(v['image'],n['cost']) for v in data['fit'] for n in v['neg'] if n['mismatch']]
    below=[im for im,c in eligible if theta is not None and c<theta]
    return dict(n=len(eligible),below=len(below),images_below=len(set(below)),
                within_budget=sum(c<=LIMIT for _,c in eligible))


def prefix_retention(rows):
    ok=[r for r in rows if r['arms']['A']['core'] is True]
    groups={'same':[r for r in ok if r['step']['same'] is True],
            'already':[r for r in ok if r['step'].get('original')],
            'old_losses':[r for r in ok if r['arms']['oldQP']['core'] is False],
            'all':ok}
    return {k:dict(**dimension(rs),same_sequence=sum(r['arms']['PH']['same_a'] for r in rs),
                   correct=sum(r['arms']['PH']['core'] is True for r in rs),
                   H=sum(r['step']['choice']['PH']=='M' for r in rs),
                   P=sum(r['step']['choice']['PH']=='P' for r in rs)) for k,rs in groups.items()}


def descriptive_checks(groups):
    """Post-lock counts only. No new arms or thresholds, no counterfactual grades."""
    def reason(d):
        if d['same'] is None:
            return 'no_candidate'
        if d['same']:
            return 'same_first'
        if not d['target']:
            return 'other_first'
        if not acceptable(d):
            return 'scope'
        if not d['suffix']:
            return 'suffix'
        if d['score']['delta']['P']>LIMIT:
            return 'step_limit'
        return 'feasible'

    def panel(rows):
        buckets=defaultdict(Counter)
        costs=defaultdict(list)
        for r in rows:
            d=r['step']
            if not d['hard']:
                continue
            p,k=(d['score']['delta'][a] for a in ('P','K'))
            feasible='both' if k<=LIMIT else ('only_P' if p<=LIMIT else 'neither')
            c=buckets[feasible]
            c['hard']+=1
            c['scope']+=int(acceptable(d))
            c['scope_and_suffix']+=int(acceptable(d) and d['suffix'])
            c['H']+=int(d['choice']['H']=='M')
            if d['choice']['M']=='M' and d['choice']['D']=='A':
                costs['M_rejected_by_Q'].append(p)
            if acceptable(d) and d['suffix']:
                costs['scope_and_suffix'].append(p)
            if d['choice']['PH']=='P':
                costs['taken_P'].append(p)
        return dict(buckets={k:dict(c) for k,c in buckets.items()},
                    costs={k:dict(n=len(a),minimum=min(a),maximum=max(a)) for k,a in costs.items()})

    rows=groups['T2G']
    flow=defaultdict(Counter)
    for r in rows:
        d=r['step']
        v=r['arms']
        c=flow[reason(d)]
        c['total']+=1
        c['error']+=int(v['PH']['core'] is False)
        c['repaired']+=int(v['PH']['core'] is True and v['A']['core'] is False)
        c['original_repairs']+=int(v['A']['core'] is False and v['M']['core'] is True)
    return dict(T2G_flow={k:dict(v) for k,v in flow.items()},
                feasibility={k:panel(groups[k]) for k in ('T2G','T2L','new_pos','direct_pos')+PROTECT})


def evaluate(data,prior,first,cert,margin,previous):
    groups=group_records(data,prior,first,cert,margin,previous)
    variants={i:k for i,k,_,_ in margin['posthoc']}
    original=endpoints(groups['T2G'],groups['T2L'],variants)
    tasks={t:exact(groups[t]) for t in ('native','T2G','new_pos','direct_pos')}
    split=defaultdict(list)
    for k,rows in groups.items():
        for r in rows:
            split[k+'_'+r['mode']].append(r)
    local={t:locality(rs) for t,rs in split.items() if rs[0]['group'] in LOCAL}
    assert len(local)==12 and sum(t['n'] for t in local.values())==1391
    audits=risk_audits(groups)
    flags=[]
    for t in local:
        for r in split[t]:
            if any(risk(r,k) for k in FOCUS):
                flags.append(dict(index=r['index'],image=r['image'],edit=r['edit'],group=t,input=r['input'],
                    choice=r['step']['choice'],delta={k:r['arms'][k]['kl']-r['arms']['A']['kl'] for k in FOCUS}))
    return dict(registration=REG,decision=assess(original,tasks,local),seed=SEED,replicates=BOOT,
                training=data['training'],panels=data['panels'],records=len(data['records']),
                unique=data['unique_inputs'],work=data['work'],checked=data['checked'],usage=data['usage'],
                exact=tasks,legacy=original,challenge=challenge(groups),locality=local,risk=audits,
                violations=flags,policy={k:policy_audit(rs) for k,rs in split.items()},
                training_risk=training_risk(data),retention=prefix_retention(groups['T2G']),
                posthoc_descriptive=descriptive_checks(groups),
                opportunity={a+'_'+b:opportunity(groups['T2G'],(a,b)) for a,b in
                             [('PH','KH'),('P','K'),('PU','KU'),('PM','KM')]})


def rebuild(folder):
    def events(tag):
        return json.loads((folder/('MDU_'+tag+'_EVENTS.json')).read_text())
    return evaluate(*(events(t) for t in ('OPENING_GUARD','SCOPE_PIVOT','AMPLITUDE_CALIBRATION',
                                          'RESPONSE_CERTIFICATE','RESPONSE_MARGIN','SCOPE_FREE')))


if __name__=='__main__':
    folder=Path(__file__).resolve().parents[2]/'reports/med_scope_subspace_v1_20261128'
    print(json.dumps(rebuild(folder),ensure_ascii=False,allow_nan=False,indent=2))
