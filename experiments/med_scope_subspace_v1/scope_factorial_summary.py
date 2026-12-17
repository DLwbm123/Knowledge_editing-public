"""Rebuild the 2x2 from public, deidentified receipts. NumPy only."""
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np

from .amplitude_calibration_overall import harmonic,weighted
from .matched_response_score import NEW
from .matched_response_summary import ratio
from .opening_guard_summary import dimension,group_records as previous_groups
from .response_margin_summary import reconstruct
from .scope_factorial_core import ARMS,LIMIT,MAIN,OLD,PREVIOUS,REG,SIZES,actions,admitted,calibrate,choose,wins

SEED=20261221
BOOT=10000
PRIOR=('M','PH','KH')
BASE=('A',)+ARMS
ALL=BASE+PRIOR
WRAPPED=('new_pos','direct_pos','extra_pos')
SAME=('hold_ind','n5a','new_ind','direct_ind','extra_ind')
LOCAL=SAME+('T2L','n5b','cross_conflict','cross_aligned','cross_nogold')
SIMPLE=(('PK','KK'),('PP','KP'),('KP','KK'),('PP','PK'))
PAIRS=(('PP','KK'),)+SIMPLE+(('PP','A'),('PP','PH'),('PP','KH'),('PP','M'),('KK','A'),
       ('KK','KH'),('KK','PH'),('PP','PB'),('KK','KB'),('PB','KB'),('PP0','KK0'),
       ('PP','PP0'),('KK','KK0'),('PP0','PK0'),('PP0','KP0'),('KP0','KK0'),('PK0','KK0'))
# First letter: gate. Second letter: correction. Positive means P better for accuracy.
EFFECTS={
    'scope':dict(PP=.5,PK=.5,KP=-.5,KK=-.5),
    'action':dict(PP=.5,KP=.5,PK=-.5,KK=-.5),
    'interaction':dict(PP=1.,PK=-1.,KP=-1.,KK=1.)}


def check(d,audit,theta):
    assert actions(d,theta)==d['choice']
    assert d['hard']==bool(d['visual'] and d['ratio']>1 and not d['same'] and d['target'])
    if d['hard']:
        assert d['peer'] is None if not d['rivals'] else d['peer'] is not None
        assert d['Q']==(d['positive'][1]>max(0.,d['negative'][1]))
        assert d['N']==(d['positive'][0]>max(0.,d['negative'][0]))
        assert d['positive'][1]==d['own']
        p,k=d['cost']['P'],d['cost']['K']
        assert k==min(x for x in d['parts'].values() if x is not None) and p<=k+1.e-9
        assert d['C']==(d['suffix'] and d['nll_B']<np.log(2))
        # One-factor independence, including when the other costs are absent.
        for x in 'KP':
            only=dict(d,cost={x:d['cost'][x]})
            assert choose(only,x+x,{x:theta[x]})==d['choice'][x+x]
    else:
        assert d['cost'] is None and not d['suffix']
    used=set(d['choice'].values()) & set('PK')
    if used:
        assert audit['first'] and d['suffix'] and all(d['cost'][x]<=LIMIT for x in used)
    if audit['length'] is not None:
        assert set(audit['deltas'])==used
        for k,v in audit['deltas'].items():
            assert abs(v*audit['length']-d['cost'][k])<.001


def group_records(data,old,pivot,first,cert,margin,free):
    assert data['registration']==REG and old['registration']==PREVIOUS
    fit=calibrate(data['fit'])
    assert len(data['fit'])==150 and fit==data['training'] and fit['P']==old['training']
    by_id={r['edit']:r for r in old['fit']}
    for r in data['fit']:
        same=by_id[r['edit']]
        assert r['image']==same['image']
        for key in ('pos','neg'):
            for x,orig in zip(r[key],same[key],strict=True):
                assert x['P']==orig['cost'] and x['mismatch']==orig['mismatch']
                assert x['K']==min(a for a in x['parts'].values() if a is not None)
                assert x['P']<=x['K']+1.e-9
    theta={x:v['theta'] for x,v in fit.items()}
    archive={(r['query'],r['route'],r['edit']):r['arms'] for r in reconstruct(first,cert,margin)}
    past=previous_groups(old,pivot,first,cert,margin,free)
    assert len(data['records'])==3643 and len(old['records'])==3370
    groups=defaultdict(list)
    for j,r in enumerate(data['records']):
        t=r['group']
        d=r['step']
        audit=r['audit']
        check(d,audit,theta)
        raw={k:dict(v) for k,v in r['arms'].items()}
        if t in ('T2G','T2L'):
            scores=archive[r['query'],r['mode'],r['edit']]
            for v in raw.values():
                labels={scores[k]['core'] for k in v['match'] if scores[k]['core'] is not None}
                assert len(labels)<=1 and all(scores[k]['exact']==v['ok'] for k in v['match'])
                v['core']=next(iter(labels),None)
        arms=dict(A=raw['A'])
        for k,x in d['choice'].items():
            if x in 'PK':
                v=raw['Y']
                assert not v['same_a']
                if t in LOCAL:
                    v=dict(v,kl=raw['A']['kl']+audit['deltas'][x])
            else:
                assert x in 'AB'
                v=raw.get(x,raw['A'])
            arms[k]=v
        former=None
        if j<len(old['records']):
            ref=past[t][len(groups[t])]
            assert r['index']<=OLD
            assert all(r.get(k)==ref.get(k) for k in (
                'group','index','mode','input','edit','selected','image','query','pair','positive','parent_seen'))
            assert arms['A']==ref['arms']['A']
            assert all(d[k]==ref['step'][k] for k in ('ratio','hard','suffix','visual','same','target'))
            if d['hard']:
                assert all(d[k]==ref['step']['gate'][k] for k in 'NQ')
                assert all(d['cost'][k]==ref['step']['score']['delta'][k] for k in 'KP')
            arms.update({k:ref['arms'][k] for k in PRIOR})
            former=ref['former']
        else:
            assert t in ('extra_ind','extra_pos') and r['index']>OLD
        groups[t].append(dict(r,arms=arms,former=former))
    assert len(groups['extra_pos'])==150 and len(groups['extra_ind'])==123
    assert len({r['index'] for r in data['records']})==SIZES['policy']
    assert len({r['input'] for r in data['records']})==data['unique_inputs']
    return groups


def clusters(rows):
    idx={s:j for j,s in enumerate(sorted({r['image'] for r in rows}))}
    n=len(idx)
    indices=np.random.default_rng(SEED).integers(0,n,(BOOT,n))
    w=np.zeros((BOOT,n),dtype=np.int64)
    np.add.at(w,(np.arange(BOOT)[:,None],indices),1)
    return idx,w


def contrasts(names):
    basic={a+'_'+b:{a:1.,b:-1.} for a,b in PAIRS if a in names and b in names}
    basic.update(EFFECTS)
    return basic


def mean_bound(z):
    return [float(z[0]),float(z[1])]


def summarize(values):
    """Values contain [lower, upper] scores and matching source bootstrap replicates."""
    def interval(point,samples):
        mask=np.isfinite(samples).all(0)
        assert mask.any()
        return dict(pct=mean_bound(point),ci=[float(np.quantile(samples[0,mask],.025)),
                                               float(np.quantile(samples[1,mask],.975))],valid=int(mask.sum()))
    table={k:interval(*v) for k,v in values.items()}
    pairs={}
    for k,terms in contrasts(values).items():
        def signed(i):
            return sum(c*(values[a][i] if c>0 else values[a][i][::-1]) for a,c in terms.items())
        pairs[k]=interval(signed(0),signed(1))
    return dict(arms=table,paired=pairs)


def estimate(rows,names,idx,w,fn):
    v=np.zeros((len(idx),1+2*len(names)),dtype=np.int64)
    for r in rows:
        outcomes=[fn(r,k) for k in names]
        v[idx[r['image']]]+=[1]+[int(t is not None and t) for t in outcomes]+[
            int(t is None or t) for t in outcomes]
    pts,samples=ratio(v,w)
    return {k:(pts[j::len(names)],samples[:,j::len(names)].T) for j,k in enumerate(names)}


def matched(rows,a,b,field):
    gain=loss=unknown=0
    by=Counter()
    lo=hi=0
    for r in rows:
        x,y=[r['arms'][k][field] for k in (a,b)]
        if x is None or y is None:
            unknown+=1
            if r['arms'][a]['payload']==r['arms'][b]['payload'] and a not in PRIOR and b not in PRIOR:
                # Same generated text with uncertain label cannot change the paired count.
                continue
            lo+=int(bool(x))-int(y is not False)
            hi+=int(x is not False)-int(bool(y))
            continue
        d=int(x)-int(y)
        lo+=d
        hi+=d
        by[r['image']]+=d
        gain+=int(d>0)
        loss+=int(d<0)
    return dict(gain=gain,loss=loss,unknown_pair=unknown,net=[lo,hi],
                images_up=sum(v>0 for v in by.values()),images_down=sum(v<0 for v in by.values()))


def counts(rows,names,field='ok'):
    table={}
    for a in names:
        values=[r['arms'][a] for r in rows]
        table[a]=dict(correct=sum(v[field] is True for v in values),unknown=sum(v[field] is None for v in values),
            cap=sum(v['cap'] for v in values),changed=sum(not v['same_a'] for v in values),
            unknown_right=sum(v[field] is None and r['arms']['A'][field] is True for r,v in zip(rows,values)),
            same_on_right=sum(v['same_a'] and r['arms']['A'][field] is True for r,v in zip(rows,values)),
            repair_target=sum(v[field] is True and r['arms']['A'][field] is False and v['source_hit']
                              for r,v in zip(rows,values)),**matched(rows,a,'A',field))
    return dict(**dimension(rows),arms=table,pairs={a+'_'+b:matched(rows,a,b,field)
                for a,b in PAIRS if a in names and b in names})


def task(rows,field='ok'):
    names=tuple(rows[0]['arms'])
    z=estimate(rows,names,*clusters(rows),lambda r,a:r['arms'][a][field])
    return dict(**counts(rows,names,field),bootstrap=summarize(z))


def overall(g,l):
    idx,w=clusters(g+l)
    assert len(idx)==129 and len(g)==571 and len(l)==54
    assert len({r['edit'] for r in g})==150 and len({r['edit'] for r in l})==31
    scores={k:{} for k in ('G','L','H')}
    for k in ALL:
        gv,gb=weighted(g,k,idx,w)
        lv,lb=weighted(l,k,idx,w)
        scores['G'][k]=gv,gb
        scores['L'][k]=lv,lb
        scores['H'][k]=harmonic(gv,lv),harmonic(gb,lb)
    return {t:summarize(v) for t,v in scores.items()}


def challenge(groups):
    names=ALL
    tables={}
    estimates={}
    rows={k:groups[k] for k in NEW}
    idx,w=clusters(sum(rows.values(),[]))
    pairs=defaultdict(list)
    for r in rows['cond']:
        pairs[r['pair']].append(r)
    assert len(pairs)==44
    rows['cond']=[]
    for pair in pairs.values():
        assert len(pair)==2 and {r['positive'] for r in pair}=={False,True}
        assert len({(r['image'],r['edit']) for r in pair})==1
        rows['cond'].append(dict(image=pair[0]['image'],arms={a:dict(ok=all(
            r['arms'][a]['ok'] for r in pair)) for a in names}))
    for k,rs in rows.items():
        v=estimate(rs,names,idx,w,lambda r,a:r['arms'][a]['ok'])
        estimates[k]=v
        tables[k]=dict(n=len(rs),correct={a:sum(r['arms'][a]['ok'] for r in rs) for a in names},
                       bootstrap=summarize(v))
    def avg(keys):
        return summarize({k:tuple(np.mean([estimates[t][k][j] for t in keys],axis=0) for j in (0,1)) for k in names})
    return dict(tables=tables,all_five=avg(NEW),composition=avg(('count','pair','cond')),
        true={k:sum(r['arms'][k]['ok'] for r in groups['cond'] if r['positive']) for k in names},
        false={k:sum(r['arms'][k]['ok'] for r in groups['cond'] if not r['positive']) for k in names})


def over(r,k):
    return r['arms'][k]['kl']-r['arms']['A']['kl']>LIMIT


def safety(rows,bootstrap=False):
    names=tuple(k for k in ALL if all(k in r['arms'] for r in rows))
    table={}
    for k in names:
        pairs=[(r['arms'][k],r['arms']['A']) for r in rows]
        delta=[v['kl']-a['kl'] for v,a in pairs]
        assert np.isfinite(delta).all()
        changes={}
        for f in ('source_hit','copied','same_base','same_base_text'):
            changes[f]=dict(total=sum(v[f] for v,_ in pairs),added=sum(v[f] and not a[f] for v,a in pairs),
                            lost=sum(a[f] and not v[f] for v,a in pairs))
        target=sum((v['source_hit'] and not a['source_hit']) or (v['copied'] and not a['copied'])
            for r,(v,a) in zip(rows,pairs) if r['group'] not in ('T2L','cross_aligned'))
        bad=[r for r in rows if over(r,k)]
        passed=not (bad or target or changes['same_base']['lost'] or changes['same_base_text']['lost'])
        table[k]=dict(over=dimension(bad),passed=passed,target_violations=target,**changes,
            changed=sum(not v['same_a'] for v,_ in pairs),maximum=max(delta,default=None),
            median=float(np.median(delta)) if delta else None,
            median_kl=float(np.median([v['kl'] for v,_ in pairs])) if pairs else None)
    out=dict(**dimension(rows),arms=table)
    if bootstrap and rows:
        out.update(bootstrap=summarize(estimate(rows,names,*clusters(rows),over)))
    return out


def risk(groups,by_mode):
    old=sum((groups[t] for t in SAME[:-1]),[])
    extra=groups['extra_ind']
    current=groups['hold_ind']+groups['n5a']
    m=[r for r in old if over(r,'M')]
    f=[r for r in current if r['former']['kl']-r['arms']['A']['kl']>LIMIT]
    assert len(old)==490 and len(m)==17 and len(f)==2 and len(extra)==123
    loc={k:safety(rs,True) for k,rs in by_mode.items() if rs[0]['group'] in LOCAL}
    assert len(loc)==13 and sum(r['n'] for r in loc.values())==1514
    audits={'old_M_17':safety(m),'old_F_2':safety(f),'old_490':safety(old,True),
            'combined':safety(old+extra,True)}
    for t in SAME:
        for seen,label in [(True,'seen'),(False,'unseen')]:
            audits[t+'_'+label]=safety([r for r in groups[t] if r['parent_seen']==seen])
    flags=[]
    for tag in loc:
        for r in by_mode[tag]:
            a=r['arms']['A']
            if any(over(r,k) or not r['arms'][k]['same_a'] for k in ARMS):
                flags.append(dict(index=r['index'],input=r['input'],image=r['image'],edit=r['edit'],group=tag,
                    choice=r['step']['choice'],delta={k:r['arms'][k]['kl']-a['kl'] for k in ARMS}))
    return dict(panels=loc,audits=audits,modified=flags)


def flow(rows,theta):
    hard=[r for r in rows if r['step']['hard']]
    suffix=[r for r in hard if r['step']['suffix']]
    rivalry=[r for r in suffix if r['step']['rivals']]
    won=[r for r in suffix if wins(r['step'])]
    common=[r for r in won if any(r['step'][k] for k in 'NQC')]
    def accepted(r,x):
        return admitted(r['step'],x,theta)
    counts=Counter(('both' if accepted(r,'K') else 'P') if accepted(r,'P')
                   else 'K' if accepted(r,'K') else 'neither' for r in common)
    actions_by_arm={k:dict(Counter(r['step']['choice'][k] for r in rows)) for k in ARMS}
    used=[r for r in rows if r['audit']['first'] is not None]
    return dict(**dimension(rows),owner=sum(r['edit']==r['selected'] for r in rows),
        visual=sum(r['step']['visual'] for r in rows),hard=len(hard),suffix=len(suffix),
        rivals=len(rivalry),peer_rejected=len(suffix)-len(won),peer_survivors=len(won),
        evidence=len(common),split=dict(counts),actions=actions_by_arm,
        admitted={x:sum(accepted(r,x) for r in rows) for x in 'KP'},
        first_replayed=len(used),tail_mismatches=sum(not r['audit']['suffix'] for r in used),
        shared_equal=sum(r['audit']['same_B'] is True for r in rows),
        shared_unequal=sum(r['audit']['same_B'] is False for r in rows))


def attribution(rows,theta):
    def detail(rr,a,b):
        return dict(**dimension(rr),
            different=sum(r['arms'][a]['payload']!=r['arms'][b]['payload'] for r in rr),
            core=matched(rr,a,b,'core'),exact=matched(rr,a,b,'ok'))
    comparisons={}
    for a,b in (('PP','KK'),)+SIMPLE+(('PP0','PK0'),('KP0','KK0')):
        groups=defaultdict(list)
        for r in rows:
            u,v=(r['step']['choice'][k] for k in (a,b))
            groups[u+'_'+v].append(r)
        comparisons[a+'_'+b]={k:detail(rr,a,b) for k,rr in groups.items()}
    extra={}
    for x in 'KP':
        p,k=x+'P',x+'K'
        eligible=[r for r in rows if r['step']['choice'][p]=='P' and r['step']['choice'][k]!='K']
        extra[x]={b:detail([r for r in eligible if r['step']['choice'][k]==b],p,k) for b in 'AB'}
    gained=defaultdict(list)
    for r in rows:
        v=r['arms']
        if v['A']['core'] is False and v['PP']['core'] is True:
            gained[r['step']['choice']['PP']].append(r)
    changes={}
    for k in ('A','B','P'):
        rr=gained[k]
        changes[k]=dict(**dimension(rr),previously=sum(r['arms']['PH']['core'] is True for r in rr),
            scalar_correct=sum(r['arms']['KK']['core'] is True for r in rr),
            outside_head=sum(r['step']['cost']['P']>LIMIT for r in rr))
    return dict(by_transition=comparisons,projection_only=extra,repairs=changes)


def audit(rows,variants,theta):
    out=[]
    for r in rows:
        d=r['step']
        z=r['arms']
        if not (any((z[a]['core'],z[a]['ok'])!=(z['A']['core'],z['A']['ok']) for a in ALL)
                or not z['A']['core'] or any(d['choice'][a]!='A' for a in MAIN)):
            continue
        out.append(dict(query=r['query'],image=r['image'],edit=r['edit'],variant=variants[r['query']],
            own=r['selected']==r['edit'],repair34=z['A']['core'] is False and z['PH']['core'] is True,
            scope={k:admitted(d,k,theta) for k in 'KP'},choice=d['choice'],cost=d['cost'],
            hard=d['hard'],suffix=d['suffix'],wins=wins(d),N=d['N'],Q=d['Q'],C=d['C'],
            core={a:v['core'] for a,v in z.items()},exact={a:v['ok'] for a,v in z.items()}))
    return out


def trace_after_seal(rows,old,theta):
    """Descriptive accounting only. No label, group or old action is read by the policy."""
    prior={r['query']:r['step'] for r in old['records'] if r['group']=='T2G'}
    def path(d):
        if not d['visual'] or d['ratio']<=1: return 'initial'
        if d['same']: return 'same_first'
        if not d['target']: return 'other_first'
        if not d['suffix']: return 'suffix'
        if not wins(d): return 'peer'
        if not (d['C'] or d['N'] or d['Q']): return 'evidence'
        if not admitted(d,'P',theta): return 'scope'
        return {'A':'retained','B':'amplitude','P':'projection'}[d['choice']['PP']]
    def detail(rr):
        groups=defaultdict(list)
        for r in rr:
            groups[path(r['step'])].append(r)
        return {t:dict(**dimension(rs),owner=sum(r['selected']==r['edit'] for r in rs),
                pp_incorrect=sum(r['arms']['PP']['core'] is False for r in rs),
                pp_unknown=sum(r['arms']['PP']['core'] is None for r in rs),
                pp_vs_a=matched(rs,'PP','A','core'),pp_vs_ph=matched(rs,'PP','PH','core'),
                pp_vs_kk=matched(rs,'PP','KK','core')) for t,rs in groups.items()}
    blocked=[]
    for r in rows:
        x=prior[r['query']]
        if (r['arms']['PH']['core'] is False and x['hard'] and x['suffix']
                and any(x['gate'][key] for key in 'NQM') and x['score']['delta']['P']>LIMIT):
            blocked.append(r)
    assert len(blocked)==19
    return dict(all=detail(rows),prior_19=detail(blocked),
                prior_19_queries=sorted(r['query'] for r in blocked))


def evidence_after_seal(groups,fit,theta):
    """Attribute observed responses. No re-gating and no unexecuted scores."""
    def active(r):
        return r['step']['choice']['PP']!='A'
    def category(r):
        return ''.join(v for v in 'NQC' if r['step'][v])
    local=[r for t in LOCAL for r in groups[t]]
    traces=[]
    for r in local:
        if not active(r): continue
        a=r['arms']['A']
        v=r['arms']['PP']
        d=r['step']
        traces.append(dict(group=r['group'],request=r['index'],image=r['image'],edit=r['edit'],
            owner=r['edit']==r['selected'],evidence=category(r),parent_seen=r.get('parent_seen'),
            K=d['cost']['K'],P=d['cost']['P'],nll_B=d['nll_B'],KK=d['choice']['KK'],PP=d['choice']['PP'],
            delta=v['kl']-a['kl'],over=over(r,'PP'),lost_base=a['same_base'] and not v['same_base'],
            added_source=not a['source_hit'] and v['source_hit'],added_selected=not a['copied'] and v['copied']))
    gates={}
    positive=[r for r in groups['T2G'] if active(r)]
    for k in sorted({category(r) for r in positive}|{t['evidence'] for t in traces}):
        rows=[r for r in positive if category(r)==k]
        matched_local=[t for t in traces if t['evidence']==k]
        gates[k]=dict(**dimension(rows),T2G={b:matched(rows,'PP',b,'core') for b in ('A','KK','PH')},
            projection=sum(r['step']['choice']['PP']=='P' for r in rows),
            keep=sum(r['arms']['PH']['core'] is True
                     and r['arms']['PP']['core'] is True for r in rows if r['arms']['A']['core'] is False),
            protected_actions=len(matched_local),over=sum(t['over'] for t in matched_local))
    train=[(r['image'],v) for r in fit for v in r['neg'] if v['mismatch']]
    lower={k:[i for i,v in train if theta[k] is not None and v[k]<theta[k]] for k in 'KP'}
    return dict(gates=gates,protected_actions=traces,
        eligible_negatives_below_cut={k:dict(views=len(v),images=len(set(v))) for k,v in lower.items()})


def assess(tasks,core,overall,local):
    guards={}
    for k in MAIN:
        check=dict(keeps34=core['kept']['arms'][k]['correct']==34,T0=tasks['native']['arms'][k]['correct']==150,
                   locality=all(v['arms'][k]['passed'] for v in local['panels'].values()),
                   L=overall['L']['arms'][k]['pct'][0]>=96.77)
        for tag in ('T2G','T2L'):
            r=core[tag]['arms'][k]
            check[tag]=r['loss']==0 and r['unknown_right']==0
        for tag in WRAPPED:
            check[tag]=tasks[tag]['arms'][k]['correct']>=tasks[tag]['arms']['A']['correct']
        guards[k]=dict(passed=all(check.values()),checks=check)
    net=core['T2G']['pairs']['PP_KK']['net']
    exact=tasks['T2G']['pairs']['PP_KK']['net']
    lower=core['T2G']['bootstrap']['paired']['PP_KK']['ci'][0]
    g=overall['G']['arms']['PP']['pct'][0]
    passed=net[0]>=5 and g>=93. and guards['PP']['passed']
    return dict(primary='PP_KK',net=net,exact=exact,independent=net[0]>=5,exact_five=exact[0]>=5,
                improves=bool(g>=93.),protection=guards,passed=passed,positive_lower=lower>0,
                supported=passed and lower>0)


def evaluate(data,old,pivot,first,cert,margin,free):
    groups=group_records(data,old,pivot,first,cert,margin,free)
    g,l=groups['T2G'],groups['T2L']
    repairs=[r for r in g if r['arms']['A']['core'] is False and r['arms']['PH']['core'] is True]
    assert len(repairs)==34 and len({r['image'] for r in repairs})==33
    assert sum(r['arms']['PH']['core'] is True for r in g)==522
    variants={i:k for i,k,_,_ in margin['posthoc']}
    assert set(variants)=={r['query'] for r in g}
    theta={k:v['theta'] for k,v in data['training'].items()}
    tasks={t:task(groups[t]) for t in ('T2G','native')+WRAPPED}
    core=dict(T2G=task(g,'core'),T2L=task(l,'core'),kept=counts(repairs,ALL,'core'),
        previous30=counts([r for r in repairs if r['arms']['M']['core'] is True],ALL,'core'),
        variants={s:counts([r for r in g if variants[r['query']]==s],ALL,'core')
                  for s in sorted(set(variants.values()))})
    scores=overall(g,l)
    by_mode=defaultdict(list)
    for t,rows in groups.items():
        for r in rows:
            by_mode[t+'_'+r['mode']].append(r)
    local=risk(groups,by_mode)
    return dict(registration=REG,seed=SEED,replicates=BOOT,decision=assess(tasks,core,scores,local),
        records=len(data['records']),unique=data['unique_inputs'],training=data['training'],
        panels=data['panels'],usage=data['usage'],work=data['work'],checked=data['checked'],
        exact=tasks,core=core,overall=scores,locality=local,challenge=challenge(groups),
        policy={t:flow(rows,theta) for t,rows in by_mode.items()},attribution=attribution(g,theta),
        audit=audit(g,variants,theta),
        posthoc_descriptive={**trace_after_seal(g,old,theta),
                             **evidence_after_seal(groups,data['fit'],theta)})


def rebuild(folder):
    def events(tag):
        return json.loads((folder/('MDU_'+tag+'_EVENTS.json')).read_text())
    return evaluate(*(events(t) for t in ('SCOPE_FACTORIAL','OPENING_GUARD','SCOPE_PIVOT',
        'AMPLITUDE_CALIBRATION','RESPONSE_CERTIFICATE','RESPONSE_MARGIN','SCOPE_FREE')))


if __name__=='__main__':
    folder=Path(__file__).resolve().parents[2]/'reports/med_scope_subspace_v1_20261128'
    print(json.dumps(rebuild(folder),ensure_ascii=False,allow_nan=False,indent=2))
