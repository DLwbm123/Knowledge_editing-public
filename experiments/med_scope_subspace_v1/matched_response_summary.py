"""Rebuild the matched-action tables from anonymous indicators and the three public ledgers."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from .amplitude_calibration_overall import weighted, harmonic
from .matched_response_score import ARMS, LOCAL, NEW
from .response_margin_summary import reconstruct

REG='319323077b59db6ca05341d1ebfdd480e6cae011'
BOOT=10000
SEED=20261217
BUDGET=.001


def cluster_weights(rows):
    images={k:i for i,k in enumerate(sorted({r['image'] for r in rows}))}
    n=len(images)
    assert n>0
    draw=np.random.default_rng(SEED).integers(0,n,size=(BOOT,n))
    weights=np.zeros((BOOT,n),dtype=np.int64)
    np.add.at(weights,(np.arange(BOOT)[:,None],draw),1)
    return images,weights


def interval(sample):
    return np.quantile(sample,[.025,.975]).tolist()


def ratio(values,weight):
    """Return percentage and bootstrap vector. Empty resampled strata are missing."""
    v=np.asarray(values,dtype=np.int64)
    sums=np.einsum('ij,jk->ik',weight,v)
    n=sums[:,0]
    assert (sums[:,1:]<=n[:,None]).all() and sums.min()>=0
    out=np.full((weight.shape[0],v.shape[1]-1),np.nan)
    np.divide(100*sums[:,1:],n[:,None],out=out,where=n[:,None]>0)
    return 100*v[:,1:].sum(0)/v[:,0].sum(),out


def joint_pairs(rows):
    pairs=defaultdict(list)
    for r in rows:
        pairs[r['pair']].append(r)
    result=[]
    for q in pairs.values():
        assert len(q)==2 and {r['positive'] for r in q}=={True,False}
        assert len({(r['image'],r['edit']) for r in q})==1
        arms={k:dict(ok=all(r['arms'][k]['ok'] for r in q)) for k in ARMS}
        result.append(dict(image=q[0]['image'],edit=q[0]['edit'],admit=any(r['admit'] for r in q),
                           arms=arms))
    return result


def gains(rows,arm,control):
    pairs=Counter((r['arms'][arm]['ok'],r['arms'][control]['ok']) for r in rows)
    return dict(gain=pairs[True,False],loss=pairs[False,True],both=pairs[True,True],
                neither=pairs[False,False])


def counts(rows):
    return dict(n=len(rows),images=len({r['image'] for r in rows}),
                edits=len({r['edit'] for r in rows}),admitted=sum(r['admit'] for r in rows),
                correct={k:sum(r['arms'][k]['ok'] for r in rows) for k in ARMS},
                paired_vs_A={k:gains(rows,k,'A') for k in ARMS[1:]},
                M_vs={k:gains(rows,'M',k) for k in ARMS[:-1]})


def paired(values,samples):
    valid=np.isfinite(samples).all(axis=1)
    assert valid.any()
    ci=samples[valid]
    return dict(used=int(valid.sum()),pct={k:float(v) for k,v in zip(ARMS,values)},
                ci={k:interval(w) for k,w in zip(ARMS,ci.T)},
                M_vs={k:dict(pp=float(values[-1]-v),ci=interval(ci[:,-1]-w))
                      for k,v,w in zip(ARMS[:-1],values[:-1],ci.T[:-1])})


def measure(rows,images,weights):
    matrix=np.zeros((len(images),len(ARMS)+1),dtype=np.int64)
    for r in rows:
        matrix[images[r['image']]]+=[1]+[int(r['arms'][a]['ok']) for a in ARMS]
    return ratio(matrix,weights)


def table(rows,images,weights):
    active=[r for r in rows if r['admit']]
    stats=dict(all=counts(rows),exposed=counts(active) if active else None)
    if rows:
        stats['paired']=paired(*measure(rows,images,weights))
    if active:
        # Report only draws with at least one admitted image.
        stats['exposed_paired']=paired(*measure(active,images,weights))
    return stats


def new_tasks(groups):
    raw={g:groups[g] for g in NEW}
    flat=sum(raw.values(),[])
    assert len(flat)==958
    images,weights=cluster_weights(flat)
    assert len(images)==129
    cond=raw['cond']
    raw['cond']=joint_pairs(cond)
    assert len(raw['cond'])==44
    primary=[measure(rows,images,weights) for rows in raw.values()]
    pooled=sum(raw.values(),[])
    aux=dict(single_cond=cond,condition_met=[r for r in cond if r['positive']],
             condition_not_met=[r for r in cond if not r['positive']],
             original45=[r for r in raw['format_t2g'] if r['original_open']],
             other526=[r for r in raw['format_t2g'] if not r['original_open']],
             pooled914=pooled,single958=flat)
    # Descriptive reference audit, outside the primary family weighting.
    aux['requires_change']=[r for r in flat if r['requires_change']]
    aux['accepts_original']=[r for r in flat if not r['requires_change']]
    result={k:table(v,images,weights) for k,v in {**raw,**aux}.items()}
    partial={}
    for group in ('format_native','format_t2g','count','pair','original45'):
        q=raw.get(group,aux.get(group))
        use=[k for k in q[0]['arms']['A'] if k in ('prefix','content','digit','structure','first','second')]
        partial[group]={flag:{a:sum(r['arms'][a][flag] for r in q) for a in ARMS} for flag in use}
    macro=paired(np.mean([p for p,s in primary],axis=0),np.mean([s for p,s in primary],axis=0))
    return dict(primary=macro,groups=result,diagnostic=partial,images=len(images),seed=SEED,replicates=BOOT)


def identity(rows):
    triggers=[r for r in rows if r['admit']]
    out=dict(n=len(rows),accepted=len(triggers),images=len({r['image'] for r in triggers}),
             reasons=dict(Counter(r['reason'] for r in rows)),
             total_images=len({r['image'] for r in rows}),
             selected_owner=sum(r['edit']==r['selected'] for r in rows),
             r0_off=sum(r['selected'] is None for r in rows),
             in_radius=sum(r.get('within_image',False) for r in rows),
             amplitude_possible=sum(r.get('projection_above_one',False) for r in rows),
             unique_inputs=len({r['input'] for r in rows}),
             caps={k:sum(r['arms'][k]['cap'] for r in rows) for k in ARMS})
    if all('requires_change' in r for r in rows):
        out['requires_change']=sum(r['requires_change'] for r in rows)
        out['admitted_requires_change']=sum(r['requires_change'] for r in triggers)
    if triggers:
        z=[r['z'] for r in triggers]
        out['median_extra_reduction_vs_B']=median(1-(r['scales']['M']-1)/(r['scales']['B']-1)
                                                  for r in triggers)
        out.update(accepted_owner=sum(r['edit']==r['selected'] for r in triggers),
                   accepted_copies={k:sum(r['arms'][k]['copied'] for r in triggers) for k in ARMS},
                   same_M={k:{flag:sum(r['arms'][k][flag] for r in triggers)
                        for flag in ('same_m','raw_m','norm_m')} for k in ARMS},
                   eos={k:sum(r['arms'][k]['eos'] for r in triggers) for k in ARMS},
                   min_z=min(z),min_teacher_probability=1/(1+math.exp(-min(z))),
                   median_multiplier={k:median(r['scales'][k] for r in triggers) for k in 'BKM'},
                   secant=sum(r['scales']['M']<r['projected'] for r in triggers))
    return out


def validated(data):
    assert data['registration']==REG
    groups=defaultdict(list)
    for r in data['records']:
        arms=r['arms']
        assert 'A' in arms and set(arms)<=set(ARMS)
        arms={k:arms.get(k,arms['A']) for k in ARMS}
        assert arms['A']['same_a'] and arms['M']['same_m']
        if not r['admit']:
            assert r['reason']!='admit' and all(x==arms['A'] for x in arms.values())
        else:
            assert r['reason']=='admit' and r['selected'] is not None
            assert r['z']>=r['margin']>0 and r['scales']['K']==2
            assert 1<r['scales']['M']<=r['projected']<=r['scales']['B']+1.e-9
            assert arms['R']['copied']
        groups[r['group']].append(dict(r,arms=arms))
    assert {k:len(v) for k,v in groups.items()}==dict(
        format_native=150,format_t2g=571,count=26,pair=123,cond=88,
        hold_ind=123,n5a=121,n5b=121,replay=45,native=150)
    assert data['inputs']['training_hits']=={'native':150}
    return groups


def guard(rows,name):
    output={}
    for k in ARMS:
        terms=[r['arms'][k] for r in rows]
        old=[r['arms']['A'] for r in rows]
        fields=('copied','source_hit','same_base','same_base_text')
        changes={f:dict(count=sum(t[f] for t in terms),
                        added=sum(t[f] and not o[f] for t,o in zip(terms,old)),
                        lost=sum(o[f] and not t[f] for t,o in zip(terms,old))) for f in fields}
        kl=[t['kl'] for t in terms if t['kl'] is not None]
        delta=[t['kl']-o['kl'] for t,o in zip(terms,old) if t['kl'] is not None]
        assert all(math.isfinite(v) and v>=-1.e-8 for v in kl)
        assert len(kl)==len(terms) or k=='R'
        excess=sum(d>BUDGET for d in delta)
        passed=not excess and len(delta)==len(rows)
        if name!='cross_aligned' and name!='T2L':
            passed=passed and not (changes['source_hit']['added'] or changes['copied']['added'])
        passed=passed and not (changes['same_base']['lost'] or changes['same_base_text']['lost'])
        complete=len(kl)==len(terms)
        output[k]=dict(**changes,over=excess if complete else None,undefined=len(terms)-len(kl),
                       median=median(kl) if complete else None,maximum=max(kl) if complete else None,
                       max_delta=max(delta) if complete else None,pass_guard=passed)
    return dict(n=len(rows),admitted=sum(r['admit'] for r in rows),
                inputs=len({r['input'] for r in rows}),base_cap=sum(r['base_cap'] for r in rows),
                arms=output)


def core_counts(rows):
    summary={}
    for k in ARMS:
        a=[r['arms']['A']['core'] for r in rows]
        outcomes=[r['arms'][k] for r in rows]
        v=[x['core'] for x in outcomes]
        assert None not in a
        summary[k]=dict(n=len(rows),correct=v.count(True),unknown=v.count(None),
                        gain=sum(t is True and not prev for t,prev in zip(v,a)),
                        loss=sum(t is False and prev for t,prev in zip(v,a)),
                        unknown_old_right=sum(t is None and prev for t,prev in zip(v,a)),
                        unknown_old_wrong=sum(t is None and not prev for t,prev in zip(v,a)),
                        exact=sum(x['exact'] for x in outcomes),copied=sum(x['copied'] for x in outcomes),
                        cap=sum(x['cap'] for x in outcomes))
    return summary


def historical(rows,groups):
    port={r['query']:r for r in groups['replay']}
    active={r['query'] for r in rows if r['scales']['M']>1}
    assert active==set(port)=={r['query'] for r in groups['format_t2g'] if r['original_open']}
    assert all(r['group']=='T2G' for r in rows if r['scales']['M']>1)
    # Match only within the event and only by exact decoded text.
    g,l=[],[]
    negatives=defaultdict(list)
    for r in rows:
        prior=r['arms']
        arms=dict.fromkeys(ARMS,prior['A'])
        accept=r['query'] in port
        if accept:
            n=port[r['query']]
            assert r['group']=='T2G' and n['image']==r['image'] and n['edit']==r['edit']
            assert n['selected']==r['selected_edit'] and abs(n['scales']['M']-r['scales']['M'])<1.e-7
            for k in ARMS:
                terms=n['arms'][k]
                matches=n['reuse'][k]
                votes={prior[v]['core'] for v in matches if prior[v]['core'] is not None}
                assert len(votes)<=1
                core=next(iter(votes),None)
                for v in matches:
                    assert prior[v]['exact']==terms['ok'] and prior[v]['copied']==terms['copied']
                if k in ('A','B','M'):
                    assert core==prior[k]['core']
                arms[k]=dict(core=core,exact=terms['ok'],copied=terms['copied'],cap=terms['cap'])
        new=dict(r,arms=arms,admit=accept,input=r['query'])
        if r['group']=='T2G':
            g.append(new)
        else:
            new['base_cap']=prior['Base']['cap']
            negatives[(r['group'],r['route'])].append(new)
            if r['group']=='T2L':
                l.append(new)
    assert len(g)==571 and len(l)==54
    images,w=cluster_weights(g+l)
    assert len(images)==129
    pts={}
    for k in ARMS:
        gv,gb=weighted(g,k,images,w)
        lv,lb=weighted(l,k,images,w)
        pts[k]=dict(G=(gv,gb),L=(lv,lb),H=(harmonic(gv,lv),harmonic(gb,lb)))
    def metric(value,sample):
        return dict(bounds=value.tolist(),ci=[float(np.quantile(sample[0],.025)),
                                              float(np.quantile(sample[1],.975))])
    overall={k:{m:metric(*x) for m,x in v.items()} for k,v in pts.items()}
    diff={k:{m:metric(x-v[m][0][::-1],y-v[m][1][::-1]) for m,(x,y) in pts['M'].items()}
          for k,v in pts.items() if k!='M'}
    summary=dict(T2G=core_counts(g),T2L=core_counts(l),active=core_counts([r for r in g if r['admit']]),
                 estimates=overall,paired_M_minus=diff,seed=SEED,images=len(images),replicates=BOOT)
    vigilance={group+'_'+mode:guard(q,group) for (group,mode),q in negatives.items()}
    return summary,vigilance


def local_audit(groups):
    """Describe the admitted same-image inputs, keeping ambiguous ownership explicit."""
    audit={}
    for tag in ('hold_ind','n5a'):
        by_prompt=defaultdict(list)
        for r in groups[tag]:
            if r['admit']:
                by_prompt[r['input']].append(r)
        entries=[]
        for uid,events in sorted(by_prompt.items()):
            first=events[0]
            assert all(e['selected']==first['selected'] and e['image']==first['image'] for e in events)
            def terms(k):
                row=first['arms'][k]
                values=[e['arms'][k]['kl'] for e in events]
                assert all(v==values[0] for v in values)
                delta=row['kl']-first['arms']['A']['kl'] if row['kl'] is not None else None
                return dict(delta=delta,selected_hit=row['copied'],same_base=row['same_base'],
                    exact=sum(r['local_audit']['matches_reference'][k] for r in events))
            entries.append(dict(image=first['image'],input=uid,n=len(events),selected=first['selected'],
                owner_matches=sum(r['edit']==r['selected'] for r in events),
                target_matches=sum(r['local_audit']['selected_matches_reference'] for r in events),
                base_matches=sum(r['local_audit']['base_matches_reference'] for r in events),
                training_negatives=first['local_audit']['negatives'],
                question_slack=first['local_audit']['below_limit'],
                arms={k:terms(k) for k in ARMS}))
        audit[tag]=entries
    return audit


def results(data,a,b,c):
    groups=validated(data)
    parent=reconstruct(a,b,c)
    old,guards=historical(parent,groups)
    guards.update({g:guard(groups[g],g) for g in LOCAL})
    checks=counts(groups['native'])
    original=c['t0']
    assert original['original_core']==original['identical']==150
    metrics=new_tasks(groups)
    inputs=sum(groups.values(),[])
    accepted=[r for r in inputs if r['admit']]
    checked=data['verification']
    assert checked['registration']==REG and checked['rendered_prompts']==958
    assert checked['redecoded_arm_records']==4*len(inputs)
    assert checked['admitted_same_tokens_as_M']=={
        k:sum(r['arms'][k]['same_m'] for r in accepted) for k in 'BRK'}
    assert all(r['admit']==(r['reason']=='admit') for r in inputs)
    pass_local={k:(checks['correct'][k]==150 and old['T2L'][k]['loss']==0 and
                    old['T2L'][k]['unknown']==0 and all(g['arms'][k]['pass_guard'] for g in guards.values()))
                for k in ARMS}
    superiority={k:metrics['primary']['M_vs'][k]['ci'][0]>0 for k in 'RBK'}
    test=dict(passed=all(superiority.values()) and pass_local['M'],positive_lower=superiority,
              locality_and_reliability=pass_local)
    return dict(registration=REG,execution=data['stats'],inputs=data['inputs'],decision=test,
                verification=checked,all_accepted=identity(accepted),
                gate={tag:identity(rows) for tag,rows in groups.items()},
                reliability=checks,original_t0=original,challenge=metrics,legacy=old,locality=guards,
                descriptive_local=local_audit(groups))


def rebuild(folder):
    def read(name):
        return json.loads((folder/('MDU_'+name+'_EVENTS.json')).read_text())
    return results(*(read(name) for name in ('MATCHED_RESPONSE','AMPLITUDE_CALIBRATION',
                                              'RESPONSE_CERTIFICATE','RESPONSE_MARGIN')))


if __name__=='__main__':
    report=Path(__file__).resolve().parents[2]/'reports/med_scope_subspace_v1_20261128'
    print(json.dumps(rebuild(report),indent=2,ensure_ascii=False,allow_nan=False))
