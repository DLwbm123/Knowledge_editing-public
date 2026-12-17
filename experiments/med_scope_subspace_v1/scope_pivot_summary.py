"""CPU-only reconstruction from the public anonymous events and previous ledgers."""
from collections import Counter,defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from .amplitude_calibration_overall import weighted,harmonic
from .matched_response_score import NEW
from .matched_response_summary import ratio
from .response_margin_summary import reconstruct

REG='aa242f7ba31f616a1fd9502c067bfbe8ee7997ec'
SEED=20261219
BOOT=10000
LIMIT=.001
SCALARS=('L','V','R','T')
MOVES=('P','K',*SCALARS,'E')
ARMS=('A','M','UM','NM','QM','NP','NK',*('Q'+a for a in MOVES),*MOVES,'B')
FOCUS=('A','M','UM','NM','QM','QP','QK','NP','NK','P','K','B')
COMPARISONS=(('QM','A'),('NM','M'),('QM','M'),('QM','NM'),('QM','UM'),('QP','A'),('QP','M'),
             ('QP','QM'),('QP','QK'),('QP','NP'),('NP','NK'),('P','K'),('P','A'),('P','B'))
CHALLENGE=('hold_ind','n5a','n5b','new_ind','T2L','cross_conflict','cross_nogold','cross_aligned')


def dispatch(row,arm):
    g=row['gate']
    if arm in ('A','M'):
        return arm,None
    if arm in ('UM','QM','NM'):
        return ('M' if g[arm] else 'A'),None
    key=arm[0] if len(arm)==2 else 'Q'
    if len(arm)==2 and g[key+'M']:
        return 'M',None
    if not g[key+'try']:
        return 'A',None
    if arm=='B':
        return 'B',None
    m=arm[-1]
    if row['pivot'] and row['pivot']['ok'][m]:
        return 'P',m
    return 'A',None


def tests(row):
    g=row['gate']
    z=row['pivot']
    assert all(g[k+'M']==(g['M'] and g[k]) for k in 'UNQ')
    for k in 'NQ':
        d=(row['competition'] or {}).get(k)
        assert g[k]==(d is not None and d['positive']>max(0.,d['negative']))
        assert g[k+'try']==(row['visual'] and row['ratio']>1 and (g[k] or g['M']))
    if z is None:
        return
    assert g['Ntry'] or g['Qtry']
    if z['ok']['P']:
        assert z['index']<min(z['length_a'],z['length_b'],z['length_p'])
        assert z['index']<z['common_b']<=min(z['length_b'],z['length_p'])
        assert z['same_b']==(z['length_b']==z['length_p']==z['common_b'])
    v=z['delta']
    assert v['K']==min(v[k] for k in SCALARS if v[k] is not None)
    assert all(x is None or x+1.e-9>=v['P'] for x in v.values())
    for k,x in v.items():
        assert z['ok'][k]==(x is not None and x<=LIMIT)
        if 'effect' in z:
            assert z['effect'][k]==(x/z['length'] if z['on_base'] and z['ok'][k] else 0.)


def group_records(data,first,cert,margin,prior):
    assert data['registration']==REG and len(data['records'])==3097
    history={(r['query'],r['route'],r['edit']):r for r in reconstruct(first,cert,margin)}
    prev=prior['records']
    assert len(prev)==2824
    groups=defaultdict(list)
    for i,r in enumerate(data['records']):
        tests(r)
        a=r['arms']['A']
        tag=r['group']
        legacy=tag in ('T2G','T2L')
        old=None
        if i<len(prev):
            earlier=prev[i]
            assert all(r[k]==earlier[k] for k in ('input','group','mode','edit','image','selected'))
            assert r['gate']['U']==earlier['admit']
            assert all(a[k]==v for k,v in earlier['arms']['A'].items())
            old=earlier['arms'].get('F',earlier['arms']['A'])
            if 'prior_index' not in r:
                event=history.pop((r['query'],r['mode'],r['edit']))
                assert (tag,r['image'],r['selected'])==(event['group'],event['image'],event['selected_edit'])
                previous=event['arms']
        else:
            assert tag in ('new_pos','new_ind')
        raw={}
        for k,v in r['arms'].items():
            w=dict(v)
            if legacy:
                labels={previous[c]['core'] for c in v['match'] if previous[c]['core'] is not None}
                assert len(labels)<=1
                w['core']=next(iter(labels),None)
                assert all(previous[c]['exact']==v['ok'] for c in v['match'])
            raw[k]=w
        shown={}
        for arm in ARMS:
            key,update=dispatch(r,arm)
            choice=raw.get(key,raw['A'])
            if update and 'kl' in a:
                choice=dict(choice,kl=a['kl']+r['pivot']['effect'][update])
            shown[arm]=choice
        if legacy:
            for k in 'AM':
                assert shown[k]['core']==previous[k]['core']
        groups[tag].append(dict(r,arms=shown,earlier=old))
    assert not history
    assert len(groups['T2G'])==571 and len(groups['T2L'])==54
    return groups

def clusters(rows):
    ix={im:i for i,im in enumerate(sorted({r['image'] for r in rows}))}
    n=len(ix)
    draw=np.random.default_rng(SEED).integers(0,n,size=(BOOT,n))
    weights=np.zeros((BOOT,n),dtype=np.int64)
    np.add.at(weights,(np.arange(BOOT)[:,None],draw),1)
    return ix,weights


def fractions(rows,ix,weights):
    m=np.zeros((len(ix),len(ARMS)+1),dtype=np.int64)
    for r in rows:
        m[ix[r['image']]]+=[1]+[int(r['arms'][a]['ok']) for a in ARMS]
    return ratio(m,weights)


def intervals(point,samples):
    valid=samples[np.isfinite(samples).all(1)]
    assert len(valid)
    def stats(v,x):
        return dict(pct=float(v),ci=list(map(float,np.quantile(x,[.025,.975]))))
    table={a:stats(p,s) for a,p,s in zip(ARMS,point,valid.T)}
    pairs={}
    for a,b in COMPARISONS:
        i,j=ARMS.index(a),ARMS.index(b)
        pairs[a+'_'+b]=stats(point[i]-point[j],valid[:,i]-valid[:,j])
    return dict(replicates=len(valid),arms=table,paired=pairs)


def counts(rows):
    result=dict(n=len(rows),images=len({r['image'] for r in rows}),
                correct={a:sum(r['arms'][a]['ok'] for r in rows) for a in ARMS})
    pairs={}
    for a,b in COMPARISONS:
        diff=Counter()
        gain=loss=0
        for r in rows:
            dx=int(r['arms'][a]['ok'])-int(r['arms'][b]['ok'])
            gain+=int(dx>0)
            loss+=int(dx<0)
            diff[r['image']]+=dx
        assert result['correct'][a]-result['correct'][b]==gain-loss
        pairs[a+'_'+b]=dict(gain=gain,loss=loss,images_up=sum(x>0 for x in diff.values()),
                             images_down=sum(x<0 for x in diff.values()))
    return dict(**result,pairs=pairs)


def exact(rows):
    ix,w=clusters(rows)
    return dict(**counts(rows),bootstrap=intervals(*fractions(rows,ix,w)))


def challenge(groups):
    rows={k:groups[k] for k in NEW}
    ix,w=clusters(sum(rows.values(),[]))
    by_pair=defaultdict(list)
    for r in rows['cond']:
        by_pair[r['pair']].append(r)
    assert len(by_pair)==44
    rows['cond']=[]
    for pair in by_pair.values():
        assert len(pair)==2 and {r['positive'] for r in pair}=={True,False}
        assert len({(r['edit'],r['image']) for r in pair})==1
        rows['cond'].append(dict(image=pair[0]['image'],
            arms={k:dict(ok=all(r['arms'][k]['ok'] for r in pair)) for k in ARMS}))
    estimates={k:fractions(q,ix,w) for k,q in rows.items()}
    def avg(tags):
        return intervals(*(np.mean([estimates[t][i] for t in tags],axis=0) for i in (0,1)))
    return dict(tables={k:dict(**counts(q),bootstrap=intervals(*estimates[k])) for k,q in rows.items()},
                condition_true=counts([r for r in groups['cond'] if r['positive']]),
                condition_false=counts([r for r in groups['cond'] if not r['positive']]),
                composition=avg(('count','pair','cond')),all_five=avg(NEW),images=len(ix))


def core(rows):
    result={}
    for k in ARMS:
        totals=Counter((r['arms']['A']['core'],r['arms'][k]['core']) for r in rows)
        values=[r['arms'][k] for r in rows]
        result[k]=dict(correct=sum(v['core'] is True for v in values),
                       unknown=sum(v['core'] is None for v in values),
                       gain=totals[False,True],loss=totals[True,False],
                       unknown_old_right=totals[True,None],unknown_old_wrong=totals[False,None],
                       exact=sum(v['ok'] for v in values),cap=sum(v['cap'] for v in values))
    return result


def legacy(g,l):
    ix,w=clusters(g+l)
    assert len(ix)==129
    measures={}
    for a in ARMS:
        gv,gb=weighted(g,a,ix,w)
        lv,lb=weighted(l,a,ix,w)
        measures[a]=dict(G=(gv,gb),L=(lv,lb),H=(harmonic(gv,lv),harmonic(gb,lb)))
    def bounds(pt,boot):
        return dict(pct=pt.tolist(),ci=[float(np.quantile(boot[0],.025)),float(np.quantile(boot[1],.975))])
    fixed={a:{k:bounds(*x) for k,x in values.items()} for a,values in measures.items()}
    paired={a+'_'+b:{k:bounds(v-measures[b][k][0][::-1],z-measures[b][k][1][::-1])
            for k,(v,z) in measures[a].items()} for a,b in COMPARISONS}
    old=[r for r in g if r['arms']['M']['core'] is True and r['arms']['A']['core'] is False]
    assert len(old)==30
    proof=[dict(query=r['query'],image=r['image'],edit=r['edit'],gate=r['gate'],
                core={a:r['arms'][a]['core'] for a in FOCUS}) for r in old]
    other=[r for r in g if not (r['arms']['M']['core'] is True and r['arms']['A']['core'] is False)]
    return dict(T2G=core(g),T2L=core(l),G_L_H=fixed,paired=paired,images=len(ix),
                kept=core(old),repairs=proof,other=core(other))


def gate(rows):
    summary=dict(n=len(rows),unique=len({r['input'] for r in rows}),
                 images=len({r['image'] for r in rows}),owner=sum(r['edit']==r['selected'] for r in rows),
                 visual=sum(r['visual'] for r in rows))
    for k in rows[0]['gate']:
        summary[k]=sum(r['gate'][k] for r in rows)
    return summary


def protection(rows,group):
    required=group not in ('T2L','cross_aligned')
    table={}
    for k in ARMS:
        pairs=[(r['arms'][k],r['arms']['A']) for r in rows]
        diff=[v['kl']-a['kl'] for v,a in pairs]
        assert np.isfinite(diff).all()
        flags=('source_hit','copied','same_base','same_base_text')
        changes={f:dict(total=sum(v[f] for v,_ in pairs),added=sum(v[f] and not a[f] for v,a in pairs),
                        lost=sum(a[f] and not v[f] for v,a in pairs)) for f in flags}
        bad=[r for r,d in zip(rows,diff) if d>LIMIT]
        passed=not bad and not changes['same_base']['lost'] and not changes['same_base_text']['lost']
        if required:
            passed=passed and not changes['source_hit']['added'] and not changes['copied']['added']
        table[k]=dict(**changes,over=len(bad),unique_over=len({r['input'] for r in bad}),
                      images_over=len({r['image'] for r in bad}),maximum_increase=max(diff),
                      median_increase=median(diff),median_kl=median(v['kl'] for v,_ in pairs),
                      changed=sum(not v['same_a'] for v,_ in pairs),passed=passed)
    return dict(**gate(rows),arms=table)


def failures(rows):
    details=[]
    for r in rows:
        prev=r['earlier']
        a=r['arms']['A']
        delta={k:r['arms'][k]['kl']-a['kl'] for k in FOCUS}
        old=prev['kl']-a['kl'] if prev else None
        if max(delta.values())>LIMIT or (old is not None and old>LIMIT):
            details.append(dict(index=r['index'],input=r['input'],group=r['group'],mode=r['mode'],
                image=r['image'],edit=r['edit'],delta=delta,prior_F=old,gate=r['gate']))
    return details

def paired_risk(groups):
    """Paired event rates. Resample source images jointly within the new wrapper panel."""
    def risk(rows,ix,w):
        keys=('M','UM','NM','QM','QP','QK','NP','NK','P','K','B')
        if all(r['earlier'] for r in rows):
            keys+=('previous_F',)
        counts=np.zeros((len(ix),1+len(keys)),dtype=np.int64)
        for r in rows:
            a=r['arms']['A']
            values=[(r['earlier'] if k=='previous_F' else r['arms'][k]) for k in keys]
            counts[ix[r['image']]]+=[1]+[int(v['kl']-a['kl']>LIMIT) for v in values]
        scores,rep=ratio(counts,w)
        valid=rep[np.isfinite(rep).all(1)]
        def interval(point,x):
            return dict(pct=float(point),ci=list(map(float,np.quantile(x,[.025,.975]))))
        results={k:interval(s,v) for k,s,v in zip(keys,scores,valid.T)}
        contrasts={}
        for a,b in (('QM','M'),('QM','previous_F'),('QP','QK'),('QM','NM'),('QP','QM')):
            if b in keys:
                i,j=keys.index(a),keys.index(b)
                contrasts[a+'_'+b]=interval(scores[i]-scores[j],valid[:,i]-valid[:,j])
        return dict(**gate(rows),rates=results,paired=contrasts,replicates=len(valid))
    g=groups['hold_ind']+groups['n5a']
    h=groups['new_ind']
    seen=[r for r in h if r['parent_seen']]
    unseen=[r for r in h if not r['parent_seen']]
    original=clusters(groups['T2G']+groups['T2L'])
    fresh=clusters(groups['new_pos']+h)
    return dict(original=risk(g,*original),wrapped=risk(h,*fresh),wrapped_seen=risk(seen,*fresh),
                wrapped_unseen=risk(unseen,*fresh),all_same_image=risk(g+h,*fresh))


def pivots(rows,key='Q',extra=False):
    considered=[r for r in rows if r['gate'][key+'try'] and not (extra and r['gate'][key+'M'])]
    active=[r for r in considered if r['pivot']]
    stats=[r['pivot'] for r in active]
    improved=[r for r in active if r['pivot']['ok']['P'] and not r['pivot']['ok']['K']]
    paths=[s for s in stats if 'effect' in s]
    costs=[s['delta']['K']-s['delta']['P'] for s in stats]
    def summarize(xs):
        return dict(minimum=min(xs),median=median(xs),maximum=max(xs)) if xs else None
    result=dict(eligible=len(considered),split=len(active),first_word=sum(s['index']==0 for s in stats),
                most_efficient=dict(Counter(s['best'] for s in stats)),
                feasible={a:sum(s['ok'][a] for s in stats) for a in MOVES},
                cost_reduction=summarize(costs),strictly_cheaper=sum(x>1e-9 for x in costs),
                extra_feasible=len(improved),extra_images=len({r['image'] for r in improved}),
                kl_delta={k:summarize([s['delta'][k] for s in stats if s['delta'][k] is not None])
                          for k in MOVES},
                on_base=sum(s['on_base'] for s in paths),local=len(paths),
                max_full_path_roundoff=max([0.]+[abs(s['full_path_roundoff']) for s in paths]),
                decoder_rechecks=sum(s['cached_rechecks'] for s in stats))
    if improved and all('ok' in r['arms']['A'] for r in improved):
        result['extra_answers']=counts(improved)
    return result


def assess(original,task,probes):
    g=task['T2G']
    fresh=task['new_pos']['correct']
    safe={}
    for k in ARMS:
        tests=dict(keeps_30=original['kept'][k]['correct']==30,
                   T0=task['native']['correct'][k]==150,
                   new_positive=fresh[k]>=fresh['A'],
                   guard=all(v['arms'][k]['passed'] for v in probes.values()))
        for t in ('T2G','T2L'):
            y=original[t][k]
            tests[t]=y['loss']==y['unknown_old_right']==0
        safe[k]=dict(components=tests,passed=all(tests.values()))
    net={c:g['correct']['QP']-g['correct'][c] for c in ('QK','QM')}
    lower={c:g['bootstrap']['paired']['QP_'+c]['ci'][0] for c in net}
    behavior=(min(net.values())>0 and g['pairs']['QP_QK']['images_up']>=2)
    return dict(protection=safe,scope=safe['QM']['passed'],unwhitened=safe['NM']['passed'],
                unique_whitening=safe['QM']['passed'] and not safe['NM']['passed'],
                primary_net=net,primary_ci_lower=lower,
                images_gaining=g['pairs']['QP_QK']['images_up'],behavior=behavior,
                independent=behavior and safe['QP']['passed'],
                supported=behavior and safe['QP']['passed'] and min(lower.values())>0)


def diagnostic(groups,posthoc):
    """Describe locked contrasts. Do not change a gate, score, or input."""
    rows=groups['T2G']
    extra={}
    for a,b in (('P','K'),('QP','QK'),('QP','QM'),('QP','M'),('QP','A')):
        wins=[r for r in rows if r['arms'][a]['ok'] and not r['arms'][b]['ok']]
        extra[a+'_'+b]=dict(exact_wins=len(wins),target_matches=sum(r['arms'][a]['source_hit'] for r in wins),
            core_repairs=sum(r['arms'][a]['core'] is True and r['arms'][b]['core'] is False for r in wins))
    selected=[]
    for r in rows:
        z=r['pivot']
        if not z or not r['gate']['Qtry']:
            continue
        if not (z['ok']['P'] or (r['gate']['M'] and not r['gate']['QM'])):
            continue
        selected.append(dict(query=r['query'],variant=posthoc[r['query']],image=r['image'],edit=r['edit'],
            own=r['edit']==r['selected'],gates={k:r['gate'][k] for k in ('M','N','Q')},
            margin={a:x['positive']-x['negative'] for a,x in r['competition'].items()},
            position=z['index']+1,delta_P=z['delta']['P'],delta_K=z['delta']['K'],
            eligible={k:z['ok'][k] for k in ('P','K')},same_B=z.get('same_b'),
            core={k:r['arms'][k]['core'] for k in FOCUS},exact={k:r['arms'][k]['ok'] for k in FOCUS}))
    local=groups['hold_ind']+groups['n5a']+groups['new_ind']
    risk={}
    for a in FOCUS:
        cases=[r for r in local if r['arms'][a]['kl']-r['arms']['A']['kl']>LIMIT]
        risk[a]=dict(events=len(cases),unique=len({r['input'] for r in cases}),
                     images=len({r['image'] for r in cases}),by_image=dict(Counter(str(r['image']) for r in cases)))
    return dict(gains=extra,pivot_or_veto=selected,over_same_image=risk)


def evaluate(data,first,cert,margin,prior):
    groups=group_records(data,first,cert,margin,prior)
    original=legacy(groups['T2G'],groups['T2L'])
    task={t:exact(groups[t]) for t in ('T2G','native','new_pos')}
    split=defaultdict(list)
    for tag,rows in groups.items():
        for r in rows:
            split[tag+'_'+r['mode']].append(r)
    probes={k:protection(rs,rs[0]['group']) for k,rs in split.items() if rs[0]['group'] in CHALLENGE}
    local=sum([groups[k] for k in CHALLENGE],[])
    assert all('kl' in r['arms']['A'] for r in local)
    def over(r,v):
        return v['kl']-r['arms']['A']['kl']>LIMIT
    past=[r for r in local if r['group'] in ('hold_ind','n5a')]
    eight=[r for r in past if over(r,r['arms']['M'])]
    two=[r for r in past if over(r,r['earlier'])]
    assert len(eight)==8 and len(two)==2 and len({r['input'] for r in eight})==5
    subsets={'former8_M':eight,'former2_F':two}
    for tag in ('hold_ind','n5a','new_ind'):
        for val,label in ((True,'seen'),(False,'unseen')):
            subsets[tag+'_'+label]=[r for r in groups[tag] if r['parent_seen']==val]
    details={k:dict(protection=protection(rs,k),answer=counts(rs)) for k,rs in subsets.items() if rs}
    posthoc={i:t for i,t,_,_ in margin['posthoc']}
    g=groups['T2G']
    assert len(posthoc)==571 and set(posthoc)=={r['query'] for r in g}
    variants={}
    for t in sorted(set(posthoc.values())):
        part=[r for r in g if posthoc[r['query']]==t]
        variants[t]=dict(gate=gate(part),answer=counts(part),core=core(part))
    result=dict(registration=REG,decision=assess(original,task,probes),seed=SEED,replicates=BOOT,
                records=len(data['records']),unique=data['unique_inputs'],training=data['fit'],
                panels=data['groups'],work=data['work'],usage=data['usage'],checked=data['checked'],
                exposure=data['exposure'],
                gate={k:gate(rs) for k,rs in split.items()},exact=task,legacy=original,
                variants_descriptive=variants,diagnostic=diagnostic(groups,posthoc),challenge=challenge(groups),
                local_answers={k:counts(groups[k]) for k in ('hold_ind','n5a','new_ind','T2L')},
                locality=probes,details=details,violations=failures(local),
                pivots={k:dict(single=pivots(rs),fallback=pivots(rs,extra=True),
                              n_fallback=pivots(rs,'N',True)) for k,rs in split.items()},
                all_local=pivots(local),paired_risk=paired_risk(groups))
    return result


def rebuild(folder):
    def events(name):
        return json.loads((folder/('MDU_'+name+'_EVENTS.json')).read_text())
    return evaluate(*(events(tag) for tag in ('SCOPE_PIVOT','AMPLITUDE_CALIBRATION',
                     'RESPONSE_CERTIFICATE','RESPONSE_MARGIN','SCOPE_FREE')))


if __name__=='__main__':
    folder=Path(__file__).resolve().parents[2]/'reports/med_scope_subspace_v1_20261128'
    print(json.dumps(rebuild(folder),ensure_ascii=False,allow_nan=False,indent=2))
