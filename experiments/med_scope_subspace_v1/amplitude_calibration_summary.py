"""Recompute the anonymous calibration report with the published arrays and NumPy."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys

import numpy as np

from .first_response_summary import Clusters, SEED, BOOT, label, span
from .amplitude_calibration_overall import overall

REG='bfe4411b319be89f2dd1d6416e6ce078b0d53761'
ARMS='ABP'
PAIRS=('PA','PB','BA')
BUDGET=.001


def validate(data):
    assert data['registration']==REG and data['reused']==557
    assert data['stats']['training_negative']==263 and data['stats']['owners']==150
    rows=data['events']
    assert len(rows)==1351 and len({r['query'] for r in rows})==986
    assert Counter((r['group'],r['route']) for r in rows)=={
        ('T2G','r0'):571,('T2L','r0'):54,
        **{(g,t):n for g,n in (('cross_conflict',101),('cross_nogold',198),
                                ('cross_aligned',64)) for t in ('r0','owner')}}
    decisions={}
    for r in rows:
        a,p=(r['arms'][k] for k in 'AP')
        assert (r['scale']>1)==(r['reason']=='apply')
        assert 1<=r['scale']<=r['projected_scale']<=max(1.,r['direct_scale'])+1.e-12
        assert a['same_a'] and a['same_a_text']
        if r['reason']!='apply':
            assert p==a
        if r['group'] in ('T2G','T2L'):
            assert type(a['core']) is bool
            for t in ARMS:
                v=r['arms'][t]
                obs=(v['core'],v['origin'],v['exact'])
                assert decisions.setdefault(v['payload'],obs)==obs
        if r['group']!='T2G':
            assert a['increase']==a['peak']==a['a_kl']==0
            for t in ARMS:
                x=r['arms'][t]
                assert abs(x['kl']-a['kl']-x['increase'])<1.e-8
                assert x['increase']<=x['peak']+1.e-8 and x['a_kl']>=-1.e-8
    assert dict(Counter(x[1] for x in decisions.values()))==data['unique_by_origin']
    return rows


def quantiles(values):
    x=list(values)
    if not x:
        return []
    return np.quantile(x,[.25,.5,.75]).tolist()


def activity(rows):
    changed=[r for r in rows if r['reason']=='apply']
    return dict(events=len(rows),inputs=len({r['query'] for r in rows}),edits=len({r['edit'] for r in rows}),
                images=len({r['image'] for r in rows}),views=len({r['view'] for r in rows}),
                selected_owner=sum(r['owner_selected'] for r in rows),
                gate=dict(Counter(r['reason'] for r in rows)),
                actions=len(changed),changed_tokens=sum(not r['arms']['P']['same_a'] for r in changed),
                opening_verified=sum(not r['arms']['A']['opening_match'] and
                                     r['arms']['P']['opening_match'] for r in changed),
                scale_q25_50_75=quantiles(r['scale'] for r in changed),
                direct_same_subset_q25_50_75=quantiles(r['direct_scale'] for r in changed))


def macro(rows,t,mode):
    groups=defaultdict(list)
    for r in rows:
        groups[r['edit']].append(label(r['arms'][t],mode))
    bounds=[span(v) for v in groups.values()]
    return [round(100*sum(b[j]/len(v) for b,v in zip(bounds,groups.values()))/len(groups),6)
            for j in range(2)]


def scored(rows):
    result=activity(rows)
    cluster=Clusters(rows)
    arms={}
    for t in ARMS:
        arm=[r['arms'][t] for r in rows]
        raw=cluster.difference({t:1},'core')
        strict=cluster.difference({t:1})
        arms[t]=dict(core=raw,strict=strict,exact=sum(a['exact'] for a in arm),
            exact_uncapped=sum(label(a,'exact') for a in arm),
            cap=sum(a['cap'] for a in arm),same_a=sum(a['same_a'] for a in arm),
            different_first=sum(not a['same_first'] for a in arm),
            history_strict=span(label(a,'history') for a in arm),
            history_core=span(a['core'] if a['origin'] in ('ledger','legacy') else None for a in arm),
            evidence=dict(Counter(a['origin'] for a in arm)),macro_core=macro(rows,t,'core'),
            macro_strict=macro(rows,t,'strict'))
    result['arms']=arms
    result['pairs']={mode:{p:cluster.pair(*p,mode=mode) for p in PAIRS}
                     for mode in ('core','strict','history','exact')}
    return result


def numeric_ci(cluster,values):
    sums=np.bincount(cluster.groups,weights=np.array(values,dtype=np.float64),minlength=cluster.n)
    estimates=np.einsum('ij,j->i',cluster.weights,sums)/cluster.n_boot
    return np.quantile(estimates,[.025,.975]).tolist()


def locality(rows):
    report=activity(rows)
    views=Clusters([dict(r,image=r['view']) for r in rows])
    images=Clusters(rows)
    report['arms']={}
    for t in ('Base','A','B','P'):
        items=[r['arms'][t] for r in rows]
        counts={k:sum(bool(x[k]) for x in items) for k in (
            'source_hit','copied','same_base','same_base_text','same_a','same_a_text','cap')}
        counts['gold_exact']=sum(a['exact'] for a in items) if all(a['exact'] is not None for a in items) else None
        if t!='Base':
            counts.update(avg_kl=float(np.mean([a['kl'] for a in items])),
                          median_kl=float(np.median([a['kl'] for a in items])),
                          mean_delta=float(np.mean([a['increase'] for a in items])),
                          max_delta=max(a['increase'] for a in items),
                          max_position_delta=max(a['peak'] for a in items),
                          over=sum(a['increase']>BUDGET for a in items),
                          position_over=sum(a['peak']>BUDGET for a in items),
                          unchanged_over=sum(a['increase']>BUDGET and a['same_a'] for a in items),
                          avg_a_kl=float(np.mean([a['a_kl'] for a in items])),
                          max_a_kl=max(a['a_kl'] for a in items),
                          a_kl_over=sum(a['a_kl']>BUDGET for a in items))
        report['arms'][t]=counts
    pairs={}
    for p in PAIRS:
        a,b=([r['arms'][t] for r in rows] for t in p)
        changes={}
        for metric in ('source_hit','copied','same_base','same_base_text','cap','over'):
            def value(x):
                return int(x['increase']>BUDGET if metric=='over' else x[metric])
            diff=[value(x)-value(y) for x,y in zip(a,b,strict=True)]
            changes[metric]=dict(added=diff.count(1),removed=diff.count(-1),net=sum(diff),
                source_ci_pp=numeric_ci(images,np.multiply(100,diff)),
                challenge_ci_pp=numeric_ci(views,np.multiply(100,diff)))
        delta=[x['kl']-y['kl'] for x,y in zip(a,b,strict=True)]
        changes['kl']=dict(source_ci=numeric_ci(images,delta),challenge_ci=numeric_ci(views,delta))
        pairs[p]=changes
    report['pairs']=pairs
    return report

def describe(g,l,repairs):
    """Descriptive overlap audit after observing aggregate gate traffic, no refit."""
    def support(rows):
        probed=[r for r in rows if 'support_score' in r]
        return dict(probed=len(probed),inside_positive_envelope=sum(r['support_score']<=0 for r in probed),
                    below_negative_boundary=sum(r['below_boundary'] for r in probed),
                    apply_inside_positive_envelope=sum(r['reason']=='apply' and r['support_score']<=0 for r in probed))
    def on_action(rows):
        use=[r for r in rows if r['reason']=='apply']
        if not use:
            return dict(n=0)
        return dict(n=len(use),unchanged_vs_direct=sum(r['arms']['B']['payload']==r['arms']['P']['payload'] for r in use),
                    correct_vs_direct=Clusters(use).pair('P','B',mode='core'),
                    scale_over_direct_q25_50_75=quantiles(r['scale']/r['direct_scale'] for r in use))
    def contrast(r):
        return r['arms']['P']['increase']>BUDGET
    violations=[r for r in l if contrast(r)]
    retained=[r for r in repairs if label(r['arms']['P']) is True]
    shared=[(r,v) for r in retained for v in violations if r['selected_edit']==v['selected_edit']]
    clashes=[(r,v) for r,v in shared if v['support_score'] < r['support_score']]
    return dict(t2g=support(g),t2l=support(l),t2g_activated=on_action(g),t2l_activated=on_action(l),
                t2l_owners=len({r['selected_edit'] for r in l}),
                t2l_breaching_owners=len({r['selected_edit'] for r in violations}),
                shared_selected_edits=len({r['selected_edit'] for r,v in shared}),
                reversed_order_edits=len({r['selected_edit'] for r,v in clashes}),
                affected_repairs=len({r['query'] for r,v in clashes}),
                involved_t2l_inputs=len({v['query'] for r,v in clashes}))


def build(data):
    rows=validate(data)
    t2g=[r for r in rows if r['group']=='T2G']
    t2l=[r for r in rows if r['group']=='T2L']
    kept=[r for r in t2g if r['arms']['A']['core']]
    missed=[r for r in t2g if not r['arms']['A']['core']]
    shared=[r for r in missed if not r['med'] and r['owner_selected']]
    other=[r for r in missed if r not in shared]
    prev_repair=[r for r in shared if label(r['arms']['B']) is True]
    prev_loss=[r for r in kept if r['arms']['B']['core'] is False]
    assert list(map(len,(shared,kept,other,prev_repair,prev_loss)))==[69,488,14,62,4]
    assert sum(r['arms']['A']['cap'] for r in kept)==3
    assert len({r['query'] for r in t2l})==52
    panels=dict(overall=t2g,repair=shared,preserve=kept,other=other,
                fixed62=prev_repair,loss4=prev_loss,old46=[r for r in kept if not r['med']],t2l=t2l)
    stats={name:scored(v) for name,v in panels.items()}
    local={'T2L':locality(t2l)}
    for family in ('cross_conflict','cross_nogold','cross_aligned'):
        for route in ('owner','r0'):
            local[family+'_'+route]=locality([r for r in rows if r['group']==family and r['route']==route])
    passed=dict(keep_62=stats['fixed62']['arms']['P']['strict']['count'][0]==62,
                restore_4=stats['loss4']['arms']['P']['strict']['count'][0]==4,
                keep_488=stats['preserve']['arms']['P']['core']['count'][0]==488,
                no_loss_on_other14=stats['other']['pairs']['core']['PA']['loss']==0,
                t2l_kept=all(r['arms']['P']['core'] is True for r in t2l if r['arms']['A']['core']),
                each_kl_in_budget=all(s['arms']['P']['over']==0 for s in local.values()),
                no_new_cross_copy=all(s['pairs']['PA'][k]['added']==0
                  for name,s in local.items() if name.startswith(('cross_conflict','cross_nogold'))
                  for k in ('source_hit','copied')),
                no_base_agreement_loss=all(s['pairs']['PA'][k]['removed']==0
                  for s in local.values() for k in ('same_base','same_base_text')))
    details=[]
    for i,r in enumerate(rows,1):
        if r['group']!='T2G':
            continue
        if r in prev_loss or (r in prev_repair and not label(r['arms']['P'])) or (
                r in kept and r['arms']['P']['core'] is not True):
            details.append(dict(event=i,was_loss=r in prev_loss,was_repair=r in prev_repair,
                                action=r['reason'],applied_scale=r['scale'],direct_scale=r['direct_scale'],
                                semantic={k:r['arms'][k]['core'] for k in ARMS}))
    return dict(registration=REG,bootstrap_seed=SEED,replicates=BOOT,budget=BUDGET,
                stats=data['stats'],reused=data['reused'],unique_by_origin=data['unique_by_origin'],
                panels=stats,local=local,criteria=passed,passed=all(passed.values()),details=details,
                exploratory=describe(t2g,t2l,prev_repair),overall=overall(t2g,t2l))


if __name__=='__main__':
    src=Path(sys.argv[1]) if len(sys.argv)>1 else (
        Path(__file__).resolve().parents[2]/'reports'/'med_scope_subspace_v1_20261128'/
        'MDU_AMPLITUDE_CALIBRATION_EVENTS.json')
    print(json.dumps(build(json.loads(src.read_text())),indent=2,allow_nan=False))
