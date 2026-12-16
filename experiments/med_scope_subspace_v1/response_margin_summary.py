"""Rebuild paired estimates from the public three-stage, label-free action chain."""
from pathlib import Path
import json
import math

from .amplitude_calibration_overall import overall
from .amplitude_calibration_summary import quantiles
from .first_response_summary import Clusters, label
from .response_certificate_summary import (
    reconstruct as reconstruct_prior, panel, local, published_upper_bounds,
)

REG='911d678b890b2dc308fad7fb454d7bb16286db47'
TAGS='FZDWM'


def log_odds(s):
    assert s>0
    return -s-math.log(-math.expm1(-s))


def check(action,prior):
    g=action['parent']
    assert prior['parent']==g>1.
    z0=log_odds(prior['a'])
    z1=log_odds(prior['b'])
    positive=log_odds(prior['c'])
    negative=action['anchor']
    assert negative>=0 and 2.*action['zero']==positive
    assert action['count']>=0 and (action['count'] or negative==0.)
    visual=all(prior['inside'])
    margin=(positive+negative)/2 if positive>negative else None
    assert margin==action['margin']
    proof=visual and z0<=0.<z1
    easy=visual and z0<positive/2<=z1
    full=margin is not None and z0<margin<=z1
    s=action['scales']
    expected=dict(F=proof,Z=easy,D=visual and full,W=full)
    assert all(s[t]==(g if passed else 1.) for t,passed in expected.items())
    if full and visual:
        trial=min(g,max(1.,1.+(g-1)*(margin-z0)/(z1-z0)))
        assert abs(action['trial']-trial)<1.e-10
        verified=action['measured']>=margin
        assert s['M']==(action['trial'] if verified else g)
    else:
        assert action['trial'] is action['measured'] is None and s['M']==1.
    assert ('new_match' in action)==(1.<s['M']<g)
    assert s['M']<=s['D'] and s['M']>=1.
    if 'new_match' in action:
        assert action['same_endpoint']


def reconstruct(parent,cert,delta):
    rows=reconstruct_prior(parent,cert)
    assert delta['parent']==parent['registration'] and delta['registration']==REG
    assert delta['t0']==cert['t0']
    actions={(a['query'],a['route']):a for a in delta['actions']}
    old={(a['query'],a['route']):a for a in cert['actions']}
    assert len(actions)==len(delta['actions']) and set(actions)==set(old)
    for key,a in actions.items():
        check(a,old[key])
    output=[]
    for r in rows:
        action=actions.get((r['query'],r['route']))
        arms=dict(r['arms'])
        scales={}
        for t in TAGS:
            g=scales[t]=action['scales'][t] if action else 1.
            m=arms['A'] if g==1. else arms['P']
            if 1.<g<r['scale'] and r['group']!='T2G':
                assert t=='M'
                m={**m,**action['kl']}
            arms[t]=m
            if r['group']!='T2G':
                assert abs(m['kl']-arms['A']['kl']-m['increase'])<1.e-8
        output.append(dict(r,arms=arms,scales=scales))
    return output


def assess(metrics,groups,t0):
    scores=metrics['arms']
    quoted=published_upper_bounds()
    best=max(*quoted.values(),*(scores[k]['H']['pct'][1] for k in ('A','med','be')))
    main=scores['M']
    test=dict(above_H=main['H']['pct'][0]>best,
              keeps_L=main['L']['pct'][0]>=scores['A']['L']['pct'][1],
              native=t0['original_core']==t0['identical']==150 and not t0['original_cap'],
              kl_guard=not any(x['over'] for x in groups.values()),
              no_new_leak=not any(x['paired_to_A'][k]['added']
                for name,x in groups.items() if name.startswith(('cross_conflict','cross_nogold'))
                for k in ('copied','source_hit')),
              preserves_base=not any(x['paired_to_A'][k]['removed']
                for x in groups.values() for k in ('same_base','same_base_text')))
    return dict(checks=test,passed=all(test.values()),target=best,other_H_bounds=quoted,
        positive_paired_lower_bound={k:metrics['paired'][k]['H']['ci'][0]>0 for k in ('A','med','be')})


def descriptive(rows,labels):
    """Post hoc decomposition only. Not consulted in the declared pass decision."""
    from collections import Counter
    g={r['query']:r for r in rows if r['group']=='T2G'}
    assert len(labels)==len(g)==571 and {row[0] for row in labels}==set(g)
    counts=Counter(k for _,k,_,_ in labels)
    assert counts==dict(paraphrase=140,negation_uncertainty=141,
                        numeric_perturbation=131,distractor_insertion=145,unknown=14)
    assert sum(v=='U' for _,_,v,_ in labels)==10
    def tab(items):
        changed=[r for r in items if r['scales']['M']>1]
        gains=[r for r in items if r['arms']['M']['core'] and not r['arms']['A']['core']]
        return dict(events=len(items),actions=len(changed),
                    scores={t:sum(r['arms'][t]['core'] for r in items) for t in 'AFZDM'},
                    paired=Clusters(items).pair('M','A',mode='core'),
                    gain_edits=len({r['edit'] for r in gains}),
                    gain_images=len({r['image'] for r in gains}),
                    exact_gains=sum(r['arms']['M']['exact'] for r in gains),
                    selected_target_gains=sum(r['arms']['M']['copied'] for r in gains),
                    non_owner_gains=sum(not r['owner_selected'] for r in gains),
                    evidence=dict(Counter(r['arms']['M']['origin'] for r in gains)))
    out={k:tab([g[i] for i,category,_,_ in labels if category==k]) for k in sorted(counts)}
    out['all']=tab(list(g.values()))
    out['old_avoidance']=tab([g[i] for i,_,_,error in labels if error=='A'])
    out['uncertain_reference']=tab([g[i] for i,_,v,_ in labels if v=='U'])
    kept=[g[i] for i,_,v,_ in labels if v!='U']
    out['without_uncertain']=tab(kept)
    out['owner_selected']=tab([r for r in g.values() if r['owner_selected']])
    from .amplitude_calibration_overall import weighted, harmonic
    l=[r for r in rows if r['group']=='T2L']
    lookup={v:i for i,v in enumerate(sorted({r['image'] for r in kept+l}))}
    assert len(lookup)==129 and len({r['edit'] for r in kept})==150
    weights=Clusters(kept+l).weights
    results={}
    for arm in ('A','M','med','be'):
        mg,sg=weighted(kept,arm,lookup,weights)
        ml,sl=weighted(l,arm,lookup,weights)
        results[arm]=(mg,harmonic(mg,ml),harmonic(sg,sl))
    import numpy as np
    out['without_uncertain']['equal_edit']={k:dict(G=float(g0[0]),H=float(h[0]),
        paired_H_to_M=np.quantile(results['M'][2][0]-samples[0],[.025,.975]).tolist())
        for k,(g0,h,samples) in results.items()}
    return out


def build(parent,cert,delta):
    rows=reconstruct(parent,cert,delta)
    g=[r for r in rows if r['group']=='T2G']
    l=[r for r in rows if r['group']=='T2L']
    keep=[r for r in g if r['arms']['A']['core']]
    miss=[r for r in g if not r['arms']['A']['core']]
    shared=[r for r in miss if not r['med'] and r['owner_selected']]
    rest=[r for r in miss if r not in shared]
    fix=[r for r in shared if label(r['arms']['B'])]
    broken=[r for r in keep if not r['arms']['B']['core']]
    assert list(map(len,(g,l,keep,shared,rest,fix,broken)))==[571,54,488,69,14,62,4]
    blocks=dict(T2G=g,T2L=l,keep=keep,shared69=shared,other14=rest,fixed62=fix,loss4=broken)
    sets={'T2L':l}
    for k in ('cross_conflict','cross_nogold','cross_aligned'):
        for mode in ('owner','r0'):
            sets[k+'_'+mode]=[r for r in rows if r['group']==k and r['route']==mode]
    metrics=overall(g,l,arms=(*'ABPJEVQS',*TAGS,'med','be'),primary='M')
    result=dict(registration=REG,t0=delta['t0'],stats=delta['stats'],overall=metrics)
    result['panels']={t:{name:panel(v,t) for name,v in blocks.items()} for t in TAGS}
    result['local']={t:{name:local(v,t) for name,v in sets.items()} for t in TAGS}
    result['goal']=assess(metrics,result['local']['M'],delta['t0'])
    actions=delta['actions']
    chosen=[a for a in actions if a['scales']['D']>1]
    smaller=[a for a in chosen if a['scales']['M']<a['parent']]
    missing={tuple(k) for k in delta['no_independent']}
    absent={}
    for name,x in {'T2G':g,**sets}.items():
        items=[r for r in x if (r['query'],r['route']) in missing]
        absent[name]=dict(events=len(items),selected_edits=len({r['selected_edit'] for r in items}),
                          actions=sum(r['scales']['M']>1. for r in items))
        if items and name in ('T2G','T2L'):
            absent[name]['comparison']=Clusters(items).pair('M','A',mode='core')
    stats=delta['stats']
    assert stats['negatives']==263 and stats['missing']==8
    result['diagnostics']=dict(
        prior_actions=len(actions),joint=len(chosen),smaller=len(smaller),
        same_output=sum(a['same_endpoint'] for a in smaller),
        smaller_mismatch=sum(not a['new_match'] for a in smaller),
        endpoint_mismatch=sum(not a['endpoint_match'] for a in actions if a['scales']['F']>1),
        trained_overlap=150-len(stats['boundaries']),negative_active=sum(q>0 for q in stats['anchors']),
        multiplier_q25_50_75=quantiles(a['scales']['M'] for a in chosen),
        endpoint_multiplier_q25_50_75=quantiles(a['parent'] for a in chosen),
        relative_reduction_q25_50_75=quantiles(1.-(a['scales']['M']-1.)/(a['parent']-1.) for a in chosen),
        threshold_q25_50_75=quantiles(stats['boundaries']),no_independent=absent,
        paired_by_event={name:{t:Clusters(x).pair('M',t,mode='core') for t in 'ABPJFZDW'} for name,x in
                         [('T2G',g),('T2L',l)]})
    result['posthoc']=descriptive(rows,delta['posthoc'])
    return result


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]/'reports'/'med_scope_subspace_v1_20261128'
    baseline=json.loads((root/'MDU_AMPLITUDE_CALIBRATION_EVENTS.json').read_text())
    cert=json.loads((root/'MDU_RESPONSE_CERTIFICATE_EVENTS.json').read_text())
    data=json.loads((root/'MDU_RESPONSE_MARGIN_EVENTS.json').read_text())
    print(json.dumps(build(baseline,cert,data),indent=2,allow_nan=False))
