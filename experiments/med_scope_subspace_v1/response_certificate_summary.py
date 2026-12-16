"""Reconstruct the prespecified arms from anonymous actions and the frozen parent."""
from pathlib import Path
import json
import math

from .amplitude_calibration_overall import overall
from .amplitude_calibration_summary import validate, scored, locality, quantiles
from .first_response_summary import Clusters, label

REG='f64c826f09623e0c1b4ddefa7be19bd817534395'
TAGS='JEVQS'
HALF=math.log(2.)


def check(action):
    g=action['parent']
    a,b,c=(action[k] for k in 'abc')
    assert all(math.isfinite(x) and x>=0 for x in (a,b,c,g))
    assert g>1 and c<=HALF
    v=all(action['inside'])
    j=b<HALF<=a
    e=b<HALF and b<=c and (a>=HALF or a>c)
    q=e and v
    s=action['scales']
    assert all(s[t]==(g if passed else 1.) for t,passed in zip('JEVQ',[j,e,v,q]))
    if q:
        fraction=min(1.,max(0.,(a-c)/(a-b)))
        candidate=min(g,max(1.,1.+(g-1)*fraction))
        assert action['attempt']==candidate
        assert s['S']==(candidate if action['trial']<=c and action['trial']<HALF else g)
    else:
        assert action['trial'] is action['attempt'] is None and s['S']==1.
    assert ('new_match' in action)==(1.<s['S']<g)
    assert s['S']<=s['Q'] and s['S']>=1.
    if 'new_match' in action:
        assert action['same_endpoint']


def reconstruct(parent,delta):
    rows=validate(parent)
    assert delta['parent']==parent['registration'] and delta['registration']==REG
    actions={(a['query'],a['route']):a for a in delta['actions']}
    assert len(actions)==len(delta['actions'])
    assert set(actions)=={(r['query'],r['route']) for r in rows if r['scale']>1.}
    for a in actions.values():
        check(a)
    output=[]
    for r in rows:
        key=(r['query'],r['route'])
        action=actions.get(key)
        if action is not None:
            assert r['scale']==action['parent']
        arms=dict(r['arms'])
        scales={}
        for t in TAGS:
            g=scales[t]=action['scales'][t] if action else 1.
            m=arms['A'] if g==1. else arms['P']
            if 1.<g<r['scale'] and r['group']!='T2G':
                assert t=='S'
                m={**m,**action['kl']}
            arms[t]=m
            if r['group']!='T2G':
                assert abs(m['kl']-arms['A']['kl']-m['increase'])<1.e-8
        output.append(dict(r,arms=arms,scales=scales))
    return output


def for_arm(rows,tag):
    # Map a new intervention to the P slot used by the original summaries.
    return [dict(r,scale=r['scales'][tag],
                 reason=('apply' if r['scales'][tag]>1 else 'withheld') if r['reason']=='apply' else r['reason'],
                 arms={**r['arms'],'P':r['arms'][tag]}) for r in rows]


def panel(rows,tag):
    s=scored(for_arm(rows,tag))
    d=s.pop('arms')['P']
    pairs=s.pop('pairs')
    return dict(**s,**d,paired_to_A={k:v['PA'] for k,v in pairs.items()})


def local(rows,tag):
    s=locality(for_arm(rows,tag))
    d=s.pop('arms')['P']
    del s['opening_verified']

    changes=s.pop('pairs')['PA']
    return dict(**s,**d,paired_to_A=changes)


def published_upper_bounds():
    # Upper endpoints (including UNKNOWN) in the fixed summary section 3.2.
    # Pad by half of its last displayed decimal before comparing.
    values={'Base':(.17,100.),'GRACE':(1.33,100.),'MEMIT-MM':(1.33,0.),
            'AlphaEdit-MM':(28.67,0.),'MDU101+MED49':(83.50,96.77)}
    highs={}
    for name,(g,l) in values.items():
        a,b=min(100.,g+.005),min(100.,l+.005)
        highs[name]=2*a*b/(a+b)
    return highs


def assess(metrics,groups,t0):
    scores=metrics['arms']
    quoted=published_upper_bounds()
    best=max(*quoted.values(),*(scores[k]['H']['pct'][1] for k in ('A','med','be')))
    main=scores['S']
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


def build(parent,delta):
    rows=reconstruct(parent,delta)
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
    metrics=overall(g,l,arms=(*'ABP',*TAGS,'med','be'),primary='S')
    result=dict(registration=REG,t0=delta['t0'],stats=delta['stats'],overall=metrics)
    result['panels']={t:{name:panel(v,t) for name,v in blocks.items()} for t in TAGS}
    result['local']={t:{name:local(v,t) for name,v in sets.items()} for t in TAGS}
    result['goal']=assess(metrics,result['local']['S'],delta['t0'])
    actions=delta['actions']
    chosen=[a for a in actions if a['scales']['Q']>1]
    smaller=[a for a in chosen if a['scales']['S']<a['parent']]
    result['diagnostics']=dict(
        prior_actions=len(actions),with_proof=sum(a['b']<HALF for a in actions),
        endpoint_mismatch=sum(a['b']<HALF and not a['endpoint_match'] for a in actions),
        joint=len(chosen),smaller=len(smaller),same_output=sum(a['same_endpoint'] for a in smaller),
        smaller_mismatch=sum(not a['new_match'] for a in smaller),
        multiplier_q25_50_75=quantiles(a['scales']['S'] for a in chosen),
        relative_reduction_q25_50_75=quantiles(1.-(a['scales']['S']-1.)/(a['parent']-1.) for a in chosen),
        threshold_q25_50_75=quantiles(delta['stats']['bounds']),
        paired_by_event={name:{t:Clusters(x).pair('S',t,mode='core') for t in 'ABPJEVQ'} for name,x in
                         [('T2G',g),('T2L',l)]})
    return result


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]/'reports'/'med_scope_subspace_v1_20261128'
    baseline=json.loads((root/'MDU_AMPLITUDE_CALIBRATION_EVENTS.json').read_text())
    data=json.loads((root/'MDU_RESPONSE_CERTIFICATE_EVENTS.json').read_text())
    print(json.dumps(build(baseline,data),indent=2,allow_nan=False))
