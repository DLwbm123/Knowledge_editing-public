"""Offline replay on the published anonymous action ledger, without private prompts."""
import argparse
from pathlib import Path
import json
import math

from .decision_action_summary import aggregate, by_arm, compare

NEW=('support_cost','support','cost_only','norm_cost','norm_support','first')
BENCH=('full','binary','centroid','image','end','mdu')
EPS=.001


def outside(s,u):
    if not (0.<=s<=1. and 0.<=u<=1.):
        raise ValueError('Expected normalized scores')
    return max(0.,(s-u)/(1-u)) if u<1 else 0.


def support_selector(upper):
    """An inference callback for branch_decode. No role or saved choices required."""
    if not 0.<=upper<=1.:
        raise ValueError('Invalid training support')
    def select(info,costs):
        if costs is None or not (info['aligned'] and info['sufficient']):
            return {'full':False}
        ce=costs[1]
        if not math.isfinite(ce) or ce<0:
            raise ValueError('Invalid reversal cost')
        return {'full':outside(info['score'],upper)*ce>EPS}
    return select


def choose(d,branch,cut):
    """The decision uses only evidence, the first disagreement and training bounds."""
    observed=branch['fork'] is not None
    image=bool(d['aligned'] and d['sufficient'] and observed)
    q=outside(d['score'],cut['coordinate'])
    amplitude=outside(d['amplitude'],cut['amplitude'])
    cb,ce=branch['costs'] if observed else (0.,0.)
    assert math.isfinite(cb+ce) and cb>=0 and ce>=0
    actions=dict(support_cost=image and q*ce>EPS,support=image and q>0.,
                 cost_only=image and ce>EPS,norm_cost=image and amplitude*ce>EPS,
                 norm_support=image and amplitude>0.,first=image and branch['fork']==0)
    assert actions['support_cost']==support_selector(cut['coordinate'])(d,branch['costs'])['full']
    assert image==branch['choices']['image']
    assert (image and d['score']*ce>(1-d['score'])*cb)==branch['choices']['full']
    assert (image and d['score']>.5)==branch['choices']['binary']
    assert all(not v or image for v in actions.values())
    return actions


def adapt(r,cut):
    d=r['decision']
    t=r['forced']
    out=r['outcomes']
    live=choose(d,d,cut)
    for a,take in live.items():
        out[a]=dict(out['image'] if take else out['base'])
        if take:
            assert out[a]==out['end']
    d['choices'].update(live)
    if t:
        assert t['valid'] and t['same_fork'] and all(t['same_choice'].values())
        forced=choose(d,t,cut)
        for a in NEW:
            if forced[a]:
                assert t['fork'] is not None and t['choices']['image']
            t['absolute'][a]=t['absolute']['image'] if forced[a] else 0.
            t['actual'][a]=t['actual']['image'] if live[a] else 0.
            assert abs(t['absolute'][a]-t['actual'][a])<1e-8
        t['choices'].update(forced)
    return dict(phase=r['phase'],index=r['index'],role=r['role'],ordinal=r['ordinal'],
                family=r['family'],selected=[k for k in NEW if live[k]],
                teacher_selected=[k for k in NEW if forced[k]] if t else None)


def report(ledger,training):
    # Round trip a copy, because each action is attached to the original events.
    rows=json.loads(json.dumps(ledger['events']))
    old=aggregate(rows)
    assert old['verify']==ledger['verify'] and old['panels']==ledger['panels']
    assert old['verify']['valid']==70 and old['verify']['verified']==217
    cuts={(v['phase'],v['index']):v for v in training['limits']}
    assert len(cuts)==10 and sum(v['n'] for v in cuts.values())==30
    assert training['forwards']==90 and not training['generations']
    assert all(v['max_error']<=1e-6 for v in cuts.values())
    for model in ledger['runtime']['fit']:
        cut=cuts[model['phase'],model['index']]
        assert abs(cut['coordinate']-model['max_neg'])<=1e-6
    selected=[adapt(r,cuts[r['phase'],r['index']]) for r in rows]
    sections={}
    for phase in ('0','1','both'):
        sub=[r for r in rows if phase=='both' or r['phase']==phase]
        arms={a:by_arm(sub,a) for a in (*NEW,*BENCH)}
        matches={a:compare(sub,'support_cost',a) for a in (*NEW[1:],*BENCH)}
        improvements={a:compare(sub,a,'full') for a in NEW}
        for a in BENCH:
            assert arms[a]==old['panels'][phase]['arms'][a]
        sections[phase]=dict(arms=arms,vs=matches,vs_previous=improvements)
    both=sections['both']
    meets=[]
    for a in NEW:
        z=both['arms'][a]
        g=z['groups']['negatives']
        if z['passed'] and g['base_token_agreement']==g['kl_n']==70 and both['vs_previous'][a]['passed']:
            meets.append(a)
    deleted=[w for v in training['limits'] for w in v['omission']]
    omission=dict(n=len(deleted),coordinate_outside=sum(w[0]>0 for w in deleted),
                  amplitude_outside=sum(w[1]>0 for w in deleted))
    return dict(training=training,omission=omission,panels=sections,met=meets,
                primary_passed='support_cost' in meets,stop_on_panel=bool(meets),events=selected)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('ledger',type=Path)
    parser.add_argument('bounds',type=Path)
    args=parser.parse_args()
    result=report(json.loads(args.ledger.read_text()),json.loads(args.bounds.read_text()))
    print(json.dumps(result,allow_nan=False,indent=2))
