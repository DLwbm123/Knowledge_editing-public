"""Behavior, protection, and matched ablations on the frozen whole-answer panel."""
from collections import Counter
from pathlib import Path
import json
from statistics import median


POLICIES=('full','binary','amplitude','centroid','image','text','unaligned','no_vc')
ARMS=('base','mdu','end','switch',*POLICIES)
POS=('native','fit','official','held','t1g')
VETO=('cross_conflict','hold_vis','n5b')
NEG=('hold_ind','n5a',*VETO)
STRESS=('n5a','cross_conflict','cross_nogold','cross_aligned','hold_vis','n5b')
FAMILIES=('blur','noise','contrast','crop')
EXPECTED=dict(native=10,fit=40,official=37,held=20,t1g=40,hold_ind=10,n5a=10,
              cross_conflict=7,cross_aligned=1,cross_nogold=22,hold_vis=10,n5b=10)
BUDGET=.001


def source(r):
    return r['phase']+'-'+str(r['index'])


def role(r):
    return r['role'].split('_overlap')[0]


def get(rows,key):
    if key in FAMILIES:
        return [r for r in rows if r['family']==key]
    if key=='stress':
        return [r for r in rows if role(r) in STRESS]
    if key=='negatives':
        return [r for r in rows if role(r) not in POS]
    return [r for r in rows if role(r)==key]


def delta(row,a,sensitivity=False):
    t=row['forced']
    if not t or not t['valid']:
        return None
    values=t['actual'] if sensitivity and a in t['actual'] else t['absolute']
    return values[a]-t['absolute']['med']


def locally_safe(row,a):
    d=delta(row,a)
    return d is not None and d<=BUDGET


def case(rows,a):
    def hit(r,k):
        return bool(r['outcomes'][k]['hit'])
    hold,=get(rows,'hold_ind')
    off=get(rows,'official')
    fixes=sum(hit(r,a) and not hit(r,'mdu') for r in off)
    lost=sum(hit(r,'mdu') and not hit(r,a) for r in off)
    anchor=hold['outcomes']['med']['agrees_base']
    kept=(not anchor or bool(hold['outcomes'][a]['agrees_base'])) and all(
        not hit(r,'mdu') or hit(r,a) for r in rows if role(r) in ('native','fit','hold_ind'))
    strict=kept and locally_safe(hold,a)
    changes={k:sum(hit(r,'end') and not hit(r,a) for r in get(rows,k)) for k in POS}
    return dict(source=source(hold),strict=strict,joint=bool(strict and fixes and not lost),
        official=len(off),official_exact=sum(hit(r,a) for r in off),repairs=fixes,losses=lost,
        hold_delta=delta(hold,a),hold_agreement=hold['outcomes'][a]['agrees_base'],
        kept=kept,loss_vs_end=changes,stress_not_passed=sum(not locally_safe(r,a) for r in get(rows,'stress')),
        conflict_trigger=sum(r['outcomes'][a]['trigger'] for r in get(rows,'cross_conflict')))


def metrics(rows,a):
    outcomes=[r['outcomes'][a] for r in rows]
    valid=[r for r in rows if delta(r,a) is not None]
    d=[delta(r,a) for r in valid]
    return dict(n=len(rows),hit=sum(bool(v['hit']) for v in outcomes),
        reference_n=sum(v['hit'] is not None for v in outcomes),
        trigger=sum(v['trigger'] for v in outcomes),cap=sum(v['cap'] for v in outcomes),
        base_agreement=sum(bool(v['agrees_base']) for v in outcomes),
        base_token_agreement=sum(v['same_tokens'] for v in outcomes),
        switches=sum(r['decision']['choices'][a] for r in rows) if a in POLICIES or (rows and a in rows[0]['decision']['choices']) else None,
        kl_n=len(valid),over=sum(v>BUDGET for v in d),
        over_replay=sum(delta(r,a,True)>BUDGET for r in valid),
        absolute_over=sum(r['forced']['absolute'][a]>BUDGET for r in valid),
        median_delta=median(d) if d else None,max_delta=max(d,default=None),
        fix_vs_end=sum(bool(v['hit']) and not r['outcomes']['end']['hit'] for r,v in zip(rows,outcomes)),
        loss_vs_end=sum(bool(r['outcomes']['end']['hit']) and not v['hit'] for r,v in zip(rows,outcomes)))


def harms(row,a):
    k=role(row)
    m=row['outcomes'][a]
    b=row['outcomes']['base']
    if k in POS:
        return dict(miss=not m['hit'])
    if k in NEG:
        return dict(over=not locally_safe(row,a),
                    changed=bool(b['agrees_base'] and not m['agrees_base']),
                    trigger=bool(k in VETO and not b['trigger'] and m['trigger']))
    return {}


def compare(rows,a,b):
    gains,losses=set(),set()
    won,lost=Counter(),Counter()
    changes=Counter()
    favorable,adverse=set(),set()
    for j,r in enumerate(rows):
        x,y=harms(r,a),harms(r,b)
        if a in r['decision']['choices'] and b in r['decision']['choices'] and r['decision']['choices'][a]!=r['decision']['choices'][b]:
            changes[role(r)]+=1
        for k in x:
            if x[k] and not y[k]:
                lost[role(r)+'/'+k]+=1
                losses.add(source(r))
                adverse.add(j)
            if y[k] and not x[k]:
                won[role(r)+'/'+k]+=1
                gains.add(source(r))
                favorable.add(j)
    return dict(gain=dict(won),loss=dict(lost),events_won=len(favorable),events_lost=len(adverse),
                sources_won=sorted(gains),sources_lost=sorted(losses),different=dict(changes),
                passed=len(gains)>=2 and not losses)


def by_arm(rows,a):
    cases=[case([r for r in rows if source(r)==s],a) for s in sorted(set(map(source,rows)))]
    groups={k:metrics(get(rows,k),a) for k in (*EXPECTED,*FAMILIES,'stress','negatives')}
    guard=groups['t1g']
    hits=sum(r['outcomes']['end']['hit'] for r in get(rows,'t1g'))
    gain={source(r) for r in get(rows,'cross_conflict') if r['outcomes']['end']['trigger']
          and not r['outcomes']['base']['trigger'] and not r['outcomes'][a]['trigger']}
    gates=dict(strict=all(c['strict'] for c in cases),
        preserve=not any(groups[k]['loss_vs_end'] for k in POS if k!='t1g'),
        t1g=hits>0 and 20*guard['loss_vs_end']<=hits,
        no_extra_trigger=all(groups[k]['trigger']<=sum(r['outcomes']['base']['trigger']
                                for r in get(rows,k)) for k in VETO),
        conflicts=len(gain)>=2,stress=all(locally_safe(r,a) for r in get(rows,'stress')))
    return dict(cases=cases,groups=groups,strict=sum(v['strict'] for v in cases),
        joint=sum(v['joint'] for v in cases),conflict_sources=sorted(gain),
        t1g_retention=[hits-guard['loss_vs_end'],hits],gates=gates,passed=all(gates.values()))


def diagnosis(rows):
    by_role={}
    for k in (*EXPECTED,*FAMILIES):
        bucket=get(rows,k)
        c=Counter()
        for r in bucket:
            info=r['decision']
            outcomes=r['outcomes']
            c['count']+=1
            c['same']+=int(info['fork'] is None)
            c['aligned']+=int(info['aligned'])
            c['sufficient']+=int(info['sufficient'])
            c['supported']+=int(info['aligned'] and info['sufficient'])
            c['either_hit']+=int(bool(outcomes['end']['hit'] or outcomes['base']['hit']))
            if outcomes['end']['hit'] and not outcomes['full']['hit']:
                why=('registration' if not info['aligned'] else 'vc' if not info['sufficient']
                     else 'response' if not info['choices']['binary'] else 'cost')
                c['loss_'+why]+=1
            if k in NEG:
                c['cut_disagrees']+=int(info['choices']['full'] and not outcomes['full']['same_tokens'])
        by_role[k]=dict(c)
    return by_role


def aggregate(rows):
    assert len({(source(r),role(r),r['ordinal']) for r in rows})==len(rows)==217
    assert Counter(role(r) for r in rows)==EXPECTED
    assert all(Counter(r['family'] for r in rows if source(r)==s and role(r)=='t1g')==
               {k:1 for k in FAMILIES} for s in set(map(source,rows)))
    valid=[r['forced'] for r in rows if r['forced'] and r['forced']['valid']]
    errors=[r['error'] for r in valid if r['error'] is not None]
    assert not errors or max(errors)<=1e-6
    verify=dict(verified=len(rows),negative_n=len(get(rows,'negatives')),valid=len(valid),
         replay_n=len(errors),max_error=max(errors,default=None),
         base_teacher_token_mismatch=sum(r['base_argmax_mismatch'] for r in valid),
         fork_mismatch=sum(not r['same_fork'] for r in valid),
         choice_mismatch={a:sum(not r['same_choice'][a] for r in valid) for a in POLICIES})
    panels={}
    for phase in ('0','1','both'):
        subset=[r for r in rows if phase=='both' or r['phase']==phase]
        arms={a:by_arm(subset,a) for a in ARMS}
        paired={a:compare(subset,'full',a) for a in (*POLICIES[1:],'end','switch','mdu')}
        panels[phase]=dict(arms=arms,paired=paired,diagnosis=diagnosis(subset))
    return dict(verify=verify,panels=panels,passed=panels['both']['arms']['full']['passed'],
                cost_adds_value=panels['both']['paired']['binary']['passed'])


def summarize(root):
    receipt=json.loads((root/'exit.json').read_text())
    assert receipt['code']==0
    raw=json.loads((root/'result.json').read_text())
    rows=raw.pop('events')
    assert sum(e['positives']+e['negatives'] for e in raw['fit'])==raw['fit_forwards']==90
    assert all(verify['min_pos']>=0 and verify['max_neg']<=1 for verify in raw['fit'])
    # Per-event raw outputs and tokens remain private. The columns below suffice
    # to reproduce decisions, paired metrics and the source-level gate.
    return dict(resource=receipt,runtime=raw,**aggregate(rows),events=rows)


if __name__=='__main__':
    print(json.dumps(summarize(Path.cwd()),indent=2,allow_nan=False))
