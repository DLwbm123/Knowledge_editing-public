"""Reproduce the scope test from the anonymous archive without GPU or private inputs."""
from collections import Counter,defaultdict
from pathlib import Path
import json
from statistics import median

import numpy as np

from .amplitude_calibration_overall import harmonic,weighted
from .matched_response_score import LOCAL,NEW
from .matched_response_summary import validated as matched
from .response_margin_summary import reconstruct
from .scope_free_evaluate import ARMS,BOOT,SEED,clusters,statistics

REG='e0e3324af5ec14e7ef65b2e26687293ab95488c8'
DELTA=.001


def join(data,first,grid,margin,challenge):
    assert data['registration']==REG and len(data['records'])==2824
    assert data['exposures']==dict(native=150)
    assert data['calibration']['hits']['negative']==0
    legacy={(r['query'],r['route'],r['edit']):r for r in reconstruct(first,grid,margin)}
    frozen=matched(challenge)
    assert challenge['verification']['pattern_counts']['M']['condition_same_both']==44
    later=iter([r for r in challenge['records'] if r['group']!='replay'])
    groups=defaultdict(list)
    for row in data['records']:
        tag=row['group']
        assert row['admit']==(row['reason']=='accept')
        if row['reason'] in ('accept','question'):
            assert row['admit']==(row['support']>row['cutoff'])
        assert row['admit'] or not row['op'] and row['scale']==1.
        arms={k:dict(row['arms'].get(k,row['arms']['A'])) for k in 'ASCF'}
        if not row['op']:
            assert arms['F']==arms['C']==arms['S']
        if not row['admit']:
            assert arms['F']==arms['A']
        if 'prior_index' in row:
            prior=next(later)
            assert prior==challenge['records'][row['prior_index']-1]
            assert all(row[t]==prior[t] for t in ('image','edit','group','selected'))
            if tag=='cond':
                assert prior['positive']==row['positive'] and prior['pair']==row['pair']
            arms['M']=dict(prior['arms'].get('M',prior['arms']['A']))
            baseline=prior['arms']['A']
            was_active=prior['admit']
        else:
            previous=legacy.pop((row['query'],row['mode'],row['edit']))
            assert (tag,row['image'],row['selected'])==(previous['group'],previous['image'],previous['selected_edit'])
            old=previous['arms']
            was_active=previous['scales']['M']>1
            baseline=old['A']
            for v in arms.values():
                if tag not in ('T2G','T2L'):
                    continue
                labels={old[k]['core'] for k in v['match'] if old[k]['core'] is not None}
                assert len(labels)<=1
                v['core']=next(iter(labels),None)
                for k in v['match']:
                    assert old[k]['exact']==v['ok']
            if tag=='T2G':
                row=dict(row,earlier_unconditional=old['B']['core'])
            arms['M']=dict(old['M'],ok=old['M']['exact'])
        for k in ('copied','source_hit','cap','same_base','same_base_text','kl','ok','core'):
            if k in baseline:
                assert arms['A'][k]==baseline[k],(tag,k)
        groups[tag].append(dict(row,arms=arms,previous_admit=was_active))
    assert not legacy and next(later,None) is None
    assert all(len(groups[k])==len(v) for k,v in frozen.items() if k!='replay')
    assert len(groups['T2G'])==571 and len(groups['T2L'])==54
    return groups


def behavior(rows):
    chosen=[r for r in rows if r['admit']]
    return dict(n=len(rows),unique=len({r['input'] for r in rows}),images=len({r['image'] for r in rows}),
        reasons=dict(Counter(r['reason'] for r in rows)),matched_owner=sum(r['selected']==r['edit'] for r in rows),
        literal=sum(r.get('literal',False) for r in rows),accepted=len(chosen),
        accepted_own=sum(r['selected']==r['edit'] for r in chosen),
        accepted_literal=sum(r['literal'] for r in chosen),active_scale=sum(r['scale']>1 for r in chosen),
        operator=sum(r['op'] for r in chosen),
        changed_F_C=sum(r['arms']['F']['payload']!=r['arms']['C']['payload'] for r in rows),
        changed_F_A=sum(not r['arms']['F']['same_a'] for r in rows),
        cap={k:sum(r['arms'][k]['cap'] for r in rows) for k in ARMS})


def core(rows):
    result={}
    for k in ARMS:
        counts=Counter((r['arms']['A']['core'],r['arms'][k]['core']) for r in rows)
        values=[r['arms'][k] for r in rows]
        result[k]=dict(correct=sum(v['core'] is True for v in values),
                       unknown=sum(v['core'] is None for v in values),
                       gain=counts[False,True],loss=counts[True,False],
                       unknown_old_right=counts[True,None],unknown_old_wrong=counts[False,None],
                       exact=sum(v['ok'] for v in values),cap=sum(v['cap'] for v in values))
    return result


def originals(g,l):
    index,w=clusters(g+l)
    measures={}
    for a in ARMS:
        gv,gb=weighted(g,a,index,w)
        lv,lb=weighted(l,a,index,w)
        measures[a]=dict(G=(gv,gb),L=(lv,lb),H=(harmonic(gv,lv),harmonic(gb,lb)))
    def bounds(pt,boot):
        return dict(pct=pt.tolist(),ci=[float(np.quantile(boot[0],.025)),float(np.quantile(boot[1],.975))])
    fixed={a:{k:bounds(*x) for k,x in values.items()} for a,values in measures.items()}
    paired={a:{k:bounds(v-values[k][0][::-1],b-values[k][1][::-1])
            for k,(v,b) in measures['F'].items()} for a,values in measures.items() if a!='F'}
    repaired=[r for r in g if r['arms']['M']['core'] and not r['arms']['A']['core']]
    assert len(repaired)==30
    proof=[dict(query=r['query'],image=r['image'],selected_own=r['selected']==r['edit'],
                reason=r['reason'],operation=r['op'],scale=r['scale'],
                support=r.get('support'),cutoff=r.get('cutoff'),
                core={a:r['arms'][a]['core'] for a in ARMS}) for r in repaired]
    return dict(T2G=core(g),T2L=core(l),G_L_H=fixed,F_minus=paired,replicates=BOOT,
                images=len(index),seed=SEED,kept=core(repaired),repairs=proof,
                new_excluding_original30=core([r for r in g if r not in repaired]))


def locality(rows,group):
    res={}
    audit=[]
    for k in ARMS:
        pairs=[(r['arms'][k],r['arms']['A']) for r in rows]
        diff=[v['kl']-old['kl'] for v,old in pairs]
        flags=['copied','source_hit','same_base','same_base_text']
        changes={f:dict(total=sum(v[f] for v,_ in pairs),added=sum(v[f] and not o[f] for v,o in pairs),
                        lost=sum(o[f] and not v[f] for v,o in pairs)) for f in flags}
        violating=[r for r,x in zip(rows,diff) if x>DELTA]
        passed=not violating and not changes['same_base']['lost'] and not changes['same_base_text']['lost']
        if group not in ('T2L','cross_aligned'):
            passed=passed and not changes['source_hit']['added'] and not changes['copied']['added']
        assert np.isfinite(diff).all()
        res[k]=dict(**changes,over=len(violating),unique_over=len({r['input'] for r in violating}),
                    images_over=len({r['image'] for r in violating}),maximum_increase=max(diff),
                    median_increase=median(diff),median_kl=median(v['kl'] for v,_ in pairs),passed=passed)
    for r in rows:
        y=r['arms']
        if y['M']['kl']-y['A']['kl']>DELTA or y['F']['kl']-y['A']['kl']>DELTA:
            audit.append(dict(input=r['input'],image=r['image'],edit=r['edit'],selected=r['selected'],
                reason=r['reason'],operator=r['op'],support=r.get('support'),cutoff=r.get('cutoff'),
                delta={k:y[k]['kl']-y['A']['kl'] for k in ARMS},
                copied={k:y[k]['copied'] for k in ARMS},same_base={k:y[k]['same_base'] for k in ARMS}))
    return dict(n=len(rows),unique=len({r['input'] for r in rows}),accepted=sum(r['admit'] for r in rows),
                arms=res,audit=audit)


def diagnostics(groups,labels):
    """Descriptive decompositions only, never consulted in admission or the joint test."""
    rows=groups['T2G']
    table={i:k for i,k,_,_ in labels}
    assert len(table)==571 and {r['query'] for r in rows}==set(table)
    original=[r for r in rows if r['arms']['M']['core'] and not r['arms']['A']['core']]
    def detail(items):
        old=[r for r in items if r['query'] in repaired_ids]
        kept=[r for r in old if r['arms']['F']['core'] is True]
        return dict(n=len(items),admitted=sum(r['admit'] for r in items),
                    activated=sum(r['op'] or r['scale']>1 for r in items),
                    old_gain=len(old),remaining=len(kept),scores=core(items))
    repaired_ids={r['query'] for r in original}
    assert len(repaired_ids)==30
    by_type={k:detail([r for r in rows if table[r['query']]==k]) for k in sorted(set(table.values()))}
    partitions=defaultdict(list)
    for r in rows:
        action=('evidence' if r['op'] else 'amplify' if r['scale']>1 else
                'no_change' if r['admit'] else r['reason'])
        partitions[action].append(r)
    by_action={k:detail(q) for k,q in partitions.items()}
    transfers={}
    for k in NEW:
        parts=defaultdict(list)
        for r in groups[k]:
            key=('literal' if r.get('literal') else 'projection') if r['admit'] else 'closed'
            parts[key].append(r)
        transfers[k]={kind:dict(n=len(part),using_context=sum(r['op'] for r in part),
                         strict_inputs={a:sum(r['arms'][a]['ok'] for r in part) for a in ARMS})
                      for kind,part in parts.items()}
    changes={}
    for k in ('hold_ind','n5a'):
        loc=groups[k]
        prior=[r for r in loc if r['arms']['M']['kl']-r['arms']['A']['kl']>DELTA]
        updates=[r for r in loc if r['admit']]
        changes[k]=dict(former=len(prior),also_accepted=sum(r['admit'] for r in prior),
                        prior_rejected=sum(not r['admit'] for r in prior),
                        current_inputs=[dict(image=r['image'],edit=r['edit'],selected=r['selected'],
                             input=r['input'],previous=r in prior,support=r['support'],lex=r['lex'],
                             context=r['context'],cutoff=r['cutoff'],scale=r['scale'],
                             increment=r['arms']['F']['kl']-r['arms']['A']['kl'],
                             target={a:r['arms'][a]['copied'] for a in ARMS},
                             exact={a:r['arms'][a]['ok'] for a in 'ASCF'}) for r in updates])
    missed=[r for r in original if not r['admit']]
    previously_lost={r['query'] for r in rows
                     if r['arms']['A']['core'] and r['earlier_unconditional'] is False}
    current_loss={r['query'] for r in rows
                  if r['arms']['A']['core'] and r['arms']['F']['core'] is False}
    def summary(values):
        return [min(values),median(values),max(values)] if values else None
    test=dict(blocked=len(missed),blocked_old_fixed_correct=sum(
              r['earlier_unconditional'] is True for r in missed),
              blocked_support=summary([r['support'] for r in missed]),
              blocked_margin=summary([r['support']-r['cutoff'] for r in missed]),
              lost_with_old_fixed=sorted(previously_lost),lost_with_F=sorted(current_loss))
    return dict(variants=by_type,execution=by_action,scope_per_input=transfers,
                previously_over_budget=changes,prior_unconditional=test)


def evaluate(data,first,grid,margin,challenge):
    groups=join(data,first,grid,margin,challenge)
    legacy=originals(groups['T2G'],groups['T2L'])
    split={}
    for k,rows in groups.items():
        for mode in sorted({r['mode'] for r in rows}):
            split[(k,mode)]=[r for r in rows if r['mode']==mode]
    guard={g+'_'+mode:locality(items,g) for (g,mode),items in split.items()
           if g in LOCAL or g=='T2L' or g.startswith('cross_')}
    former=[r for g in ('hold_ind','n5a') for r in groups[g]
            if r['arms']['M']['kl']-r['arms']['A']['kl']>DELTA]
    assert len(former)==8 and len({r['input'] for r in former})==5
    tasks=statistics(groups)
    native={a:sum(r['arms'][a]['ok'] for r in groups['native']) for a in ARMS}
    comp=tasks['composition']['F_minus']
    checks=dict(keeps_all_30=legacy['kept']['F']['correct']==30,
                T0=native['F']==150,
                T2G_no_loss=legacy['T2G']['F']['loss']==legacy['T2G']['F']['unknown_old_right']==0,
                T2L_no_loss=legacy['T2L']['F']['loss']==legacy['T2L']['F']['unknown_old_right']==0,
                guards=all(d['arms']['F']['passed'] for d in guard.values()),
                combination=all(comp[a]['pp']>0 for a in 'ASC'),
                paired_or_conditional=any(tasks['tables'][g]['all']['correct']['F']>0 for g in ('pair','cond')))
    check=dict(joint=all(checks.values()),components=checks,
               combination_positive_lower=all(comp[a]['ci'][0]>0 for a in 'ASC'))
    return dict(registration=REG,decision=check,usage=data['usage'],work=data['work'],
                verification=data['verification'],descriptive=diagnostics(groups,margin['posthoc']),
                exposure=data['exposures'],unique=data['unique_inputs'],training=data['calibration'],
                evidence_exact=data['evidence_match'],T0=native,legacy=legacy,challenge=tasks,locality=guard,
                prior_8=locality(former,'former'),behavior={k+'_'+m:behavior(q) for (k,m),q in split.items()})


def rebuild(folder):
    def events(name):
        return json.loads((folder/('MDU_'+name+'_EVENTS.json')).read_text())
    return evaluate(*(events(tag) for tag in ('SCOPE_FREE','AMPLITUDE_CALIBRATION',
                     'RESPONSE_CERTIFICATE','RESPONSE_MARGIN','MATCHED_RESPONSE')))


if __name__=='__main__':
    folder=Path(__file__).resolve().parents[2]/'reports/med_scope_subspace_v1_20261128'
    print(json.dumps(rebuild(folder),ensure_ascii=False,allow_nan=False,indent=2))
