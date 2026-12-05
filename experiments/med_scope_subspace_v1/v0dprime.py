"""Solve and evaluate the analytic scope gate with matched blur and library controls."""
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky, eigvalsh
import torch

from .g0_t1g import digest, read, save
from .v0_eval import HELD, NATIVE, POS, auc, axis_metrics, families, scores, summary
from .v0_fisher import covariance, fingerprint, signed_axes
from .v0prime import as_threshold, distribution
from .v0prime_inputs import original
from .v0dprime_data import release_valid, save_torch


NAMES = ('C0','C1','C2','C3','D')
REQUIRED_POSITIVE = (*NATIVE,*HELD,'gamma','T1G')
REQUIRED_NEGATIVE = ('hold_vis','n5b','n3_eval/cross_conflict')


def checked_state(path, expected):
    assert digest(path)==expected
    return torch.load(path,weights_only=True,map_location='cpu')


def raw_inputs(config):
    base,prime=(Path(config[k]) for k in ('base','prime'))
    prior=original(base)
    metadata=read(base/'train.private.json')
    old=checked_state(base/'train.pt',prior['training_features'])
    assert old['ids']==[r['id'] for r in metadata['rows']]
    old_keys=[r['image_sha256'] for r in metadata['rows']]
    added=checked_state(prime/'added.pt',read(prime/'capture.json')['features'])
    new_rows=read(prime/'pairs.private.json')
    assert added['ids']==[r['id'] for r in new_rows]
    new_keys=[r['image_sha256'] for r in new_rows]
    raw=checked_state('raw.pt',read('raw_receipt.json')['digest'])
    return ((old_keys,old['features']),(new_keys,added['features']),(raw['keys'],raw['features']))


def index(keys,values):
    assert len(keys)==len(values) and torch.isfinite(values).all()
    return dict(zip(keys,values,strict=True))


def solve(config):
    plan=read('training.private.json')
    roster=read('training_roster.json')
    assert roster['digest']==digest('training.private.json')
    base,prime=(Path(config[k]) for k in ('base','prime'))
    locked=original(base)
    base_solution=checked_state(base/'solve.pt',locked['solution'])
    prime_receipt=read(prime/'solve_receipt.json')
    locked_prime=read(prime/'solve_release.json')
    assert locked_prime['digest']==digest(prime/'solve_receipt.json')
    extended=checked_state(prime/'revised.pt',prime_receipt['solution'])
    low=checked_state('low_train.pt',read('low_train_receipt.json')['digest'])
    assert low['keys']==list(plan['images'])
    all_raw=raw_inputs(config)
    by_feature={}
    for name in ('VP','IK'):
        combined={}
        for keys,features in all_raw:
            for key,v in index(keys,features[name]).items():
                combined.setdefault(key,v)
        assert set(plan['images'])<=set(combined)
        by_feature[name]=combined
    by_feature.update({f'VP{key}':index(low['keys'],value) for key,value in low['features'].items()})

    owners=sorted(map(int,plan['means']))
    pilot=plan['pilot']
    plan_for=(('C0','VP',False),('IK','IK',False),
              ('C1','VP1.5',True),('C2','VP3.0',True),('D','VP',True))
    models,receipt={},{}
    for label,feature,use_new in plan_for:
        x=by_feature[feature]
        ids=[*plan['old'],*plan['new']] if use_new else plan['old']
        ids1,ids2=zip(*ids,strict=True)

        def batch(keys):
            return torch.stack([x[h] for h in keys]).numpy().astype('float64')
        def center(role):
            return np.stack([batch(plan['means'][str(o)][role]).mean(0) for o in owners])

        denom,stats=covariance(batch(plan['background']),batch(ids1)-batch(ids2))
        pos,neg=center('positive'),center('case')
        w,b=signed_axes(cholesky(denom,lower=True,check_finite=False),pos,neg[:,None,:])
        which=[owners.index(o) for o in pilot]
        if label in ('C0','IK','D'):
            if label=='D':
                prior=prime_receipt['features'][feature]
                saved=extended['features'][feature]
                axis=0
            else:
                prior=locked['features'][feature]['variants']['main']
                saved=base_solution['features'][feature]['main']
                axis=1
            assert fingerprint(denom)==prior['covariance_digest'], f'{label} frozen denominator differs'
            assert np.allclose(w[which,0],saved['w'][:,axis].numpy(),rtol=1e-9,atol=1e-12)
            assert np.allclose(b[which,0],saved['b'][:,axis].numpy(),rtol=1e-9,atol=1e-12)
            w[which,0]=saved['w'][:,axis].numpy()
            b[which,0]=saved['b'][:,axis].numpy()
        np.testing.assert_allclose(np.einsum('nd,nd->n',pos,w[:,0])-b[:,0],1.,atol=1e-9)
        np.testing.assert_allclose(np.einsum('nd,nd->n',neg,w[:,0])-b[:,0],0.,atol=1e-9)
        models[label]=dict(w=torch.from_numpy(w),b=torch.from_numpy(b),feature=feature)
        receipt[label]=dict(stats,covariance_digest=fingerprint(denom),
            means_digest=fingerprint(np.stack([pos,neg])),direction_digest=fingerprint(w),
            offset_digest=fingerprint(b),spectrum=eigvalsh(denom,check_finite=False).tolist())
        print('SOLVED',label,len(owners),len(ids),flush=True)
    save_torch('solve.pt',dict(owners=owners,pilot=pilot,models=models))
    save('solve_receipt.json',dict(prereg=config['prereg'],solution=digest('solve.pt'),
         data=roster,raw=read('raw_receipt.json'),low=read('low_train_receipt.json'),fits=receipt,
         prior=dict(base=locked['solution'],added=read(prime/'capture.json')['features'])))


def event_maxima(rows,indices,values):
    result={}
    for i in indices:
        h=rows[i]['image_sha256']
        v=float(values[i])
        if h in result:
            np.testing.assert_allclose(v,result[h],atol=1e-10,rtol=0)
        result[h]=v
    return result


def evaluate_candidate(matrix,bank,rows,group,columns,pilot_cols,evidence,clusters):
    own=matrix[np.arange(len(rows)),columns]
    best=matrix[:,bank].max(axis=1)
    captured=event_maxima(rows,group['n3_cal'],best)
    adversary=event_maxima(rows,group['n3_eval'],best)
    assert len(captured)==30 and len(adversary)==26 and not set(captured)&set(adversary)
    threshold,calibration=as_threshold(captured,.1)
    assert calibration['rank']==28 and threshold is not None
    case=own>threshold
    joint=case&evidence
    competing=(best>threshold)&(best>own)
    alternate=(best>threshold)&(best>matrix[:,pilot_cols].max(axis=1)) if len(bank)>len(pilot_cols) else np.zeros_like(case)
    case_auc={}
    transforms=[k for k in group if k.startswith('T1G/')]
    for name in ['T1G',*sorted(transforms)]:
        case_auc[name]=auc(own,group[name],group['n3_eval'],clusters)
    positives=np.concatenate([group[k] for k in REQUIRED_POSITIVE])
    assert len(positives)==219
    by_family={}
    for name,ix in group.items():
        by_family[name]=dict(summary(own[ix],case[ix]), joint_open=int(joint[ix].sum()),
            wrong=int(competing[ix].sum()), outside_pilot_winner=int(alternate[ix].sum()),
            any_case_open=int((best[ix]>threshold).sum()), score_margin_median=float(np.median(own[ix]-threshold)))
    checks={f'auc/{k}':q['auc'] >= (.99 if k=='T1G' else .97) for k,q in case_auc.items()}
    checks.update({f'case/{k}': by_family[k]['rate'] >= (.95 if k=='T1G' else .97)
                  for k in (*NATIVE,*HELD,'T1G')})
    checks.update({f'case/{k}': by_family[k]['rate'] >= .90 for k in transforms})
    checks.update({f'joint/{k}':by_family[k]['joint_open'] >= .93*by_family[k]['n'] for k in REQUIRED_POSITIVE})
    checks.update({f'joint/{k}':by_family[k]['joint_open'] <= 2 for k in REQUIRED_NEGATIVE})
    wrong=int(competing[positives].sum())
    checks['wrong_routes']=wrong<=1
    report=dict(threshold=threshold,calibration=calibration,auc=case_auc,families=by_family,
        max_scores=dict(calibration=distribution(captured.values()),evaluation=distribution(adversary.values())),
        wrong_routes=wrong,wrong_routes_n=len(positives),checks=checks,passed=all(checks.values()))
    return report,dict(own=own,case=case,joint=joint)


def evaluate(config):
    release_valid()
    base=Path(config['base'])
    locked=original(base)
    frozen=read('solve_receipt.json')
    record=read(base/'eval_features.json')
    assert record['roster']==digest(base/'eval.private.json')==locked['data']['evaluation']
    rows=read(base/'eval.private.json')
    inputs=checked_state(base/'eval.pt',record['digest'])
    assert inputs['ids']==[r['id'] for r in rows] and len(rows)==428
    low=checked_state('low_eval.pt',read('low_eval_receipt.json')['digest'])
    assert set(low['keys'])=={r['image_sha256'] for r in rows}
    bound=checked_state('solve.pt',frozen['solution'])
    owners=bound['owners']
    pilot=bound['pilot']
    sol=checked_state(base/'solve.pt',locked['solution'])
    assert sol['owners']==pilot and len(owners)==142 and len(pilot)==30
    col=np.array([owners.index(r['owner']) for r in rows])
    cols30=np.array([owners.index(o) for o in pilot])
    groups=families(rows)
    clusters=np.array([r['cluster'] for r in rows])
    case_raw={k:inputs['features'][k].numpy().astype('float64') for k in ('VP','IK')}
    for k,arr in low['features'].items():
        by_image=index(low['keys'],arr)
        case_raw[f'VP{k}']=torch.stack([by_image[r['image_sha256']] for r in rows]).numpy().astype('float64')
    evidence_matrix=scores(inputs['features']['VC'].numpy().astype('float64'),sol['features']['VC']['main'])
    ec,evidence=axis_metrics(evidence_matrix,'null',rows,groups,np.array([pilot.index(r['owner']) for r in rows]))
    prior_evidence=read(Path(config['prime'])/'arm_a.json')['axes']['null']['VC']
    assert abs(ec['threshold']-prior_evidence['threshold'])<1e-10 and ec['passed']==prior_evidence['passed']
    matrices={}
    for label,model in bound['models'].items():
        matrices[label]=scores(case_raw[model['feature']],model)[:,:,0]
    matrices['C3']=(matrices['C0']+matrices['IK'])/2.
    report={}
    comparisons={}
    blur=groups['T1G/blur']
    for size,bank in ((30,cols30),(142,np.arange(len(owners)))):
        report[str(size)],aux={},{}
        for candidate in NAMES:
            report[str(size)][candidate],aux[candidate]=evaluate_candidate(matrices[candidate],
                bank,rows,groups,col,cols30,evidence,clusters)
        comparisons[str(size)]={}
        for candidate in ('C1','C2'):
            comparison={}
            before,after=aux['D'],aux[candidate]
            for k in ('case','joint'):
                a,b=before[k][blur],after[k][blur]
                comparison[k]=dict(recovered=int((~a&b).sum()),lost=int((a&~b).sum()))
            diff=after['own'][blur]-before['own'][blur]
            comparison['paired_score_change']=distribution(diff)
            comparisons[str(size)][candidate]=comparison
    old=read(Path(config['prime'])/'arm_a.json')['axes']['case']['VP']
    assert abs(report['30']['C0']['threshold']-old['threshold'])<1e-10
    assert report['30']['C0']['families']['T1G/blur']['opened']==14
    assert report['30']['C0']['families']['T1G']['opened']==94
    for k in NAMES:
        a,b=report['30'][k],report['142'][k]
        assert b['threshold']>=a['threshold'] and a['auc']==b['auc']
        assert b['families']['T1G']['opened']<=a['families']['T1G']['opened']
    chosen=next((k for k in NAMES[:-1] if report['142'][k]['passed']),None)
    save('result.json',dict(prereg=config['prereg'],solve=read('solve_release.json'),
        branch='P″' if chosen else 'Q″',chosen=chosen,gate=report,evidence=ec,
        matched_blur=comparisons,eval=read('low_eval_receipt.json'),scope=read('training_roster.json')))


if __name__=='__main__':
    phase,=sys.argv[1:]
    config=read('config.json')
    {'solve':solve,'evaluate':evaluate}[phase](config)
