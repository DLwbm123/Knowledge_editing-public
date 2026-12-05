"""Measure R0 candidate recall before frozen C2 and VC re-ranking."""
from collections import Counter, defaultdict
from pathlib import Path
import statistics
import sys

import numpy as np
import torch

from .evaluate import boot_interval
from .g0_t1g import digest, read, save
from .r0_c2 import CORE_POS, PRIMARY_NEG, inputs, zero_output_checks
from .v0_eval import families, scores
from .v0dprime import checked_state
from .v0dprime_data import save_torch
from .v0prime import as_threshold
from .v0prime_inputs import original


CANDIDATES=(3,5)


def old_routes(config):
    previous=Path(config['r0_run'])
    base=Path(config['base'])
    rows=read(base/'eval.private.json')
    assert original(base)['data']['evaluation']==digest(base/'eval.private.json')
    receipt=read(previous/'routes_receipt.json')
    assert receipt['digest']==digest(previous/'routes.private.json')
    archived=read(previous/'routes.private.json')
    assert [r['id'] for r in archived]==[r['id'] for r in rows]
    focus=[i for i,(r,a) in enumerate(zip(rows,archived,strict=True)) if
           r['role']=='T1G' and r['transform']=='blur' and r['owner']!=a['route']]
    assert len(focus)==3
    return rows,archived,focus


def rank_report(row, ranked, radii, distance, active, bank):
    owner=row['owner']
    rank=ranked.index(owner)+1
    in_radius=bool(distance[rank-1]<=radii[owner])
    return dict(rank=rank,original_r0_on=active,owner_in_radius=in_radius,owner_in_bank=owner in bank,
                raw={str(k):rank<=k for k in CANDIDATES},
                eligible={str(k):rank<=k and active and in_radius and owner in bank for k in CANDIDATES})


def ranker(runtime):
    from m3bench_repro.editors.routing import distances

    router=runtime.r0
    owner_by_slot=[runtime.by_edit[edit] for edit in router.logical_ids]
    assert len(owner_by_slot)==150 and router.distance=='euclidean'
    radius=dict(zip(owner_by_slot,router.radii,strict=True))
    keys=router._key_matrix(runtime.device)
    runtime.model.half()

    @torch.inference_mode()
    def rank(row):
        runtime.budget()
        batch=runtime.runtime.build_question_batch(runtime.record(row))
        assert batch.image_sha256==row['image_sha256']
        q=runtime.runtime.extract_layer_input_key(batch,module_path=runtime.routing_layer,pooling='mean')
        dist=distances(keys,q,router.distance)
        order=torch.argsort(dist,stable=True)
        ranked=[owner_by_slot[i] for i in order.tolist()]
        values=dist[order].tolist()
        return ranked,values,values[0]<=radius[ranked[0]]

    return radius,rank


def collect(config):
    from .runtime import FrozenRuntime

    rows,archive,focus=old_routes(config)
    dprime=Path(config['dprime'])
    previous=Path(config['r0_run'])
    solution=read(previous/'evidence_solved.json')
    bank=checked_state(previous/'evidence_solved.pt',solution['digest'])['owners']
    assert len(bank)==142 and (dprime/'complete.json').is_file()
    distinct={}
    for i,r in enumerate(rows):
        key=(r['image_sha256'],r['question'])
        distinct.setdefault(key,i)
    front=[(rows[i]['image_sha256'],rows[i]['question']) for i in focus]
    assert len(set(front))==3
    queue=[*front,*[k for k in distinct if k not in set(front)]]
    runtime=FrozenRuntime(Path.cwd(),dict(outputs=str(Path.cwd().parent),deadline=config['deadline']-60,
                         memory_bytes=config['full_memory'],max_forwards=len(queue),max_generations=0))
    radius,rank=ranker(runtime)
    assert set(bank)<=set(radius)
    result={}
    focus_rows=[]
    for j,key in enumerate(queue,1):
        r=rows[distinct[key]]
        ranked,values,active=result[key]=rank(r)
        if j<=len(front):
            focus_rows.append(rank_report(r,ranked,radius,values,active,bank))
            if j==len(front):
                save('focus.json',dict(rows=focus_rows))
                print('FOCUS_READY',len(focus_rows),flush=True)
        if j<=3 or j%50==0:
            print('PROGRESS',j,len(queue),flush=True)
    ranks=[]; values=[]; active=[]
    by_role=defaultdict(Counter)
    for r,old in zip(rows,archive,strict=True):
        ranked,dist,on=result[(r['image_sha256'],r['question'])]
        ranks.append(ranked)
        values.append(dist)
        active.append(on)
        recomputed=ranked[0] if on else None
        by_role[r['role']]['n']+=1
        by_role[r['role']]['equal']+=int(recomputed==old['route'])
    save_torch('ranks.pt',dict(ids=[r['id'] for r in rows],ranked=torch.tensor(ranks),
              distance=torch.tensor(values,dtype=torch.float32),on=torch.tensor(active),radius=radius))
    save('capture.json',dict(events=len(rows),forwards=len(queue),generations=runtime.generations,
        digest=digest('ranks.pt'),focus_digest=digest('focus.json'),
        parity={k:dict(v) for k,v in by_role.items()}))


def paired(mask,other,ix,rows):
    data=defaultdict(list)
    for i in ix:
        data[rows[i]['cluster']].append(int(mask[i])-int(other[i]))
    a=[x for group in data.values() for x in group]
    return dict(effect=statistics.mean(a),ci95=boot_interval(data,statistics.mean),
                recovered=a.count(1),lost=a.count(-1))


def route_for_k(k, ranked, eligible, owner_cols, case, evidence, limit):
    columns=owner_cols[:,:k]
    valid=eligible[:,:k]
    xx=np.arange(len(columns))[:,None]
    ev_pass=valid & (evidence[xx,columns]>limit)
    rank_score=np.where(ev_pass,case[xx,columns],float('-inf'))
    ix=np.argmax(rank_score,axis=1)
    row=np.arange(len(columns))
    best_score=rank_score[row,ix]
    chosen=np.where(np.isfinite(best_score),ranked[:,:k][row,ix],-1)
    return chosen,best_score,ev_pass


def calibration(rows,group,best):
    values={}
    for i in group['n3_cal']:
        h=rows[i]['image_sha256']
        values[h]=max(values.get(h,float('-inf')),best[i])
    assert len(values)==30
    threshold,receipt=as_threshold(values,.1)
    assert receipt['rank']==28 and threshold is not None
    finite=np.isfinite(threshold)
    return threshold,dict(receipt,available_images=int(np.isfinite(list(values.values())).sum()),
                          threshold=float(threshold) if finite else None,unbounded_below=bool(not finite))


def analyze(config):
    previous=Path(config['r0_run'])
    baseline=read(previous/'result.json')
    assert baseline['prereg'].startswith('33e7569f') and (previous/'complete.json').exists()
    rows,owners,pilot,vc,case,old_vc=inputs(config)
    _,hist,focus=old_routes(config)
    evidence_bind=read(previous/'evidence_solved.json')
    solved=checked_state(previous/'evidence_solved.pt',evidence_bind['digest'])
    assert solved['owners']==owners
    evidence=scores(vc.numpy().astype('float64'),solved)[:,:,0]
    np.testing.assert_allclose(evidence[:,[owners.index(o) for o in pilot]],old_vc,rtol=0,atol=1e-10)
    vc_threshold=baseline['decomposition']['evidence_threshold']
    threshold=baseline['thresholds']['assigned']
    receipt=read('capture.json')
    ranks=checked_state('ranks.pt',receipt['digest'])
    assert ranks['ids']==[r['id'] for r in rows] and receipt['focus_digest']==digest('focus.json')
    ranked=ranks['ranked'].numpy()
    d=ranks['distance'].numpy()
    r=np.array([[ranks['radius'][o] for o in seq] for seq in ranked])
    inside=np.isin(ranked,owners)
    in_radius=(d<=r)
    on=ranks['on'].numpy()
    assert np.array_equal(in_radius[:,0],on)
    eligible=on[:,None]&inside&in_radius
    target=np.array([r['owner'] for r in rows])
    right=ranked==target[:,None]
    assert (right.sum(axis=1)==1).all()
    group=families(rows)
    positive=np.concatenate([group[k] for k in CORE_POS])
    assert len(positive)==219
    panel={'positive':positive,**group}
    cols={o:i for i,o in enumerate(owners)}
    owner_cols=np.array([[cols.get(o,0) for o in seq] for seq in ranked])
    archived=np.array([r['route'] if r['route'] is not None else -1 for r in hist])
    r0_col=np.array([cols.get(o,0) for o in archived])
    row=np.arange(len(rows))
    r0_accept=np.isin(archived,owners)&(case[row,r0_col]>threshold)&(evidence[row,r0_col]>vc_threshold)
    r0_correct=r0_accept&(archived==target)
    for k in ('T1G','T1G/blur','positive',*PRIMARY_NEG):
        ix=panel[k]
        assert int(r0_accept[ix].sum())==baseline['evaluation']['assigned'][k]['open']
        assert int(r0_correct[ix].sum())==baseline['evaluation']['assigned'][k]['correct']
    recomputed=np.where(on,ranked[:,0],-1)
    parity=receipt['parity']
    assert sum(v['equal'] for v in parity.values())==int((recomputed==archived).sum())

    methods={}
    focus_table=read('focus.json')['rows']
    blur=group['T1G/blur']
    for k in (1,*CANDIDATES):
        chosen,winning,with_vc=route_for_k(k,ranked,eligible,owner_cols,case,evidence,vc_threshold)
        if k==1 and np.array_equal(recomputed,archived):
            assert np.array_equal(winning>threshold,r0_accept)
        adjusted,cal=calibration(rows,group,winning)
        gates={'shared':winning>threshold,'calibrated':winning>adjusted}
        passed={}
        tab={}
        for variant,a in gates.items():
            actual=a&(chosen==target)
            data={}
            for family,ix in panel.items():
                data[family]=dict(n=len(ix),open=int(a[ix].sum()),correct=int(actual[ix].sum()),
                                  wrong=int((a[ix]&~actual[ix]).sum()))
                if family=='T1G' or family.startswith('T1G/'):
                    data[family]['paired_vs_prior']=paired(actual,r0_correct,ix,rows)
            passed[variant]=dict(blur=data['T1G/blur']['correct']>=18,
                T1G=data['T1G']['correct']>=95,wrong=data['positive']['wrong']<=1,
                negatives=all(data[name]['open']==0 for name in PRIMARY_NEG))
            tab[variant]=data
        cov={family:dict(n=len(ix),raw=int(right[ix,:k].any(axis=1).sum()),
                   eligible=int((eligible[ix,:k]&right[ix,:k]).any(axis=1).sum()),
                   evidence=int((with_vc[ix]&right[ix,:k]).any(axis=1).sum()))
             for family,ix in panel.items()}
        for i,extra in zip(focus,focus_table,strict=True):
            correct_in=bool((with_vc[i]&right[i,:k]).any())
            extra.setdefault('routing',{})[str(k)]=dict(evidence_candidate=correct_in,
                analytic_winner_is_owner=bool(chosen[i]==target[i]),
                shared_correct=bool(gates['shared'][i] and chosen[i]==target[i]),
                calibrated_correct=bool(gates['calibrated'][i] and chosen[i]==target[i]))
        leak=zero_output_checks(config,rows,chosen,{k:group[k] for k in PRIMARY_NEG},gates)
        methods[str(k)]=dict(coverage=cov,calibration=cal,metrics=tab,criteria=passed,negative_frozen_outputs=leak)
        print('ASSESSED',k,tab['calibrated']['T1G']['correct'],flush=True)

    passing=[k for k in CANDIDATES if all(methods[str(k)]['criteria']['calibrated'].values())]
    summary=dict(prereg=config['prereg'],focus=focus_table,methods=methods,
                 selected=passing[0] if passing else None,shared_threshold=threshold,vc=vc_threshold,
                 capture=receipt,baseline={k:baseline['evaluation']['assigned'][k] for k in ('T1G','T1G/blur','positive',*PRIMARY_NEG)})
    assert methods['1']['metrics']['shared']['T1G']['n']==99 and len(blur)==19
    save('result.json',summary)


if __name__=='__main__':
    step,=sys.argv[1:]
    {'capture':collect,'evaluate':analyze}[step](read('config.json'))
