"""Recalibrate the V0 pilot and compare locked visual Fisher arms."""
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky, eigvalsh
import torch

from .g0_t1g import digest, read, save
from .v0_eval import AXES, HELD, axis_metrics, families, scores
from .v0_features import VISION
from .v0_fisher import covariance, fingerprint, signed_axes
from .v0prime_inputs import original, roster


CASE, NULL = AXES[1:]


def solve(config, expanded):
    root = Path(config['v0'])
    locked = original(root)
    train, unique = roster(root)
    keys = {r['id'] for r in unique.values()}
    training_file = root/'train.pt'
    assert digest(training_file) == locked['training_features']
    data = torch.load(training_file,weights_only=True,map_location='cpu')
    assert data['ids'] == [r['id'] for r in train['rows']]
    idx = {value:i for i,value in enumerate(data['ids'])}
    owners = sorted(map(int,train['means']))
    left,right = zip(*((a,b) for a,b,kind in train['pairs'] if kind=='image' and a in keys),strict=True)
    assert len(left)==777
    added = None
    if expanded:
        capture = read('capture.json')
        assert capture['features']==digest('added.pt') and capture['roster']==digest('pairs.private.json')
        added = torch.load('added.pt',weights_only=True,map_location='cpu')
        new = read('pairs.private.json')
        assert len(new)==518 and added['ids']==[r['id'] for r in new]
        assert Counter(r['parent'] for r in new)=={rid:2 for rid in keys}
    tensors, details = {},{}
    for name in VISION:
        array = data['features'][name].numpy().astype('float64')
        def batch(ids):
            return array[[idx[i] for i in ids]]
        def center(role):
            return np.stack([batch(train['means'][str(o)][role]).mean(0) for o in owners])
        j = batch(left)-batch(right)
        if expanded:
            j = np.concatenate((j,batch([r['parent'] for r in new])-added['features'][name].numpy()))
        matrix, info = covariance(batch([r['id'] for r in unique.values()]),j)
        if not expanded:
            assert fingerprint(matrix)==locked['features'][name]['variants']['main']['covariance_digest']
        factor = cholesky(matrix,lower=True,check_finite=False)
        w,b = signed_axes(factor,center('positive'),np.stack([center(k) for k in (CASE,NULL)],axis=1))
        tensors[name] = dict(w=torch.from_numpy(w),b=torch.from_numpy(b),factor=torch.from_numpy(factor))
        details[name] = dict(info,covariance_digest=fingerprint(matrix),direction_digest=fingerprint(w),
                             spectrum=eigvalsh(matrix,check_finite=False).tolist())
        print('SOLVED',name,info['nuisance_pairs'],flush=True)
    filename = 'revised.pt' if expanded else 'original_factor.pt'
    with Path(filename).open('xb') as out:
        torch.save(dict(owners=owners,features=tensors),out)
    if expanded:
        save('solve_receipt.json',dict(original=config['prereg'],prior=locked['solution'],
             capture=capture,features=details,solution=digest(filename)))


def as_threshold(maxima, alpha):
    n = len(maxima)
    rank = math.ceil((n+1)*(1-alpha))
    threshold = sorted(maxima.values())[rank-1] if rank<=n else None
    return threshold,dict(groups=n,alpha=alpha,rank=rank,
                          bound=max(0.,1-rank/(n+1)))


def distribution(values):
    a=np.quantile(list(values),[.25,.5,.75,.9,.95,1])
    return dict(zip(('q25','median','q75','p90','p95','maximum'),map(float,a),strict=True))


def unique_max(rows, group, matrix, axis_index):
    values = {}
    for ix in group:
        key = rows[ix]['image_sha256']
        best = float(matrix[ix,:,axis_index].max())
        if key in values:
            assert abs(values[key]-best)<1e-10
        values[key]=best
    return values


def describe_groups(matrix,rows,group,owners):
    case_max = unique_max(rows,group['n3_cal'],matrix,1)
    test_max = unique_max(rows,group['n3_eval'],matrix,1)
    assert not set(case_max)&set(test_max)
    result = dict(calibration=distribution(case_max.values()),evaluation=distribution(test_max.values()),
                  evaluation_images=len(test_max))
    pairs={}
    for i in group['n3_cal']:
        key=rows[i]['image_sha256']
        for j,o in enumerate(owners):
            pairs[o,key]=(float(matrix[i,j,1]),rows[i]['image_path'])
    top=sorted(pairs.items(),key=lambda item:item[1][0],reverse=True)[:10]
    private=[dict(owner=o,image=h,score=value,path=path) for (o,h),(value,path) in top]
    result['top10_original_threshold_scores']=[r['score'] for r in private]
    return result,private


def evaluation(config, arm):
    root = Path(config['v0'])
    locked = original(root)
    if arm=='B':
        release = read('solve_release.json')
        assert release['commit'] and release['digest']==digest('solve_receipt.json')
        assert read('solve_receipt.json')['solution']==digest('revised.pt') and Path('arm_a.json').is_file()
        solution=torch.load('revised.pt',weights_only=True,map_location='cpu')
    else:
        solution=torch.load(root/'solve.pt',weights_only=True,map_location='cpu')
    owners=solution['owners']
    rows=read(root/'eval.private.json')
    receipt=read(root/'eval_features.json')
    assert locked['data']['evaluation']==digest(root/'eval.private.json')==receipt['roster']
    assert receipt['digest']==digest(root/'eval.pt')
    captured=torch.load(root/'eval.pt',weights_only=True,map_location='cpu')
    assert captured['ids']==[r['id'] for r in rows]
    columns={o:i for i,o in enumerate(owners)}
    col=np.array([columns[r['owner']] for r in rows])
    group=families(rows)
    results={CASE:{},NULL:{}}
    diagnostics={}
    private={}
    gates={}
    matrices={}
    for name in VISION:
        pack=solution['features'][name]
        x=captured['features'][name].numpy().astype('float64')
        if arm=='A':
            matrix=scores(x,pack['main'])
        else:
            pair=scores(x,pack)
            matrix=np.concatenate((np.zeros_like(pair[:,:,:1]),pair),axis=2)
        matrices[name]=matrix
        assert np.isfinite(matrix).all()
        for axis in (CASE,NULL):
            if axis==CASE:
                threshold,cal=as_threshold(unique_max(rows,group['n3_cal'],matrix,1),.1)
                metric,gate=axis_metrics(matrix,axis,rows,group,col,threshold=threshold,calibration=cal)
            else:
                metric,gate=axis_metrics(matrix,axis,rows,group,col)
            results[axis][name]=metric
            gates[axis,name]=gate
        diagnostics[name],private[name]=describe_groups(matrix,rows,group,owners)
        if arm=='A':
            diagnostics[name]['original_case_threshold']=axis_metrics(matrix,CASE,rows,group,col)[0]['threshold']
    acceptable=[name for name in VISION if results[CASE][name]['passed']]
    case=max(acceptable,key=lambda x:results[CASE][x]['minimum_auc'],default=None)
    acceptable=[name for name in VISION if results[NULL][name]['passed']]
    null='VC' if 'VC' in acceptable else (max(acceptable,key=lambda x:results[NULL][x]['minimum_auc'],default=None)
                                         if arm=='B' else None)
    old=read(root/'v0_result.json')
    prior_props=old['trials']['main']['prop']
    joints={}
    if case and null:
        both=gates[CASE,case]&gates[NULL,null]
        ps=('native',*HELD,'gamma','T1G')
        ns=('hold_vis','n5b','n3_eval/cross_conflict')
        checks={key:int(both[group[key]].sum())>=.93*len(group[key]) for key in ps}
        checks.update({key:int(both[group[key]].sum())<=2 for key in ns})
        old_spec=torch.load(root/'solve.pt',weights_only=True,map_location='cpu')['features']['L26']['main']
        p=scores(captured['features']['L26'].numpy().astype('float64'),old_spec)
        tri=both&(p[np.arange(len(rows)),col,0]>prior_props['L26']['threshold'])
        potential=matrices[case][:,:,1]
        native_scores=potential[np.arange(len(rows)),col]
        own_limit=results[CASE][case]['threshold']
        conflict=(potential.max(axis=1)>native_scores)&(potential.max(axis=1)>own_limit)
        joints=dict(families={key:dict(n=len(v),two_axis=int(both[v].sum()),three_axis=int(tri[v].sum()),
                                     competing_expert=int(conflict[v].sum())) for key,v in group.items()},
                    checks=checks,passed=all(checks.values()))
    else:
        # Keep a fixed VP/VC diagnostic even when no candidate is admitted.
        p=scores(captured['features']['L26'].numpy().astype('float64'),
                 torch.load(root/'solve.pt',weights_only=True,map_location='cpu')['features']['L26']['main'])
        both=gates[CASE,'VP']&gates[NULL,'VC']
        tri=both&(p[np.arange(len(rows)),col,0]>prior_props['L26']['threshold'])
        joints=dict(families={key:dict(n=len(v),two_axis=int(both[v].sum()),three_axis=int(tri[v].sum()))
                              for key,v in group.items()},fallback_diagnostic=['VP','VC'],checks={},passed=False)
    save(f'arm_{arm.lower()}.json',dict(arm=arm,selected=dict(case=case,null=null),axes=results,
         joint=joints,diagnostics=diagnostics,prop={k:dict(kappa=m['kappa'],auc=m['auc'],cross=m['cross'])
         for k,m in prior_props.items()},passed=joints['passed']))
    if arm=='A':
        native={r['owner']:r for r in rows if r['role']=='native'}
        save('pairs_review.private.json', {f:[dict(row,original=native[row['owner']]['image_path']) for row in v]
             for f,v in private.items()})


def main():
    config=read('config.json')
    phase,=sys.argv[1:]
    if phase=='solve':
        solve(config,True)
    elif phase=='a':
        evaluation(config,'A')
    elif phase=='b':
        evaluation(config,'B')
    elif phase=='factor':
        solve(config,False)
    else:
        raise ValueError(phase)


if __name__=='__main__':
    main()
