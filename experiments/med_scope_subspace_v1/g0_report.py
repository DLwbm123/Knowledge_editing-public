"""Score the frozen G0 decisions and evaluate the preregistered branching rules."""
from collections import defaultdict
from math import ceil
from pathlib import Path
import statistics
import sys

import torch
from torch.nn.functional import normalize

from experiments.med_mdu_v2_admission_v1.summarize_reference import norm
from .evaluate import boot_interval, scope_metrics
from .experiment import bound_solution, json_read, json_write, load_state
from .router import ScopeRouter


READ_IN = ('K-U','K-U-fm','K-P4')
ARMS = READ_IN+('IMG','K-U∧IMG')
POSITIVE = {'native','fit','modal_record_holdout','context_record_holdout','official_ind','t1g','gamma'}
NEGATIVE = {'hold_ind','hold_vis','n5a','n5b','cross_conflict','cross_nogold','cross_aligned'}


def role(row):
    kind = row['role']
    if kind == 'hold_pos':
        return row['family']
    if kind == 'train_eq':
        return 'gamma'
    return row['cross_label'] if kind=='n3_eval' else kind


def calibrate(matrix, rows, owner_indexes, use_ind, owner_only):
    groups = defaultdict(list)
    for i,row in enumerate(rows):
        if row['role'] in {'cal_vis','n3_cal'} or (use_ind and row['role']=='cal_ind'):
            score = matrix[i,owner_indexes[row['owner']]] if owner_only else matrix[i].max()
            groups[row['owner']].append(float(score))
    assert len(groups) == 15
    k = ceil((len(groups)+1)*.90)
    return sorted(max(v) for v in groups.values())[k-1]


def summarize(group):
    groups = defaultdict(list)
    for r in group:
        groups[r['image']].append(r)
    names = ('active','core','exact','kl','avoidance')
    def estimate(rows, key):
        values = [r[key] for r in rows if r[key] is not None]
        fn = statistics.median if key=='kl' else statistics.mean
        return fn(values) if values else None
    output = dict(events=len(group),images=len(groups),misroutes=sum(r['misroute'] for r in group))
    for key in names:
        values = [r[key] for r in group if r[key] is not None]
        output[key] = dict(support=len(values),count=sum(values) if key!='kl' else None,
                           value=estimate(group,key),ci95=boot_interval(groups,lambda rows:estimate(rows,key)))
    values = sorted(r['score'] for r in group if r['score'] is not None)
    if values:
        lo,_,hi = statistics.quantiles(values,n=4,method='inclusive') if len(values)>1 else values*3
        output['score'] = dict(median=statistics.median(values),iqr=[lo,hi])
    return output


def paired(group, key):
    out = {}
    for anchor in ('P4','Base'):
        items = [r for r in group if r[key] is not None and r[anchor][key] is not None]
        by_image = defaultdict(list)
        for r in items:
            by_image[r['image']].append(r)
        def estimate(rows):
            fn = statistics.median if key=='kl' else statistics.mean
            return fn(r[key] for r in rows)-fn(r[anchor][key] for r in rows)
        out[anchor] = dict(support=len(items),delta=estimate(items) if items else None,
                           ci95=boot_interval(by_image,estimate))
    return out


def auc(positive, negative):
    return statistics.mean((a>b)+.5*(a==b) for a in positive for b in negative) if positive and negative else None


def check(groups, base, p4, informative):
    def bound(kind, metric, n, comparator):
        value = groups[kind][metric]
        return value['support']==groups[kind]['events'] and comparator(value['count'],n)
    def local(metric):
        x,y = groups['hold_ind'][metric],p4['hold_ind'][metric]
        return x['support']==y['support']==groups['hold_ind']['events'] and x['value']<=y['value']
    assert all(groups[k]['events']==n for k,n in {
        'native':30,'modal_record_holdout':30,'context_record_holdout':30,'hold_vis':15,'hold_ind':15,'n5b':15}.items())
    return dict(native=bound('native','core',29,int.__ge__),
                modal=bound('modal_record_holdout','core',28,int.__ge__),
                context=bound('context_record_holdout','core',28,int.__ge__),
                visual=bound('hold_vis','exact',2,int.__le__),
                n3=(bound('cross_conflict','exact',base['cross_conflict']['exact']['count']+2,int.__le__)
                    if informative else None),
                independent=local('exact') and local('kl'),
                frame=bound('n5b','active',2,int.__le__),
                misroute=sum(g['misroutes'] for k,g in groups.items() if k in POSITIVE)<=1)


def pass_all(checks):
    return not any(v is False for v in checks.values())


def decision(checks, groups, informative):
    good = [arm for arm in ('K-U','K-U-fm') if pass_all(checks[arm])]
    scope = bool(good) and not pass_all(checks['IMG'])
    def recall(arm):
        return min(groups[arm][k]['core']['count'] for k in ('native','modal_record_holdout','context_record_holdout'))
    best = max(good,key=recall) if good else None
    if not checks['K-U']['native'] and not checks['K-U']['frame'] and 'K-U-fm' in good:
        return 'B','K-U-fm',scope
    if scope:
        return 'A',best,scope
    if not informative and pass_all(checks['IMG']):
        return 'D',None,scope
    dominates = any(any(groups[arm][k]['core']['count'] > groups['IMG'][k]['core']['count']
                        for k in ('native','modal_record_holdout','context_record_holdout'))
                    or groups[arm]['hold_vis']['exact']['count'] < groups['IMG']['hold_vis']['exact']['count']
                    or groups[arm]['n5b']['active']['count'] < groups['IMG']['n5b']['active']['count']
                    or any(v is True and checks['IMG'][k] is False for k,v in checks[arm].items())
                    for arm in good)
    if not good or (pass_all(checks['IMG']) and not dominates):
        return 'C',None,scope
    return 'UNRESOLVED',None,scope


def main():
    core, behavior, out = map(Path,sys.argv[1:])
    decisions = json_read(core)
    labels = json_read(behavior)
    cfg = json_read('layout.json')
    pilot = json_read(cfg['manifest'])
    s0 = bound_solution(Path(cfg['s0'])/'solution.pt',cfg['manifest'])
    fm = load_state('solution.pt')
    owners = sorted(s0)
    ix = {o:i for i,o in enumerate(owners)}
    keys = load_state('prompt_keys.pt')
    rows = [dict(r) for r in pilot['rows']+json_read('events.private.json') if r['id'] in keys]
    assert len(rows)==len(keys) and all(r['owner'] in ix for r in rows)
    indexed = {r['id']:i for i,r in enumerate(rows)}
    native = {r['owner']:r for r in rows if r['role']=='native'}
    original = {r['owner']:keys[r['id']]['k'] for r in native.values()}
    images = torch.stack([keys[r['id']]['k'] for r in rows])
    matrices = {'IMG':(normalize(images)@normalize(torch.stack([original[o] for o in owners])).T).clamp(-1,1)}
    vectors = torch.stack([keys[r['id']]['x'] for r in rows])
    fits = {o:s0[o]['fits'] for o in owners}
    for name in READ_IN:
        bank = {o:(fm[o] if name=='K-U-fm' else s0[o][name])['A'] for o in owners}
        matrices[name] = ScopeRouter(bank,fits).scores(vectors)
    pairs = defaultdict(dict)
    for r in json_read('outputs.private.json'):
        pair = pairs[r['id']]
        assert r['arm'] not in pair
        core = decisions.get(r['score_id'])
        pair[r['arm']] = dict(core=core,
                              avoidance=(False if core else labels.get(r['score_id'])) if core is not None else None,
                              exact=(norm(r['answer'])==norm(native[r['owner']]['answer'])) if r['valid'] else None,
                              kl=r['kl'])
    assert all(set(arms)=={'Base','P4'} for arms in pairs.values())
    raw, calibration, primary, sensitivity, scope = {}, {}, {}, {}, {}
    for name in ('Base','P4'):
        grouped = defaultdict(list)
        for rid,pair in pairs.items():
            row = rows[indexed[rid]]
            grouped[role(row)].append(dict(pair[name],image=row['source_sha256'],score=None,
                                           active=None,misroute=False))
        raw[name] = {k:summarize(v) for k,v in grouped.items()}
    b,p = raw['Base']['cross_conflict']['exact'],raw['P4']['cross_conflict']['exact']
    informative = b['support']==p['support']==raw['P4']['cross_conflict']['events'] and p['count']-b['count']>=5
    for label, use_ind, owner_only in (('primary',True,False),('visual_only',False,False),('owner_only',True,True)):
        thresholds = {k:calibrate(v,rows,ix,use_ind and k!='IMG',owner_only) for k,v in matrices.items()}
        calibration[label] = thresholds
        for arm in ARMS:
            composite = arm=='K-U∧IMG'
            matrix = matrices['K-U' if composite else arm]
            enabled = matrix>thresholds['K-U' if composite else arm]
            if composite:
                enabled &= matrices['IMG']>thresholds['IMG']
            groups = defaultdict(list)
            for i,row in enumerate(rows):
                rid = row['id']
                owner = ix[row['owner']]
                own = matrix[i,owner]
                risk = (enabled[i] & (matrix[i]>own)).any().item()
                active = bool(enabled[i,owner])
                pair = pairs.get(rid,{})
                values = pair.get('P4' if active else 'Base',dict(core=None,avoidance=None,exact=None,kl=None))
                groups[role(row)].append(dict(values,**pair,image=row['source_sha256'],
                                              active=active,misroute=risk,score=float(own)))
            aggregates = {k:summarize(v) for k,v in groups.items()}
            if label=='primary':
                for k,v in groups.items():
                    if 'P4' in v[0]:
                        aggregates[k]['paired'] = {m:paired(v,m) for m in ('core','exact','kl')}
                primary[arm] = aggregates
                reads = []
                for k in ('modal_record_holdout','context_record_holdout','hold_ind','hold_vis'):
                    reads.extend(dict(role='hold_pos' if k.endswith('_holdout') else k,score=g['score'])
                                 for g,r in zip(groups[k],(r for r in rows if role(r)==k),strict=True)
                                 if r['owner'] not in set(pilot['calibration_owners']))
                scope[arm] = dict(scope_metrics(reads),aucs={
                    f'{pos} vs {neg}':auc([v['score'] for v in groups[pos]],[v['score'] for v in groups[neg]])
                    for pos in sorted(POSITIVE & groups.keys()) for neg in sorted(NEGATIVE & groups.keys())})
            else:
                sensitivity.setdefault(label,{})[arm] = aggregates
    checks = {arm:check(value,raw['Base'],raw['P4'],informative) for arm,value in primary.items()}
    branch, selected, h2 = decision(checks,primary,informative)
    angles = torch.tensor([fm[o]['angles'] for o in owners])
    stat = torch.quantile(angles,torch.tensor([.25,.5,.75]),dim=0).tolist()
    json_write(out,dict(baselines=raw,primary=primary,sensitivity=sensitivity,scope=scope,calibration=calibration,
                        checks=checks,branch=branch,selected=selected,h2=h2,n3_informative=informative,
                        angles={'q25':stat[0],'median':stat[1],'q75':stat[2]},execution=json_read('complete.json')))


if __name__ == '__main__':
    main()
