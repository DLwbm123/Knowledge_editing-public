"""Measure frozen C2 recall ceilings and N3 tail overlap."""
from pathlib import Path
import math
import sys

import numpy as np
import torch

from .g0_t1g import digest, read, save
from .pair_rerank import NEG, candidate_arrays, locked, prior_sources, rank_policies
from .v0_eval import scores
from .v0dprime import checked_state, index


def scores_for(c,split):
    rows=locked(c,split)
    _,solved,evidence,vc_min=prior_sources(c)
    routes=checked_state(f'{split}_rank.pt',read(f'{split}_rank.json')['digest'])
    vis=checked_state(f'{split}_vision.pt',read(f'{split}_vision.json')['digest'])
    assert routes['ids']==[r['id'] for r in rows]
    assert set(vis['keys'])=={r['image_sha256'] for r in rows}

    def matrix(key,spec):
        cached=index(vis['keys'],vis[key])
        x=torch.stack([cached[r['image_sha256']] for r in rows]).numpy().astype('float64')
        return scores(x,spec)[:,:,0]

    case=matrix('vp',solved['models']['C2'])
    nc=matrix('vc',evidence)
    names=solved['owners']
    ranked,f,allowed=candidate_arrays(routes,case,nc,names,vc_min)
    selected,cohort_score=rank_policies(ranked,f,allowed,read('model.json'))['pair']
    worst=np.where(allowed,f[:,:,0],float('-inf')).max(axis=1)
    o=np.array([names.index(r['owner']) for r in rows])
    i=np.arange(len(rows))
    own=np.where(nc[i,o]>vc_min,case[i,o],float('-inf'))
    in_five=(allowed&(ranked==np.array([r['owner'] for r in rows])[:,None])).any(axis=1)
    return rows,own,in_five,selected,dict(pair=cohort_score,any_top5=worst)


def public_float(value):
    return float(value) if np.isfinite(value) else None


def grouped(rows,idx,sz):
    result={}
    for i in idx:
        key=rows[i]['cluster']
        result[key]=max(result.get(key,float('-inf')),sz[i])
    return result


def negative_metrics(rows,group,values,threshold):
    report={}
    for k in NEG:
        ix=group[k]
        data=grouped(rows,ix,values)
        report[k]=dict(n=len(ix),groups=len(data),events_open=int((values[ix]>threshold).sum()),
                       groups_open=sum(x>threshold for x in data.values()))
        report[k]['groups_open']=int(report[k]['groups_open'])
    return report


def counts(values,allowed,groups,threshold):
    r={}
    for k,ids in groups.items():
        a=values[ids]>threshold
        r[k]=dict(n=len(ids),oracle=int(a.sum()),in_top5_oracle=int((a&allowed[ids]).sum()))
    return r


def tail(values):
    finite=sorted(float(v) for v in values if np.isfinite(v))
    quantiles=np.quantile(finite,[0,.25,.5,.75,.9,.95,1]).tolist() if finite else []
    return dict(groups=len(values),finite_groups=len(finite),quantiles=quantiles,
                largest=finite[-5:][::-1])


def main(c):
    parent=Path(c['pair_run'])
    frozen=read(parent/'result.json')
    assert frozen['prereg'].startswith('1972fab1') and (parent/'complete.json').is_file()
    assert frozen['cal_release']['digest']==digest(parent/'calibration.json')
    rows,own,eligible,chosen,neg=scores_for(c,'test')
    cal,_,_,_,cal_neg=scores_for(c,'cal')
    pos={'T1G':np.array([i for i,r in enumerate(rows) if r['role']=='T1G'])}
    for k in ('blur','contrast','crop','noise'):
        pos[k]=np.array([i for i in pos['T1G'] if rows[i]['transform']==k])
    assert len(pos['T1G'])==261 and len(pos['blur'])==66
    test_groups={k:np.array([i for i,r in enumerate(rows) if r['role']==k]) for k in NEG}
    cal_groups={k:np.array([i for i,r in enumerate(cal) if r['role']==k]) for k in NEG}
    all_neg=np.concatenate(list(test_groups.values()))
    all_cal=np.concatenate(list(cal_groups.values()))
    calibration=frozen['calibration']['methods']['pair']['limit']
    assert abs(cal_neg['pair'][all_cal].max()-calibration)<1e-10
    chosen_correct=chosen[pos['T1G']]==np.array([rows[i]['owner'] for i in pos['T1G']])
    assert int((chosen_correct&(neg['pair'][pos['T1G']]>calibration)).sum())==152
    assert not (neg['pair'][all_neg]>calibration).any()

    result={'published_cutoff':dict(threshold=calibration,recall=counts(own,eligible,pos,calibration)),
            'prereg':c['prereg'],'families':list(NEG),'thresholds':{},'tails':{},'targets':{}}
    for method,value in neg.items():
        threshold=value[all_neg].max()
        result['thresholds'][method]=dict(threshold=public_float(threshold),recall=counts(own,eligible,pos,threshold),
               calibration_cutoff=public_float(cal_neg[method][all_cal].max()))
        result['tails'][method]={}
        for split,records,groups,scoreset in (
             ('test',rows,test_groups,value),('cal',cal,cal_groups,cal_neg[method])):
            result['tails'][method][split]={k:tail(list(grouped(records,ix,scoreset).values())) for k,ix in groups.items()}

    for k,frac in (('T1G',.95),('blur',.90)):
        ix=pos[k]
        need=math.ceil(frac*len(ix))
        score=np.sort(own[ix])[::-1][need-1]
        t=np.nextafter(score,-np.inf)
        result['targets'][k]=dict(required=need,cutoff=public_float(t),neg={})
        for method in neg:
            result['targets'][k]['neg'][method]=dict(
                  test=negative_metrics(rows,test_groups,neg[method],t),
                  cal=negative_metrics(cal,cal_groups,cal_neg[method],t))

    # Removing the highest calibration groups is a sensitivity audit only.
    order=sorted(grouped(cal,cal_groups['n3_eval/cross_conflict'],cal_neg['pair']).values(),reverse=True)
    assert len(order)>=4
    floor=max(cal_neg['pair'][np.r_[cal_groups['hold_vis'],cal_groups['n5b']]])
    least=[]
    for drop in range(4):
        t=max(floor,order[drop])
        least.append(dict(omit=drop,threshold=public_float(t),recall=counts(own,eligible,pos,t),
                          diagnostic_test_negatives=negative_metrics(rows,test_groups,neg['pair'],t)))
    result['omit_sensitivity']=least
    groups=result['targets']['T1G']['neg']['pair']['test']['n3_eval/cross_conflict']['groups_open']
    result['multiple_groups']=bool(least[1]['recall']['T1G']['oracle']<result['targets']['T1G']['required'] and groups>=4)
    result['score_change_diagnostic']=dict(positive_finite=int(np.isfinite(own[pos['T1G']]).sum()),
                       total_can_enter_top5=int(eligible[pos['T1G']].sum()),
                       n3_neg_groups_at_required_t1g=groups)
    return result


if __name__=='__main__':
    setup=read(sys.argv[1])
    save(sys.argv[2],main(setup))
