"""Compare four analytic source-image scores with frozen features and routing."""
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
import torch

from .c2_ceiling import grouped, negative_metrics, public_float
from .g0_t1g import digest, read, save
from .pair_rerank import NEG, candidate_arrays, locked, prior_sources
from .r0_topk import paired
from .v0_eval import scores
from .v0_fisher import covariance, fingerprint
from .v0dprime import checked_state, index


ARMS = ('c2', 'absolute', 'shared', 'source')
N3 = 'n3_eval/cross_conflict'


def white(factor, x):
    return solve_triangular(factor, x.T, lower=True, check_finite=False).T


def logdet(factor):
    return float(2*np.log(factor.diagonal()).sum())


def fit(dprime, owners):
    plan = read(dprime/'training.private.json')
    assert digest(dprime/'training.private.json') == read(dprime/'training_roster.json')['digest']
    training = checked_state(dprime/'low_train.pt', read(dprime/'low_train_receipt.json')['digest'])
    cache = index(training['keys'], training['features']['3.0'])

    def batch(keys):
        return torch.stack([cache[h] for h in keys]).numpy().astype('float64')

    left, right = zip(*plan['old'], *plan['new'])
    sigma, _ = covariance(batch(plan['background']), batch(left)-batch(right))
    receipt = read(dprime/'solve_receipt.json')['fits']['C2']
    assert fingerprint(sigma) == receipt['covariance_digest']
    factor = cholesky(sigma, lower=True, check_finite=False)
    positives, negatives = [
        np.stack([batch(plan['means'][str(o)][role]).mean(0) for o in owners])
        for role in ('positive','case')
    ]
    assert fingerprint(np.stack((positives,negatives))) == receipt['means_digest']
    centres = white(factor, positives)
    augment = defaultdict(set)
    natives = []
    for owner in owners:
        keys = Counter(plan['means'][str(owner)]['positive'])
        native, = [h for h,n in keys.items() if n==5]
        others = [h for h,n in keys.items() if n==1]
        assert len(keys)==6 and len(others)==5
        natives.append(native)
        augment[native].update(others)

    offsets = {h:white(factor,batch(sorted(values))-batch([h])) for h,values in augment.items()}
    pooled = np.concatenate([d/math.sqrt(len(d)*len(offsets)) for d in offsets.values()])
    shared = pooled.T@pooled
    eye = np.eye(shared.shape[0])
    shared_factor = cholesky(eye+shared, lower=True, check_finite=False)
    base = eye+0.5*shared
    base_factor = cholesky(base, lower=True, check_finite=False)
    base_logdet = logdet(base_factor)
    latent = {}
    for h,d in offsets.items():
        delta = d*math.sqrt(0.5/len(d))
        v = white(base_factor,delta)
        gram_factor = cholesky(np.eye(len(v))+v@v.T, lower=True, check_finite=False)
        correction = solve_triangular(gram_factor,v,lower=True,check_finite=False)
        latent[h] = (correction,base_logdet+logdet(gram_factor))

    # Validate the low-rank inverse and determinant against the dense formula.
    check_key = natives[0]
    trial = centres[:3]-centres[0]
    trial_z = white(base_factor,trial)
    correction, determinant = latent[check_key]
    low_rank = (trial_z**2).sum(axis=1)-((trial_z@correction.T)**2).sum(axis=1)
    d = offsets[check_key]
    dense_factor = cholesky(base+0.5*(d.T@d)/len(d),lower=True)
    direct = (trial*cho_solve((dense_factor,True),trial.T).T).sum(axis=1)
    np.testing.assert_allclose(low_rank,direct,atol=1e-9,rtol=1e-10)
    np.testing.assert_allclose(determinant,logdet(dense_factor),atol=1e-9,rtol=1e-10)

    forbidden = set(natives)|{h for vals in augment.values() for h in vals}
    condition = [latent[h] for h in natives]
    details = dict(source_groups=len(offsets), distinct_perturbation_images=len(forbidden-set(natives)),
                   same_source_expert_multiplicity=sorted(Counter(Counter(natives).values()).items()),
                   median_local_shift_square=float(np.median([(d*d).sum()/len(d) for d in offsets.values()])),
                   pooled_trace=float(np.trace(shared)),
                   conditional_logdet_range=[min(t for _,t in condition),max(t for _,t in condition)],
                   diagonal_ridge=1.0,local_weight=0.5)
    return centres,factor,shared_factor,base_factor,condition,forbidden,details


def calculate(c, split, pack, evidence, vc_min, fitted):
    centres,factor,shared_factor,base_factor,condition,training,_ = fitted
    rows = locked(c,split)
    ranks = checked_state(f'{split}_rank.pt',read(f'{split}_rank.json')['digest'])
    vs = checked_state(f'{split}_vision.pt',read(f'{split}_vision.json')['digest'])
    assert ranks['ids']==[r['id'] for r in rows]
    assert set(vs['keys'])=={r['image_sha256'] for r in rows} and not training & set(vs['keys'])
    keys, query_position = np.unique([r['image_sha256'] for r in rows],return_inverse=True)

    def features(field):
        lookup = index(vs['keys'],vs[field])
        return torch.stack([lookup[h] for h in keys]).numpy().astype('float64')

    x = features('vp')
    vc = scores(features('vc'),evidence)[query_position,:,0]
    raw_c2 = scores(x,pack['models']['C2'])[:,:,0]
    order, _, eligible = candidate_arrays(ranks,raw_c2[query_position],vc,pack['owners'],vc_min)
    owners = {e:j for j,e in enumerate(pack['owners'])}
    columns = np.array([[owners.get(e,0) for e in row] for row in order])
    own_columns = np.array([owners[r['owner']] for r in rows])
    query = white(factor,x)
    all_scores = {'c2':raw_c2, 'absolute':-cdist(query,centres,'sqeuclidean'),
                  'shared':-cdist(white(shared_factor,query),white(shared_factor,centres),'sqeuclidean')}
    y, centre = white(base_factor,query), white(base_factor,centres)
    distance = cdist(y,centre,'sqeuclidean')
    for j,(correction,determinant) in enumerate(condition):
        shifted = (y-centre[j])@correction.T
        distance[:,j] += determinant-(shifted**2).sum(axis=1)
    all_scores['source'] = -distance

    event = np.arange(len(rows))
    owner = np.array([r['owner'] for r in rows])
    covered = (eligible&(order==owner[:,None])).any(axis=1)
    own_vc = vc[event,own_columns]>vc_min
    matrices = {}
    for name,value in all_scores.items():
        assert np.isfinite(value).all()
        best = np.where(eligible,value[query_position[:,None],columns],float('-inf'))
        col = best.argmax(axis=1)
        high = best[event,col]
        chosen = np.where(np.isfinite(high),order[event,col],-1)
        own = np.where(own_vc,value[query_position,own_columns],float('-inf'))
        matrices[name] = (high, chosen, own)
    groups = defaultdict(list)
    for i,row in enumerate(rows):
        groups[row['role']].append(i)
        if row['role']=='T1G':
            groups[f"T1G/{row['transform']}"].append(i)
    groups = {role:np.array(ids) for role,ids in groups.items()}
    return rows,owner,covered,matrices,groups


def boundary(rows,groups,score):
    all_negative = np.concatenate([groups[k] for k in NEG])
    return max(grouped(rows,all_negative,score).values())


def oracle(own,covered,pos,cut):
    return {k:dict(n=len(ix), correct=int((own[ix]>cut).sum()),
                   within_top5=int(((own[ix]>cut)&covered[ix]).sum()))
            for k,ix in pos.items()}


def evaluate(c, prereg, output):
    _, pack, evidence, vc_min = prior_sources(c)
    fitted = fit(Path(c['dprime']),pack['owners'])
    prior = read('result.json')
    assert prior['prereg'].startswith('1972fab1') and Path('complete.json').exists()
    assert prior['cal_release']['digest']==digest('calibration.json')

    cal, _, _, cal_scores, cal_groups = calculate(c,'cal',pack,evidence,vc_min,fitted)
    assert len(cal)==96 and set(cal_groups)==set(NEG)
    cuts = {k:boundary(cal,cal_groups,cal_scores[k][0]) for k in ARMS}
    assert np.isfinite(list(cuts.values())).all()
    cal_path = output/'calibration.json'
    save(cal_path,dict(prereg=prereg, thresholds=cuts, cal_features=digest('cal_vision.pt'),
                       cal_roster=digest('cal.private.json')))
    assert read(cal_path)['thresholds']==cuts

    test, owner, covered, test_scores, groups = calculate(c,'test',pack,evidence,vc_min,fitted)
    pos = {k:ix for k,ix in groups.items() if k.startswith('T1G')}
    assert len(test)==417 and len(pos['T1G'])==261 and len(pos['T1G/blur'])==66
    assert sum(covered[pos['T1G']])==251
    old_cut = prior['calibration']['methods']['pair']['limit']
    out = dict(prereg=prereg,source_estimation=fitted[-1],frozen_vc_cutoff=vc_min,
               original_c2_threshold=old_cut, methods={})
    finite_policy = {}
    for name in ARMS:
        high, chosen, own = test_scores[name]
        cut = cuts[name]
        empirical = boundary(test,groups,high)
        cal_neg = negative_metrics(cal,cal_groups,cal_scores[name][0],cut)
        assert all(d['events_open']==0 for d in cal_neg.values())
        out['methods'][name] = dict(calibration_threshold=cut,calibration_negatives=cal_neg,
                                    empirical_evaluation_threshold=empirical,
                                    oracle_calibrated=oracle(own,covered,pos,cut),
                                    oracle_empirical_zero_open=oracle(own,covered,pos,empirical))

    for name in ARMS:
        high, chosen, _ = test_scores[name]
        cut = cuts[name]
        chosen_correct = chosen==owner
        opened = high>cut
        finite_policy[name] = chosen_correct&opened
        performance = {k:dict(n=len(ix),covered=int(covered[ix].sum()),
                             correct_winner=int(chosen_correct[ix].sum()),
                             correct_open=int(finite_policy[name][ix].sum()),
                             wrong_open=int((opened[ix]&~chosen_correct[ix]).sum()),
                             closed=int((~opened[ix]).sum()))
                       for k,ix in pos.items()}
        negatives = negative_metrics(test,groups,high,cut)
        criteria = dict(blur=performance['T1G/blur']['correct_open']>=60,
                        t1g=performance['T1G']['correct_open']>=248,
                        wrong=performance['T1G']['wrong_open']<=1,
                        zero_negatives=all(d['events_open']==0 for d in negatives.values()))
        out['methods'][name].update(top5=performance, evaluation_negatives=negatives,
                                    criteria=criteria, passed=all(criteria.values()))
    for name,baseline in [('absolute','c2'),('shared','c2'),('source','c2'),
                          ('source','absolute'),('source','shared')]:
        comparison = out['methods'][name].setdefault('top5_paired',{})
        comparison[baseline] = {k:paired(finite_policy[name],finite_policy[baseline],pos[k],test)
                                for k in ('T1G','T1G/blur')}

    out['original_reference'] = dict(oracle=oracle(test_scores['c2'][2],covered,pos,old_cut),
        top5={k:prior['metrics']['top5']['families'][k] for k in ('T1G','T1G/blur')},
        pair={k:prior['metrics']['pair']['families'][k] for k in ('T1G','T1G/blur')})
    assert out['original_reference']['oracle']['T1G']['correct']==175
    assert out['original_reference']['oracle']['T1G']['within_top5']==169
    assert out['methods']['c2']['oracle_empirical_zero_open']['T1G']['within_top5']==214
    counts = {k:v['oracle_empirical_zero_open']['T1G']['correct'] for k,v in out['methods'].items()}
    out['source_passes_oracle_comparison'] = counts['source']>max(counts['absolute'],counts['shared'])
    out['forwards'] = 0
    out['calibration_lock'] = digest(cal_path)
    save(output/'result.json',out)


if __name__=='__main__':
    evaluate(read('config.json'),sys.argv[1],Path(sys.argv[2]))
