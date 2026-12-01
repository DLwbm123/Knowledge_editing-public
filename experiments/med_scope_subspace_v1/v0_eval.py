"""Evaluate the locked V0 representations on the pilot and choose the preregistered branch."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .experiment import bound_solution
from .g0_t1g import digest, read, save
from .router import ScopeRouter
from .v0_features import LANGUAGE, VISION
from .v0_fisher import AXES


NATIVE = ('native',)
HELD = ('modal_record_holdout', 'context_record_holdout')
CASE_NEG = ('n3_eval',)
VIS_NEG = ('hold_vis', 'n5b')
POS = NATIVE + HELD + ('gamma', 'T1G')
CAL = ('cal_ind', 'n3_cal', 'cal_vis')


def families(rows):
    result = defaultdict(list)
    for i, row in enumerate(rows):
        role = row['role']
        result[role].append(i)
        if role == 'T1G':
            result[f"T1G/{row['transform']}"].append(i)
        if role == 'n3_eval':
            result[f"n3_eval/{row['cross_label']}"].append(i)
    assert len([k for k in result if k.startswith('T1G/')]) == 4
    assert sorted(len(v) for k, v in result.items() if k.startswith('n3_eval/')) == [12, 16, 17]
    return result


def auc(scores, pos, neg, clusters):
    """Tie-aware weighted AUC, with positive/negative events resampled by image."""
    ids = np.r_[pos, neg]
    _, rank = np.unique(scores[ids], return_inverse=True)
    _, group = np.unique(clusters[ids], return_inverse=True)
    n, m, d = len(pos), len(neg), rank.max() + 1
    g = group.max() + 1
    p = np.zeros((g, d))
    q = np.zeros((g, d))
    np.add.at(p, (group[:n], rank[:n]), 1)
    np.add.at(q, (group[n:], rank[n:]), 1)
    rng = np.random.default_rng(20261130)
    draws = np.vstack([np.ones(g), rng.multinomial(g, np.full(g, 1 / g), size=2000)])
    a, b = draws @ p, draws @ q
    hits = (a * (np.cumsum(b, axis=1) - .5 * b)).sum(axis=1)
    support = a.sum(axis=1) * b.sum(axis=1)
    values = hits[support > 0] / support[support > 0]
    return dict(auc=float(values[0]), ci=np.quantile(values[1:], [.025, .975]).tolist(),
                positive=n, negative=m, images=int(g), bootstrap_valid=int(len(values) - 1))


def summary(values, decisions):
    return dict(n=len(values), median=float(np.median(values)), iqr=np.quantile(values,[.25,.75]).tolist(),
                opened=int(decisions.sum()), rate=float(decisions.mean()))


def axis_metrics(matrix, axis, rows, group, owner_columns, *, threshold=None, calibration=None):
    k = AXES.index(axis)
    own = matrix[np.arange(len(rows)), owner_columns, k]
    if calibration is None:
        blocks = defaultdict(list)
        for i in group[CAL[k]]:
            blocks[rows[i]['owner']].append(float(matrix[i, :, k].max()))
        assert len(blocks) == 15
        threshold = max(max(v) for v in blocks.values())
        calibration = dict(groups=len(blocks), alpha=.1, rank=15)
    limit = threshold if threshold is not None else float('inf')
    opened = own > limit
    clusters = np.array([r['cluster'] for r in rows])

    def union(keys):
        return np.concatenate([group[key] for key in keys])

    def compare(positive, negative):
        return auc(own, union(positive), union(negative), clusters)

    kappa = None
    if axis == 'prop':
        a = np.median(own[union(NATIVE)])
        b = np.median(own[union(HELD)])
        kappa = float(a / b) if b != 0 else None
        measures = dict(native=compare(NATIVE, ('hold_ind','n5a')), held=compare(HELD, ('n5a',)))
        checks = dict(native=measures['native']['auc'] >= .95, held=measures['held']['auc'] >= .95,
                      kappa=kappa is not None and .8 <= kappa <= 1.25)
    elif axis == 'case':
        measures = dict(T1G=compare(('T1G',), CASE_NEG))
        measures.update({key:compare((key,), CASE_NEG) for key in sorted(group) if key.startswith('T1G/')})
        checks = {key:value['auc'] >= (.99 if key == 'T1G' else .97) for key,value in measures.items()}
        checks.update(T1G_open=opened[union(('T1G',))].mean() >= .95,
                      native_open=opened[union(NATIVE)].mean() >= .97,
                      held_open=opened[union(HELD)].mean() >= .97)
    else:
        measures = dict(positive=compare(POS,VIS_NEG))
        checks = dict(positive=measures['positive']['auc'] >= .99)
    cells = {
        'native/original': NATIVE,
        'native/perturbed': ('gamma','T1G'),
        'rewrite/original': HELD + ('official_ind',),
        'native/blur': ('hold_vis','cal_vis'),
        'rewrite/blur': ('n5b',),
        'native/other_patient': ('n3_eval',),
        'different/original': ('hold_ind','cal_ind','n5a'),
    }
    return dict(auc=measures, kappa=kappa, threshold=threshold,
                calibration=calibration,
                families={key:summary(own[ix],opened[ix]) for key,ix in group.items()},
                cross={key:summary(own[union(keys)],opened[union(keys)]) for key,keys in cells.items()},
                checks={k:bool(v) for k,v in checks.items()}, passed=all(checks.values()),
                minimum_auc=min(x['auc'] for x in measures.values())),opened


def scores(x, spec):
    if 'w' in spec:
        return np.einsum('ed,oad->eoa', x, spec['w'].numpy(), optimize=True) - spec['b'].numpy()
    if 'center' in spec:
        c = spec['center'].numpy()
        out = (x @ c.T) / np.maximum(np.linalg.norm(x,axis=1)[:,None] * np.linalg.norm(c,axis=1),1e-12)
    else:
        out = np.linalg.norm(np.einsum('ed,ord->eor',x,spec['basis'].numpy(),optimize=True),axis=-1)
    return np.repeat(out[:,:,None],3,axis=2)


def choose(primary, gates, group):
    selected = {}
    for axis in AXES:
        passing = [name for name in (*LANGUAGE,*VISION) if
                   name in primary[axis] and primary[axis][name]['passed']]
        if passing:
            selected[axis] = max(passing,key=lambda name:primary[axis][name]['minimum_auc'])
    joint = None
    if len(selected) == 3:
        values = np.stack([gates[(a,selected[a])] for a in AXES], axis=1)
        joined = values.all(axis=1)
        subsets = dict(group)
        subsets['held'] = np.concatenate([group[k] for k in HELD])
        counts = {key:dict(n=len(ix),opened=int(joined[ix].sum()),rate=float(joined[ix].mean()),
                           axis_pattern=np.bincount(values[ix] @ np.array([4,2,1]),minlength=8).tolist())
                  for key,ix in subsets.items()}
        pos = {k:counts[k]['rate'] >= .93 for k in ('native','held','gamma','T1G')}
        conflict, = [k for k in counts if k.startswith('n3_eval/') and counts[k]['n'] == 16]
        neg = {k:counts[k]['opened'] <= 2 for k in ('hold_vis','n5b',conflict)}
        joint = dict(families=counts, checks=dict(pos,**neg), passed=all(pos.values()) and all(neg.values()))
        branch = 'P' if joint['passed'] else 'S'
    elif 'prop' not in selected:
        branch = 'R'
    elif 'case' not in selected and 'null' in selected:
        branch = 'Q'
    else:
        branch = 'NO_ADMISSION'
    return dict(branch=branch, selected=selected, joint=joint)


def main():
    cfg = read('layout.json')
    release = read('solve_release.json')
    frozen = read('solve_receipt.json')
    features = read('eval_features.json')
    assert release['digest'] == digest('solve_receipt.json') and release['commit']
    assert frozen['solution'] == digest('solve.pt') and features['digest'] == digest('eval.pt')
    assert features['roster'] == digest('eval.private.json') == frozen['data']['evaluation']
    solution = torch.load('solve.pt',map_location='cpu',weights_only=True)
    values = torch.load('eval.pt',map_location='cpu',weights_only=True)
    rows = read('eval.private.json')
    assert values['ids'] == [r['id'] for r in rows]
    group = families(rows)
    columns = {o:i for i,o in enumerate(solution['owners'])}
    owner_columns = np.array([columns[r['owner']] for r in rows])
    variants = defaultdict(lambda: {axis:{} for axis in AXES})
    gates = {}
    for name,packs in solution['features'].items():
        x = values['features'][name].numpy().astype('float64')
        for variant,spec in packs.items():
            matrix = scores(x,spec)
            assert np.isfinite(matrix).all()
            for axis in AXES if name in LANGUAGE else AXES[1:]:
                result,opened = axis_metrics(matrix,axis,rows,group,owner_columns)
                variants[variant][axis][name] = result
                if variant == 'main':
                    gates[(axis,name)] = opened
        print('ASSESSED',name,flush=True)
    prior = bound_solution(Path(cfg['s0'])/'solution.pt',cfg['manifest'])
    owners = solution['owners']
    legacy = ScopeRouter({o:prior[o]['K-U']['A'] for o in owners},{o:prior[o]['fits'] for o in owners})
    legacy_scores = legacy.scores(values['features']['KU']).numpy()
    matrix = np.repeat(legacy_scores[:,:,None],3,axis=2)
    assert legacy.owners == owners
    for axis in AXES:
        variants['old_KU'][axis]['KU'],_ = axis_metrics(matrix,axis,rows,group,owner_columns)
    decision = choose(variants['main'],gates,group)
    save('v0_result.json',dict(registration=read('registration.json'),solve=release,features=features,
         data=frozen['data'],trials=variants,decision=decision,events={k:len(v) for k,v in group.items()}))


if __name__ == '__main__':
    main()
