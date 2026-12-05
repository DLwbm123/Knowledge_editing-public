"""Compare isolated read-in cores and joint hard-view branch correction."""
import math
from pathlib import Path
import sys

import torch

from .analytic_hard_budget import MAX_NORM, SCALES, evaluate, generate, make_batch, setup
from .analytic_prefix_path import LocalCorrection, best_competitor, length_match, margins, trace_arm
from .analytic_single_core import check_solver, deriv, solve, teacher
from .g0_prepare import norm
from .g0_t1g import digest, read, save
from .train_value import mounted


def fit_pair(learner, rows):
    """Equal weight for each view, with fourfold weight at each first failed token."""
    assert len(rows) == 2 and learner.core_name == 'G4'
    with torch.no_grad():
        learner.core.copy_(learner.start)
    batches = [make_batch(learner.runtime, row) for row in rows]
    initial, first_gradients, jacobians, targets, bad_positions = [], [], [], [], []
    for batch in batches:
        with mounted(learner.runtime, learner.expert) as hook:
            y, t = teacher(learner.runtime, batch, hook)
            y, t = y[:8], t[:8]
            competitors = best_competitor(y, t)
            gaps = (y.gather(1, t[:, None]) - y.gather(1, competitors[:, None])).flatten()
            bad = (gaps.detach() <= 0).nonzero().flatten().tolist()[:3]
            assert bad, 'Expected a negative canonical-answer margin in each hard view'
            gradient = torch.stack([deriv(gaps[j], learner.core, retain=k+1 < len(bad))
                                    for k, j in enumerate(bad)])
        first_gradients.append(gradient[0])
        weight = torch.ones(len(bad), dtype=torch.float64)
        weight[0] = 2.
        weight /= math.sqrt(2)
        jacobians.append(gradient * weight[:, None])
        targets.append((0.1 - gaps.detach().cpu().double()[bad]) * weight)
        initial.append((y.detach(), t))
        bad_positions.append(bad)

    def score(logits):
        records = []
        for y, (_, t), bad in zip(logits, initial, bad_positions, strict=True):
            gap = margins(y, t).tolist()
            records.append(dict(prefix=length_match(t.tolist(), y.argmax(1).tolist()),
                                head_gaps=gap, first_gap=gap[bad[0]]))
        return records

    def order(record):
        views = record['views']
        return (min(v['prefix'] for v in views), sum(v['prefix'] for v in views),
                min(v['first_gap'] for v in views),
                sum(sum(v['head_gaps']) / len(v['head_gaps']) for v in views))

    zero = learner.check(learner.start)
    assert zero is not None
    baseline = score([y for y, _ in initial])
    choices = [(dict(zero, views=baseline, direction='no_update', fraction=0.), learner.start)]
    j = torch.cat(jacobians)
    first, _ = solve(learner.penalty, torch.stack(first_gradients).mean(0), learner.ridge)
    joint, _ = solve(torch.cat((learner.penalty, j)), j.T @ torch.cat(targets), learner.ridge)
    tried = 0
    for name, direction in [('first', first), ('joint', joint)]:
        step = direction.reshape_as(learner.core).to(learner.core)
        ratio = learner.radius / max(float(step.norm()), 1e-12)
        step *= ratio if name == 'first' else min(ratio, 1.)
        for fraction in SCALES[:-1]:
            tried += 1
            candidate = learner.start + fraction * step
            budget = learner.check(candidate)
            if budget is None:
                continue
            with torch.no_grad(), mounted(learner.runtime, learner.expert) as hook:
                measured = [teacher(learner.runtime, b, hook)[0][:8] for b in batches]
            choices.append((dict(budget, views=score(measured), direction=name, fraction=fraction),
                            candidate))
    result, best = max(choices, key=lambda entry: order(entry[0]))
    assert order(result) >= order(choices[0][0]) and learner.check(best) is not None
    weights = {k: v.detach().cpu().clone() for k, v in learner.expert.state_dict().items()}
    assert all(torch.equal(v, learner.initial[k]) for k, v in weights.items() if k != 'G4')
    return weights, dict(initial=baseline, best=result, bad_positions=bad_positions,
                         tried=tried, accepted=len(choices)-1)


@torch.no_grad()
def relative_input(runtime, owner, med, arms):
    b, a = runtime.expert(owner, med).factors()
    changes = {}
    for name, state in arms.items():
        other_b, other_a = runtime.expert(owner, state).factors()
        assert torch.equal(other_b, b)
        changes[name] = float((other_a - a).norm() / a.norm())
    return changes


def worker(output, job, lane):
    previous = Path(job['previous'])
    assert digest(previous/'fit_lock.json') == job['previous_fit_lock']
    lock = read(previous/'fit_lock.json')
    owner_index = lock['indices'][lane]
    bundle = read(previous/'roster.private.json')[owner_index]
    approved = lock['screens'][str(owner_index)]
    assert digest(previous/approved['file']) == approved['digest']
    selection = read(previous/approved['file'])
    runtime = setup(job, output, lane)
    check_solver()
    owner = bundle['owner']
    official = bundle['held']
    med = runtime.checkpoint('MED', owner)
    arms, fits, views = {'med': med}, {}, []
    if lane == 0:
        views = [selection['train']]
        for core in ('G4', 'G3'):
            learner = LocalCorrection(runtime, bundle, med, core)
            arms[f'{core}_direct'], fits[f'{core}_direct'] = learner.fit(official)
            arms[f'{core}_transfer'], fits[f'{core}_transfer'] = learner.fit(views[0])
            del learner
            print('FIT_COMPLETE', core, flush=True)
    else:
        trials_path = previous/f'semantic_trials{owner_index}.json'
        assert digest(trials_path) == job['semantic_receipt']
        trials = read(trials_path)
        chosen = [next(t for t in trials if t['train']['id'] == selection['train']['id']), trials[6]]
        views = [t['train'] for t in chosen]
        forbidden = {norm(r['question']) for r in (official, bundle['native'], *bundle['fit'],
                                                    *bundle['train_ind'], *bundle['hold_ind'])}
        assert len({norm(r['question']) for r in views}) == 2
        assert all(norm(r['question']) not in forbidden and norm(r['answer']) == norm(official['answer'])
                   for r in views)
        expert = runtime.expert(owner, med)
        for r, prior in zip(views, chosen, strict=True):
            decoded = generate(runtime, r, expert)
            assert not decoded['cap'] and decoded == prior['train_med']
            assert norm(decoded['text']) != norm(r['answer'])
        del expert
        learner = LocalCorrection(runtime, bundle, med)
        for index, row in enumerate(views, 1):
            name = f'G4_single{index}'
            arms[name], fits[name] = learner.fit(row)
        arms['G4_joint'], fits['G4_joint'] = fit_pair(learner, views)
        del learner
        print('FIT_COMPLETE', 'pair', flush=True)

    print('FITS_LOCKED', lane, flush=True)
    official_batch = make_batch(runtime, official)
    traces, training = {}, {}
    for name, state in arms.items():
        expert = runtime.expert(owner, state)
        traces[name], _ = trace_arm(runtime, official, official_batch, expert)
        training[name] = []
        for row in views:
            decoded = generate(runtime, row, expert)
            training[name].append(not decoded['cap'] and norm(decoded['text']) == norm(row['answer']))
    prior = read(Path(job['prefix_run'])/f'e{lane}.json')
    replay_name = 'G4_direct' if lane == 0 else 'G4_single1'
    prior_name = 'prefix_oracle' if lane == 0 else 'prefix_train'
    assert abs(traces[replay_name]['average_score'] - prior['new'][prior_name]['average_score']) < 1e-5
    assert traces[replay_name]['exact'] == prior['new'][prior_name]['exact']
    preservation = evaluate(runtime, bundle, selection, arms)
    changes = relative_input(runtime, owner, med, arms)
    assert set(changes) == set(arms)
    assert changes['med'] == 0.
    save(output/f'e{lane}.json', dict(official=traces, fit=fits, training_exact=training,
         preservation=preservation, relative_A=changes, forwards=runtime.forwards,
         generations=runtime.generations, peak=torch.cuda.max_memory_reserved()))
    print('COMPLETE', lane, flush=True)


if __name__ == '__main__':
    mode, path, *args = sys.argv[1:]
    output = Path(path)
    job = read(output/'job.json')
    if mode == 'worker':
        worker(output, job, int(args[0]))
    else:
        assert mode == 'aggregate'
        save(output/'result.json', dict(prereg=job['prereg'], cases=[read(output/f'e{i}.json') for i in range(2)]))
