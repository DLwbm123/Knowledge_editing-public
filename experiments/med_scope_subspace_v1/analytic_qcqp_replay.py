"""Replay one locked first attempt and measure the training protection geometry."""

import time
from pathlib import Path

import torch
from torch import nn
from torch.func import functional_call, jvp

from .analytic_mdu_qcqp5 import BLOCK, CAP, CORES, prepare, runtime_for, train_one
from .analytic_single_core import kl, teacher
from .g0_t1g import digest, read, save

INDEX = 2
GRID = (0., 1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1.)
STEPS = (1/64, 1/32)


class TeacherLogits(nn.Module):
    def __init__(self, expert, guard, batch):
        super().__init__()
        self.expert = expert
        self.guard = guard
        self.batch = batch

    def forward(self):
        return teacher(self.guard.runtime, self.batch, self.guard.hook)[0]


def directional_fisher(prob, slope):
    centered = slope - (prob * slope).sum(-1, keepdim=True)
    return float((prob * centered.square()).sum(-1).mean())


@torch.no_grad()
def measure(guard, expert, end, direction):
    zero = guard.initial
    delta = [b.double() - a.double() for a, b in zip(zero, end, strict=True)]

    def place(t):
        for p, a, d in zip(guard.params, zero, delta, strict=True):
            p.copy_(a.double() + t * d)

    grid = []
    derivatives = []
    for query, (batch, reference, center) in enumerate(guard.constraints):
        place(0.)
        initial_logits = teacher(guard.runtime, batch, guard.hook)[0].double()
        med_logp = initial_logits.log_softmax(-1)
        med_prob = med_logp.exp()
        first = float(guard.linear[query] @ direction)
        sketch = float((guard.sketches[query] @ direction).square().sum())
        at, fisher = {}, {}
        for t in (*GRID, *(-h for h in STEPS)):
            place(t)
            logits = initial_logits if t == 0 else teacher(guard.runtime, batch, guard.hook)[0].double()
            at[t] = (logits, float(kl(logits, reference)) - center)
        place(0.)
        teacher_model = TeacherLogits(expert, guard, batch)
        fields = tuple('expert.' + key for key in CORES)

        def logits_at(*values):
            return functional_call(teacher_model, dict(zip(fields, values, strict=True)), ())

        try:
            output, tangent = jvp(logits_at, tuple(zero), tuple(d.float() for d in delta))
        except (NotImplementedError, RuntimeError) as exc:
            if 'forward' not in str(exc).lower() and 'jvp' not in str(exc).lower():
                raise
        else:
            torch.testing.assert_close(output.double(), initial_logits, rtol=1e-5, atol=1e-5)
            fisher['jvp'] = directional_fisher(med_prob, tangent.double())

        second = []
        for h in STEPS:
            plus, k_plus = at[h]
            minus, k_minus = at[-h]
            slope = (plus - minus) / (2 * h)
            second.append(dict(h=h, fisher=directional_fisher(med_prob, slope),
                               kl_slope=(k_plus - k_minus) / (2 * h),
                               kl_second=(k_plus + k_minus - 2 * at[0.][1]) / h**2))
        derivatives.append(dict(sketch=sketch, kl_slope=first, **fisher, finite_differences=second))
        values = []
        for t in GRID:
            place(t)
            position = guard.point()
            logits, actual = at[t]
            values.append(dict(t=t, proxy=float(guard.prediction(position)[query]),
                               linear=float(guard.linear[query] @ position), actual=actual,
                               med_anchored=float(kl(logits, med_logp))))
        grid.append(values)
        print('QUERY_DONE', query + 1, flush=True)
    return dict(grid=grid, derivatives=derivatives)


def replay(out, arm):
    opened = time.monotonic()
    assert arm in ('N', 'D') and BLOCK == 40 and CAP == .001
    job = read(out/'job.json')
    previous = Path(job['previous'])
    panel = read(previous/'panel.json')
    assert panel['prereg'] == job['parent_prereg']
    train_path = previous/'train.private.json'
    assert digest(train_path) == panel['train']
    item = read(train_path)[INDEX]
    assert len(item['bundle']['train_ind']) == 2 and item['hard']['role'] == 'train_eq'
    expected = read(previous/f'fit{INDEX}.{arm}.json')['attempts'][0]
    runtime = runtime_for(out, job, 1000, 0)
    setup = prepare(runtime, item)
    diagnostic = {}

    def capture(guard, attempt):
        assert (attempt['start'], attempt['stop'], attempt['fraction']) == (1, 40, .9)
        assert len(attempt['notes']) == len(expected['notes']) == BLOCK
        assert attempt['passed'] == expected['passed']
        direction = guard.point()
        end = [p.detach().clone() for p in guard.params]
        predicted = guard.prediction(direction)
        observed = torch.tensor(attempt['measured'], dtype=torch.float64)
        recorded = torch.tensor(expected['measured'], dtype=torch.float64)
        recorded_proxy = recorded - torch.tensor(expected['proxy_error'], dtype=torch.float64)
        diagnostic.update(observed=observed.tolist(), predicted=predicted.tolist(),
                          actual_replay_error=float((observed-recorded).abs().max()),
                          proxy_replay_error=float((predicted-recorded_proxy).abs().max()),
                          cumulative_path=sum(s['norm'] for s in attempt['notes']),
                          displacement=float(direction.norm()), passed=attempt['passed'])
        with (out/f'{arm}.private.pt').open('xb') as file:
            torch.save(dict(endpoint=dict(zip(CORES, (w.cpu() for w in end), strict=True)),
                            input_direction=direction, normalization=guard.scales), file)
        print('ENDPOINT_SAVED', flush=True)
        if max(diagnostic['actual_replay_error'], diagnostic['proxy_replay_error']) > 1e-6:
            diagnostic['status'] = 'REPLAY_MISMATCH'
            return
        try:
            diagnostic.update(measure(guard, guard.hook.expert, end, direction))
        finally:
            with torch.no_grad():
                for parameter, weight in zip(guard.params, end, strict=True):
                    parameter.copy_(weight)
        for q, points in enumerate(diagnostic['grid']):
            assert abs(points[-1]['actual'] - observed[q]) <= 1e-6
            assert abs(points[-1]['proxy'] - predicted[q]) <= 1e-10
        diagnostic['status'] = 'COMPLETE'

    result = train_one(runtime, item, setup, out, INDEX, arm, limit=BLOCK, first_attempt=capture)
    assert len(result['attempts']) == 1 and runtime.generations == 0
    diagnostic.update(arm=arm, seconds=time.monotonic()-opened, terminal=result['terminal_kl'],
                      forwards=runtime.forwards, peak_reserved_bytes=torch.cuda.max_memory_reserved())
    save(out/f'{arm}.json', diagnostic)
    print('REPLAY_DONE', diagnostic['status'], flush=True)
