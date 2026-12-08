"""Paired safety updates inside the frozen MED-to-MDU continuation."""
from dataclasses import replace
import math
from pathlib import Path
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_answer_path import DECAY, RIDGE
from .analytic_budget_projection import SCALES, check_projection, project_direction
from .analytic_hard_budget import CAP, evaluate, make_batch
from .analytic_mdu_pilot import accuracy_rows, assess
from .analytic_protection_coverage import hold_metrics
from .analytic_sealed_transfer import paired
from .g0_t1g import digest, read, save
from .analytic_single_core import kl, seed_for, teacher
from .train_value import mounted


ARMS = ('scalar', 'projected')
STEPS = 160
N = 4
CORES = ('G1', 'G2', 'G3', 'G4')


def binding(out, job):
    archive = Path(job['outputs']) / 'med-mdu150-v1-20261105/run/MDU'
    catalog = Path(job['catalog'])
    source = read(archive / 'TRAIN_SOURCE_BOUND_PRIVATE.json')
    admit = read(archive / 'ROLE_ADMISSION.json')
    assert admit['status'] == 'SOURCE_49_INPUTS_CHECKED'
    entries = {row['task']['order']: row for row in source}
    assert set(entries) == set(admit['owners']) and len(entries) == 49
    tokens = {r['order']: r for r in read(archive / 'TOKEN_LOCK.private.json')['records']
              if r['status'] == 'TOKEN_BOUND'}
    initial = read(archive / 'STATE_BINDING.private.json')
    assert initial['status'] == 'STATE_BINDING_PASS'
    prior = read(Path(job['pilot']) / 'train.private.json')
    used = {r['bundle']['native']['image_sha256'] for r in prior}
    candidates = read(catalog / 'train.private.json')
    assert digest(catalog / 'train.private.json') == read(catalog / 'panel.json')['train']
    for lane in range(2):
        for index in read(catalog / 'r1' / str(lane) / 'mapping.json'):
            used.add(candidates[index]['bundle']['native']['image_sha256'])
    train, selected = [], []
    for i, item in enumerate(candidates):
        b = item['bundle']
        owner = b['owner']
        if owner not in entries or owner not in tokens or b['native']['image_sha256'] in used:
            continue
        rows = entries[owner]['source_rows']
        assert [r['audit_role'] for r in rows] == ['NATIVE', 'FIT', 'FIT', 'FIT', 'FIT']
        assert len(tokens[owner]['views']) == 5 and 1 <= len(b['train_ind']) <= 2
        expected = {(r['question'], r['answer'].strip(), r['image_sha256']) for r in [b['native'], *b['fit']]}
        actual = {(r['question'], r['reference'].strip(), r['image_sha256']) for r in rows}
        if actual != expected:
            continue
        train.append(dict(bundle=b, rows=rows, token_lock=tokens[owner],
                          task=entries[owner]['task'], initial=initial['initial_digests'][str(owner)]))
        selected.append(i)
        used.add(b['native']['image_sha256'])
        if len(train) == N:
            break
    assert len(train) == N, 'Too few unexposed, exactly bound source views'
    eval_path = catalog / 'eval.private.json'
    assert digest(eval_path) == read(catalog / 'panel.json')['eval']
    save(out / 'train.private.json', train)
    save(out / 'panel.json', dict(prereg=job['prereg'], train=digest(out / 'train.private.json'),
                                  selected=selected, evaluation=digest(eval_path)))
    print('PANEL_LOCKED', len(train), flush=True)


class Budget:
    def __init__(self, runtime, expert, hook, protected, base, rows, project, counters):
        self.runtime, self.hook, self.counters = runtime, hook, counters
        self.params = [getattr(expert, key) for key in CORES]
        self.scales = [float(p.norm()) for p in self.params]
        assert all(s > 0. for s in self.scales)
        self.sizes = [p.numel() for p in self.params]
        self.constraints = []
        groups = ([], [])
        for batch, logp, row in zip(protected, base, rows, strict=True):
            if project:
                logits, _ = teacher(runtime, batch, hook)
                groups[logp is not None].append(self.sketch(logits, seed_for(row)))
            else:
                with torch.no_grad():
                    logits, _ = teacher(runtime, batch, hook)
            target = logits.detach().double().log_softmax(-1) if logp is None else logp
            center = float(kl(logits.detach().double(), target))
            self.constraints.append((batch, target, center))
        if project:
            self.fisher = torch.cat([torch.cat(g) / math.sqrt(len(g)) for g in groups])
            self.damping = max(1e-5, RIDGE * float(self.fisher.square().sum()))

    def gradient(self, value, retain=False):
        self.counters['budget_backwards'] += 1
        derivatives = torch.autograd.grad(value, self.params, retain_graph=retain)
        result = torch.cat([d.detach().reshape(-1).cpu().double() * s
                            for d, s in zip(derivatives, self.scales, strict=True)])
        assert torch.isfinite(result).all()
        return result

    def sketch(self, logits, seed):
        root = logits.detach().softmax(-1).sqrt()
        rng = torch.Generator(device=logits.device).manual_seed(seed)
        count = 8
        rows = []
        for i in range(count):
            sign = torch.randint(0, 2, root.shape, device=logits.device, generator=rng).float().mul_(2).sub_(1)
            weighted = root * sign
            tangent = (weighted - root.square() * weighted.sum(-1, keepdim=True)) / math.sqrt(count * len(root))
            rows.append(self.gradient((tangent * logits).sum(), i + 1 < count))
        return torch.stack(rows)

    def value(self, constraint):
        batch, target, center = constraint
        return kl(teacher(self.runtime, batch, self.hook)[0].double(), target) - center

    @torch.no_grad()
    def check(self):
        largest = -math.inf
        for constraint in self.constraints:
            change = float(self.value(constraint))
            if not math.isfinite(change):
                raise ValueError('Nonfinite locality KL')
            if change > CAP + 1e-9:
                return None
            largest = max(largest, change)
        return largest

    @torch.no_grad()
    def place(self, previous, direction, alpha):
        for p, old, s, piece in zip(self.params, previous, self.scales, direction.split(self.sizes), strict=True):
            p.copy_(old + (alpha * s * piece.reshape_as(p)).to(p))

    def step(self, optimizer, project):
        previous = [p.detach().clone() for p in self.params]
        optimizer.step()
        result = self.check()
        if result is not None:
            return dict(alpha=1., trigger=False, changed=False, max_kl=result)
        direction = torch.cat([(p.detach().double() - old.double()).reshape(-1).cpu() / s
                               for p, old, s in zip(self.params, previous, self.scales, strict=True)])
        changed = False
        if project:
            self.place(previous, direction, 0.)
            gradients, slack = [], []
            for constraint in self.constraints:
                value = self.value(constraint)
                slack.append(.9 * max(0., CAP - float(value.detach())))
                gradients.append(self.gradient(value))
            corrected, _, _ = project_direction(direction, torch.stack(gradients),
                                                 torch.tensor(slack, dtype=direction.dtype),
                                                 math.sqrt(DECAY) * self.fisher, self.damping)
            changed = float((corrected - direction).norm()) > 1e-8 * max(float(direction.norm()), 1e-12)
            direction = corrected
        for alpha in (SCALES if changed else SCALES[1:]):
            self.place(previous, direction, alpha)
            result = self.check()
            if result is not None:
                return dict(alpha=alpha, trigger=True, changed=changed, max_kl=result)
        self.place(previous, direction, 0.)
        return dict(alpha=None, trigger=True, changed=changed, max_kl=None)


def fit_case(runtime, item, out, index, med, *, compact_fit=None, replay_all=False):
    # Historical overlays supply the exact span objective and optimizer.
    from experiments.med_mdu150_v1.matched_train import train_step
    from structures import optimizer_for

    bundle = item['bundle']
    owner = bundle['owner']
    seed = item['task']['seed']
    assert item['task']['edit_id'] == runtime.by_order[owner]['edit_id'] and seed == runtime.by_order[owner]['seed']
    assert runtime.state_digest(med) == item['initial']
    token_lock = item['token_lock']
    n = token_lock['answer_tokens']
    assert n >= 1 and [tuple(p) for p in token_lock['spans']] == ([(0, n)] if n == 1 else [(0, n//2), (n//2, n)])
    bound = {r['question']: r for r in [bundle['native'], *bundle['fit']]}
    positive = [bound[r['question']] for r in item['rows']]
    with torch.no_grad(), runtime.tokenize_images():
        batches = [runtime.runtime.build_edit_batch(runtime.record(r)) for r in positive]
    assert [b.image_sha256 for b in batches] == [r['image_sha256'] for r in positive]
    batches = [replace(b, inputs_embeds=b.inputs_embeds.float()) for b in batches]
    negative = bundle['train_ind']
    protected = [b.forward_kwargs() for b in batches] + [make_batch(runtime, r, 'base') for r in negative]
    with torch.no_grad():
        base = [None]*len(batches) + [teacher(runtime, b)[0].double().log_softmax(-1)
                                       for b in protected[len(batches):]]
    arms = (*ARMS, 'replay') if index == 0 or replay_all else ARMS
    for arm in arms:
        runtime.seed(seed)
        expert = runtime.expert(owner, med)
        expert.requires_grad_(True)
        optimizer = optimizer_for(expert, runtime.model)
        counters = dict(backwards=0, budget_backwards=0)
        before = runtime.forwards
        started = time.monotonic()
        trace = []
        with mounted(runtime, expert) as hook:
            def objective(step):
                runtime.budget()
                record = train_step(runtime.runtime, hook, expert, batches, item['rows'],
                                    token_lock, 'MDU', step, counters)
                runtime.forwards += 4
                return record

            extra = {}
            if compact_fit is not None and arm != 'replay':
                trace, terminal_kl, extra = compact_fit(
                    runtime, expert, hook, protected, base, positive+negative, arm, counters,
                    optimizer, objective, index)
            else:
                guard = Budget(runtime, expert, hook, protected, base, positive+negative,
                               arm == 'projected', counters) if arm != 'replay' else None
                for step in range(1, STEPS+1):
                    record = objective(step)
                    if guard is None:
                        optimizer.step()
                    else:
                        record.update(guard.step(optimizer, arm == 'projected'))
                    trace.append(record)
                    if step == 1 or step % 10 == 0:
                        print('FIT_PROGRESS', index+1, arm, step, flush=True)
                terminal_kl = guard.check() if guard is not None else None
                assert guard is None or terminal_kl is not None
        final = {k: v.detach().cpu().clone() for k, v in expert.state_dict().items()}
        with (out / f's{index}.{arm}.pt').open('xb') as stream:
            torch.save(final, stream)
        save(out / f'fit{index}.{arm}.json', dict(trace=trace, **counters, **extra, terminal_kl=terminal_kl,
                forwards=runtime.forwards-before, seconds=time.monotonic()-started,
                state=digest(out / f's{index}.{arm}.pt')))
        print('ARM_LOCKED', index+1, arm, flush=True)


def fit(out, job, lane, train):
    check_projection()
    runtime = runtime_for(out, job, 250000, 1)
    for i in range(lane, N, 2):
        b = train[i]['bundle']
        fit_case(runtime, train[i], out, i, runtime.checkpoint('MED', b['owner']))
    save(out / f'fit_lane{lane}.json', dict(peak_bytes=torch.cuda.max_memory_reserved(),
                                           forwards=runtime.forwards, generations=runtime.generations))


def lock(out, job, panel):
    arms = {str(i): {a:read(out/f'fit{i}.{a}.json')['state'] for a in
             ((*ARMS, 'replay') if i == 0 else ARMS)} for i in range(N)}
    save(out / 'weights.lock.json', dict(prereg=job['prereg'], panel=digest(out/'panel.json'), states=arms))
    print('WEIGHTS_LOCKED', N, flush=True)


def test(out, job, panel, lane, train, *, count=N):
    receipt = read(out/'weights.lock.json')
    assert receipt['prereg'] == job['prereg'] and receipt['panel'] == digest(out/'panel.json')
    eval_path = Path(job['catalog'])/'eval.private.json'
    assert digest(eval_path) == panel['evaluation']
    evaluation = read(eval_path)
    runtime = runtime_for(out, job, 15000, 500)
    for i in range(lane, count, 2):
        data = evaluation[panel['selected'][i]]
        bundle = dict(train[i]['bundle'], hold_ind=data['hold'])
        owner = bundle['owner']
        med, mdu = (runtime.checkpoint(a, owner) for a in ('MED', 'MDU'))
        states = dict(med=med, mdu=mdu)
        for a, sig in receipt['states'][str(i)].items():
            path = out / f's{i}.{a}.pt'
            assert sig == digest(path)
            states[a] = torch.load(path, map_location='cpu', weights_only=True)
        replay = states.pop('replay', None)
        reproduction = None
        if replay is not None:
            expected = torch.cat([mdu[k].double().flatten() for k in CORES])
            result = torch.cat([replay[k].double().flatten() for k in CORES])
            initial = torch.cat([med[k].double().flatten() for k in CORES])
            error = float((result-expected).norm()/(expected-initial).norm())
            reproduction = dict(weight_equal=torch.equal(result, expected), relative_update_error=error,
                                tolerance=.01, within_tolerance=error<=.01)
        rows, private = accuracy_rows(runtime, owner, {a:runtime.expert(owner, v) for a,v in states.items()},
                                      data['held']+data['official'])
        observed = evaluate(runtime,bundle,None,states,include_held=False)
        metrics = assess(observed, rows)
        hold = [r for r in observed if r['role']=='hold_ind']
        for a in ('mdu', *ARMS):
            m = metrics[a]
            med_locality = hold_metrics(hold, a)
            m['held_vs_med'] = med_locality
            m['locality_vs_med'] = (med_locality['passes'] and m['original_behavior_kept']
                                    and m['held_reference_kept'])
            delta = m['positive']['all']['delta_mdu']
            m['joint_vs_med'] = bool(m['locality_vs_med'] and delta['repairs'] and not delta['losses'])
        save(out/f'answers{i}.private.json',private)
        save(out/f'case{i}.json', dict(case=i+1, dataset=bundle['native']['dataset'], events=rows,
             metrics=metrics, projected_vs_scalar=paired(rows,'scalar','projected'), reproduction=reproduction))
        print('CASE_COMPLETE', i+1, len(rows), flush=True)


def main(mode, out, lane):
    job = read(out/'job.json')
    if mode == 'bind':
        binding(out,job)
        return
    panel = read(out/'panel.json')
    assert panel['prereg'] == job['prereg'] and digest(out/'train.private.json') == panel['train']
    if mode == 'lock':
        lock(out,job,panel)
    elif mode == 'fit':
        fit(out,job,lane,read(out/'train.private.json'))
    elif mode == 'test':
        test(out,job,panel,lane,read(out/'train.private.json'))
    else:
        assert mode == 'collect'
        save(out/'result.json',dict(prereg=job['prereg'], gpus=job['gpus'],
             cases=[read(out/f'case{i}.json') for i in range(N)],
             fits=[{a:read(out/f'fit{i}.{a}.json') for a in ARMS} for i in range(N)],
             lanes=[read(out/f'fit_lane{i}.json') for i in range(2)]))
