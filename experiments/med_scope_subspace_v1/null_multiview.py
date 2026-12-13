"""Stepwise multi-view protection. No evaluation output is loaded during fitting."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

from .analytic_mdu_qcqp5 import Solvers, prepare, runtime_for, window_fit
from .analytic_qcqp_scale import file_for, fixed_task
from .directional_views_data import training_set, sources, norm
from .directional_views_prefix import frozen_prefix, parity
from .directional_views_run import metric_digest
from .g0_t1g import read, save, digest
from .qcqp_protocol import chosen_views, fp32_candidate
from .runtime import FrozenRuntime
from .scope_transfer import once
from .train_value import mounted

PREVIOUS = 'dc65fc436a8e1fac4986fc8c3191a111b4c47177'
PROMPTS = 'c011f1493d6b2d1480d4f97ccc1cde3343803a376b3a87ea903002e3e0988d08'
NEW = ('NV', 'BV', 'NV2', 'BV2')
OLD = ('N0', 'N2')
REPLAY = 'replay'
TARGETS = [(1, REPLAY)] + [(i, a) for i in range(5) for a in NEW]


def size(arm):
    if arm in (REPLAY, 'N0'):
        return 7
    if arm == 'N2':
        return 9
    assert arm in NEW
    return 13 if arm.endswith('2') else 11


def caps(arm):
    return [.001] * 5 + [.0005] * (size(arm) - 5)


def bind(root):
    job = read(root/'job.json')
    prior = Path(job['previous'])
    assert read(prior/'exit.json')['code'] == 0
    inputs = read(prior/'input.lock.json')
    assert inputs['prereg'] == PREVIOUS
    old_views, archive = sources(prior)
    out = archive/'1'
    old = read(file_for(out, 'train'))
    assert inputs['source'] == digest(out/'panel.json')
    assert inputs['views'] == digest(old_views/'items.lock.json')
    assert read(old_views/'items.lock.json')['items'] == digest(old_views/'items.private.json')
    archive_views = read(old_views/'items.private.json')
    assert read(out/'weights.lock.json')['panel'] == digest(out/'panel.json')
    expected = read(out/'weights.lock.json')['states']
    items = training_set(prior)
    new = read(root/'phrasing.private.json')
    assert FrozenRuntime.digest(new) == PROMPTS
    assert len(old) == len(items) == len(new) == 5
    images, links, panel = set(), [], []
    for i, (s, origin, add) in enumerate(zip(items, old, new, strict=True)):
        assert all(v == origin[k] for k, v in s.items() if k != 'extra')
        b = s['bundle']
        sha = b['native']['image_sha256']
        assert sha not in images and 'hold_ind' not in b and 'held' not in b
        images.add(sha)
        assert len(s['extra']) == 4 and len(origin['extra']) == len(b['train_ind']) == 2
        negatives = b['train_ind'] + s['extra'] + origin['extra']
        assert all(x['base_tokens'] and x['role'] == 'train_ind' and
                   x['relation'] == 'independent' for x in negatives)
        rows = [b['native'], *b['fit'], s['hard'], *negatives]
        assert all(q['owner'] == b['owner'] and q['image_sha256'] == sha for q in rows)
        texts = {norm(q['question']) for q in rows}
        assert len(texts) == 14 and len(add['positive']) == 2 and len(add['negative']) == 4
        case = archive_views[f'1-{i}']
        texts.update(norm(q[-1]) for q in case['queries'])
        texts.update(norm(q) for forms in case['train'] for q in forms)
        proposed = {norm(q) for q in add['positive'] + add['negative']}
        assert len(proposed) == 6 and '' not in proposed and proposed.isdisjoint(texts)
        states, metrics = {}, set()
        for key in OLD:
            f = read(out/f'fit{i}.{key}.json')
            assert f['state'] == expected[i][key] == digest(out/f's{i}.{key}.pt')
            assert f['train_caps'] == caps(key) and len(f['trace']) == 160
            metrics.add(f['fixed_metric'])
            states[key] = f['state']
        metric, = metrics
        links.append(dict(states=states, metric=metric))
        panel.append(dict(s, bundle=dict(b, train_ind=negatives)))
    once(root/'panel.private.json', panel)
    once(root/'inputs.lock.json', dict(panel=digest(root/'panel.private.json'),
          prior=digest(prior/'train.lock.json'), roster=digest(out/'weights.lock.json'),
          prereg=job['prereg'], prompts=PROMPTS, links=links))
    return panel, out, links


class Inspected(Solvers):
    """Observe B and N at exactly the same first trigger, then restore the chosen step."""

    def candidates(self, z, d, slack, arms):
        both = super().candidates(z, d, slack, ('N',))
        b, n = both['B'][0], both['N'][0]
        delta = float(np.max(np.abs(self.geo.costs(z, n) - self.geo.costs(z, b))))
        assert delta <= 1e-10
        self.diagnostic = dict(alpha=both['B'][3]['alpha'], proxy_gap=delta,
                               rank=self.geo.constraint_basis.shape[1],
                               restored_norm=float(np.linalg.norm(n - b)),
                               proposal_norm=float(np.linalg.norm(d)))
        if self.audit is None:
            self.first = {key: both[key][0] for key in ('B', 'N')}
        return both

    @torch.no_grad()
    def inspect(self, old):
        keep = [p.detach().clone() for p in self.params]
        result = {}
        def place(values):
            for p, v in zip(self.params, values, strict=True):
                p.copy_(v)
        try:
            with torch.random.fork_rng(devices=[0]):
                for label in ('start','B','N'):
                    tensors = old if label == 'start' else fp32_candidate(
                        old, self.scales, self.first[label])[0]
                    place(tensors)
                    measured = self.exact().tolist()
                    loss = fixed_task(self.runtime, self.hook, self.setup)['mean']
                    result[label] = dict(loss=loss, kl=measured)
        finally:
            place(keep)
        assert all(torch.equal(p, v) for p, v in zip(self.params, keep, strict=True))
        return result

    def step(self, optimizer, offset, ceiling, arm, shadow):
        assert arm in ('N', 'B') and not shadow
        initial = [int(optimizer.state[p]['step']) if optimizer.state.get(p) else 0
                   for p in self.params]
        old = [p.detach().clone() for p in self.params] if self.audit is None else None
        self.diagnostic = None
        stat, _ = super().step(optimizer, offset, ceiling, arm, False)
        assert [int(optimizer.state[p]['step']) for p in self.params] == [j+1 for j in initial]
        self.calls += 1
        if self.calls == 1:
            changed = any(not torch.equal(p,v) for p,v in zip(self.params,old,strict=True))
            assert stat['applied']==changed
            if not changed:
                # The optimizer step counter was checked above. Rejection may restore all FP32 values.
                assert getattr(self,'keep_zero',False) and stat['norm']==0.
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.params)
                print('FIRST_NO_WRITE',stat.get('status','raw'),stat['trigger'],
                      (self.diagnostic or {}).get('proposal_norm'),flush=True)
            self.first_step = sha256(self.point().numpy().tobytes()).hexdigest()
            print('FIRST_UPDATE', float(self.point().norm()), flush=True)
        assert stat['trigger'] == (self.diagnostic is not None)
        if self.diagnostic is not None:
            stat['paired'] = self.diagnostic
            if self.audit is None:
                self.audit = dict(call=self.calls, **self.diagnostic, **self.inspect(old))
                self.first = None
        return stat, None


def setup_for(setup, arm):
    n = size(arm)
    return (*setup[:3], *(v[:n] for v in setup[3:]))


def fit_arm(rt, root, i, arm, item, full, links, *, keep_zero=False):
    from experiments.med_mdu150_v1.matched_train import train_step
    from structures import optimizer_for

    writer = 'B' if arm.startswith('B') else 'N'
    start = time.monotonic()
    start_forwards = rt.forwards
    owner = item['bundle']['owner']
    task = item['task']
    assert (task['edit_id'],task['seed']) == (rt.by_order[owner]['edit_id'],rt.by_order[owner]['seed'])
    med = rt.checkpoint('MED', owner)
    assert rt.state_digest(med) == item['initial']
    rt.seed(task['seed'])
    expert = rt.expert(owner, med).requires_grad_(True)
    assert sum(p.numel() for p in expert.parameters()) == 7168
    optimizer = optimizer_for(expert, rt.model)
    counters = dict(backwards=0, budget_backwards=0)
    setup = setup_for(full, arm)
    batches, rows, lock, protected, base, items = setup
    assert len(protected) == len(base) == len(items) == size(arm)
    with mounted(rt, expert) as hook:
        def objective(step):
            rt.budget()
            pair = chosen_views(writer, step)
            note = train_step(rt.runtime,hook,expert,batches,rows,lock,'MDU',step,counters,
                              chosen=pair)
            rt.forwards += 4
            return dict(note, view=pair[1])
        before = fixed_task(rt, hook, setup)
        guard = Inspected(rt,expert,hook,protected,base,items,counters,7)
        guard.keep_zero = keep_zero
        guard.setup, guard.audit, guard.calls = setup, None, 0
        metric = metric_digest(guard.initial_metric)
        assert metric == links['metric']
        trial = window_fit(rt,expert,optimizer,guard,objective,writer,160,block=10,
                           refresh_rows=items,train_caps=caps(arm))
        assert metric_digest(guard.geo) == metric
        after = fixed_task(rt, hook, setup)
        assert guard.calls*2 == counters['backwards']
        assert guard.calls == sum(len(a['notes']) for a in trial['attempts'])
        trial.update(baseline=before, terminal_task=after, first_step=guard.first_step,
                     first_trigger=guard.audit, fixed_metric=metric)
    state = {k:v.detach().cpu().clone() for k,v in expert.state_dict().items()}
    path = root/f's{i}.{arm}.pt'
    if path.exists():
        raise FileExistsError(path.name)
    temp = path.with_suffix('.pending')
    with temp.open('xb') as stream:
        torch.save(state, stream)
    assert rt.state_digest(torch.load(temp, map_location='cpu',weights_only=True)) == rt.state_digest(state)
    temp.rename(path)
    trial.update(**counters, state=digest(path), seconds=time.monotonic()-start,
                 forwards=rt.forwards-start_forwards, initial=item['initial'])
    save(root/f'fit{i}.{arm}.json', trial)
    print('SAVED', i+1, arm, len(trial['attempts']), round(trial['seconds'],1), flush=True)

def check_file(root, i, arm, item, reference, *, keep_zero=False):
    t = read(root/f'fit{i}.{arm}.json')
    assert t['fixed_metric'] == reference['metric'] and t['initial'] == item['initial']
    assert t['state'] == digest(root/f's{i}.{arm}.pt')
    assert t['train_caps'] == caps(arm) and len(t['trace']) == 160
    assert [v['step'] for v in t['trace']] == list(range(1,161))
    assert all(y <= cap+1e-9 for y,cap in zip(t['terminal_kl'],caps(arm),strict=True))
    for a in t['attempts']:
        if a['passed']:
            assert len(a['notes']) == 10
            assert all(y <= cap+1e-9 for y,cap in zip(a['measured'],caps(arm),strict=True))
    if not any(a['applied'] for a in t['trace']):
        if keep_zero:
            assert all(a.get('skipped') or a['norm']==0. for a in t['trace'])
        else:
            assert all(a.get('skipped') for a in t['trace'])
    return t


def compare_replay(root, out, replay):
    ref = read(out/'fit1.N0.json')
    def decisions(t):
        return [(a['start'],a['fraction'],a['passed']) for a in t['attempts']]
    assert decisions(ref) == decisions(replay), 'Replay decisions differ'
    hist, current = [torch.load(p,map_location='cpu',weights_only=True)
                     for p in (out/'s1.N0.pt',root/'s1.replay.pt')]
    assert hist.keys() == current.keys()
    assert all(torch.equal(hist[k],current[k]) for k in hist), 'Replay state mismatch'
    assert ref['terminal_kl'] == replay['terminal_kl']
    once(root/'replay.lock.json',dict(same=True, steps=160, state=replay['state'],
         trace=digest(root/'fit1.replay.json'), attempts=len(decisions(ref))))
    print('REPLAY_OK', len(decisions(ref)), flush=True)


def train(root):
    panel, out, links = bind(root)
    print('BOUND',len(panel), flush=True)
    rt = runtime_for(root, read(root/'job.json'), 160000, 0)
    for i, arms in [(1,(REPLAY,))] + [(j,NEW) for j in range(5)]:
        item = panel[i]
        cachefile = root/('replay.cache.json' if arms == (REPLAY,) else f'{i}.cache.json')
        if not cachefile.exists():
            setup = prepare(rt, item)
            assert [q['role'] for q in setup[-1]] == ['native']+['fit']*4+['train_ind']*8
            with frozen_prefix(rt, setup) as stats:
                owner = item['bundle']['owner']
                expert = rt.expert(owner, rt.checkpoint('MED',owner)).requires_grad_(True)
                with mounted(rt,expert) as hook:
                    for b in (setup[3][0], setup[3][-1]):
                        parity(rt,b,expert,hook)
                del expert
                print('CACHE_PARITY', i+1, flush=True)
                for arm in arms:
                    print('TRAIN',i+1,arm, flush=True)
                    if not (root/f'fit{i}.{arm}.json').exists():
                        fit_arm(rt,root,i,arm,item,setup,links[i])
                    check_file(root,i,arm,item,links[i])
            del setup
            once(cachefile,stats)
        if arms == (REPLAY,):
            compare_replay(root,out,check_file(root,1,REPLAY,item,links[1]))
        else:
            rec = [check_file(root,i,a,item,links[i]) for a in arms]
            assert len({r['baseline']['mean'] for r in rec}) == 1
            for n, b in ((rec[0],rec[1]),(rec[2],rec[3])):
                assert n['first_trigger'] == b['first_trigger']
    assert not rt.generations
    seals = []
    for i, key in TARGETS:
        t = check_file(root,i,key,panel[i],links[i])
        seals.append(dict(index=i,arm=key,state=t['state'],trace=digest(root/f'fit{i}.{key}.json')))
    once(root/'weights.lock.json',dict(inputs=digest(root/'inputs.lock.json'),fits=seals,
         replay=digest(root/'replay.lock.json'), training=rt.generations, forwards=rt.forwards,
         peak=torch.cuda.max_memory_reserved(), elapsed=time.time()-read(root/'job.json')['started']))
    print('LOCKED',len(seals),flush=True)
