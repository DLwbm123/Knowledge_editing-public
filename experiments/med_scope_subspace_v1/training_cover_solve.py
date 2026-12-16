"""All fitted decisions are functions of the visible training rectangle only."""
import time

import numpy as np
import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .analytic_hard_budget import make_batch
from .runtime import load
from .training_cover_data import GRID, GROUPS, fold, read, freeze, digest, norm
from .training_cover_fit import locked
from .write_repair import minimum
from .write_repair_fit import CAPS, TOL
from .write_repair_correct import (Problem, descending_grid, direction_stats, GAP_TOL,
                                   TRUST_TOL, linear_limits)
from .write_repair_measure import margins
from .training_cover_shared import ImageBase


LABELS = ('A', 'P0', 'P1', 'P2', 'P3', 'S0', 'S1', 'S2', 'S3')


def cap(bv, t):
    bounds = np.array([*CAPS, *np.clip(bv[11:], 0., .0005)], dtype=np.float64)
    bounds[5:] = np.minimum(bounds[5:], t)
    return bounds


def good(rec, q):
    return bool(rec['eos'] and len(rec['tokens']) < 128 and norm(rec['answer'])
                and norm(rec['answer']) == norm(q['answer']))


def matches(rec, q):
    return bool(rec['eos'] and len(rec['tokens']) < 128 and rec['tokens'] == q['base_tokens'])


def neg_key(z, k):
    return f'n{z}.{k}'


def cell(group, z, k):
    return group['candidates'][str(z)][k]


def prompts(item):
    b = item['bundle']
    return [b['native'], *b['fit'], item['hard']]


def state(expert):
    return {k: v.detach().cpu().clone() for k, v in expert.state_dict().items()}


def persist(rt, path, weights):
    fp = rt.state_digest(weights)
    if not path.exists():
        tmp = path.with_suffix('.pend')
        torch.save(weights, tmp)
        tmp.replace(path)
    assert rt.state_digest(load(path)) == fp
    return dict(fingerprint=fp, state=digest(path))


class Outputs:
    """Cache exact weight and query pairs per image. Every access is row-specific."""
    def __init__(self, rt):
        self.rt = rt
        self.raw = {}
        self.bind = {}
        self.scalar = {}
        self.shared = None
        self.fold_positive = None

    def get(self, expert, fp, key, q):
        ident = (q['image_sha256'], q['id'], q['question'])
        assert self.bind.setdefault(key, ident) == ident
        table = self.raw.setdefault(fp, {})
        if key not in table:
            assert self.rt.state_digest(expert.state_dict()) == fp
            y = decode(self.rt, q, expert)
            assert len(y['tokens']) >= 128 or y['eos']
            table[key] = y
        return table[key]


def motion(d, v, metric):
    if np.any(v):
        return direction_stats(d, v, metric)
    assert not np.any(d)
    return dict(radius_ratio=0., parallel=0., orthogonal=0., movement=0.)


class Visible(Problem):
    """One supported pool, in MED coordinates. Nothing outside this list is scored."""
    def __init__(self, case, item, more, negs, cache):
        self.case, self.cache = case, cache
        self.rt = rt = case.rt
        self.negs = negs
        self.prompts = prompts(item)
        assert len(case.guard.constraints) == 5+len(negs)
        self.metric = case.metric
        self.keys = [f'r{k}' for k in range(5)] + [k for k, _ in negs]
        self.refs = {}
        self.extra_hits = []
        for a in ('med', 'U'):
            case.put(a)
            fp = rt.state_digest(case.states[a])
            self.refs[a] = [matches(cache.get(case.expert, fp, k, q), q) for k, q in negs]
        self.protected = [x or y for x, y in zip(self.refs['med'], self.refs['U'], strict=True)]
        self.pos_keys = [f'p{k}' for k in range(6)]
        for j, q in enumerate(more):
            key = f'p{j+6}'
            hit = good(cache.get(case.expert, fp, key, q), q)
            self.extra_hits.append(hit)
            if hit:
                self.prompts.append(q)
                self.pos_keys.append(key)
                case.pos.append(make_batch(rt, q))
        self.bv = self.inspect('BV')
        self.v = case.put('U')
        self.origin = [p.detach().double().clone() for p in case.guard.params]
        self.anchor = [p.double().clone() for p in case.guard.initial]
        self.radius = self.metric.norm(self.v)
        self.values, gaps = case.exact()
        self.floors = [np.minimum(x, 1.) for x in gaps]
        self.caps = cap(self.bv, GRID[0])
        self.first = None
        self.ncalls = len(self.caps)
        assert len(self.floors) == len(self.prompts) == len(self.pos_keys)
        assert len(self.keys) == self.ncalls == len(self.values)
        assert np.isfinite(self.values).all() and np.isfinite(self.bv).all()
        self.initial_gap = float(min(np.min(g-h) for g,h in zip(gaps, self.floors, strict=True)))
        self.initial_margin = float(min(np.min(g) for g in gaps))

    def inspect(self, arm):
        self.case.put(arm)
        return self.case.exact(False)[0]

    def meta(self):
        return dict(n=len(self.values)-5, extra_hits=self.extra_hits, guards=self.keys[5:],
                    bv=self.bv.tolist(), u=self.values.tolist(), rule=cap(self.bv, GRID[0]).tolist(),
                    same_med=self.refs['med'], same_u=self.refs['U'], radius=self.radius,
                    min_margin=self.initial_margin, positions=sum(map(len,self.floors)))

    def jacobian(self, point):
        # The initial derivative and positive constraints are independent of t.
        # Reuse is restricted to the SAME fold and SAME visible pool.
        if np.any(point):
            return self.linearize(point)
        if self.first is None:
            if self.cache.fold_positive is None:
                self.first = self.linearize(point)
                jac0, b0 = self.first
                self.cache.fold_positive = (self.pos_keys[:], np.concatenate(self.floors),
                    jac0[self.ncalls:].copy(), b0[self.ncalls:].copy())
            else:
                # The two pools in ONE fold have precisely the same answer
                # rows and floors at U. Only the KL block must be rebuilt.
                names, floors, suffix, suffix_rhs = self.cache.fold_positive
                assert names == self.pos_keys and np.array_equal(floors,np.concatenate(self.floors))
                guard = self.case.guard
                assert np.array_equal(guard.point().numpy(),self.v)
                block = []
                with self.case.attach():
                    for j,c in enumerate(guard.constraints):
                        y=guard.value(c)
                        assert abs(float(y.detach())-self.values[j]) <= 1.e-10
                        block.append(guard.gradient(y).numpy())
                self.first=(np.vstack([*block,suffix]), np.r_[np.zeros(self.ncalls),suffix_rhs])
        jac, rhs = self.first
        rhs = rhs.copy()
        rhs[:self.ncalls] = linear_limits(self.values-self.caps, jac[:self.ncalls], point)
        return jac, rhs

    def behavior(self, negative=True):
        expert = self.case.expert
        fp = self.rt.state_digest(expert.state_dict())
        def run(k, q):
            return self.cache.get(expert, fp, k, q)
        flags = [good(run(k,q), q) for k,q in zip(self.pos_keys, self.prompts, strict=True)]
        record = dict(positive=flags, ok=all(flags))
        if record['ok'] and negative:
            seq = []
            for j,(k,q) in enumerate(self.negs):
                r = run(k,q)
                same = matches(r, q)
                seq.append(same)
                if len(r['tokens']) >= 128 or (self.protected[j] and not same):
                    record.update(ok=False, reason='cap' if len(r['tokens']) >= 128 else 'sequence',
                                  first=j)
                    break
            record.update(same=seq)
        elif not record['ok']:
            record.update(reason='positive')
        return record

    def stats(self, d, values, gap, margin):
        note = motion(d, self.v, self.metric)
        error = float((values-self.caps).max())
        passed = bool(error <= TOL and gap >= -GAP_TOL and note['radius_ratio'] <= 1.+TRUST_TOL)
        return dict(note, max_excess=error, gap=gap, min_margin=margin, passed=passed,
                    values=values.tolist(), peak=float(values[5:].max()))

    def project(self, t):
        self.caps = cap(self.bv, t)
        start_trigger = bool(np.any(self.values > self.caps+TOL))
        d = np.zeros_like(self.v)
        self.case.put('U')
        note = self.stats(d, self.values, self.initial_gap, self.initial_margin)
        trial = [note]
        status = 'round_limit'
        for j in range(17):
            if note['passed']:
                note['behavior'] = self.behavior()
                if note['behavior']['ok']:
                    status = 'accepted' if np.any(d) else 'identity'
                else:
                    status = note['behavior']['reason']
                break
            if self.radius == 0:
                status = 'no_radius'
                break
            if j == 16:
                break
            if getattr(self.cache, 'speed', None) is not None and np.any(d):
                from .training_cover_fast import solve
                sol = solve(self, d, self.cache.speed)
            else:
                J, b = self.jacobian(d)
                sol = minimum(self.metric, J, b, self.radius)
            if sol.step is None:
                trial.append(dict(local=sol.status, qp=sol.diagnostics))
                status = sol.status
                break
            previous = d
            d = self.place(step=sol.step)
            note = self.check(d)
            note.update(local=sol.status, qp=sol.diagnostics,
                        peak=max(note['values'][5:]), rounding=float(np.linalg.norm(d-sol.step)))
            trial.append(note)
            if np.array_equal(d, previous) and not note['passed']:
                status = 'stationary'
                break
        return dict(status=status, triggered=start_trigger, trials=trial,
                    accepted=status in ('accepted', 'identity'), t=t)

    @torch.no_grad()
    def scalar_point(self, alpha, d, active):
        # Check the broadest unresolved cap first. Failed rows certify rejection
        # for all tighter caps at THIS alpha only. No monotonicity in alpha.
        bounds = cap(self.bv, GRID[min(active)])
        cache = self.cache.scalar.setdefault(alpha, {})
        order = np.argsort(bounds-self.values, kind='stable')
        vals = np.empty_like(self.values)
        with self.case.attach() as hook:
            for i in order:
                key = self.keys[i]
                if key not in cache:
                    cache[key] = float(self.case.guard.value(self.case.guard.constraints[i]))
                vals[i] = cache[key]
                assert np.isfinite(vals[i])
                if vals[i] > bounds[i]+TOL:
                    return None
            if motion(d, self.v, self.metric)['radius_ratio'] > 1.+TRUST_TOL:
                return None
            if 'gaps' not in cache:
                gaps = [margins(self.rt, hook, p).cpu().numpy() for p in self.case.pos]
                cache['gaps'] = (float(min(np.min(g-h) for g,h in zip(gaps,self.floors,strict=True))),
                                 float(min(np.min(g) for g in gaps)))
        return vals, *cache['gaps']


def pick(root, stem, problem, label, rec):
    if rec['accepted']:
        path = root/(stem+'.'+label+'.pt')
        rec.update(persist(problem.rt, path, state(problem.case.expert)))
        last = rec['trials'][-1]
        assert last['behavior']['ok'] and last['passed']
        assert len(last['behavior']['same']) == len(problem.negs)
        assert max(last['values'][5:]) <= rec['t'] + TOL
        rec.update(selected=last)
    else:
        rec['fingerprint'] = problem.rt.state_digest(problem.case.states['U'])
    return rec


def scalars(root, stem, problem):
    records = {k:dict(t=t, triggered=bool(np.any(problem.values > cap(problem.bv,t)+TOL)),
                      accepted=False, status='grid_exhausted', trials=[], first_kl=None,
                      attempted=0) for k,t in enumerate(GRID)}
    active = set(records)
    for a in descending_grid():
        if not active:
            break
        for k in active:
            records[k]['attempted'] += 1
        d = problem.place(alpha=a)
        result = problem.scalar_point(a, d, active)
        if result is None:
            continue
        vals, gap, margin = result
        for k in sorted(active):
            record = records[k]
            problem.caps = cap(problem.bv, GRID[k])
            if np.any(vals > problem.caps+TOL):
                continue
            note = problem.stats(d, vals, gap, margin)
            note['alpha'] = a
            if record['first_kl'] is None:
                record['first_kl'] = dict(alpha=a, gap=gap, peak=note['peak'],
                                          positive=problem.behavior(False)['positive'])
            record['trials'].append(note)
            if note['passed']:
                note['behavior'] = problem.behavior()
                if note['behavior']['ok']:
                    record.update(status='accepted' if np.any(d) else 'identity', accepted=True)
                    pick(root, stem, problem, 'S'+str(k), record)
                    active.remove(k)
    for k in active:
        pick(root, stem, problem, 'S'+str(k), records[k])
    return {'S'+str(k):v for k,v in records.items()}


def solve_pool(root, rt, i, h, item, group, mask, sparse, cache):
    stem = f'solve{i}.{h}'
    ids = mask['sparse' if sparse else 'cross']
    extra = [cell(group, *key) for key in ids]
    base = item['bundle']['train_ind'] + item['extra']
    negs = [(f'b{j}', q) for j,q in enumerate(base)] + [
        (neg_key(*key), q) for key, q in zip(ids, extra, strict=True)]
    assert len(base) == 6 and len({q[0] for q in negs}) == len(negs)
    t0, f0, g0 = time.time(), rt.forwards, rt.generations
    if cache.shared is None:
        cache.shared = ImageBase(root,rt,item,i)
        if i==0 and h==0 and sparse:
            cache.shared.parity(extra)
    with cache.shared.pool(extra) as case:
        arena = Visible(case, item, group['pos'][:2], negs, cache)
        for a, values in (('BV',arena.bv), ('U',arena.values)):
            terminal = read(root/f'fit{i}.{a}.json')['terminal_kl']
            assert np.max(np.abs(values[:11]-terminal)) <= 1.e-10
            assert (values[:11] <= np.array(CAPS)+TOL).all()
        trials = {}
        for k,t in enumerate(GRID[:1] if sparse else GRID):
            label = 'A' if sparse else 'P'+str(k)
            x = arena.project(t)
            trials[label] = pick(root, stem, arena, label, x)
            print('SELECT', i+1, h+1, label, x['status'], len(x['trials'])-1,
                  rt.forwards, rt.generations, round(time.time()-t0,1), flush=True)
        if not sparse:
            trials.update(scalars(root, stem, arena))
        return dict(meta=arena.meta(), trials=trials, product=cache.speed, seconds=time.time()-t0,
                    forwards=rt.forwards-f0, generations=rt.generations-g0,
                    backwards=case.back['budget_backwards'])


def record(root, i, h):
    stem = f'solve{i}.{h}'
    a,b = [read(root/f'{stem}.{k}.json') for k in ('a','b')]
    results = {**a['trials'], **b['trials']}
    assert tuple(results) == LABELS
    for label, r in results.items():
        if r['accepted']:
            assert digest(root/f'{stem}.{label}.pt') == r['state']
        else:
            assert r['fingerprint'] == read(root/f'check{i}.U.json')['fingerprint']
    return a,b,results


def choose(root):
    start = time.time()
    cfg, panel, groups = locked(root)
    rt = runtime_for(root,cfg,220000,24000)
    print('INPUTS', len(panel), flush=True)
    files = []
    for i, (tag, sets) in enumerate(GROUPS.items()):
        cache = Outputs(rt)
        for h in range(len(sets)):
            if not hasattr(cache, 'speed'):
                cache.speed = None
            if (i,h)>=(3,1) and cache.speed is None:
                cache.speed = {}
            cache.fold_positive = None
            mask = fold(sets, h)
            stem = f'solve{i}.{h}'
            for k in ('a','b'):
                f = root/f'{stem}.{k}.json'
                if not f.exists():
                    result = solve_pool(root,rt,i,h,panel[i],groups[i],mask,k=='a',cache)
                    freeze(f,result)
                files.append(digest(f))
            _,_,results = record(root,i,h)
            print('STORED',i+1,h+1,sum(r['accepted'] for r in results.values()),
                  rt.forwards,rt.generations,round(time.time()-start,1),flush=True)
        # Per-run partial raw cache is forensic only. It never supplies a missing decision.
        freeze(root/f'train_greedy{i}.{time.time_ns()}.private.json',cache.raw)
    assert len(files)==50
    freeze(root/'choices.lock.json',dict(fits=digest(root/'fits.lock.json'),records=files,
           forwards=rt.forwards, generations=rt.generations, peak=torch.cuda.max_memory_reserved(),
           elapsed=time.time()-start))
    print('LOCKED',len(files),flush=True)


def choices(root):
    cfg,panel,groups=locked(root)
    seal=read(root/'choices.lock.json')
    assert seal['fits']==digest(root/'fits.lock.json')
    files=[digest(root/f'solve{i}.{h}.{k}.json') for i,sets in enumerate(GROUPS.values())
           for h in range(len(sets)) for k in ('a','b')]
    assert files==seal['records']
    return cfg,panel,groups
