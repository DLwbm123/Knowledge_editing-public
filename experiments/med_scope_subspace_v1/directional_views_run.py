"""Matched 2 x 2 trial with one provisional Adam trajectory per block."""
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

from .analytic_mdu_integrated import CORES
from .analytic_mdu_qcqp5 import Solvers, prepare, restore, snapshot, runtime_for
from .analytic_qcqp_short import fixed_task
from .directional_views import METHODS, FRACTIONS, FINE, TOL, correct, cpu_checks, dry_run
from .directional_views_data import sources, training_set
from .directional_views_prefix import frozen_prefix, parity
from .g0_t1g import digest, read, save
from .qcqp_protocol import chosen_views, fp32_candidate
from .scope_transfer import once
from .train_value import mounted


def full_setup(rt,item):
    copied = dict(item,bundle=dict(item['bundle'],
        train_ind=item['bundle']['train_ind']+item['extra']))
    setup = prepare(rt,copied)
    assert [q['role'] for q in setup[-1]]==['native']+['fit']*4+['train_ind']*6
    return setup


def metric_digest(metric):
    return sha256(metric.F.tobytes()+np.asarray([metric.ridge,metric.decay]).tobytes()).hexdigest()


def measure(guard,d,start,enabled):
    """Real provisional endpoint. No gradients from disabled cases reach the solver."""
    geo = guard.geo
    predicted = start+geo.costs(np.zeros_like(d),d)
    values = []
    grads = {}
    for i,c in enumerate(guard.constraints):
        with torch.set_grad_enabled(enabled):
            loss = guard.value(c)
        val = float(loss.detach())
        if enabled and val-predicted[i]>TOL:
            grads[i] = guard.gradient(loss).numpy()
        values.append(val)
        del loss
    raw = np.asarray(values)
    if not np.isfinite(raw).all():
        raise ValueError('Invalid provisional KL')
    if enabled:
        model,labels,err = correct(geo,d,raw-start,grads)
    else:
        model,labels,err = geo,[0]*len(values),0.
    audit = dict(raw=values,estimated=predicted.tolist(),labels=labels,calibration_error=err)
    return model,audit


@torch.no_grad()
def project(guard,model,start,d,caps,origin,endpoint):
    """Every candidate is placed from the same center, even after a failed check."""
    z = np.zeros_like(d)
    limits = np.maximum(0.,caps-start)
    assert (start<=caps+TOL).all()
    def store(u):
        if np.array_equal(u,d):
            return endpoint,d
        return fp32_candidate(origin,guard.scales,u)
    attempts = []

    def verify(tensors,actual,slack,record):
        proxy = model.costs(z,actual)
        gap = float(max(proxy-slack))
        record.update(predicted=(start+proxy).tolist(),gap=gap,
                      norm=float(np.linalg.norm(actual)),distance=model.distance(d,actual))
        attempts.append(record)
        if gap>TOL or not np.any(actual):
            record.update(measured=None,passed=False)
            return None
        for p,x in zip(guard.params,tensors,strict=True):
            p.copy_(x)
        stored = guard.point().numpy()
        np.testing.assert_allclose(actual,stored,rtol=1e-12,atol=1e-12)
        exact = guard.exact().numpy()
        passed = bool((exact<=caps+TOL).all())
        record.update(measured=exact.tolist(),passed=passed)
        return exact if passed else None

    for fraction in FRACTIONS:
        slack = fraction*limits
        proposal,u,details = dry_run(model,d,slack,store)
        result = verify(proposal,u,slack,dict(fraction=fraction,halved=0,**details))
        if result is not None:
            return result,attempts
    for j,alpha in enumerate(FINE,1):
        v,stored = store(alpha*u)
        result = verify(v,stored,slack,dict(fraction=FRACTIONS[-1],halved=j))
        if result is not None:
            return result,attempts
    return None,attempts


def fit_one(rt,item,setup,arm,index,root,reference_metric):
    from experiments.med_mdu150_v1.matched_train import train_step
    from structures import optimizer_for
    started = time.monotonic()
    forward_start = rt.forwards
    b = item['bundle']
    owner = b['owner']
    med = rt.checkpoint('MED',owner)
    assert rt.state_digest(med)==item['initial']
    assert (item['task']['edit_id'],item['task']['seed'])==(
        rt.by_order[owner]['edit_id'],rt.by_order[owner]['seed'])
    rt.seed(item['task']['seed'])
    expert = rt.expert(owner,med).requires_grad_(True)
    opt = optimizer_for(expert,rt.model)
    batches,labels,lock,protected,base,rows = setup
    count = 11 if arm.startswith('V') else 7
    caps = np.array([.001]*5+[.0005]*(count-5))
    counters = dict(backwards=0,budget_backwards=0)
    log = []
    with mounted(rt,expert) as hook:
        before = fixed_task(rt,hook,setup)
        guard = Solvers(rt,expert,hook,protected[:count],base[:count],rows[:count],counters,7)
        metric = metric_digest(guard.initial_metric)
        assert metric==reference_metric
        exact = guard.exact().numpy()
        assert np.max(np.abs(exact))<1e-10
        for step in range(1,161,10):
            rt.budget()
            snap = snapshot(expert,opt)
            origin = [snap[0][key] for key in CORES]
            assert not bool(guard.point().any())
            note = dict(first=step,start=exact.tolist())
            start_step = [int(opt.state[p]['step']) if opt.state.get(p) else 0 for p in guard.params]
            for j in range(step,step+10):
                train_step(rt.runtime,hook,expert,batches,labels,lock,'MDU',j,counters,
                           chosen=chosen_views('D',j))
                opt.step()
                rt.forwards += 4
            end_step = [int(opt.state[p]['step']) for p in guard.params]
            assert end_step==[x+10 for x in start_step]
            note['optimizer_start'] = start_step[0]
            note['optimizer_end'] = end_step[0]
            d = guard.point().numpy().copy()
            if not np.isfinite(d).all():
                raise ValueError('Nonfinite Adam proposal')
            if step==1:
                assert np.any(d) and np.linalg.norm(d)>1.e-12
                print('PASS first Adam step count and displacement',index+1,arm,round(float(np.linalg.norm(d)),7),flush=True)
                first_hash = sha256(d.tobytes()).hexdigest()
            endpoint = [v.detach().clone() for v in guard.params]
            model,fields = measure(guard,d,exact,arm.endswith('+'))
            update,tries = project(guard,model,exact,d,caps,origin,endpoint)
            note.update(fields,raw_norm=float(np.linalg.norm(d)),tries=tries,moved=update is not None)
            if update is None:
                restore(snap,expert,opt)
                assert not bool(guard.point().any())
            else:
                exact = update
                if step<151:
                    guard.refresh(rows[:count],torch.from_numpy(exact),step+10)
                    assert metric_digest(guard.geo)==metric
            note['end'] = exact.tolist()
            log.append(note)
            print('WINDOW',index+1,arm,step+9,'tries',len(tries),'kept',int(note['moved']),
                  'seconds',round(time.monotonic()-started,1),flush=True)
        final = guard.exact().numpy()
        assert np.array_equal(exact,final) and np.all(final<=caps+TOL)
        after = fixed_task(rt,hook,setup)
    assert counters['backwards']==320 and len(log)==16
    state = {k:v.detach().cpu().clone() for k,v in expert.state_dict().items()}
    name = root/f'{index}-{arm}.pt'
    if name.exists():
        raise FileExistsError(name.name)
    pending = name.with_suffix('.pending')
    torch.save(state,pending)
    pending.replace(name)
    load = torch.load(name,weights_only=True,map_location='cpu')
    assert rt.state_digest(load)==rt.state_digest(state)
    trial = dict(initial=item['initial'],metric=metric,proposal=first_hash,weights=digest(name),
                 summary=dict(arm=arm,index=index,caps=caps.tolist(),windows=log,
                              seconds=time.monotonic()-started,forwards=rt.forwards-forward_start,
                              **counters,before=before['mean'],after=after['mean'],
                              before_pairs=before['pairs'],after_pairs=after['pairs']))
    save(root/f'{index}-{arm}.fit.json',trial)
    print('SAVED',index+1,arm,round(trial['summary']['seconds']),flush=True)


def check_trial(root,i,arm,item):
    path = root/f'{i}-{arm}.fit.json'
    fit = read(path)
    assert fit['initial']==item['initial'] and fit['weights']==digest(root/f'{i}-{arm}.pt')
    s = fit['summary']
    assert s['arm']==arm and s['index']==i
    assert [w['first'] for w in s['windows']]==list(range(1,161,10))
    last = [0.]*len(s['caps'])
    for w in s['windows']:
        assert max(abs(x-y) for x,y in zip(w['start'],last,strict=True))<=1e-10
        assert w['moved']==w['tries'][-1]['passed']
        assert w['end']==(w['tries'][-1]['measured'] if w['moved'] else w['start'])
        assert all(v<=limit+TOL for v,limit in zip(w['end'],s['caps'],strict=True))
        last = w['end']
    return fit


def run(root):
    cpu_checks()
    job = read(root/'job.json')
    panel = training_set(root)
    views,parent = sources(root)
    bound = read(root/'input.lock.json')
    assert bound['source']==digest(parent/'1/panel.json')
    timing = time.time()
    rt = runtime_for(root,job,125000,0)
    locks = []
    for i,item in enumerate(panel):
        path = root/f'{i}.case.lock.json'
        if not path.exists():
            expected = {read(parent/'1'/f'fit{i}.{method}.json')['fixed_metric']
                        for method in ('N0','D0')}
            metric, = expected
            print('TRAIN',i+1,flush=True)
            setup = full_setup(rt,item)
            with frozen_prefix(rt,setup) as counts:
                expert = rt.expert(item['bundle']['owner'],
                                   rt.checkpoint('MED',item['bundle']['owner'])).requires_grad_(True)
                with mounted(rt,expert) as hook:
                    for batch in (setup[3][0],setup[3][-1]):
                        parity(rt,batch,expert,hook)
                del expert
                print('PASS prefix parity',counts,flush=True)
                for arm in METHODS:
                    if not (root/f'{i}-{arm}.fit.json').is_file():
                        fit_one(rt,item,setup,arm,i,root,metric)
                    check_trial(root,i,arm,item)
            del setup
            rec = [check_trial(root,i,a,item) for a in METHODS]
            assert len({f['proposal'] for f in rec})==1
            assert {f['metric'] for f in rec}==expected
            assert len({f['summary']['before'] for f in rec})==1
            once(path,dict(cache=counts,files={a:digest(root/f'{i}-{a}.fit.json') for a in METHODS}))
        assert read(path)['files']=={a:digest(root/f'{i}-{a}.fit.json') for a in METHODS}
        locks.append(digest(path))
    assert rt.generations==0
    for i,item in enumerate(panel):
        for a in METHODS:
            check_trial(root,i,a,item)
    once(root/'weights.lock.json',dict(training=digest(root/'train.lock.json'),cases=locks,
        elapsed=time.time()-job['started'],worker=time.time()-timing,
        peak=torch.cuda.max_memory_reserved(),forwards=rt.forwards,generations=rt.generations))
    print('LOCKED',len(locks)*len(METHODS),rt.forwards,rt.generations,flush=True)
