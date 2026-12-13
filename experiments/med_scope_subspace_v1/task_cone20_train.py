"""Run both frozen optimizers on a new cohort. No test data or output is read."""
from pathlib import Path
import time
import torch

from . import null_multiview as scalar
from . import task_cone_train as projected
from .analytic_adam_rejection import runtime_for
from .directional_views_run import full_setup, metric_digest
from .directional_views_prefix import frozen_prefix, parity
from .g0_t1g import digest, read
from .runtime import load
from .scope_transfer import once
from .task_cone20_data import inputs
from .train_value import mounted

ARMS = ('BV','U')
METHODS = ('med','mdu',*ARMS)
DRIVERS = dict(BV=scalar,U=projected)


def shared_metric(rt, item, setup):
    """Obtain the fixed Fisher from this source's initial MED, before either fit."""
    owner = item['bundle']['owner']
    med = rt.checkpoint('MED',owner)
    assert rt.state_digest(med)==item['initial']
    rt.seed(item['task']['seed'])
    expert = rt.expert(owner,med).requires_grad_(True)
    with mounted(rt,expert) as hook:
        for batch in (setup[3][0],setup[0][-1].forward_kwargs(),setup[3][10]):
            parity(rt,batch,expert,hook)
        guard = scalar.Inspected(rt,expert,hook,*setup[3:],dict(budget_backwards=0),7)
        return dict(metric=metric_digest(guard.initial_metric))


def check_pair(root,i,item):
    link_file = root/f'metric{i}.json'
    link = read(link_file)
    assert link['initial']==item['initial']
    states,rows = [],[]
    for a in ARMS:
        row=DRIVERS[a].check_file(root,i,a,item,link,keep_zero=True)
        fingerprint = read(root/f'check{i}.{a}.json')
        assert fingerprint['state']==row['state'] and fingerprint['metric']==digest(link_file)
        assert fingerprint['trial']==digest(root/f'fit{i}.{a}.json')
        if not any(t['applied'] for t in row['trace']):
            assert fingerprint['fingerprint']==item['initial']
        if a=='U':
            assert fingerprint['fingerprint']==row['fingerprint']
            assert [d['step'] for d in row['cones']]==[1]+[d['next_step'] for d in row['refreshes']]
        rows.append(row)
        states.append(fingerprint)
    b,u=rows
    for key in ('initial','fixed_metric','baseline','train_caps'):
        assert b[key]==u[key],(i,key)
    x,y=[r['first_trigger'] for r in rows]
    assert (x is None)==(y is None)
    if x is not None:
        for key in ('call','rank','alpha','start','B'):
            assert x[key]==y[key],(i,key)
        assert abs(x['restored_norm']-y['radius'])<1.e-12
    if x is None or x['call']>1:
        assert b['first_step']==u['first_step']
    if x is None:
        assert states[0]['fingerprint']==states[1]['fingerprint']
    return states


def train_source(root,rt,i,item):
    missing = [a for a in ARMS if not (root/f'fit{i}.{a}.json').exists()]
    if missing:
        setup = full_setup(rt,item)
        assert len(setup[0])==6 and setup[1][-1]['question']==item['hard']['question']
        with frozen_prefix(rt,setup) as stats:
            link = dict(initial=item['initial'],**shared_metric(rt,item,setup))
            once(root/f'metric{i}.json',link)
            print('CACHE_PARITY',i+1,flush=True)
            for a in missing:
                print('FIT',i+1,a,flush=True)
                DRIVERS[a].fit_arm(rt,root,i,a,item,setup,link,keep_zero=True)
                DRIVERS[a].check_file(root,i,a,item,link,keep_zero=True)
        del setup
        if not (root/f'cache{i}.json').exists():
            once(root/f'cache{i}.json',stats)
    for a in ARMS:
        path = root/f's{i}.{a}.pt'
        state = load(path)
        once(root/f'check{i}.{a}.json',dict(index=i,arm=a,fingerprint=rt.state_digest(state),
             metric=digest(root/f'metric{i}.json'),state=digest(path),trial=digest(root/f'fit{i}.{a}.json')))
    checked=check_pair(root,i,item)
    print('MATCHED',i+1,flush=True)
    return checked


def fit(root):
    start=time.time()
    job,cases=inputs(root)
    cpu=projected.algebra_check()
    print('ALGEBRA',cpu,flush=True)
    rt=runtime_for(root,job,500000,0)
    locks=[r for i,item in enumerate(cases) for r in train_source(root,rt,i,item)]
    assert len(locks)==40 and not rt.generations
    once(root/'fits.lock.json',dict(train=digest(root/'train.lock.json'),records=locks,cpu=cpu,
         generations=0,forwards=rt.forwards,peak=torch.cuda.max_memory_reserved(),elapsed=time.time()-start))
    print('LOCKED',len(locks),flush=True)


def locked(root):
    cfg,cases=inputs(root)
    lock=read(root/'fits.lock.json')
    assert lock['train']==digest(root/'train.lock.json') and lock['generations']==0
    assert lock['records']==[r for i,item in enumerate(cases) for r in check_pair(root,i,item)]
    return cfg,cases
