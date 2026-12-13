"""Matched continuation with per-step real-KL checks on the original MED budget."""
import time
from pathlib import Path

import numpy as np
import torch

from .analytic_mdu_qcqp5 import Solvers, prepare, runtime_for
from .analytic_hard_budget import make_batch
from .directional_views_prefix import frozen_prefix, parity
from .directional_views_run import metric_digest
from .g0_t1g import digest, read, save
from .prefix_direction import directions
from .prefix_direction_restore import ARMS
from .prefix_direction_screen import (anchored, describe, gold, initial_states, path_scores,
                                      score, train_rows)
from .qcqp_protocol import fp32_candidate
from .runtime import load
from .scope_transfer import once
from .train_value import mounted

CAPS = [.001]*5+[.0005]*6
LIMIT = 24
TOL = 1.e-9


def screened(root):
    obj = anchored(root)
    s = read(root/'screen.lock.json')
    assert s['anchors']==digest(root/'anchor.lock.json')
    assert s['files']==[digest(root/f'screen{i}.private.json') for i in range(5)]
    return obj


@torch.no_grad()
def place(params,vals):
    for param,val in zip(params,vals,strict=True):
        param.copy_(val)


def gaps_and_gradients(guard,train):
    mats, info = [], []
    for batch in train:
        gaps = path_scores(guard.runtime,guard.hook,batch)
        row = describe(gaps)
        mats.append(guard.gradient(gaps[row['chosen']]))
        info.append(row)
    return info,torch.stack(mats).numpy()


def proposal(guard,optimizer,G,margin,old):
    # G is a derivative in normalized coordinates. Adam expects raw TT derivatives.
    optimizer.zero_grad(set_to_none=True)
    gradient = -np.maximum(1.-margin,0.)@G / len(margin)
    pieces = torch.from_numpy(gradient).split(guard.sizes)
    for p,s,g in zip(guard.params,guard.scales,pieces,strict=True):
        p.grad = (g/s).reshape_as(p).to(p)
    size = torch.nn.utils.clip_grad_norm_(guard.params,1.)
    assert torch.isfinite(size)
    optimizer.step()
    trial = [p.detach().clone() for p in guard.params]
    d = np.concatenate([((v.double()-w.double()).reshape(-1).cpu().numpy()/s)
                        for v,w,s in zip(trial,old,guard.scales,strict=True)])
    place(guard.params,old)
    return d,trial,float(size)


def feasible(kl):
    return all(x<=y+TOL for x,y in zip(kl,CAPS,strict=True))


@torch.no_grad()
def inspect(guard,batches):
    return [describe(path_scores(guard.runtime,guard.hook,b)) for b in batches]


@torch.no_grad()
def test_candidate(guard,train,old,trial,force):
    place(guard.params,trial)
    delta = guard.exact().tolist()
    safe = feasible(delta)
    stats = inspect(guard,train) if force or safe else None
    place(guard.params,old)
    return dict(kl=delta,safe=safe,objective=list(score(stats)) if stats else None)


def compare_trigger(guard,train,old,steps):
    paired = {}
    for name,step in steps.items():
        trial,stored = fp32_candidate(old,guard.scales,step)
        paired[name] = dict(test_candidate(guard,train,old,trial,True),
                            stored=float(np.linalg.norm(stored)))
    assert all(torch.equal(x,y) for x,y in zip(old,guard.params,strict=True))
    return paired


def line_search(guard,train,old,proposed,adam,native,initial):
    # Evaluate real cumulative risk from the same point for every tried fraction.
    history = []
    for n in range(13):
        beta = 2.**(-n)
        if native and n==0:
            trial,stored = adam,proposed
        else:
            trial,stored = fp32_candidate(old,guard.scales,beta*proposed)
        norm = float(np.linalg.norm(stored))
        if not norm:
            history.append(dict(fraction=beta,stored=0.,status='zero'))
            break
        values = test_candidate(guard,train,old,trial,False)
        if not values['safe']:
            status = 'risk'
        elif tuple(values['objective'])<=initial:
            status = 'path'
        else:
            status = 'accepted'
        history.append(dict(values,fraction=beta,stored=norm,status=status))
        if status=='accepted':
            place(guard.params,trial)
            return history
    assert all(torch.equal(x,y) for x,y in zip(guard.params,old,strict=True))
    return history


def update(rt,expert,optimizer,guard,train,rows,branch,expected):
    trace = []
    audit = None
    cause = 'limit'
    before = inspect(guard,train)
    assert before==expected
    current = score(before)
    actual = guard.exact().tolist()
    origin = actual.copy()
    assert feasible(actual)
    warm = branch.startswith('V')
    method = branch[-1]
    for j in range(LIMIT):
        if min(q['minimum'] for q in before)>=1.:
            cause = 'satisfied'
            break
        if j>0 or warm:
            guard.refresh(rows,torch.tensor(actual,dtype=torch.float64),j+1)
        assert np.linalg.norm(guard.point().numpy())<1.e-12
        info,G = gaps_and_gradients(guard,train)
        assert score(info)==current
        m = np.asarray([q['margin'] for q in info])
        old = [p.detach().clone() for p in guard.params]
        d,adam,grad = proposal(guard,optimizer,G,m,old)
        steps,details = directions(guard.geo,d,np.asarray(CAPS)-actual,G,m)
        triggered = details['alpha']<1.
        if triggered and audit is None:
            audit = dict(index=j,candidates=compare_trigger(guard,train,old,steps))
        attempts = line_search(guard,train,old,steps[method],adam,not triggered,current)
        last = attempts[-1]
        trace.append(dict(start=list(current),selected=m.tolist(),grad=grad,geometry=details,
                          attempts=attempts))
        print('PROPOSAL',j+1,round(details['alpha'],6),len(attempts),last['status'],
              last.get('objective'),flush=True)
        if last['status']!='accepted':
            cause = 'no_step'
            break
        actual = last['kl']
        current = tuple(last['objective'])
        before = inspect(guard,train)
        assert score(before)==current
    final = inspect(guard,train)
    assert score(final)==current and guard.exact().tolist()==actual and feasible(actual)
    assert all(torch.isfinite(v).all() for v in expert.parameters())
    return dict(initial_paths=expected,final_paths=final,initial_kl=origin,terminal=actual,
                stop=cause,steps=trace,first=audit)


def change(state,initial):
    def core(s):
        g1,g2,g3,g4=[s[f'G{k}'].double() for k in range(1,5)]
        return (torch.einsum('ia,ajb->ijb',g1[0],g2).reshape(4096,4),
                torch.einsum('aib,bj->aij',g3,g4[:,:,0]).reshape(4,14336))
    def norm2(b,a):
        return float(((b.T@b)*(a@a.T)).sum())
    x,y = core(initial)
    u,v = core(state)
    diff = norm2(torch.cat((x,-u),1),torch.cat((y,v),0))
    return float(np.sqrt(max(0.,diff)/norm2(x,y)))


def train_branch(rt,root,i,item,setup,train,link,branch,states):
    from structures import optimizer_for

    init = 'BV' if branch.startswith('V') else 'med'
    start = time.monotonic()
    count = rt.forwards
    rt.seed(item['task']['seed'])
    owner = item['bundle']['owner']
    assert item['task']['edit_id']==rt.by_order[owner]['edit_id']
    assert item['task']['seed']==rt.by_order[owner]['seed']
    expert = rt.expert(owner,states['med']).requires_grad_(True)
    assert sum(p.numel() for p in expert.parameters())==7168
    seen = read(root/f'screen{i}.private.json')['results'][init]
    expected = [row['path'] for row in seen]
    counters = dict(budget_backwards=0)
    with mounted(rt,expert) as hook:
        protected,base,rows = [x[:11] for x in setup[3:]]
        assert [r['role'] for r in rows]==['native']+['fit']*4+['train_ind']*6
        guard = Solvers(rt,expert,hook,protected,base,rows,counters,7)
        metric = metric_digest(guard.initial_metric)
        assert link['metric']==metric
        if init=='BV':
            expert.load_state_dict(states[init],strict=True)
        optimizer = optimizer_for(expert,rt.model)
        result = update(rt,expert,optimizer,guard,train,rows,branch,expected)
        if init=='BV':
            assert result['initial_kl']==read(root/f'fit{i}.BV.json')['terminal_kl']
        else:
            assert max(map(abs,result['initial_kl']))<1.e-10
        assert metric_digest(guard.geo)==metric
    state = {k:v.detach().cpu().clone() for k,v in expert.state_dict().items()}
    path = root/f's{i}.{branch}.pt'
    assert not path.exists()
    temp = path.with_suffix('.pending')
    with temp.open('xb') as f:
        torch.save(state,f)
    assert rt.state_digest(load(temp))==rt.state_digest(state)
    temp.rename(path)
    elapsed = time.monotonic()-start
    result.update(state=digest(path),fingerprint=rt.state_digest(state),origin=rt.state_digest(states[init]),
        relative_med=change(state,states['med']),relative_start=change(state,states[init]),
        metric=metric,seconds=elapsed,forwards=rt.forwards-count,
        arm=branch,index=i,screen=digest(root/'screen.lock.json'),**counters)
    save(root/f'fit{i}.{branch}.json',result)
    print('ENDPOINT',i+1,branch,result['stop'],len(result['steps']),round(elapsed,1),flush=True)


def binding(root,i,a,link):
    name = root/f'fit{i}.{a}.json'
    row = read(name)
    assert row['metric']==link['metric'] and row['arm']==a and row['index']==i
    assert row['screen']==digest(root/'screen.lock.json')
    assert row['state']==digest(root/f's{i}.{a}.pt') and feasible(row['terminal'])
    return dict(index=i,arm=a,state=row['state'],trace=digest(name))


def fit(root):
    job,_,panel,links = screened(root)
    rt = runtime_for(root,job,210000,0)
    fits = []
    for i,(item,link) in enumerate(zip(panel,links,strict=True)):
        print('GROUP',i+1,flush=True)
        states = initial_states(rt,root,item,i)
        rows = train_rows(root,item,i)
        assert read(root/f'screen{i}.private.json')['views']==rt.digest(rows)
        setup = prepare(rt,item)
        train = [make_batch(rt,q) for q in rows]
        assert len({tuple(gold(rt,b,q)) for b,q in zip(train,rows,strict=True)})==1
        cached = (*setup[:3],setup[3]+train,*setup[4:])
        with frozen_prefix(rt,cached) as stats:
            owner = item['bundle']['owner']
            probe = rt.expert(owner,states['med']).requires_grad_(True)
            with mounted(rt,probe) as hook:
                for b in (train[0],train[-1],setup[3][10]):
                    parity(rt,b,probe,hook)
            del probe
            for a in ARMS:
                print('FIT',i+1,a,flush=True)
                if not (root/f'fit{i}.{a}.json').exists():
                    train_branch(rt,root,i,item,setup,train,link,a,states)
                fits.append(binding(root,i,a,link))
        savepath = root/f'cache-fit{i}.json'
        if not savepath.exists():
            save(savepath,stats)
        del cached,setup,train
        for arms in (ARMS[:4],ARMS[4:]):
            traces = [read(root/f'fit{i}.{a}.json') for a in arms]
            for key in ('initial_paths','initial_kl','first','origin','metric'):
                assert all(row[key]==traces[0][key] for row in traces)
            if traces[0]['first']:
                j = traces[0]['first']['index']
                assert all(row['steps'][j]['geometry']==traces[0]['steps'][j]['geometry']
                           for row in traces)
        print('MATCHED',i+1,flush=True)
    assert len(fits)==30 and rt.generations==0
    once(root/'fits.lock.json',dict(screen=digest(root/'screen.lock.json'),records=fits,
         generations=rt.generations,forwards=rt.forwards,peak=torch.cuda.max_memory_reserved()))
    print('LOCKED',len(fits),flush=True)
