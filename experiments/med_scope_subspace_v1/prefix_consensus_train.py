"""Compare scalar and common-gain directions under identical real-KL backtracking."""
import time

import numpy as np
import torch

from .analytic_mdu_qcqp5 import Solvers, prepare, runtime_for
from .analytic_hard_budget import make_batch
from .directional_views_prefix import frozen_prefix, parity
from .directional_views_run import metric_digest
from .g0_t1g import digest, read, save
from .prefix_consensus import directions
from .prefix_consensus_screen import ARMS, initial_states, screened, train_rows
from .prefix_direction_screen import gold, score
from .prefix_direction_train import (CAPS, LIMIT, binding, change, compare_trigger, feasible,
                                     gaps_and_gradients, inspect, line_search, proposal)
from .runtime import load
from .scope_transfer import once
from .train_value import mounted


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
    entry = None
    for j in range(LIMIT):
        if min(q['minimum'] for q in before)>=1.:
            cause = 'satisfied'
            break
        if j>0:
            guard.refresh(rows,torch.tensor(actual,dtype=torch.float64),j+1)
        assert np.linalg.norm(guard.point().numpy())<1.e-12
        info,G = gaps_and_gradients(guard,train)
        assert score(info)==current
        m = np.asarray([q['margin'] for q in info])
        old = [p.detach().clone() for p in guard.params]
        d,adam,grad = proposal(guard,optimizer,G,m,old)
        steps,details = directions(guard.geo,d,np.asarray(CAPS)-actual,G,m)
        triggered = details['alpha']<1.
        if j==0 or (triggered and audit is None):
            snapshot = dict(index=j,candidates=compare_trigger(guard,train,old,steps))
            if j==0:
                entry = snapshot
            if triggered:
                audit = snapshot
        native = not triggered and np.array_equal(steps[branch],d)
        attempts = line_search(guard,train,old,steps[branch],adam,native,current)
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
                stop=cause,steps=trace,entry=entry,first=audit)


def train_branch(rt,root,i,item,setup,train,link,branch,states):
    from structures import optimizer_for

    start = time.monotonic()
    count = rt.forwards
    rt.seed(item['task']['seed'])
    owner = item['bundle']['owner']
    assert item['task']['edit_id']==rt.by_order[owner]['edit_id']
    assert item['task']['seed']==rt.by_order[owner]['seed']
    expert = rt.expert(owner,states['med']).requires_grad_(True)
    assert sum(p.numel() for p in expert.parameters())==7168
    seen = read(root/f'screen{i}.private.json')
    expected = [seen['records'][k]['path'] for k in seen['selection']['selected']]
    counters = dict(budget_backwards=0)
    with mounted(rt,expert) as hook:
        protected,base,rows = [x[:11] for x in setup[3:]]
        assert [r['role'] for r in rows]==['native']+['fit']*4+['train_ind']*6
        guard = Solvers(rt,expert,hook,protected,base,rows,counters,7)
        metric = metric_digest(guard.initial_metric)
        assert link['metric']==metric
        optimizer = optimizer_for(expert,rt.model)
        result = update(rt,expert,optimizer,guard,train,rows,branch,expected)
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
    result.update(state=digest(path),fingerprint=rt.state_digest(state),origin=rt.state_digest(states['med']),
        relative_med=change(state,states['med']),relative_start=change(state,states['med']),
        metric=metric,seconds=elapsed,forwards=rt.forwards-count,
        arm=branch,index=i,screen=digest(root/'screen.lock.json'),**counters)
    save(root/f'fit{i}.{branch}.json',result)
    print('ENDPOINT',i+1,branch,result['stop'],len(result['steps']),round(elapsed,1),flush=True)


def fit(root):
    job,_,panel,links = screened(root)
    rt = runtime_for(root,job,220000,0)
    fits = []
    for i,(item,link) in enumerate(zip(panel,links,strict=True)):
        print('GROUP',i+1,flush=True)
        states = initial_states(rt,root,item,i)
        rows = train_rows(root,item,i)
        assert read(root/f'screen{i}.private.json')['chosen_views']==rt.digest(rows)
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
        traces = [read(root/f'fit{i}.{a}.json') for a in ARMS]
        for key in ('initial_paths','initial_kl','entry','origin','metric'):
            assert all(row[key]==traces[0][key] for row in traces)
        if traces[0]['entry']:
            assert all(row['steps'][0]['geometry']==traces[0]['steps'][0]['geometry']
                       for row in traces)
        # B vs N and A vs T follow identical steps until their own first constraint binds.
        for left,right in ((0,2),(1,3)):
            x,y = traces[left],traces[right]
            assert x['first']==y['first']
            if x['first'] is None:
                assert x['fingerprint']==y['fingerprint'] and x['steps']==y['steps']
            else:
                index = x['first']['index']
                assert x['steps'][:index]==y['steps'][:index]
                assert x['steps'][index]['geometry']==y['steps'][index]['geometry']
        print('MATCHED',i+1,flush=True)
    assert len(fits)==20 and rt.generations==0
    once(root/'fits.lock.json',dict(screen=digest(root/'screen.lock.json'),records=fits,
         generations=rt.generations,forwards=rt.forwards,peak=torch.cuda.max_memory_reserved()))
    print('LOCKED',len(fits),flush=True)
