"""Training supports and locked prompt decisions. No decoded answer is an input."""
from pathlib import Path
import time

import torch

from .analytic_adam_rejection import runtime_for
from .c21_hard_data import IDS
from .c21_hard_fit import single
from .c21_scope import Scope, training_blocks, winner, RULES
from .c21_scope_fit import locked
from .counterfactual_read_data import view
from .counterfactual_read_eval import held_roster
from .runtime import load
from .sequence_mass_data import digest, freeze, read


def minimal(q):
    return {k:q[k] for k in ('question','image_path','image_sha256','owner','dataset','id')}


def centers(rt, row, pool):
    assert len(pool)==4
    return torch.stack([single(rt,view(minimal(row),b)) for b in pool])


def support(rt,d,h):
    q = d['prompts']
    assert len(q)==12
    raw = torch.stack([single(rt,minimal(r)) for r in [*q,d['gamma'],d['blur']]])
    old = torch.stack([centers(rt,r,d['background']) for r in q])
    near = torch.stack([centers(rt,q[j],h) for j in (0,5)])
    assert raw.shape==(14,14336) and old.shape==(12,4,14336) and near.shape==(2,4,14336)
    blocks = training_blocks(raw,old,near)
    for block in blocks.values():
        assert torch.isfinite(block).all() and block.norm(dim=1).min()>0
    # Keep directions and data needed for identical-prompt mean reuse, never text.
    return dict(blocks=blocks,mean=old.double().mean(1),native=raw[:6])


@torch.no_grad()
def train(root):
    start = time.time()
    cfg, _, _, data, near, *_ = locked(root)
    rt = runtime_for(root,cfg,500,0)
    records = []
    for i in IDS:
        k = str(i)
        q = support(rt,data[k],near[k])
        f = root / f't{i}.pt'
        tmp = f.with_suffix('.part')
        torch.save(q,tmp)
        tmp.replace(f)
        loaded = load(f)
        for name in ('mean','native'):
            assert torch.equal(loaded[name],q[name])
        assert all(torch.equal(v,loaded['blocks'][k]) for k,v in q['blocks'].items())
        Scope(loaded['blocks'])
        records.append(dict(index=i,file=digest(f)))
        print('SUPPORT',i+1,rt.forwards,round(time.time()-start,1),flush=True)
    assert rt.forwards==70*len(IDS) and not rt.generations
    freeze(root/'supports.lock.json',dict(fit=digest(root/'fits.lock.json'),records=records,
           forwards=rt.forwards, generations=rt.generations,elapsed=time.time()-start,
           peak=torch.cuda.max_memory_reserved()))


def evaluation(root):
    cfg, panel, ref, data, near, extra, old, bank = locked(root)
    seal = read(root/'supports.lock.json')
    assert seal['fit']==digest(root/'fits.lock.json') and seal['generations']==0
    assert seal['records']==[dict(index=i,file=digest(root/f't{i}.pt')) for i in IDS]
    roster, counts = held_roster(extra,old,bank,data)
    obs = read(Path(cfg['previous'])/'evaluation.lock.json')
    assert digest(old/'evaluation.private.json')==read(old/'evaluation.lock.json')['questions']
    assert obs['counts']==counts and sum(counts.values())==335
    excluded = {q['image_sha256'] for rows in near.values() for q in rows}
    assert all(row['image_sha256'] not in excluded for rows in roster.values() for role,row in rows)
    freeze(root/'panel.lock.json',dict(supports=digest(root/'supports.lock.json'),
           main=digest(old/'evaluation.private.json'),stress=digest(extra/'stress.private.json'),
           bank=digest(bank/'events.private.json'),counts=counts,overlap=0))
    return cfg, panel, ref, data, extra, old, roster


@torch.no_grad()
def route(root):
    start = time.time()
    cfg, _, _, data, _, _, roster = evaluation(root)
    rt = runtime_for(root,cfg,2000,0)
    records = []
    for i in IDS:
        stored = load(root/f't{i}.pt')
        gate = Scope(stored['blocks'])
        d = data[str(i)]
        cache = {q['question']:v for q,v in zip(d['prompts'],stored['mean'],strict=True)}
        assert len(cache)==12
        before = rt.forwards
        decisions, extra = [], 0
        parity = 0.
        for j,(_,row) in enumerate(roster[i]):
            q = minimal(row)
            text = q['question']
            if text not in cache:
                cache[text] = centers(rt,q,d['background']).double().mean(0)
                extra += 4
            x = single(rt,q)
            obs = gate.decide(x,cache[text])
            decisions.append(obs)
            if j < 6:
                ref = stored['native'][j]
                parity = max(parity,float((x-ref).norm()/ref.norm()))
        assert rt.forwards-before==len(decisions)+extra and parity<1.e-5
        f = root/f'route{i}.json'
        freeze(f,dict(index=i,decisions=decisions,extra=extra,parity=parity))
        records.append(dict(index=i,file=digest(f)))
        print('ROUTES',i+1,len(decisions),rt.forwards,round(time.time()-start,1),flush=True)
    assert not rt.generations
    freeze(root/'routes.lock.json',dict(panel=digest(root/'panel.lock.json'),records=records,
           forwards=rt.forwards, generations=0, elapsed=time.time()-start,
           peak=torch.cuda.max_memory_reserved()))


def routed(root):
    state = evaluation(root)
    seal = read(root/'routes.lock.json')
    assert seal['panel']==digest(root/'panel.lock.json') and seal['generations']==0
    assert seal['records']==[dict(index=i,file=digest(root/f'route{i}.json')) for i in IDS]
    groups = {}
    n = 0
    for i in IDS:
        record = read(root/f'route{i}.json')
        assert record['index']==i and len(record['decisions'])==len(state[-1][i])
        n += len(record['decisions']) + record['extra']
        for v in record['decisions']:
            assert v['routes']=={k:winner(v['scores'][k]) for k in RULES}
            assert v['kkt']<=1.e-8
        groups[i] = record
    assert n==seal['forwards']
    return state,groups
