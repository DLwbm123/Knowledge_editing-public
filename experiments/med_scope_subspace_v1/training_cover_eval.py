"""Freeze shadow outcomes, then calibrate. Decode the separate positives last."""
from collections import defaultdict
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_hard_budget import make_batch
from .analytic_single_core import kl, teacher
from .directional_views_prefix import frozen_prefix
from .runtime import load
from .train_value import mounted
from .training_cover_calibration import calibrate, deviation, PARTS
from .training_cover_data import BUDGET, GROUPS, PROBES, canonical, digest, fold, freeze, read
from .training_cover_solve import LABELS, Outputs, cell, choices, good, matches, neg_key, prompts, record

BASES = ('M','BV','U')
METHODS = (*BASES,*LABELS)


def networks(rt, root, i, item, sets):
    rt.seed(item['task']['seed'])
    owner = item['bundle']['owner']
    initial = rt.checkpoint('MED', owner)
    assert rt.state_digest(initial) == item['initial']
    nets, links, picked = {}, [], []

    def attach(fp, path=None):
        if fp not in nets:
            w = load(path) if path is not None else initial
            assert rt.state_digest(w) == fp
            nets[fp] = rt.expert(owner,w).requires_grad_(False)
        return fp
    ref = dict(M=attach(item['initial']))
    for a in ('BV','U'):
        fp = read(root/f'check{i}.{a}.json')['fingerprint']
        ref[a] = attach(fp, root/f's{i}.{a}.pt')
    for h in range(len(sets)):
        a,b,p = record(root,i,h)
        mapping = dict(ref)
        for label,r in p.items():
            if r['accepted']:
                mapping[label] = attach(r['fingerprint'],root/f'solve{i}.{h}.{label}.pt')
            else:
                assert r['fingerprint'] == ref['U']
                mapping[label] = ref['U']
        assert tuple(mapping) == METHODS
        links.append(mapping)
        picked.append(p)
    return nets, links, picked


def cache_for(root, i, rt, nets):
    cache = Outputs(rt)
    for path in sorted(root.glob(f'train_greedy{i}.*.private.json')):
        for fp, table in read(path).items():
            if fp not in nets:
                continue
            assert rt.state_digest(nets[fp].state_dict()) == fp
            data = cache.raw.setdefault(fp,{})
            for key,r in table.items():
                assert data.setdefault(key,r) == r
    return cache


def keyset(sets, links):
    table = defaultdict(set)
    for h, link in enumerate(links):
        mask = fold(sets,h)
        for role in PARTS:
            for key in mask[role]:
                table[key].update(link.values())
    return table


@torch.no_grad()
def measure(rt, q, nets, active):
    batch = make_batch(rt,q,'base')
    with frozen_prefix(rt, ([],[],[],[batch])):
        logits, y = teacher(rt,batch)
        assert y.tolist() == q['base_tokens'][:-1] and q['base_tokens'][-1] == rt.eos
        ref = logits.double().log_softmax(-1)
        out = {}
        for fp in sorted(active):
            with mounted(rt,nets[fp]) as hook:
                z,t = teacher(rt,batch,hook)
                assert torch.equal(t,y)
                v = kl(z.double(),ref)
                assert torch.isfinite(v) and float(v)>-1.e-9
                out[fp] = float(v)
    return out


def shadow(root, rt, i, item, group, sets):
    nets, links, selected = networks(rt,root,i,item,sets)
    cache = cache_for(root,i,rt,nets)
    table, contexts = {}, {}
    pos = group['pos'][2]
    med, u = links[0]['M'], links[0]['U']
    for fp, net in nets.items():
        contexts[fp] = good(cache.get(net, fp, 'p8',pos),pos)
    for key,active in sorted(keyset(sets,links).items()):
        q = cell(group,*key)
        name = neg_key(*key)
        costs = measure(rt,q,nets,active)
        ids, rows = {}, {}
        for fp in sorted(active):
            y = cache.get(nets[fp], fp, name, q)
            rows[fp] = dict(kl=costs[fp], delta=costs[fp]-costs[med],
                            same=matches(y,q), cap=len(y['tokens'])>=128,
                            seq=ids.setdefault(tuple(y['tokens']),len(ids)))
        for fp,v in rows.items():
            v['lost_m'] = rows[med]['same'] and not v['same']
            v['lost_u'] = rows[u]['same'] and not v['same']
            v['intact'] = not (v['lost_m'] or v['lost_u'] or v['cap'])
            v['over'] = v['delta'] > BUDGET
            v['strict'] = v['intact'] and not v['over']
        table[name] = rows
    folds, statistics = [], []
    for h,link in enumerate(links):
        mask = fold(sets,h)
        outcome = {name:contexts[fp] for name,fp in link.items()}
        inner, fit = {}, {}
        for role in PARTS:
            rows = []
            for z,k in mask[role]:
                obs = table[neg_key(z,k)]
                rows.append(dict(z=z, form=k, data={a:obs[fp] for a,fp in link.items()}))
            inner[role] = rows
        for label,decision in selected[h].items():
            if not decision['accepted']:
                fit[label] = dict(ok=False)
                continue
            peak = decision['selected']['peak']
            samples = [r['data'][label] for role in PARTS for r in inner[role]]
            hidden = {role:[r['data'][label]['delta'] for r in inner[role]] for role in PARTS}
            fit[label] = dict(ok=True, seen=peak, gaps=deviation(peak,hidden),
                              intact=all(x['intact'] for x in samples),
                              internal_hit=not outcome['U'] or outcome[label],
                              over=sum(x['over'] for x in samples))
        folds.append(dict(hold=h, context=outcome, negatives=inner))
        statistics.append(fit)
    freeze(root/f'shadow{i}.private.json',cache.raw)
    return dict(i=i, answers=digest(root/f'shadow{i}.private.json'), folds=folds,
                stats=statistics, unique=len(nets))


def inner(root):
    cfg,panel,groups = choices(root)
    start = time.time()
    rt = runtime_for(root,cfg,30000,12000)
    tables, seals = [], []
    for i,sets in enumerate(GROUPS.values()):
        path = root/f'shadow{i}.json'
        if not path.exists():
            freeze(path,shadow(root,rt,i,panel[i],groups[i],sets))
        out = read(path)
        assert out['i'] == i and out['answers'] == digest(root/f'shadow{i}.private.json')
        tables.append(out['stats'])
        seals.append(digest(path))
        print('INNER',i+1,out['unique'],rt.forwards,rt.generations,round(time.time()-start),flush=True)
    freeze(root/'shadows.lock.json',dict(choices=digest(root/'choices.lock.json'), seals=seals))
    result = calibrate(tables)
    freeze(root/'calibration.lock.json',dict(shadow=digest(root/'shadows.lock.json'), decided=result,
           forwards=rt.forwards,generations=rt.generations,peak=torch.cuda.max_memory_reserved(),
           elapsed=time.time()-start))
    print('CALIBRATED',len(result),flush=True)


def calibrated(root):
    cfg,panel,groups = choices(root)
    lock = read(root/'calibration.lock.json')
    assert lock['shadow'] == digest(root/'shadows.lock.json')
    shadow = read(root/'shadows.lock.json')
    assert shadow['choices'] == digest(root/'choices.lock.json')
    assert shadow['seals'] == [digest(root/f'shadow{i}.json') for i in range(8)]
    assert lock['decided'] == calibrate([read(root/f'shadow{i}.json')['stats'] for i in range(8)])
    return cfg,panel,groups


def external(root,rt,i,item,group,sets,questions):
    nets,links,picked = networks(rt,root,i,item,sets)
    cache = Outputs(rt)
    cache.raw = read(root/f'shadow{i}.private.json')
    assert read(root/f'shadow{i}.json')['answers'] == digest(root/f'shadow{i}.private.json')
    assert set(cache.raw) <= set(nets)
    rows = prompts(item) + group['pos'] + [
        dict(item['bundle']['native'], question=q, id=f'indirect-{i}-{k}')
        for k,q in enumerate(questions)]
    assert len(rows) == 17
    table = {}
    for fp,net in nets.items():
        outputs = [cache.get(net,fp,f'p{k}',q) for k,q in enumerate(rows)]
        table[fp] = [good(y,q) for y,q in zip(outputs,rows,strict=True)]
    frozen = read(root/f'shadow{i}.json')
    results = []
    for h,link in enumerate(links):
        score = {a:table[fp] for a,fp in link.items()}
        assert {a:v[8] for a,v in score.items()} == frozen['folds'][h]['context']
        for a,r in picked[h].items():
            if r['accepted']:
                assert all(score[a][:6])
                assert all(not score['U'][j] or score[a][j] for j in [6,7])
        results.append(score)
    freeze(root/f'test{i}.private.json',cache.raw)
    return dict(i=i, results=results, answers=digest(root/f'test{i}.private.json'), unique=len(nets))


def final(root):
    start = time.time()
    cfg,panel,groups = calibrated(root)
    receipt = digest(root/'calibration.lock.json')
    freeze(root/'test_access.lock.json',dict(receipt=receipt, inputs=digest(root/'input.lock.json')))
    proposals = read(root/'probe.private.json')
    assert canonical(proposals) == PROBES
    rt = runtime_for(root,cfg,2000,6500)
    files = []
    for i,sets in enumerate(GROUPS.values()):
        path = root/f'test{i}.json'
        if not path.exists():
            freeze(path,external(root,rt,i,panel[i],groups[i],sets,proposals[i]))
        out = read(path)
        assert out['i'] == i and out['answers'] == digest(root/f'test{i}.private.json')
        files.append(digest(path))
        print('TEST', i+1, out['unique'], rt.generations, round(time.time()-start), flush=True)
    freeze(root/'results.lock.json',dict(calibration=receipt, access=digest(root/'test_access.lock.json'),
           files=files,forwards=rt.forwards,generations=rt.generations,peak=torch.cuda.max_memory_reserved(),
           elapsed=time.time()-start))
    print('COMPLETE',len(files),flush=True)
