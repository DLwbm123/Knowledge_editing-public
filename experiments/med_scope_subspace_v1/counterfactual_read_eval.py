"""Only collect held-out features once *all* training operators are locked."""
from collections import Counter
from pathlib import Path
import time

import torch

from .counterfactual_read import solve_all, score
from .counterfactual_read_data import (IDS, setup, checked, capture_one,
                                       same_question, norm, runtime_for)
from .runtime import load
from .sequence_mass_data import read, freeze, digest

PAIRED = ('native','fit','practice')
T1 = ('blur','contrast','crop','noise')
STRESS = ('cross_conflict','cross_aligned','cross_nogold','owner_hold_vis','owner_n5b')


def evaluation(root):
    cfg,prev,old,_,bank = setup(root)
    data = checked(root)
    sol = read(root/'solutions.lock.json')
    assert sol['train']==digest(root/'train.lock.json')
    for i,v in zip(IDS,sol['cases'],strict=True):
        assert i==v['index'] and v['parameters']==digest(root/f'w{i}.pt')
    panel,counts = held_roster(prev,old,bank,data)
    freeze(root/'evaluation.lock.json',dict(solutions=digest(root/'solutions.lock.json'),
           counts=counts,main=digest(old/'evaluation.private.json'),extras=digest(prev/'stress.private.json'),
           bank=digest(bank/'events.private.json'),extra_image_overlap=0,same_image_holdout_text_overlap=0))
    return cfg,data,panel


def held_roster(prev,old,bank,data):
    """Rebuild the same input order independently of archived parameter files."""
    f,g = old/'evaluation.private.json',prev/'stress.private.json'
    assert digest(f)==read(old/'evaluation.lock.json')['questions']
    assert digest(g)==read(prev/'evaluation.lock.json')['stress']
    prior,stress,events = read(f),read(g),read(bank/'events.private.json')
    aux = {r['image_sha256'] for d in data.values()
           for r in [*d['background'],d['gamma'],d['blur']]}
    panel,counts = {},Counter()
    for i in IDS:
        d = data[str(i)]
        prompts = d['prompts']
        n = prompts[0]
        keys = {norm(q['question']) for q in prompts}
        group = []
        questions = set()
        def add(role,r):
            assert r['owner']==n['owner'] and r['image_sha256'] not in aux
            h = r['image_sha256']
            q = norm(r['question'])
            if h==n['image_sha256']:
                assert (q in keys)==(role in PAIRED)
                assert q not in questions
                questions.add(q)
            assert (h==n['image_sha256'])==(role not in (*T1,*STRESS))
            # Do not give the evaluator answers, model responses or old scores.
            row = {k:r[k] for k in ('question','image_path','image_sha256','owner','dataset','id')}
            group.append((role,row))
            counts[role]+=1
        for e in [*prior[i],*stress[str(i)]]:
            add(e['role'],e['row'])
        assert [x[0] for x in group[:6]]==['native']+['fit']*4+['practice']
        assert all(group[j][1]['question']==r['question'] for j,r in enumerate(prompts[:6]))
        assert len(stress[str(i)])==14
        variants = {}
        for r in events:
            if r['role']=='T1G' and r['owner']==n['owner']:
                t, = [k for k in T1 if k in Path(r['original_image_path']).stem]
                assert t not in variants and r['question']==n['question']
                variants[t] = r
        assert set(variants)==set(T1)
        for t in T1:
            add(t,variants[t])
        panel[i] = group
    expected = dict(native=7,fit=28,practice=7,held=14,probe=56,hold=7,new_same=42,new_cross=21,
                    fresh_same=42,fresh_other=21,cross_conflict=8,cross_nogold=4,cross_aligned=9,
                    owner_hold_vis=7,owner_n5b=7,**dict.fromkeys(T1,7))
    assert 21<=counts['official']<=28 and counts==dict(expected,official=counts['official'])
    return panel,counts


@torch.no_grad()
def run(root):
    start = time.time()
    solve_all(root)
    cfg,data,panel = evaluation(root)
    train = read(root/'train.lock.json')
    print('PANEL',sum(map(len,panel.values())),flush=True)
    rt = runtime_for(root,cfg,2500,0)
    cases = []
    for i in IDS:
        c = load(root/f'w{i}.pt')
        train_i = load(root/f'z{i}.pt')
        bg = data[str(i)]['background']
        prompts = data[str(i)]['prompts']
        # Only reuse for identical question bytes with fixed background pictures.
        centers = {q['question']:z.double().mean(0)
                   for q,z in zip(prompts,train_i['background'],strict=True)}
        stats = []
        extras = 0
        before = rt.forwards
        for j,(role,q) in enumerate(panel[i]):
            text = q['question']
            if text not in centers:
                centers[text] = same_question(rt,q,bg).double().mean(0)
                extras+=4
            x = train_i['rows'][j] if j<6 else capture_one(rt,q)
            stats.append(dict(role=role,**score(c,x,centers[text])))
        assert rt.forwards-before==len(stats)-6+extras
        cases.append(dict(source=i+1,events=stats,extra_forwards=extras))
        freeze(root/f'r{i}.json',cases[-1])
        print('EVAL_STATES',i+1,rt.forwards,round(time.time()-start,1),flush=True)
    assert rt.generations==0 and rt.forwards+train['forwards']<=3000
    ev = read(root/'evaluation.lock.json')
    inputs = read(root/'inputs.lock.json')
    sol = read(root/'solutions.lock.json')
    final = dict(prereg=inputs['prereg'],pool=inputs['pool'],counts=ev['counts'],
            aux_overlap=ev['extra_image_overlap'],text_overlap=ev['same_image_holdout_text_overlap'],
            train_forwards=train['forwards'],test_forwards=rt.forwards,generations=0,
            elapsed=[train['elapsed'],time.time()-start],peak=max(train['peak'],torch.cuda.max_memory_reserved()),
            cases=cases)
    for c,t,s in zip(cases,train['cases'],sol['cases'],strict=True):
        assert c['source']==t['index']+1==s['index']+1
        c.update(parity=t['parity'],matched=t['matched'],checks=s['checks'])
    freeze(root/'anonymous.json',final)
    freeze(root/'results.lock.json',dict(evaluation=digest(root/'evaluation.lock.json'),
                                        release=digest(root/'anonymous.json')))
    print('FINISHED',len(cases),flush=True)
