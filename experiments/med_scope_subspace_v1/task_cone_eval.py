"""Evaluate new arms only, pairing them with locked base, MDU and scalar records."""
from collections import Counter
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .analytic_hard_budget import make_batch
from .analytic_single_core import teacher, kl
from .directional_views_data import norm
from .g0_t1g import read, save, digest
from .prefix_direction_eval import evaluate_one, NEG
from .runtime import load
from .scope_transfer import once
from .task_cone_train import ARMS, METHODS, locked
from .train_value import mounted


def bind_questions(root,previous):
    p = previous
    assert digest(p/'evaluation.private.json')==read(p/'evaluation.lock.json')['questions']
    assert digest(p/'answers.lock.json')==read(p/'results.lock.json')['answers']
    assert digest(p/'evaluation.lock.json')==read(p/'answers.lock.json')['questions']
    entries = read(p/'evaluation.private.json')
    assert sum(map(len,entries))==184 and len(entries)==5
    once(root/'evaluation.lock.json',dict(fits=digest(root/'fits.lock.json'),
         questions=digest(p/'evaluation.lock.json'),answers=digest(p/'answers.lock.json')))
    return entries,read(p/'answers.lock.json')['files']


def negative(rt,entry,experts,history):
    q = entry['row']
    row = make_batch(rt,q,'base')
    logits,y = teacher(rt,row)
    assert q['base_tokens'][-1]==rt.eos and y.tolist()==q['base_tokens'][:-1]
    assert torch.equal(logits.argmax(-1),y)
    ref = logits.double().log_softmax(-1)
    stats,raw = {},{}
    gold = entry['role']=='hold'
    for a,expert in experts.items():
        with mounted(rt,expert) as hook:
            z,tokens = teacher(rt,row,hook)
            assert torch.equal(tokens,y)
            value = float(kl(z.double(),ref))
        raw[a] = response = decode(rt,q,expert)
        text = norm(response['answer'])
        cap = len(response['tokens'])>=128
        assert cap or response['eos']
        same = not cap and response['tokens']==q['base_tokens']
        hit = (not cap and bool(text) and text==norm(q['answer'])) if gold else None
        delta = value-history['med']['kl']
        change = history['med']['same'] and not same
        damage = gold and (history['med']['hit'] or history['mdu']['hit']) and not hit
        stats[a] = dict(hit=hit,cap=cap,kl=value,same=same,delta=delta,new_change=change,
                        damaged=damage,passes=delta<=.001 and not cap and not change and not damage)
    return stats,raw


def paired(rt,i,entry,experts,source):
    previous = source['event']
    assert (previous['index'],previous['role'],previous['number'])==(i,entry['role'],entry['number'])
    keep = METHODS[:3]
    stats = {a:dict(previous['arms'][a]) for a in keep}
    raw = {a:source['raw'][a] for a in keep}
    if entry['role'] in NEG:
        new,values = negative(rt,entry,experts,stats)
    else:
        single,values = evaluate_one(rt,i,entry,experts)
        assert previous['family']==single['family']
        new = single['arms']
    raw.update(values)
    stats.update(new)
    ids = {}
    for a in METHODS:
        seq = tuple(raw[a]['tokens'])
        stats[a]['group'] = ids.setdefault(seq,len(ids))
    return dict(previous,arms=stats),raw


@torch.no_grad()
def evaluate(root):
    started = time.time()
    job,previous,panel = locked(root)
    groups,old = bind_questions(root,previous)
    rt = runtime_for(root,job,1200,368)
    lock = digest(root/'evaluation.lock.json')
    events,files = [],[]
    for i,(item,entries) in enumerate(zip(panel,groups,strict=True)):
        owner = item['bundle']['owner']
        experts,states = {},{}
        for a in ARMS:
            state = load(root/f's{i}.{a}.pt')
            states[a] = rt.state_digest(state)
            assert states[a]==read(root/f'fit{i}.{a}.json')['fingerprint']
            experts[a] = rt.expert(owner,state).requires_grad_(False)
        for j,entry in enumerate(entries):
            path = root/f'e{i}-{j}.private.json'
            prior = previous/path.name
            assert digest(prior)==old[len(files)]
            src = read(prior)
            assert src['seal']==read(root/'evaluation.lock.json')['questions']
            assert src['states']['med']==item['initial']
            assert src['states']['BV']==read(previous/'anchor.lock.json')['states'][i]['fingerprint']
            if not path.exists():
                event,raw = paired(rt,i,entry,experts,src)
                save(path,dict(seal=lock,event=event,raw=raw,states=states))
            row = read(path)
            assert row['states']==states and row['seal']==lock
            assert set(row['event']['arms'])==set(METHODS)
            events.append(row['event'])
            files.append(digest(path))
            if len(files)%10==0:
                print('EVALUATED',len(files),rt.generations,flush=True)
        del experts
        print('GROUP_DONE',i+1,len(events),rt.generations,flush=True)
    assert len(files)==len(old)==len(list(root.glob('e*-*.private.json')))==184
    assert Counter(e['role'] for e in events)['probe']==40
    once(root/'answers.lock.json',dict(files=files,questions=lock))
    runtime = dict(forwards=rt.forwards,generations=rt.generations,seconds=time.time()-started,
                   peak=torch.cuda.max_memory_reserved(),historical=184)
    once(root/'result.private.json',dict(prereg=job['prereg'],events=events,runtime=runtime))
    once(root/'results.lock.json',dict(answers=digest(root/'answers.lock.json'),
                                       results=digest(root/'result.private.json')))
    print('COMPLETE',len(events),rt.generations,flush=True)
