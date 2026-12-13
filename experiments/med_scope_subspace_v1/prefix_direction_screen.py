"""Bind training-only natural views and compare reference and free paths."""
from pathlib import Path

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .analytic_hard_budget import make_batch
from .analytic_prefix_path import length_match, margins
from .directional_views_data import norm
from .g0_t1g import digest, read, save
from .prefix_direction_restore import inputs
from .runtime import load
from .scope_transfer import once
from .train_value import mounted, shifted_scores


def anchored(root):
    job,previous,panel,links = inputs(root)
    lock = read(root/'anchor.lock.json')
    assert lock['bound'] == digest(root/'bound.json') and len(lock['states'])==5
    for i,record in enumerate(lock['states']):
        assert record['state']==digest(root/f's{i}.BV.pt')
        assert record['trace']==digest(root/f'fit{i}.BV.json')
    return job,previous,panel,links


def train_rows(root, item, i):
    b = item['bundle']
    native = b['native']
    raw = read(root/'train.private.json')[i]
    assert len(raw)==5 and item['hard']['answer'].strip()==native['answer'].strip()
    rows = [item['hard']]+[dict(native,id=f'prompt-{i}-{j}',role='train_eq',question=t)
                           for j,t in enumerate(raw)]
    seen = {norm(q['question']) for q in [native,*b['fit'],*b['train_ind']]}
    for row in rows:
        text = norm(row['question'])
        assert text and text not in seen
        seen.add(text)
    return rows


def gold(rt, batch, row):
    labels = batch['labels'][0]
    y = labels[labels!=-100].tolist()
    assert len(y)>1 and y[-1]==rt.eos and y.count(rt.eos)==1
    decoded = rt.runtime.adapter.tokenizer.decode(y,skip_special_tokens=True)
    assert norm(decoded)==norm(row['answer'])
    return y


def path_scores(rt, hook, batch):
    hook.set_teacher_routing(batch['labels'])
    logits, targets = shifted_scores(rt, batch)
    return margins(logits,targets)


def describe(gaps):
    v = gaps.detach().double()
    assert v.ndim==1 and len(v)>1 and torch.isfinite(v).all()
    wrong = (v<=0).nonzero()
    prefix = int(wrong[0,0]) if len(wrong) else len(v)
    chosen = prefix if prefix<len(v) else int(v.argmin())
    return dict(size=len(v),prefix=prefix,chosen=chosen,margin=float(v[chosen]),
                minimum=float(v.min()),hinge=float(((1.-v).clamp_min(0.)**2).mean()))


def score(paths):
    assert len(paths)==6
    return (sum(p['size']==p['prefix'] for p in paths),
            sum(p['prefix'] for p in paths),
            -sum(p['hinge'] for p in paths)/6.)


def reading(raw,row,targets):
    capped = len(raw['tokens'])>=128
    assert raw['eos'] or capped
    return dict(hit=not capped and norm(raw['answer'])==norm(row['answer']),cap=capped,
                matches=raw['tokens']==targets,generated_prefix=length_match(raw['tokens'],targets))


def initial_states(rt,root,item,i):
    owner = item['bundle']['owner']
    states = dict(med=rt.checkpoint('MED',owner),BV=load(root/f's{i}.BV.pt'))
    assert rt.state_digest(states['med']) == item['initial']
    assert rt.state_digest(states['BV'])==read(root/'anchor.lock.json')['states'][i]['fingerprint']
    return states


@torch.no_grad()
def screen(root):
    job,_,panel,_ = anchored(root)
    rt = runtime_for(root,job,120,60)
    lock = digest(root/'anchor.lock.json')
    result = []
    for i,item in enumerate(panel):
        record = root/f'screen{i}.private.json'
        rows = train_rows(root,item,i)
        if not record.exists():
            batches = [make_batch(rt,q) for q in rows]
            labels = [gold(rt,b,q) for b,q in zip(batches,rows,strict=True)]
            assert len({tuple(v) for v in labels})==1
            outcomes = {}
            for a,state in initial_states(rt,root,item,i).items():
                expert = rt.expert(item['bundle']['owner'],state).requires_grad_(False)
                info = []
                for q,b,y in zip(rows,batches,labels,strict=True):
                    raw = decode(rt,q,expert)
                    with mounted(rt,expert) as hook:
                        path = describe(path_scores(rt,hook,b))
                    info.append(dict(path=path,metric=reading(raw,q,y),raw=raw))
                outcomes[a] = info
            save(record,dict(lock=lock,views=rt.digest(rows),results=outcomes))
        obs = read(record)
        assert obs['lock']==lock and obs['views']==rt.digest(rows)
        result.append(digest(record))
        for a,info in obs['results'].items():
            assert len(info)==6
            print('SCREEN',i+1,a,'hit',sum(r['metric']['hit'] for r in info),
                  'path',score([r['path'] for r in info]),'alignment',
                  sum(r['path']['prefix']==r['metric']['generated_prefix'] for r in info),flush=True)
    once(root/'screen.lock.json',dict(anchors=lock,files=result,forwards=rt.forwards,
             generations=rt.generations,peak=torch.cuda.max_memory_reserved()))
