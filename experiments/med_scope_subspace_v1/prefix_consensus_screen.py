"""Screen frozen MED on training prompts only. No held-out responses enter selection."""
from pathlib import Path

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .analytic_hard_budget import make_batch
from .directional_views_data import norm
from .g0_t1g import digest, read, save
from .prefix_consensus import algebra_check
from .prefix_direction_restore import inputs as original, PREREG as PREVIOUS
from .prefix_direction_screen import (describe, gold, path_scores, reading,
                                      train_rows as previous_rows)
from .scope_transfer import once
from .train_value import mounted

PREREG = 'cacf2f654685e97d2ed9965ee6d6f13030e8d2bd'
PROMPTS = dict(train='076c18a38e0ad7feba1e8a7159693082b5cce2f34bfe96b4a6541339b252e78c',
               test='d65accd1d6fadd965205f08dcccee5c41ebec81229636d6be6c34fed054efba0',
               neg='3ba8ee57061f36351be793b3db2f7efe91a31e8fbabbb948da1af4dd7728c94a')
ARMS = ('B','A','N','T')
DEPLOY = ('med','mdu',*ARMS)
TARGETS = [(i,a) for i in range(5) for a in ARMS]


def inputs(root):
    job = read(root/'job.json')
    previous = Path(job['previous'])
    assert job['prereg']==PREREG and read(previous/'job.json')['prereg']==PREVIOUS
    assert read(previous/'exit.json')['code']==0 and (previous/'bound.json').is_file()
    _,_,panel,links = original(previous)
    files = {k:digest(root/(k+'.private.json')) for k in PROMPTS}
    assert files==PROMPTS
    once(root/'bound.json',dict(prereg=PREREG,source=digest(previous/'bound.json'),
         training=digest(previous/'screen.lock.json'),prompts=files))
    return job,previous,panel,links


def candidates(root,previous,item,i):
    bundle = item['bundle']
    native = bundle['native']
    raw = read(root/'train.private.json')[i]
    assert len(raw)==12
    fresh = [dict(native,id=f'prompt2-{i}-{j}',role='train_eq',question=t)
             for j,t in enumerate(raw)]
    rows = fresh+previous_rows(previous,item,i)
    seen = {norm(r['question']) for r in [native,*bundle['fit'],*bundle['train_ind']]}
    for q in rows:
        text = norm(q['question'])
        assert text and text not in seen
        seen.add(text)
    return rows


def initial_states(rt,root,item,i):
    state = rt.checkpoint('MED',item['bundle']['owner'])
    assert rt.state_digest(state)==item['initial']
    return dict(med=state)


def classify(records):
    """Select wrongs in registered order, then hits in order of increasing margin."""
    assert len(records)==18
    wrong,correct = [],[]
    for k,r in enumerate(records):
        if r['metric']['hit']:
            correct.append(k)
        elif r['path']['minimum']<=0.:
            wrong.append(k)
    correct.sort(key=lambda k:(records[k]['path']['minimum'],k))
    chosen = (wrong[:4]+correct+wrong[4:])[:6]
    assert len(set(chosen))==len(chosen)
    return dict(wrong=wrong,selected=chosen)


def supported(groups):
    return (len(groups)==5 and all(len(g['selected'])==6 for g in groups)
            and sum(len(g['wrong'])>=2 for g in groups)>=2)


def train_rows(root,item,i):
    previous = Path(read(root/'job.json')['previous'])
    rows = candidates(root,previous,item,i)
    trial = read(root/f'screen{i}.private.json')
    assert trial['selection']==classify(trial['records'])
    picked = [rows[j] for j in trial['selection']['selected']]
    assert len(picked)==6
    return picked


def screened(root):
    obj = inputs(root)
    s = read(root/'screen.lock.json')
    assert s['bound']==digest(root/'bound.json') and s['support']
    assert s['files']==[digest(root/f'screen{i}.private.json') for i in range(5)]
    groups = [classify(read(root/f'screen{i}.private.json')['records']) for i in range(5)]
    assert s['groups']==groups and supported(groups)
    return obj


@torch.no_grad()
def screen(root):
    job,previous,panel,_ = inputs(root)
    cpu = algebra_check()
    print('ALGEBRA',cpu,flush=True)
    rt = runtime_for(root,job,150,90)
    lock = digest(root/'bound.json')
    files,groups = [],[]
    for i,item in enumerate(panel):
        path = root/f'screen{i}.private.json'
        rows = candidates(root,previous,item,i)
        owner = item['bundle']['owner']
        state = initial_states(rt,root,item,i)['med']
        if not path.exists():
            expert = rt.expert(owner,state).requires_grad_(False)
            info = []
            tokens = []
            for q in rows:
                batch = make_batch(rt,q)
                y = gold(rt,batch,q)
                raw = decode(rt,q,expert)
                with mounted(rt,expert) as hook:
                    gap = describe(path_scores(rt,hook,batch))
                info.append(dict(path=gap,metric=reading(raw,q,y),raw=raw))
                tokens.append(tuple(y))
            assert len(set(tokens))==1
            s = classify(info)
            save(path,dict(lock=lock,views=rt.digest(rows),records=info,selection=s,
                           chosen_views=rt.digest([rows[k] for k in s['selected']])))
        record = read(path)
        assert record['views']==rt.digest(rows) and record['lock']==lock
        info = record['records']
        old = previous/f'screen{i}.private.json'
        assert digest(old)==read(previous/'screen.lock.json')['files'][i]
        for x,y in zip(info[12:],read(old)['results']['med'],strict=True):
            assert x['raw']['tokens']==y['raw']['tokens'] and x['path']==y['path']
            assert x['metric']==y['metric']
        assert record['selection']==classify(info)
        groups.append(record['selection'])
        files.append(digest(path))
        print('SCREEN',i+1,'wrong',len(groups[-1]['wrong']),
              'alignment',sum(q['metric']['generated_prefix']==q['path']['prefix']
                              for q in info),flush=True)
    once(root/'screen.lock.json',dict(bound=lock,files=files,cpu=cpu,groups=groups,
         support=supported(groups),forwards=rt.forwards,generations=rt.generations,
         peak=torch.cuda.max_memory_reserved()))
    print('SUPPORT',supported(groups),flush=True)
