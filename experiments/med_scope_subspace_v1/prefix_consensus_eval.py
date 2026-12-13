"""Evaluate all locked arms on the same full denominators. No model selection."""
from collections import Counter
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_hard_budget import make_batch
from .directional_views_data import norm, prefix
from .directional_views_eval import event_metrics
from .g0_t1g import digest, read, save
from .prefix_consensus_screen import (ARMS, DEPLOY, candidates, initial_states, screened,
                                      train_rows)
from .prefix_direction_screen import describe, gold, path_scores, reading
from .prefix_direction_train import binding
from .runtime import load
from .scope_transfer import once
from .train_value import mounted

NEW = ('probe','outer_same','outer_cross','practice')
NEG = ('hold','style','restyle','extra','new_same','new_cross','outer_same','outer_cross')
FAMILIES = ('limited','form','dialogue','doubt')


def locked(root):
    job,previous,panel,links = screened(root)
    freezes = read(root/'fits.lock.json')
    assert freezes['screen']==digest(root/'screen.lock.json')
    assert freezes['records']==[binding(root,i,a,link) for i,link in enumerate(links) for a in ARMS]
    assert freezes['generations']==0
    return job,previous,panel


def combine(root,previous,panel):
    assert digest(previous/'evaluation.private.json')==read(previous/'evaluation.lock.json')['questions']
    assert digest(previous/'answers.lock.json')==read(previous/'results.lock.json')['answers']
    assert digest(previous/'evaluation.lock.json')==read(previous/'answers.lock.json')['questions']
    old = read(previous/'evaluation.private.json')
    all_pos = read(root/'test.private.json')
    all_neg = read(root/'neg.private.json')
    out = []
    for i,item in enumerate(panel):
        origin = item['bundle']
        native = origin['native']
        training = train_rows(root,item,i)
        assert len(old[i])==(36 if i==0 else 37)
        assert all(e['role']=='practice' for e in old[i][-6:])
        past = [dict(e,role='past') if e['role']=='probe' else e for e in old[i][:-6]]
        assert all(e['role']!='practice' for e in past)
        entire = candidates(root,previous,item,i)
        assert past[0]['row']==native
        seen = {norm(v['question']) for v in [*origin['train_ind'],*entire,native,*origin['fit']]}
        assert len(seen)==31
        for old_entry in past:
            q = old_entry['row']
            assert q['image_sha256']==native['image_sha256'] and q['owner']==origin['owner']
            t = norm(q['question'])
            if old_entry['role'] not in ('native','fit'):
                assert t not in seen
            seen.add(t)
        rows = list(past)
        for role,group in (('probe',all_pos[i]),('outer_same',all_neg[i][:2]),('outer_cross',all_neg[i][2:])):
            for j,question in enumerate(group):
                text = norm(question)
                assert text and text not in seen
                seen.add(text)
                new = dict(native,question=question,answer='' if role in NEG else native['answer'],
                           id=f'second-{i}-{role}-{j}',role=role)
                assert 'base_tokens' not in new
                rows.append(dict(role=role,number=j,row=new))
        rows.extend(dict(role='practice',number=j,row=q) for j,q in enumerate(training))
        out.append(rows)
    assert Counter(e['role'] for group in out for e in group)==dict(
        native=5,fit=20,official=19,held=10,hold=5,style=10,fresh=10,restyle=10,extra=10,
        past=40,new_same=10,new_cross=5,probe=40,outer_same=10,outer_cross=10,practice=30)
    once(root/'combined.private.json',out)
    once(root/'combined.lock.json',dict(fits=digest(root/'fits.lock.json'),
        questions=digest(root/'combined.private.json'),historical=digest(previous/'results.lock.json')))
    return out


def nets(rt,root,item,i):
    owner = item['bundle']['owner']
    start = initial_states(rt,root,item,i)
    states = dict(med=start['med'],mdu=rt.checkpoint('MDU',owner))
    for a in ARMS:
        states[a] = load(root/f's{i}.{a}.pt')
        assert rt.state_digest(states[a])==read(root/f'fit{i}.{a}.json')['fingerprint']
    assert tuple(states)==DEPLOY
    return ({a:rt.expert(owner,s).requires_grad_(False) for a,s in states.items()},
            {a:rt.state_digest(s) for a,s in states.items()})


def evaluate_one(rt,i,entry,expert):
    role = entry['role']
    scored = dict(entry,role='style') if role in NEG and role!='hold' else entry
    event,raw = event_metrics(scored,i,expert,None,rt)
    event['role'] = role
    if role=='probe':
        event['family'] = FAMILIES[entry['number']//2]
    row = entry['row']
    if role not in NEG:
        b = make_batch(rt,row)
        labels = gold(rt,b,row)
    clusters = {}
    for arm,result in event['arms'].items():
        value = raw[arm]
        token_key = tuple(value['tokens'])
        result['group'] = clusters.setdefault(token_key,len(clusters))
        if role in NEG:
            continue
        with mounted(rt,expert[arm]) as hook:
            result['path'] = describe(path_scores(rt,hook,b))
        metric = reading(value,row,labels)
        assert result['hit']==metric['hit'] and result['cap']==metric['cap']
        result.update(metric)
    return event,raw


def compare(old,r):
    for arm in ('med','mdu'):
        assert r['states'][arm]==old['states'][arm]
        assert r['raw'][arm]['tokens']==old['raw'][arm]['tokens']
        x,y = (record['event']['arms'][arm] for record in (r,old))
        assert all(x[k]==y[k] for k in ('hit','cap','same'))
        if y['kl'] is not None:
            assert abs(x['kl']-y['kl'])<1.e-8 and x['passes']==y['passes']


def practice_check(root,i,r):
    j = r['event']['number']
    trial = read(root/f'screen{i}.private.json')
    for a in DEPLOY:
        current = r['event']['arms'][a]
        if a=='med':
            expected = trial['records'][trial['selection']['selected'][j]]
            assert expected['raw']['tokens']==r['raw'][a]['tokens']
            assert expected['path']==current['path']
        if a in ARMS:
            assert read(root/f'fit{i}.{a}.json')['final_paths'][j]==current['path']


@torch.no_grad()
def evaluate(root):
    started = time.time()
    job,previous,panel = locked(root)
    queues = combine(root,previous,panel)
    rt = runtime_for(root,job,4000,1484)
    for group in queues:
        for entry in group:
            if entry['role'] in ('outer_same','outer_cross'):
                entry['row'] = prefix(rt,root,entry['row'])
    once(root/'evaluation.private.json',queues)
    once(root/'evaluation.lock.json',dict(combined=digest(root/'combined.lock.json'),
                                         questions=digest(root/'evaluation.private.json')))
    print('PREFIXES_READY',rt.generations,flush=True)
    seal = digest(root/'evaluation.lock.json')
    old_hashes = read(previous/'answers.lock.json')['files']
    ids,events = [],[]
    counts = Counter()
    historical = 0
    for i,(item,entries) in enumerate(zip(panel,queues,strict=True)):
        expert,states = nets(rt,root,item,i)
        for j,entry in enumerate(entries):
            path = root/f'e{i}-{j}.private.json'
            if not path.exists():
                evt,raw = evaluate_one(rt,i,entry,expert)
                save(path,dict(seal=seal,states=states,raw=raw,event=evt))
            r = read(path)
            evt = r['event']
            assert r['states']==states and r['seal']==seal
            assert (evt['index'],evt['number'],evt['role'])==(i,entry['number'],entry['role'])
            if evt['role'] not in NEW:
                src = previous/path.name
                assert old_hashes[historical+6*i]==digest(src)
                compare(read(src),r)
                historical += 1
            elif evt['role']=='practice':
                practice_check(root,i,r)
            counts[evt['role']] += 1
            events.append(evt)
            ids.append(digest(path))
            if len(events)%10==0:
                print('EVALUATED',len(events),rt.generations,flush=True)
        del expert
        print('GROUP_DONE',i+1,len(events),rt.generations,flush=True)
    assert historical==154 and len(events)==len(ids)==244 and counts['practice']==30
    assert len(list(root.glob('e*-*.private.json')))==244
    assert len(list(root.glob('*.base.private.json')))==20
    once(root/'answers.lock.json',dict(files=ids,questions=seal))
    runtime = dict(forwards=rt.forwards,generations=rt.generations,seconds=time.time()-started,
                   peak=torch.cuda.max_memory_reserved(),historical=historical)
    once(root/'result.private.json',dict(prereg=job['prereg'],events=events,runtime=runtime))
    once(root/'results.lock.json',dict(answers=digest(root/'answers.lock.json'),
                                       results=digest(root/'result.private.json')))
    print('COMPLETE',len(ids),rt.generations,flush=True)
