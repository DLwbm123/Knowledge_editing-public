"""Locked owner-expert evaluation of the 69 existing events plus 30 new expressions."""
from collections import Counter
from pathlib import Path
import time

import torch

from .directional_views_data import prefix, norm
from .directional_views_eval import event_metrics, reference
from .g0_t1g import read, digest, save
from .null_multiview import (NEW, OLD, TARGETS, bind, check_file, runtime_for)
from .scope_transfer import once

ARMS = ('med','mdu',*OLD,*NEW)
NEW_ROLES = ('fresh','restyle','extra')
UNLABELLED = ('restyle','extra')


def checked(root):
    panel, archive, links = bind(root)
    lock = read(root/'weights.lock.json')
    assert lock['inputs'] == digest(root/'inputs.lock.json')
    assert lock['replay'] == digest(root/'replay.lock.json')
    assert read(root/'replay.lock.json')['same'] and lock['training'] == 0
    for (i,a), info in zip(TARGETS,lock['fits'],strict=True):
        t = check_file(root,i,a,panel[i],links[i])
        assert info == dict(index=i,arm=a,state=t['state'],trace=digest(root/f'fit{i}.{a}.json'))
    return panel,archive,links


def queries(root, panel):
    prior = Path(read(root/'job.json')['previous'])
    assert read(prior/'evaluation.lock.json')['panel'] == digest(prior/'evaluation.private.json')
    assert read(prior/'results.lock.json')['results'] == digest(prior/'results.json')
    old = read(prior/'evaluation.private.json')
    prior_events = read(prior/'results.json')['events']
    assert len(prior_events) == sum(map(len,old)) == 69
    new = read(root/'phrasing.private.json')
    combined = []
    for i, (item,group,novel) in enumerate(zip(panel,old,new,strict=True)):
        b = item['bundle']
        native = b['native']
        seen = {norm(q['question']) for q in [native,*b['fit'],item['hard'],*b['train_ind']]}
        assert len(seen) == 14
        assert group[0]['row'] == native
        for e in group:
            row = e['row']
            assert row['owner'] == native['owner'] and row['image_sha256'] == native['image_sha256']
            text = norm(row['question'])
            if e['role'] not in ('native','fit'):
                assert text not in seen
        seen.update(norm(e['row']['question']) for e in group)
        rows = list(group)
        for kind, questions in zip(NEW_ROLES, (novel['positive'],novel['negative'][:2],
                                               novel['negative'][2:]),strict=True):
            for j,text in enumerate(questions):
                assert norm(text) and norm(text) not in seen
                seen.add(norm(text))
                q = dict(native, question=text, role=kind,id=f'held-{i}-{kind}-{j}',
                         answer=native['answer'] if kind == 'fresh' else '')
                q.pop('base_tokens', None)
                rows.append(dict(role=kind,number=j,row=q))
        combined.append(rows)
    assert Counter(e['role'] for g in combined for e in g) == dict(
        native=5,fit=20,official=19,held=10,hold=5,style=10,fresh=10,restyle=10,extra=10)
    once(root/'test.private.json',combined)
    once(root/'test.lock.json',dict(weights=digest(root/'weights.lock.json'),
         queries=digest(root/'test.private.json'), previous=digest(prior/'evaluation.lock.json'),
         scores=digest(prior/'results.lock.json')))
    return combined, {(e['index'],e['role'],e['number']):e for e in prior_events}


def experts(rt, root, archive, links, item, i):
    owner = item['bundle']['owner']
    states = dict(med=rt.checkpoint('MED',owner),mdu=rt.checkpoint('MDU',owner))
    assert rt.state_digest(states['med']) == item['initial']
    for a in OLD + NEW:
        path = (archive if a in OLD else root)/f's{i}.{a}.pt'
        expected = links['states'][a] if a in OLD else read(root/f'fit{i}.{a}.json')['state']
        assert digest(path) == expected
        states[a] = torch.load(path,map_location='cpu',weights_only=True)
    assert tuple(states) == ARMS
    return ({a:rt.expert(owner,s).requires_grad_(False) for a,s in states.items()},
            {a:rt.state_digest(s) for a,s in states.items()})


def compare_history(event, old, legacy):
    i, role, j = event['index'], event['role'], event['number']
    if role in NEW_ROLES:
        return 0,0
    prior = old[i,role,j]
    legacy_records = reference(legacy,role,j)
    counts = sums = 0
    for arm in ('med','mdu','N0','N2'):
        cur = event['arms'][arm]
        if arm == 'N2':
            if not legacy_records:
                continue
            v = legacy_records['N2']
            hit = v['exact' if role in ('official','held') else 'hit']
            expected = v.get('base_kl')
        else:
            v = prior['arms'][arm]
            hit = v['hit']
            expected = v['kl']
            assert v['same'] == cur['same']
        assert cur['hit'] == hit and cur['cap'] == v['cap'], (i,role,j,arm)
        counts += 1
        if role in ('style','hold'):
            assert abs(cur['kl']-expected) < 1e-8, (i,role,j,arm)
            sums += 1
    return counts,sums


@torch.no_grad()
def evaluate(root):
    start = time.time()
    job = read(root/'job.json')
    panel, archive, links = checked(root)
    rows, old = queries(root, panel)
    print('EVAL_BOUND',sum(map(len,rows)),flush=True)
    rt = runtime_for(root,job,2000,812)
    for group in rows:
        for entry in group:
            if entry['role'] in UNLABELLED:
                entry['row'] = prefix(rt,root,entry['row'])
    once(root/'evaluation.private.json',rows)
    once(root/'evaluation.lock.json',dict(test=digest(root/'test.lock.json'),
         questions=digest(root/'evaluation.private.json')))
    seal = digest(root/'evaluation.lock.json')
    flags = kls = 0
    files, events = [], []
    for i, (item,group) in enumerate(zip(panel,rows,strict=True)):
        loaded, ids = experts(rt,root,archive,links[i],item,i)
        legacy = read(archive/f'case{i}.json')
        for j, entry in enumerate(group):
            path = root/f'e{i}-{j}.private.json'
            if not path.exists():
                # The two fresh negative sets share the no-reference style score.
                scored = dict(entry,role='style') if entry['role'] in UNLABELLED else entry
                result,raw = event_metrics(scored,i,loaded,None,rt)
                result['role'] = entry['role']
                save(path,dict(seal=seal,states=ids,raw=raw,event=result))
            obs = read(path)
            assert obs['seal'] == seal and obs['states'] == ids and set(obs['raw']) == set(ARMS)
            e = obs['event']
            assert (e['index'],e['role'],e['number']) == (i,entry['role'],entry['number'])
            a,b = compare_history(e,old,legacy)
            flags += a
            kls += b
            events.append(e)
            files.append(digest(path))
        print('GROUP',i+1,len(files),rt.generations,flags,kls,flush=True)
    assert len(files)==99 and flags==266 and kls==50
    assert len(list(root.glob('*.base.private.json')))==20
    once(root/'answers.lock.json',dict(questions=seal,files=files))
    info = read(root/'weights.lock.json')
    fit = read(root/'fit.exit.json')
    assert fit['code'] == 0
    timing = dict(history_flags=flags,history_kl=kls,generations=rt.generations,
                  training=info['training'],forwards=[info['forwards'],rt.forwards],
                  peak=max(info['peak'],torch.cuda.max_memory_reserved()),train_sec=fit['elapsed'],
                  eval_sec=time.time()-start, cache=[read(root/f'{i}.cache.json') for i in range(5)],
                  elapsed=time.time()-job['started'])
    once(root/'result.private.json',dict(prereg=job['prereg'],runtime=timing,events=events))
    once(root/'results.lock.json',dict(answers=digest(root/'answers.lock.json'),
         results=digest(root/'result.private.json')))
    print('COMPLETE',len(events),flags,kls,rt.generations,flush=True)
