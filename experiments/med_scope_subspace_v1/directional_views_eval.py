"""Inspect test rows only after every trained state has been sealed."""
from collections import Counter
from pathlib import Path
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .analytic_hard_budget import make_batch
from .analytic_qcqp_scale import evaluation, file_for
from .analytic_single_core import teacher, kl
from .directional_views import METHODS
from .directional_views_data import sources, training_set, prefix, norm
from .directional_views_run import check_trial
from .g0_t1g import read, save, digest
from .scope_transfer import once
from .train_value import mounted

HISTORY = ('med','mdu','N0','D0')
ARMS = (*HISTORY,*METHODS)
NEG = ('hold','style')


def locked(root):
    lock = read(root/'weights.lock.json')
    assert lock['training']==digest(root/'train.lock.json') and lock['generations']==0
    panel = training_set(root)
    for i,item in enumerate(panel):
        case = root/f'{i}.case.lock.json'
        assert lock['cases'][i]==digest(case)
        assert read(case)['files']=={m:digest(root/f'{i}-{m}.fit.json') for m in METHODS}
        for method in METHODS:
            check_trial(root,i,method,item)
    return panel


def test_panel(root):
    panel = locked(root)
    inputs = read(root/'input.lock.json')
    assert inputs['hidden']==digest(root/'hidden.private.json')
    hidden = read(root/'hidden.private.json')
    _,previous = sources(root)
    out = previous/'1'
    assert inputs['source']==digest(out/'panel.json')
    originals = read(file_for(out,'train'))
    held = evaluation(previous,'1',read(out/'panel.json'),originals)
    manifest = []
    for i,(item,test,added) in enumerate(zip(panel,held,hidden,strict=True)):
        b = item['bundle']
        positive = [b['native'],*b['fit'],item['hard']]
        seen = {norm(q['question']) for q in positive+item['extra']+b['train_ind']}
        assert len(seen)==12
        assert len(test['hold'])==1 and len(test['held'])==len(added)==2
        entries = []
        for group,rows in [('native',[b['native']]),('fit',b['fit']),('official',test['official']),
                           ('held',test['held']),('hold',test['hold']),('style',added)]:
            for j,q in enumerate(rows):
                assert q['image_sha256']==b['native']['image_sha256'] and q['owner']==b['owner']
                text = norm(q['question'])
                if group not in ('native','fit'):
                    assert text not in seen,(i,group,j)
                if group=='style':
                    assert text not in {norm(r['question']) for r in
                                        test['hold']+test['official']+test['held']}
                entries.append(dict(role=group,number=j,row=q))
        manifest.append(entries)
    assert Counter(v['role'] for entries in manifest for v in entries)==dict(
        native=5,fit=20,official=19,held=10,hold=5,style=10)
    once(root/'eval.private.json',manifest)
    once(root/'eval.lock.json',dict(weights=digest(root/'weights.lock.json'),
        tests=digest(root/'eval.private.json'),history=digest(out/'weights.lock.json')))
    return panel,manifest,out


def nets(rt,root,archive,item,index):
    owner = item['bundle']['owner']
    states = {'med':rt.checkpoint('MED',owner),'mdu':rt.checkpoint('MDU',owner)}
    assert rt.state_digest(states['med'])==item['initial']
    history = read(archive/'weights.lock.json')['states'][index]
    for arm in ('N0','D0'):
        path = archive/f's{index}.{arm}.pt'
        assert digest(path)==history[arm]
        states[arm] = torch.load(path,map_location='cpu',weights_only=True)
    for arm in METHODS:
        path = root/f'{index}-{arm}.pt'
        assert digest(path)==read(root/f'{index}-{arm}.fit.json')['weights']
        states[arm] = torch.load(path,map_location='cpu',weights_only=True)
    return ({k:rt.expert(owner,v).requires_grad_(False) for k,v in states.items()},
            {k:rt.state_digest(v) for k,v in states.items()})


def reference(legacy,role,j):
    if role=='style':
        return None
    if role in ('official','held'):
        return legacy['events'][role][j]['arms']
    key = 'hold_ind' if role=='hold' else role
    return [r for r in legacy['protected'] if r['role']==key][j]['arms']


def event_metrics(event,owner,experts,source,rt,*,audit_archive=None):
    q,role,j = event['row'],event['role'],event['number']
    negative = role in NEG
    if negative:
        batch = make_batch(rt,q,'base')
        base,t = teacher(rt,batch)
        assert q['base_tokens'][-1]==rt.eos and t.tolist()==q['base_tokens'][:-1]
        if not torch.equal(base.argmax(-1),t):
            # A historical, already frozen reference can differ from the current
            # full-pass argmax. Only the explicitly bound archive can be audited.
            assert role=='hold' and source is None and audit_archive is not None
            audit_archive(q,batch,base,t)
        ref = base.double().log_softmax(-1)
    observed,raw = {},{}
    for arm,expert in experts.items():
        value = None
        if negative:
            with mounted(rt,expert) as hook:
                z,tokens = teacher(rt,batch,hook)
            assert torch.equal(t,tokens)
            value = float(kl(z.double(),ref))
        raw[arm] = response = decode(rt,q,expert)
        text = norm(response['answer'])
        capped = len(response['tokens'])>=128
        assert capped or response['eos']
        hit = (not capped and bool(text) and text==norm(q['answer'])) if role!='style' else None
        same = None if not negative else (not capped and response['tokens']==q['base_tokens'])
        observed[arm] = dict(cap=capped,hit=hit,same=same,kl=value)
        if arm in HISTORY and source is not None:
            check = source[arm]
            assert hit==check['exact' if role in ('official','held') else 'hit']
            assert capped==check['cap']
            if negative:
                assert abs(value-check['base_kl'])<1e-8
    for arm,rec in observed.items():
        if negative:
            rec['delta'] = rec['kl']-observed['med']['kl']
            rec['new_change'] = observed['med']['same'] and not rec['same']
            rec['damaged'] = (role=='hold' and (observed['med']['hit'] or observed['mdu']['hit'])
                              and not rec['hit'])
            rec['passes'] = (rec['delta']<=.001 and not rec['cap'] and not rec['new_change']
                              and not rec['damaged'])
    style = q.get('family') if role=='held' else None
    if role=='held':
        assert style in ('modal_record_holdout','context_record_holdout')
    return dict(index=owner,role=role,number=j,family=style,arms=observed),raw


@torch.no_grad()
def run(root):
    started = time.time()
    job = read(root/'job.json')
    panel,manifest,archive = test_panel(root)
    rt = runtime_for(root,job,1000,570)
    for entries in manifest:
        for rec in entries:
            if rec['role']=='style':
                rec['row'] = prefix(rt,root,rec['row'])
    once(root/'evaluation.private.json',manifest)
    once(root/'evaluation.lock.json',dict(tests=digest(root/'eval.lock.json'),
                                         panel=digest(root/'evaluation.private.json')))
    events,ledger = [],[]
    seal = digest(root/'evaluation.lock.json')
    for i,(item,entries) in enumerate(zip(panel,manifest,strict=True)):
        experts,states = nets(rt,root,archive,item,i)
        old = read(archive/f'case{i}.json')
        for k,event in enumerate(entries):
            name = root/f'e{i}-{k}.private.json'
            if not name.exists():
                ref = reference(old,event['role'],event['number'])
                public,raw = event_metrics(event,i,experts,ref,rt)
                save(name,dict(seal=seal,states=states,raw=raw,event=public))
            obs = read(name)
            assert obs['seal']==seal and obs['states']==states
            row = obs['event']
            assert (row['index'],row['role'],row['number'])==(i,event['role'],event['number'])
            assert all(len(obs['raw'][k]['tokens']) for k in ARMS)
            events.append(row)
            ledger.append(digest(name))
        print('OBSERVED',i+1,len(events),rt.generations,rt.forwards,flush=True)
    assert len(events)==69 and sum(v['role']!='style' for v in events)*4==236
    once(root/'answers.lock.json',dict(inputs=seal,events=ledger))
    trial = [[check_trial(root,i,arm,item)['summary'] for arm in METHODS]
             for i,item in enumerate(panel)]
    timing = read(root/'weights.lock.json')
    pre = read(root/'train.lock.json')
    actual = dict(prefix=pre['generations'],training=timing['generations'],evaluation=rt.generations,
                  forwards=[pre['forwards'],timing['forwards'],rt.forwards],
                  peak=max(pre['peak'],timing['peak'],torch.cuda.max_memory_reserved()),
                  elapsed=time.time()-job['started'],training_seconds=timing['worker'],
                  eval_seconds=time.time()-started)
    result = dict(prereg=job['prereg'],events=events,fit=trial,runtime=actual,
                  cache=[read(root/f'{i}.case.lock.json')['cache'] for i in range(5)])
    once(root/'results.json',result)
    once(root/'results.lock.json',dict(answers=digest(root/'answers.lock.json'),
                                       results=digest(root/'results.json')))
    print('COMPLETE',len(events),actual,flush=True)
