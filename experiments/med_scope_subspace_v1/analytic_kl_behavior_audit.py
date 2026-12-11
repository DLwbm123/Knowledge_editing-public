"""Audit frozen independent questions and preserve legacy locality decisions."""

from collections import Counter
from pathlib import Path
import random
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_hard_budget import CAP, make_batch
from .analytic_protection_coverage import hold_metrics
from .analytic_qcqp_scale import file_for
from .analytic_single_core import seed_for, teacher
from .g0_t1g import digest, norm, read, save
from .train_value import mounted

ARMS = ('base', 'med', 'mdu', 'A1', 'B', 'N', 'D')
GRID = (.0005, .001, .002, .005)
ALARM = 1e-6


def source_key(item):
    native = item['bundle']['native']
    task = item['task']
    return (native['source_sha256'], native['image_sha256'], native['id'],
            task['edit_id'], task['seed'])


def bind(job):
    previous, current = Path(job['historical']), Path(job['scale'])/'0'
    locked = read(previous/'weights.lock.json')
    panel = read(previous/'panel.json')
    current_panel = read(current/'panel.json')
    current_lock = read(current/'weights.lock.json')
    assert locked['train']==panel['train'] and locked['eval']==panel['eval']
    assert current_lock['panel']==digest(current/'panel.json')
    assert panel['eval']==current_panel['eval']==digest(previous/'eval.private.json')
    assert read(previous/'exit.json')['code']==0
    assert read(current.parent/'exit.json')['status']=='COMPLETE'
    independent = read(current.parent/'1'/'panel.json')
    assert independent['n']==20 and read(current.parent/'decision.json')['admit'] is False

    items = read(file_for(current,'train'))
    historical = {source_key(item):(i,item) for i,item in enumerate(read(file_for(previous,'train')))}
    assert len(historical)==len(items)==5
    by_source = {source_key(item):rec for item,rec in zip(
                 read(file_for(previous,'train')),read(file_for(previous,'eval')),strict=True)}
    records, denominators = [], Counter()
    for idx,item in enumerate(items):
        old_index,old = historical[source_key(item)]
        assert old==item
        rec = by_source[source_key(item)]
        legacy = read(current/f'case{idx}.json')
        old_result = read(previous/f'case{old_index}.json')
        bundle = item['bundle']
        native = bundle['native']
        hold, = rec['hold']
        protection = [*bundle['train_ind'],hold]
        assert [r['role'] for r in protection]==['train_ind','train_ind','hold_ind']
        assert all(r['image_sha256']==native['image_sha256'] and r['relation']=='independent'
                   and r['base_tokens'] for r in protection)
        assert len({norm(r['question']) for r in protection})==len(protection)==3
        paths = {}
        for folder,number,weights,names in [
                (previous,old_index,locked,('A0','A1')), (current,idx,current_lock,('B','N','D'))]:
            for name in names:
                f = folder/f's{number}.{name}.pt'
                info = read(folder/f'fit{number}.{name}.json')
                hashed = digest(f)
                assert hashed==weights['states'][number][name]==info['state']
                paths[name] = str(f)
        for group,rows in legacy['events'].items():
            denominators[group] += len(rows)
        for row in legacy['protected']:
            denominators[row['role']]+=1
        held_rows = [r for r in legacy['protected'] if r['role']=='hold_ind']
        official = {name:[r['arms'][name]['exact'] for r in legacy['events']['official']]
                    for name in ('med','mdu','B','N','D')}
        official['A1'] = [r['arms']['A1']['exact'] for r in old_result['events']['official']]
        assert len(official['A1'])==len(official['med'])==len(rec['official'])
        expected = {a:hold_metrics(held_rows,a)['passes'] for a in ('med','mdu','B','N','D')}
        for a in expected:
            assert (expected[a] and legacy['locality'][a]['keep'])==legacy['locality'][a]['passes']
        records.append(dict(item=item,rows=protection,paths=paths,legacy=legacy,
                            old_result=old_result,official=official,expected=expected))
    assert denominators==dict(official=18,held=10,native=5,fit=20,hold_ind=5)
    counts = {a:dict(official=sum(sum(r['official'][a]) for r in records),
                     locality=sum(r['legacy']['locality'][a]['passes'] for r in records))
              for a in ('med','mdu','B','N','D')}
    assert [(counts[a]['official'],counts[a]['locality']) for a in ('med','mdu','B','N','D')]==[
        (13,5),(14,1),(15,4),(17,3),(18,2)]
    return records,dict(denominators=dict(denominators),historical_counts=counts,verified_refresh_states=15,
                        verified_archived_states=10,independent_commitment_count=independent['n'])


def measure(logs, tokens, arm):
    base, med, edited = (logs[k] for k in ('base','med',arm))
    assert base.shape==med.shape==edited.shape and base.ndim==2 and len(tokens)==len(base)
    q, p0, p = (v.exp() for v in (base,med,edited))
    legacy = (q*(base-edited)).sum(-1)
    start = (q*(base-med)).sum(-1)
    direct = (p0*(med-edited)).sum(-1)
    tv = .5*(p-p0).abs().sum(-1)
    delta = legacy-start
    cancel = delta-(q*(med-edited)).sum(-1)
    top = med.argmax(-1,keepdim=True)
    competitors = edited.scatter(-1,top,-torch.inf)
    margin = edited.gather(-1,top).squeeze(-1)-competitors.amax(-1)
    base_token_delta = (p-p0).gather(-1,tokens[:,None]).squeeze(-1)
    return dict(base_kl=float(legacy.mean()),med_base_kl=float(start.mean()),
                delta_base_kl=float(legacy.mean()-start.mean()),med_edit_kl=float(direct.mean()),
                tv=float(tv.mean()),top1_changes=int((edited.argmax(-1)!=top.squeeze(-1)).sum()),
                cancellation_max=float(cancel.abs().max()),
                positions=dict(delta_kl=delta.tolist(),base_kl=legacy.tolist(),med_edit_kl=direct.tolist(),
                               med_token_margin=margin.tolist(),base_token_delta=base_token_delta.tolist()))


@torch.no_grad()
def distributions(runtime,row,experts,batch):
    logs = {}
    expected = torch.tensor([v for v in row['base_tokens'] if v!=runtime.eos],device=runtime.device)
    for arm in ARMS:
        if arm=='base':
            y,tokens = teacher(runtime,batch)
        else:
            with mounted(runtime,experts[arm]) as hook:
                y,tokens = teacher(runtime,batch,hook)
        assert torch.equal(tokens,expected)
        logp = y.double().log_softmax(-1)
        assert torch.isfinite(logp).all()
        assert torch.allclose(logp.exp().sum(-1),torch.ones_like(logp[:,0]),atol=1e-12,rtol=0)
        logs[arm] = logp
    return dict(tokens=len(expected),vocabulary=logs['base'].shape[-1],
                arms={arm:measure(logs,expected,arm) for arm in ARMS})


def boolean_flags(raw,row,base_text):
    text = norm(raw['answer'])
    cap = len(raw['tokens'])>=128
    return dict(hit=bool(text and text==norm(row['answer']) and not cap),
                agrees_base=bool(text and text==norm(base_text) and not cap),cap=cap,empty=not bool(text))


def readout(runtime,record,index,blind):
    item = record['item']
    owner = item['bundle']['owner']
    task = item['task']
    assert (task['edit_id'],task['seed'])==(runtime.by_order[owner]['edit_id'],runtime.by_order[owner]['seed'])
    med = runtime.checkpoint('MED',owner)
    assert runtime.state_digest(med)==item['initial']
    states = {a:torch.load(path,map_location='cpu',weights_only=True) for a,path in record['paths'].items()}
    assert runtime.state_digest(states['A0'])==runtime.state_digest(runtime.checkpoint('MDU',owner))
    states['mdu'] = states.pop('A0')
    states['med'] = med
    experts = {a:runtime.expert(owner,state) for a,state in states.items()}
    held, = [r for r in record['legacy']['protected'] if r['role']=='hold_ind']
    old_held, = [r for r in record['old_result']['protected'] if r['role']=='hold_ind']
    result, ledger = [], []
    for ordinal,row in enumerate(record['rows']):
        hold = row['role']=='hold_ind'
        batch = make_batch(runtime,row,'base')
        scores = distributions(runtime,row,experts,batch)
        scores['role'] = row['role']
        if hold:
            repeat = distributions(runtime,row,experts,make_batch(runtime,row,'base'))
            scores['repeat_error'] = max(
                abs(scores['arms'][a][k]-repeat['arms'][a][k]) for a in ARMS
                for k in ('base_kl','med_base_kl','delta_base_kl','med_edit_kl','tv'))
            assert scores['repeat_error']<=ALARM
            scores['replay_error'] = max(abs(scores['arms'][a]['base_kl']-old['base_kl'])
                 for a,old in {**held['arms'],'A1':old_held['arms']['A1']}.items())
            assert scores['replay_error']<=ALARM
            base_answer = runtime.runtime.adapter.tokenizer.decode(row['base_tokens'],skip_special_tokens=True)
            behavior = {'base':dict(answer=base_answer,tokens=row['base_tokens'])}
            for arm in ARMS[1:]:
                runtime.seed(seed_for(row))
                behavior[arm] = runtime.generate(row,experts[arm])
            flags = {a:boolean_flags(raw,row,base_answer) for a,raw in behavior.items()}
            for a,old in {**held['arms'],'A1':old_held['arms']['A1']}.items():
                assert all(flags[a][k]==old[k] for k in ('hit','agrees_base','cap'))
                original = record['expected'][a] if a!='A1' else record['old_result']['locality'][a]['passes']
                now = scores['arms'][a]['delta_base_kl']<=CAP and (
                    flags[a]['agrees_base']>=flags['med']['agrees_base'])
                assert original==now
            pairs = {f'{a}_vs_{b}':dict(raw_same=behavior[a]['answer']==behavior[b]['answer'],
                     norm_same=norm(behavior[a]['answer'])==norm(behavior[b]['answer']))
                     for i,a in enumerate(ARMS) for b in ARMS[:i]}
            scores.update(r0=held['route_owner'],behavior=flags,pairs=pairs,
                          threshold_pass={a:[scores['arms'][a]['delta_base_kl']<=q and
                              flags[a]['agrees_base']>=flags['med']['agrees_base'] for q in GRID] for a in ARMS})
            # No arm identities, metrics or filenames enter the blinded review packet.
            texts = sorted({norm(y['answer']) for y in behavior.values()})
            random.Random(20261211+index).shuffle(texts)
            blind.append(dict(source=index,question=row['question'],reference=row['answer'],
                options=[dict(label=i+1,output=next(y['answer'] for y in behavior.values() if norm(y['answer'])==x))
                         for i,x in enumerate(texts)],train_questions=[v['question'] for v in record['rows'][:2]]))
            responses = {a:dict(answer=y['answer'],tokens=y['tokens'],
                                blind_label=texts.index(norm(y['answer']))+1)
                         for a,y in behavior.items()}
        else:
            scores['replay_error'] = max(abs(scores['arms'][a]['delta_base_kl']-
              record['legacy']['costs'][a]['terminal_training_kl'][5+ordinal]) for a in ('B','N','D'))
            assert scores['replay_error']<=ALARM
            responses = None
        ledger.append(dict(source=index,role=row['role'],query=row['id'],image_hash=row['image_sha256'],
                           prompt_hash=runtime.digest(row['question']),prefix_hash=runtime.digest(row['base_tokens']),
                           weights={a:runtime.state_digest(state) for a,state in states.items()},
                           responses=responses))
        result.append(scores)
    return dict(source=index,queries=result,official=record['official']),ledger


def run(out):
    start = time.monotonic()
    job = read(out/'job.json')
    rows,p0 = bind(job)
    save(out/'p0.json',p0)
    runtime = runtime_for(out,job,500,50)
    blind, cases, ledger = [], [], []
    for idx,row in enumerate(rows,1):
        result, private = readout(runtime,row,idx,blind)
        ledger.extend(private)
        cases.append(result)
        print('AUDITED_SOURCE',idx,flush=True)
    save(out/'blind.private.json',blind)
    save(out/'ledger.private.json',dict(queries=ledger,decode=runtime.runtime.generation_config))
    save(out/'readout.json',dict(p0=p0,thresholds=GRID,cases=cases,seconds=time.monotonic()-start,
                                 forwards=runtime.forwards,generated=runtime.generations,
                                 peak_reserved_bytes=torch.cuda.max_memory_reserved()))
    print('AUDIT_COMPLETE',flush=True)
