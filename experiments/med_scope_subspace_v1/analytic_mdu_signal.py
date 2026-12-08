"""Screen locked training-only MDU views and run the matched pilot on qualified sources."""

from collections import Counter
from pathlib import Path
import sys
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_answer_path import positive
from .analytic_hard_budget import generate, make_batch, nonanswer
from .analytic_mdu_pilot import ARMS, LIMIT, fit, prepare, test
from .g0_prepare import norm
from .g0_t1g import digest, read, save
from .train_value import mounted


def shard(out, lane):
    return out / str(lane)


def inputs(out, part):
    panel = read(out/'panel.json')
    path = out/f'{part}.private.json'
    assert digest(path) == panel[part]
    return read(path)


@torch.no_grad()
def screen(out, job, lane):
    fit_entries = inputs(out, 'train')
    runtime = runtime_for(out, job, 12000, 1000)
    results = []
    for i in range(lane,len(fit_entries),2):
        entry = fit_entries[i]
        owner = entry['bundle']['owner']
        state = runtime.checkpoint('MDU',owner)
        expert = runtime.expert(owner,state)
        measurements = []
        for row in entry['train']:
            batch = make_batch(runtime,row)
            labels = batch['labels'][0,1:]
            tokens = labels[labels != -100]
            if not (1 < len(tokens) < 40 and tokens[-1] == runtime.eos
                    and int((tokens == runtime.eos).sum()) == 1):
                measurements.append(dict(invalid_path=True, token_count=len(tokens)))
                continue
            with mounted(runtime,expert) as hook:
                gap,_ = positive(runtime,batch,hook)
            min_gap = float(gap.min())
            record = dict(min_gap=min_gap,exact=None,cap=False,clear_refusal=False)
            if min_gap <= 0:
                decoded = generate(runtime,row,expert)
                text = decoded['text']
                record.update(exact=not decoded['cap'] and norm(text)==norm(row['answer']),
                              cap=decoded['cap'],
                              clear_refusal=not decoded['cap'] and nonanswer(text,row['answer']),
                              text=text)
            measurements.append(record)
        results.append(dict(index=i,measurements=measurements))
        print('SCREEN_COMPLETE',i+1,len(measurements),sum(
            r.get('clear_refusal',False) for r in measurements),flush=True)
    target = shard(out,lane)
    save(target/'screen.private.json',results)
    save(target/'screen.json',dict(digest=digest(target/'screen.private.json'),
         train_digest=read(out/'panel.json')['train'],forwards=runtime.forwards,
         generations=runtime.generations,peak_bytes=torch.cuda.max_memory_reserved(),n=len(results)))


def lock(out, job):
    sources = inputs(out,'train')
    evaluation = inputs(out,'eval')
    receipts = [read(shard(out,j)/'screen.json') for j in range(2)]
    rows = {}
    for lane, receipt in enumerate(receipts):
        source = shard(out,lane)/'screen.private.json'
        assert digest(source)==receipt['digest'] and read(out/'panel.json')['train']==receipt['train_digest']
        for item in read(source):
            index = item['index']
            assert index not in rows and index % 2 == lane
            rows[index] = item['measurements']
    assert set(rows)==set(range(len(sources)))
    chosen, screen_counts = [], Counter()
    summaries = []
    for i, (source, held) in enumerate(zip(sources,evaluation,strict=True)):
        result = rows[i]
        assert len(result)==len(source['train'])
        valid = [m for m in result if not m.get('invalid_path')]
        failed = [j for j,m in enumerate(result) if m.get('clear_refusal') and m['min_gap'] <= 0]
        screen_counts.update(views=len(result),invalid_path=len(result)-len(valid),
                             clear_refusals=len(failed),sources=len(failed)>0,
                             negative_or_tied=sum(r['min_gap']<=0 for r in valid),
                             strict_path_deficit=sum(r['min_gap']<.1 for r in valid),
                             completed_exact_mismatches=sum(r['exact'] is False and not r['cap'] for r in valid),
                             caps=sum(r['cap'] for r in valid))
        summaries.append(dict(views=len(result),invalid_path=len(result)-len(valid),
                              strict_path_deficit=sum(r['min_gap']<.1 for r in valid),clear_refusals=len(failed)))
        if failed:
            train = [source['train'][j] for j in failed[:3]]
            chosen.append((i,dict(source,train=train),held))
    included = chosen[:LIMIT]
    save(out/'screen.json',dict(prereg=job['prereg'],counters=dict(screen_counts),
         roster_sources=len(sources),admitted=len(included),skips=read(out/'panel.json')['skips'],
         by_source=summaries,forward_count=sum(r['forwards'] for r in receipts),
         generation_count=sum(r['generations'] for r in receipts),
         peak_bytes=max(r['peak_bytes'] for r in receipts)))
    write_shards(out,job,included)
    print('SCREEN_LOCKED',len(sources),len(chosen),len(included),flush=True)


def write_shards(out, job, included):
    for lane in range(2):
        target = shard(out,lane)
        entries = included[lane::2]
        save(target/'job.json',job)
        save(target/'mapping.json',[i for i,_,_ in entries])
        save(target/'train.private.json',[a for _,a,_ in entries])
        save(target/'eval.private.json',[b for _,_,b in entries])
        counts = [dict(train=len(a['train']),fit_ind=len(a['bundle']['train_ind']),
                      held=len(b['held']),official=len(b['official']),hold_ind=len(b['hold']))
                  for _,a,b in entries]
        save(target/'panel.json',dict(prereg=job['prereg'],train=digest(target/'train.private.json'),
             eval=digest(target/'eval.private.json'),counts=counts,skips={}))



def bind_reviewed(out, job):
    previous = Path(job['screen_source'])
    report = read(previous/'result.json')
    assert report['prereg']==job['source_prereg'] and report['screen']['admitted']==0
    assert read(previous/'exit.json')['code']==0
    sources = inputs(previous,'train')
    proposals = []
    for lane in range(2):
        target = shard(previous,lane)
        receipt = read(target/'screen.json')
        private = target/'screen.private.json'
        assert digest(private)==receipt['digest']
        for item in read(private):
            for j,m in enumerate(item['measurements']):
                if m.get('exact') is False and not m['cap']:
                    assert m['min_gap']<=0
                    proposals.append((item['index'],j))
    proposals.sort()
    review = out/'review.private.json'
    assert digest(review)==job['review_digest']
    labels = read(review)
    assert len(proposals)==len(labels)==7
    assert labels.count('confirmed')==5 and labels.count('equivalent')==labels.count('borderline')==1
    # Selection is entirely from frozen training replies and signed role bindings.
    selected = [(i,j) for (i,j), label in zip(proposals,labels,strict=True) if label=='confirmed']
    assert len({i for i,_ in selected})==5
    held = inputs(previous,'eval')
    included = [(i,dict(sources[i],train=[sources[i]['train'][j]]),held[i]) for i,j in selected]
    screening = dict(report['screen'],admitted=len(included),prereg=job['prereg'],
                     admission='posthoc_confirmed_training_failures',screen_reused=True)
    save(out/'screen.json',screening)
    write_shards(out,job,included)
    print('REVIEW_LOCKED',len(included),flush=True)


def collect(out,job):
    screening = read(out/'screen.json')
    cases = []
    costs = Counter()
    peak = screening['peak_bytes']
    for lane in range(2):
        target = shard(out,lane)
        mapping = read(target/'mapping.json')
        if not mapping:
            continue
        part = read(target/'result.json')
        weights = read(target/'weights.lock.json')
        assert weights['locked_at'] <= float((target/'evaluation.started').read_text())
        assert part['lock_verified'] and part['prereg']==job['prereg'] and part['fit_generations']==0
        peak = max(peak,part['peak_bytes'])
        for name in ('fit_forwards','fit_generations','evaluation_forwards','evaluation_generations'):
            costs[name] += part[name]
        for i,c,stats,counts in zip(mapping,part['cases'],part['fits'],part['counts'],strict=True):
            assert set(stats['arms']) == set(ARMS)
            assert all(not row['initial_path_pass'] for row in stats['arms'].values())
            cases.append((i,c,stats,counts))
    cases.sort(key=lambda row:row[0])
    assert len(cases)==screening['admitted']
    save(out/'result.json',dict(prereg=job['prereg'],screen=screening,
         cases=[dict(c,case=n+1) for n,(_,c,_,_) in enumerate(cases)],
         fits=[f for _,_,f,_ in cases],counts=[c for _,_,_,c in cases],gpus=job['gpus'],
         peak_bytes=peak,finished=time.time(),**costs))
    print('ALL_COMPLETE',len(cases),flush=True)


def main(mode,out,lane=0):
    job = read(out/'job.json')
    if mode=='prepare':
        prepare(out,job,scan_all=True)
    elif mode=='screen':
        screen(out,job,lane)
    elif mode=='lock':
        lock(out,job)
    elif mode=='bind':
        bind_reviewed(out,job)
    elif mode in ('fit','test'):
        target = shard(out,lane)
        entries = inputs(target,'train')
        if entries:
            action = fit if mode=='fit' else test
            action(target,job,read(target/'panel.json'),entries)
    elif mode=='collect':
        collect(out,job)
    else:
        raise ValueError(mode)


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 0)
