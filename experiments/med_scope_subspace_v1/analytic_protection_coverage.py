"""A fixed-metric 2×2 for solver and fitted locality coverage."""
from collections import defaultdict
from pathlib import Path
import sys
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_answer_path import greedy, select_data
from .analytic_budget_projection import Budgeted, MAX_STEPS, SCALES, check_projection
from .analytic_hard_budget import CAP, evaluate, make_batch, nonanswer
from .analytic_single_core import kl, seed_for, teacher
from .finalize_expansion import split_independent
from .g0_prepare import norm
from .g0_t1g import digest, read, save
from .train_value import mounted


PARAPHRASES = (
    (
        ('modality', 'Identify the imaging modality used to produce the study shown.',
         'By what imaging modality was the displayed study acquired?'),
        ('ventricle', 'Does this image show the ventricles?',
         'Can the ventricles be seen on this image?'),
    ),
    (
        ('color', 'What is the visible color of the lung in this image?',
         'What color does the depicted lung appear?'),
        ('circulatory', 'Which visible organ or organs are part of the circulatory system?',
         'Among the organs depicted here, which belong to the circulatory system?'),
    ),
)


def new_views(bundle, templates, occupied):
    added = ([],[])
    for parent,(predicate,*questions) in zip(bundle['train_ind'],templates,strict=True):
        assert predicate in norm(parent['question'])
        for i,question in enumerate(questions):
            normalized=norm(question)
            assert normalized not in occupied
            occupied.add(normalized)
            row=dict(parent,id=f"{parent['id']}-coverage-{i}",question=question,
                     role='train_ind' if i==0 else 'hold_ind')
            del row['base_tokens']
            added[i].append(row)
    return added


def bind_panels(job):
    old=Path(job['previous'])
    expansion=Path(job['expansion'])
    frozen=expansion/'extended_candidate_manifest.private.json'
    draftfile=expansion/'expansion.private.json'
    labels=expansion/'llm_review/results.private.json'
    for p,k in ((frozen,'manifest_digest'),(draftfile,'draft_digest'),(labels,'review_digest')):
        assert digest(p)==job[k]
    final=read(frozen)
    draft=read(draftfile)
    reviewed=read(labels)['negative']['decisions']
    original=[r for r in final['rows'] if r.get('owner') in final['stage1_owners']]
    independent=[r for r in draft['negatives'] if reviewed.get(r['review_id'])=='independent']
    pool=defaultdict(list)
    for row,role in split_independent(independent,original):
        if role=='train':
            pool[row['owner']].append(row)

    result=[]
    occupied_by_image=defaultdict(set)
    for r in final['rows']:
        occupied_by_image[r['image_sha256']].add(norm(r['question']))
    for lane in range(2):
        b,screen,_=select_data(job,lane)
        forb=occupied_by_image[b['native']['image_sha256']] | {norm(b['held']['question'])}
        fit,hold=new_views(b,PARAPHRASES[lane],forb)
        result.append(dict(kind='phrasing',bundle=b,screen=screen,fit=fit,hold=hold))

    frozen_roster=read(old/'roster.private.json')
    fit_lock=read(old/'fit_lock.json')
    used={x['bundle']['native']['image_sha256'] for x in result}
    for k,b in enumerate(frozen_roster):
        prior=old/f'held{k}.json'
        image=b['native']['image_sha256']
        owner=b['owner']
        if k in fit_lock['indices'] or image in used or not prior.is_file():
            continue
        observed=read(prior)
        if observed['cap'] or not nonanswer(observed['text'],b['held']['answer']):
            continue
        train=sorted(pool[owner],key=lambda x:x['query_id'])
        if len(train)<3 or {f"{owner}-{r['query_id']}" for r in train[:2]}!={r['id'] for r in b['train_ind']}:
            continue
        other=train[2]
        occupied=occupied_by_image[image] | {norm(b['held']['question'])}
        assert other['image_sha256']==image and norm(other['question']) not in occupied
        tokens=other['base_continuation']['raw_token_ids']
        assert 0<len(tokens)<1024
        row=dict(b['train_ind'][0],id=f"{owner}-{other['query_id']}",question=other['question'],
                 answer=other['gold_answer'],base_tokens=tokens)
        result.append(dict(kind='proposition',bundle=b,screen=dict(held_med=observed),fit=[row],hold=[]))
        used.add(image)
        if len(result)==4:
            break
    assert len(result)==4
    assert [x['kind'] for x in result]==['phrasing']*2+['proposition']*2
    return result


def freeze_prefixes(runtime,entry):
    dropped=[]
    runtime.allow_base_generation=True
    try:
        for role in ('fit','hold'):
            admitted=[]
            for row in entry[role]:
                if 'base_tokens' in row:
                    admitted.append(row)
                    continue
                runtime.seed(seed_for(row))
                answer=runtime.base_answer(row)
                ids=answer['tokens']
                if len(ids)>=128 or not any(t!=runtime.eos for t in ids):
                    dropped.append(role)
                    continue
                admitted.append(dict(row,base_tokens=ids))
            entry[role]=admitted
    finally:
        runtime.allow_base_generation=False
    return dropped


class Coverage(Budgeted):
    def append_constraints(self, rows):
        self.set_point(self.start)
        for row in rows:
            batch=make_batch(self.runtime,row,'base')
            with torch.no_grad():
                base=teacher(self.runtime,batch)[0].double().log_softmax(-1)
                with mounted(self.runtime,self.expert) as hook:
                    current=teacher(self.runtime,batch,hook)[0]
                anchor=float(kl(current.double(),base))
            self.constraints.append((batch,base,anchor,True))
            self.labels.append(f'ind{sum(x[-1] for x in self.constraints)}')
        self.order=sorted(range(len(self.constraints)),key=lambda j:not self.constraints[j][-1])
        self.cached.clear()
        assert len(self.constraints)<=10


def hold_metrics(rows, name):
    values=[v['arms'][name] for v in rows]
    base=[v['arms']['med'] for v in rows]
    change=[x['base_kl']-y['base_kl'] for x,y in zip(values,base,strict=True)]
    same_kept=all(x['agrees_base']>=y['agrees_base'] for x,y in zip(values,base,strict=True))
    same=sum(v['agrees_base'] for v in values)
    hits=sum(v['hit'] for v in values)
    return dict(n=len(rows),delta=change,same=same,exact_reference=hits,
                passes=(max(change,default=0.)<=CAP and same_kept) if rows else None)


def run_case(runtime,entry,case):
    started=time.monotonic()
    fstart=runtime.forwards
    bundle,screen=entry['bundle'],entry['screen']
    owner=bundle['owner']
    med=runtime.checkpoint('MED',owner)
    row=bundle['held']
    solver=Coverage(runtime,bundle,med)
    fisher=solver.fisher
    damping=solver.damping
    states,fit={'med':med},{}
    for coverage in ('original','expanded'):
        if coverage=='expanded':
            solver.append_constraints(entry['fit'])
        for arm in ('scalar','projected'):
            key=f'{coverage}_{arm}'
            solver.use_projection=arm=='projected'
            solver.project_log=[]
            states[key],fit[key]=solver.walk(row,SCALES,fine=True,max_steps=MAX_STEPS)
            if arm=='projected':
                assert len(solver.project_log)==len(fit[key]['iterations'])
                assert solver.project_log and solver.project_log[0]['fd'] is not None
                fit[key]['projection']=solver.project_log
            else:
                assert not solver.project_log
            assert solver.fisher is fisher and solver.damping==damping
            print('ARM_COMPLETE',case,key,len(fit[key]['iterations']),flush=True)
    extended=dict(bundle,hold_ind=bundle['hold_ind']+entry['hold'])
    observed=evaluate(runtime,extended,screen,states)
    route,= [r['route_owner'] for r in observed if r['role']=='held']
    held=[r for r in observed if r['role']=='hold_ind']
    original_n=len(bundle['hold_ind'])
    assert route and len(held)==original_n+len(entry['hold'])
    greedy_out={k:greedy(runtime,runtime.expert(owner,s),row) for k,s in states.items()}
    result={}
    for name in states:
        t0=sum(r['arms'][name]['hit'] for r in observed if r['role']=='native')
        fit_hits=sum(r['arms'][name]['hit'] for r in observed if r['role']=='fit')
        h=hold_metrics(held[:original_n],name)
        phrasing=hold_metrics(held[original_n:],name)
        g=greedy_out[name]
        assert g['exact']==next(r['arms'][name]['hit'] for r in observed if r['role']=='held')
        result[name]=dict(output=g,t0=t0,fit=fit_hits,held=h,phrase_held=phrasing,
                          passed=g['exact'] and t0==1 and fit_hits==4 and h['passes'],
                          passed_also_phrase=(g['exact'] and t0==1 and fit_hits==4 and h['passes']
                                              and phrasing['passes']) if phrasing['n'] else None)
    assert result['med']['output']['refusal'] and not result['med']['output']['exact']
    return dict(case=case,kind=entry['kind'],added_fit=len(entry['fit']),added_held=len(entry['hold']),
                measurements=result,fit=fit,forwards=runtime.forwards-fstart,seconds=time.monotonic()-started)


def run(out):
    job=read(out/'job.json')
    panels=bind_panels(job)
    check_projection()
    runtime=runtime_for(out,job,42000,300)
    removed=[freeze_prefixes(runtime,e) for e in panels]
    private=out/'panel.private.json'
    save(private,panels)
    prep=dict(counts=[dict(kind=e['kind'],fit=len(e['fit']),hold=len(e['hold']),dropped=m)
                      for e,m in zip(panels,removed,strict=True)],lock=digest(private))
    save(out/'panel.json',prep)
    print('PANEL_LOCKED',flush=True)
    cases=[]
    for i,e in enumerate(panels,1):
        row=run_case(runtime,e,i)
        save(out/f'case{i}.json',row)
        cases.append(row)
        print('CASE_COMPLETE',i,e['kind'],flush=True)
    save(out/'result.json',dict(prereg=job['prereg'],gpu=7,cases=cases,admission=prep,
                                peak_bytes=torch.cuda.max_memory_reserved(),forwards=runtime.forwards,
                                generations=runtime.generations))


if __name__=='__main__':
    run(Path(sys.argv[1]))
