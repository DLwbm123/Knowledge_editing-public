"""Replay greedy divergence and test a same-budget one-core prefix objective."""
import math
from pathlib import Path
import sys
import time

import torch

from .analytic_hard_budget import CAP, MAX_NORM, SCALES, choose, evaluate, make_batch, nonanswer, setup
from .analytic_single_core import check_solver, deriv, kl, seed_for, sketch, solve, teacher
from .g0_t1g import digest, read, save
from .g0_prepare import norm
from .train_value import mounted


def length_match(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:
            return i
    return min(len(a),len(b))


@torch.no_grad()
def traced(runtime,row,expert,prefix=()):
    from transformers import LogitsProcessorList

    model=runtime.runtime.llava_model()
    old=model.generate
    seen=[]

    def processor(input_ids,scores):
        i=len(seen)
        seen.append(scores[0].detach().float().cpu().clone() if i<24 else None)
        if i<len(prefix):
            changed=torch.full_like(scores,float('-inf'))
            changed[:,prefix[i]]=0.
            return changed
        return scores

    def wrapped(*args,**kwargs):
        assert 'logits_processor' not in kwargs and kwargs.get('num_beams',1)==1
        return old(*args,**kwargs,logits_processor=LogitsProcessorList([processor]))

    model.generate=wrapped
    try:
        runtime.seed(seed_for(row))
        result=runtime.generate(row,expert)
    finally:
        model.generate=old
    observed=result['tokens']
    logged=[prefix[i] if i<len(prefix) else int(v.argmax()) for i,v in enumerate(seen) if v is not None]
    assert observed[:len(logged)]==logged, 'Greedy token and captured logits differ'
    return result,seen


def best_competitor(y,labels):
    return y.detach().clone().scatter_(1,labels[:,None],float('-inf')).argmax(1)


def margins(y,labels):
    best=best_competitor(y,labels)
    return (y.gather(1,labels[:,None])-y.gather(1,best[:,None])).flatten()


@torch.no_grad()
def trace_arm(runtime,row,batch,expert):
    result,seen=traced(runtime,row,expert)
    with mounted(runtime,expert) as hook:
        y,t=teacher(runtime,batch,hook)
    gold=t.tolist()
    first=length_match(result['tokens'],gold)
    gap=margins(y,t)
    diagnostic=dict(first_prefix=first,target_length=len(gold),tokens=len(result['tokens']),
                    exact=norm(result['answer'])==norm(row['answer']) and len(result['tokens'])<128,
                    refuses=nonanswer(result['answer'],row['answer']),
                    head_gaps=gap[:8].cpu().tolist(),average_score=float(-torch.nn.functional.cross_entropy(y,t)))
    if first<len(gold) and first<len(seen) and seen[first] is not None:
        z=seen[first]
        a,b=gold[first],result['tokens'][first]
        assert a!=b and int(z.argmax())==b
        trial=y[first]
        valid=torch.isfinite(z)
        drift=float((trial.detach().cpu()[valid]-z[valid]).abs().max())
        diagnostic['decision']=dict(rank=1+int((z>z[a]).sum()),gap=float(z[a]-z[b]),
                                    teacher_gap=float(trial[a]-trial[b]),raw_finite_max_abs=drift,
                                    valid_logits=int(valid.sum()))
    return diagnostic,gold


@torch.no_grad()
def forced_probe(runtime,row,expert,gold,k):
    if k>=len(gold):
        return None
    result,_=traced(runtime,row,expert,gold[:k])
    return dict(forced=k,greedy_reference_after_force=length_match(result['tokens'],gold)-k,
                remaining_reference_tokens=len(gold)-k,
                exact=norm(result['answer'])==norm(row['answer']) and len(result['tokens'])<128,
                refuses=nonanswer(result['answer'],row['answer']),
                capped=len(result['tokens'])>=128)


class LocalCorrection:
    def __init__(self,runtime,bundle,state,core_name="G4"):
        self.runtime=runtime
        self.initial=state
        self.expert=runtime.expert(bundle['owner'],state)
        for p in self.expert.parameters():
            p.requires_grad_(False)
        assert core_name in {"G3","G4"}
        self.core_name=core_name
        self.core=getattr(self.expert,core_name).requires_grad_(True)
        self.start=self.core.detach().clone()
        self.radius=MAX_NORM*float(self.start.norm())
        self.constraints=[]
        keep,ind=[],[]
        for row in (bundle['native'],*bundle['fit'],*bundle['train_ind']):
            other=row['role']=='train_ind'
            batch=make_batch(runtime,row,'base' if other else 'reference')
            with torch.no_grad():
                base=teacher(runtime,batch)[0].double().log_softmax(-1) if other else None
            with mounted(runtime,self.expert) as hook:
                logits,_=teacher(runtime,batch,hook)
                target=base if other else logits.detach().double().log_softmax(-1)
                anchor=float(kl(logits.detach().double(),target))
                J,_=sketch(logits,self.core,seed_for(row))
            (ind if other else keep).append(J)
            self.constraints.append((batch,target,anchor,other))
        self.penalty=torch.cat((torch.cat(keep)/math.sqrt(len(keep)),torch.cat(ind)/math.sqrt(len(ind))))
        self.ridge=max(1e-6,float(self.penalty.square().sum())*.01)

    @torch.no_grad()
    def check(self,trial):
        self.core.copy_(trial)
        relative=float((self.core-self.start).norm()/self.start.norm())
        if relative>MAX_NORM+1e-6:
            return None
        keep,ind=[],[]
        with mounted(self.runtime,self.expert) as hook:
            for batch,target,anchor,other in self.constraints:
                y,_=teacher(self.runtime,batch,hook)
                change=float(kl(y.double(),target))-anchor
                if change>CAP+1e-9:
                    return None
                (ind if other else keep).append(change)
        return dict(relative=relative,keep_max=max(keep),independent_max=max(ind))

    def fit(self,row):
        with torch.no_grad():
            self.core.copy_(self.start)
        batch=make_batch(self.runtime,row)
        with mounted(self.runtime,self.expert) as hook:
            y,t=teacher(self.runtime,batch,hook)
            width=min(8,len(t))
            t=t[:width]
            y=y[:width]
            competitor=best_competitor(y,t)
            fixed=(y.gather(1,t[:,None])-y.gather(1,competitor[:,None])).flatten()
            bad=(fixed.detach()<=0).nonzero().flatten().tolist()[:3]
            rows=[deriv(fixed[j],self.core,retain=k+1<len(bad)) for k,j in enumerate(bad)]
        ref_y=y.detach()
        first=bad[0] if bad else width-1

        def score(logits):
            g=margins(logits,t).tolist()
            matched=length_match(t.tolist(),logits.argmax(1).tolist())
            return dict(prefix=matched,minimum_first8=min(g),first_gap=g[first],head_gaps=g)

        initial=score(ref_y)
        zero=self.check(self.start)
        assert zero is not None
        choices=[(dict(initial,**zero,direction='no_update',fraction=0.),self.start)]
        tried,passed=0,0
        if rows:
            j=torch.stack(rows)
            w=torch.ones(len(j),dtype=torch.float64)
            w[0]=2.
            jw=j*w[:,None]
            desired=(0.1-fixed.detach().cpu().double()[bad])*w
            first_dir,_=solve(self.penalty,j[0],self.ridge)
            joint_dir,_=solve(torch.cat((self.penalty,jw)),jw.T@desired,self.ridge)
            for direction,d in [('first',first_dir),('joint',joint_dir)]:
                step=d.reshape_as(self.core).to(self.core)
                f=self.radius/max(float(step.norm()),1e-12)
                step=step*(f if direction=='first' else min(f,1.))
                for ratio in SCALES[:-1]:
                    value=self.start+ratio*step
                    tried+=1
                    budget=self.check(value)
                    if budget is None:
                        continue
                    passed+=1
                    with torch.no_grad(), mounted(self.runtime,self.expert) as hook:
                        logits,_=teacher(self.runtime,batch,hook)
                        measured=score(logits[:width])
                    choices.append((dict(measured,**budget,direction=direction,fraction=ratio),value))
        result,best=max(choices,key=lambda e:(e[0]['prefix'],e[0]['first_gap'],
                                             sum(e[0]['head_gaps'])/len(e[0]['head_gaps'])))
        assert self.check(best) is not None
        final={k:v.detach().cpu().clone() for k,v in self.expert.state_dict().items()}
        assert set(final)==set(self.initial) and all(torch.equal(v,self.initial[k]) for k,v in final.items() if k!=self.core_name)
        return final,dict(initial=initial,best=result,bad_positions=bad,
                          tried=tried,accepted=passed)


def worker(output,job,lane):
    previous=Path(job['previous'])
    assert digest(previous/'fit_lock.json')==job['previous_fit_lock']
    lock=read(previous/'fit_lock.json')
    i=lock['indices'][lane]
    bundle=read(previous/'roster.private.json')[i]
    row=bundle['held']
    approved=lock['screens'][str(i)]
    assert digest(previous/approved['file'])==approved['digest']
    selection=read(previous/approved['file'])
    runtime=setup(job,output,lane)
    check_solver()
    old,fit=choose(runtime,bundle,selection)
    print('RECONSTRUCTED',lane,flush=True)
    batch=make_batch(runtime,row)
    paths={}
    prior=next(v for v in read(previous/f'e{i}.json')['metrics'] if v['role']=='held')
    for name,weights in old.items():
        expert=runtime.expert(bundle['owner'],weights)
        trace,gold=trace_arm(runtime,row,batch,expert)
        earlier=prior['arms'][name]
        assert trace['exact']==earlier['hit']
        assert abs(trace['average_score']-earlier['score'])<1e-5
        paths[name]=trace
    closed=runtime.expert(bundle['owner'],old['closed'])
    k=paths['closed']['first_prefix']+1
    probes=[forced_probe(runtime,row,closed,gold,n) for n in (k,k+2)]
    save(output/f'path{lane}.json',dict(previous=paths,forced=probes))
    print('PATH_COMPLETE',lane,flush=True)

    learner=LocalCorrection(runtime,bundle,old['med'])
    trained,train_log=learner.fit(selection['train'])
    oracle,oracle_log=learner.fit(row)
    new={}
    for name,s in [('prefix_train',trained),('prefix_oracle',oracle)]:
        e=runtime.expert(bundle['owner'],s)
        trace,_=trace_arm(runtime,row,batch,e)
        new[name]=trace
    measures=evaluate(runtime,bundle,selection,dict(med=old['med'],closed=trained,adam=oracle))
    for value in measures:
        arms=value['arms']
        value['arms']=dict(med=arms['med'],prefix_train=arms['closed'],prefix_oracle=arms['adam'])
    save(output/f'e{lane}.json',dict(previous=paths,forced=probes,new=new,train_fit=train_log,
         oracle_fit=oracle_log,preservation=measures,forwards=runtime.forwards,
         generations=runtime.generations,peak=torch.cuda.max_memory_reserved()))
    print('COMPLETE',lane,flush=True)


def aggregate(output,job):
    cases=[read(output/f'e{i}.json') for i in range(job['lanes'])]
    assert len(cases)==2
    save(output/'result.json',dict(prereg=job['prereg'],cases=cases,
                                  previous=job['previous_public'],n=len(cases)))


if __name__=='__main__':
    mode,path,*tail=sys.argv[1:]
    output=Path(path)
    job=read(output/'job.json')
    if mode=='worker':
        worker(output,job,int(tail[0]))
    else:
        aggregate(output,job)
