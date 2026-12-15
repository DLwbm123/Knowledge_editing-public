"""Measure the frozen training-only gate. No held-out inference is possible here."""
from contextlib import contextmanager
import time

import numpy as np
import torch

from .analytic_adam_rejection import runtime_for
from .analytic_hard_budget import make_batch
from .analytic_mdu_qcqp5 import Solvers
from .analytic_single_core import kl, teacher
from .directional_views_prefix import frozen_prefix
from .directional_views_run import full_setup, metric_digest
from .runtime import load
from .sequence_mass_data import digest, freeze, read
from .train_value import mounted, shifted_scores
from .write_repair import Metric, measurement, screening
from .write_repair_fit import IDS, CAPS, TOL, locked


def margins(rt, hook, batch):
    """Every labeled position, including EOS, against the full non-target vocabulary."""
    hook.set_teacher_routing(batch['labels'])
    logits, y = shifted_scores(rt,batch)
    assert len(y)>1 and y[-1]==rt.eos and (y==rt.eos).sum()==1
    index=y[:,None]
    best=logits.detach().scatter(1,index,-torch.inf).argmax(-1,keepdim=True)
    target=logits.gather(1,index).flatten().double()
    alternative=logits.gather(1,best).flatten().double()
    result=target-alternative
    assert torch.isfinite(result).all()
    return result


class Case:
    def __init__(self, rt, expert, setup, guard, states):
        self.rt, self.expert, self.guard, self.states = rt, expert, guard, states
        self.pos=[batch.forward_kwargs() for batch in setup[0]]
        self.prompts=setup[1]
        assert len(self.pos)==len(self.prompts)==6
        gram=guard.initial_metric
        assert gram.decay==.1 and gram.F.shape==(56,7168)
        self.metric=Metric(gram.F,gram.ridge,gram.decay)
        self.back=guard.counters

    @contextmanager
    def attach(self):
        with mounted(self.rt,self.expert) as hook:
            self.guard.hook=hook
            yield hook

    def put(self, arm):
        self.expert.load_state_dict(self.states[arm],strict=True)
        return self.guard.point().numpy()

    @torch.no_grad()
    def exact(self, with_gaps=True):
        with self.attach() as hook:
            values=self.guard.exact().numpy()
            gaps=[margins(self.rt,hook,b).cpu().numpy() for b in self.pos] if with_gaps else []
        return values,gaps


@contextmanager
def open_case(root, rt, item, i, extra):
    b=item['bundle']
    owner=b['owner']
    rt.seed(item['task']['seed'])
    med=rt.checkpoint('MED',owner)
    assert rt.state_digest(med)==item['initial']
    states=dict(med=med)
    for arm in ('BV','U'):
        state=load(root/f's{i}.{arm}.pt')
        assert rt.state_digest(state)==read(root/f'check{i}.{arm}.json')['fingerprint']
        states[arm]=state
    setup=full_setup(rt,item)
    expert=rt.expert(owner,med).requires_grad_(True)
    assert len(setup[3])==11
    batches=[make_batch(rt,r,'base') for r in extra]
    with torch.no_grad():
        refs=[]
        for batch,r in zip(batches,extra,strict=True):
            scores,y=teacher(rt,batch)
            assert y.tolist()==r['base_tokens'][:-1]
            refs.append(scores.double().log_softmax(-1))
            del scores
    # Same frozen MED initialization and original 11 constraints. Only the five
    # positives and the first two independent questions define the fixed metric.
    all_batches=(*setup[:3],setup[3]+batches,*setup[4:])
    with frozen_prefix(rt,all_batches):
        with mounted(rt,expert) as hook:
            guard=Solvers(rt,expert,hook,*setup[3:],dict(budget_backwards=0),7)
            link=read(root/f'metric{i}.json')
            assert metric_digest(guard.initial_metric)==link['metric']
            with torch.no_grad():
                for batch,t in zip(batches,refs,strict=True):
                    center=float(kl(teacher(rt,batch,hook)[0].double(),t))
                    guard.constraints.append((batch,t,center))
        yield Case(rt,expert,setup,guard,states)


def assess(root,i,case,extra):
    residuals={}
    for arm in ('BV','U'):
        v=case.put(arm)
        values,gaps=case.exact(arm=='U')
        old=read(root/f'fit{i}.{arm}.json')['terminal_kl']
        error=float(np.max(np.abs(values[:11]-old)))
        assert error<=1.e-10 and np.all(values[:11]<=np.array(CAPS)+TOL), (i,arm,error)
        residuals[arm]=dict(bound_error=error,old=values[:11].tolist(),new=values[11:].tolist())
    assert len(v)==7168 and len(gaps)==6 and all(g.min()>0 for g in gaps)
    questions=[]
    with case.attach():
        for j,row in enumerate(extra):
            c=case.guard.constraints[11+j]
            value=case.guard.value(c)
            assert abs(float(value.detach())-values[11+j])<=1.e-10
            g=case.guard.gradient(value).numpy()
            info=measurement(values[11+j],residuals['BV']['new'][j],g,v,case.metric,TOL)
            info.update(attribute=row['attribute'],base_med=c[2])
            questions.append(info)
    return dict(index=i,questions=questions,verified=residuals,
                min_margins=[float(g.min()) for g in gaps],
                positions=sum(map(len,gaps)),relative=float(np.linalg.norm(v)),
                radius=case.metric.norm(v))


def run(root):
    start=time.time()
    cfg,_,panel,groups=locked(root)
    rt=runtime_for(root,cfg,5000,0)
    rows=[]
    back=0
    for i in IDS:
        with open_case(root,rt,panel[i],i,groups[i]) as case:
            record=assess(root,i,case,groups[i])
            back+=case.back['budget_backwards']
        del case
        rows.append(record)
        print('AUDITED',i+1,len(record['questions']),rt.forwards,flush=True)
    rt.budget()
    gate=screening(rows)
    assert rt.generations==0
    freeze(root/'trigger.lock.json',dict(fits=digest(root/'fits.lock.json'),rows=rows,**gate,
           forwards=rt.forwards,backwards=back,generations=rt.generations,
           peak=torch.cuda.max_memory_reserved(),elapsed=time.time()-start))
    print('SCREENED',sum(r['triggered'] for r in gate['flags']),
          sum(r['viable'] for r in gate['flags']),gate['advance'],flush=True)


def screened(root):
    setup=locked(root)
    lock=read(root/'trigger.lock.json')
    assert lock['fits']==digest(root/'fits.lock.json')
    rows=lock['rows']
    assert [r['index'] for r in rows]==list(IDS)
    check=screening(rows)
    assert check['advance']==lock['advance'] and check['flags']==lock['flags']
    return setup, lock
