"""Correct Adam directions with per-query signed KL gradients in the fixed TT space."""
from itertools import combinations
from pathlib import Path
import sys
import time

import torch

from .analytic_adam_rejection import Replayed, runtime_for
from .analytic_answer_path import DECAY, greedy, preservation, select_data
from .analytic_hard_budget import CAP, MAX_NORM
from .analytic_single_core import kl, solve, teacher
from .g0_t1g import digest, read, save
from .train_value import mounted


ARMS = ('scalar','projected')
MAX_STEPS = 32
SCALES = tuple(2.**(-i) for i in range(19))


def project_direction(direction, a, slack, fisher, ridge):
    """Enumerate the small active set, solving each equality case in the Fisher metric."""
    assert a.ndim == 2 and a.shape == (len(slack),len(direction)) and len(a) <= 10
    assert bool(torch.all(slack >= 0))
    size = a.norm(dim=1)
    use = size > 1e-10
    indices = use.nonzero().flatten().tolist()
    if not indices:
        return direction,[],0.
    a = a[use] / size[use,None]
    slack = slack[use] / size[use]
    excess = a @ direction - slack
    if float(excess.max()) <= 1e-10:
        return direction,[],0.
    inv, _ = solve(fisher, a.T, ridge)
    gram = a @ inv
    best = None
    for count in range(1,len(a)+1):
        for active in combinations(range(len(a)),count):
            idx = list(active)
            block = gram[idx][:,idx]
            rhs = excess[idx]
            multiplier = torch.linalg.pinv(block, rtol=1e-10, hermitian=True) @ rhs
            if float((block @ multiplier - rhs).abs().max()) > 1e-9 or float(multiplier.min()) < -1e-9:
                continue
            candidate = direction - inv[:,idx] @ multiplier
            primal = float((a @ candidate - slack).clamp_min(0).max())
            if primal > 1e-9:
                continue
            dist = float(multiplier @ (block @ multiplier))
            if best is None or dist < best[0]:
                best = dist,candidate,idx,primal
    assert best is not None, 'No feasible KKT solution despite feasible zero'
    return best[1],[indices[i] for i in best[2]],best[3]


def check_projection():
    a = torch.tensor([[1.,0.],[0.,1.],[1.,1.],[2.,0.]],dtype=torch.float64)
    slack = torch.tensor([.5,.4,.8,1.],dtype=torch.float64)
    d = torch.tensor([1.,1.],dtype=torch.float64)
    f = torch.zeros((1,2),dtype=torch.float64)
    p, active, error = project_direction(d,a,slack,f,1.)
    torch.testing.assert_close(p,torch.tensor([.4,.4],dtype=f.dtype),rtol=0.,atol=1e-9)
    assert active and error <= 1e-9
    p, active, _ = project_direction(-d,a,slack,f,1.)
    assert torch.equal(p,-d) and not active


class Budgeted(Replayed):
    def __init__(self,runtime,bundle,med):
        super().__init__(runtime,bundle,med)
        self.use_projection = False
        self.project_log = []

    def constraints_at(self):
        values, grads = [], []
        with mounted(self.runtime,self.expert) as hook:
            for batch,target,anchor,_ in self.constraints:
                logits,_ = teacher(self.runtime,batch,hook)
                loss = kl(logits.double(),target)
                values.append(float(loss.detach())-anchor)
                grads.append(self.gradient_row(loss,False))
        return torch.tensor(values,dtype=torch.float64),torch.stack(grads)

    def norm_feasible(self,z,d):
        if max(float(x.norm()) for x in (z+d).split(self.widths)) <= MAX_NORM:
            return d,1.
        lo,hi = 0.,1.
        for _ in range(31):
            mid = (lo+hi)/2
            size = max(float(x.norm()) for x in (z+mid*d).split(self.widths))
            if size<=MAX_NORM:
                lo=mid
            else:
                hi=mid
        return lo*d,lo

    def direction(self,batches,z,adam):
        proposed = super().direction(batches,z,adam)
        if not self.use_projection:
            return proposed
        d = self.project(z+proposed)-z
        actual,a = self.constraints_at()
        assert float(actual.max()) <= CAP+2e-9
        room = (CAP-actual).clamp_min(0)
        p,active,resid = project_direction(d.detach().cpu().double(),a,.90*room,
                                           DECAY**.5*self.fisher,self.damping)
        final,scale = self.norm_feasible(z,p.to(d))
        original = d.detach().cpu().double()
        update = final.detach().cpu().double()
        linear = a @ update
        if not self.project_log:
            h=.015625
            high=self.inspect(z+h*d,batches,complete=True)
            low=self.inspect(z-h*d,batches,complete=True)
            obs=torch.tensor([(high['changes'][k]-low['changes'][k])/(2*h)
                              for k in self.labels],dtype=torch.float64)
            predicted=a @ original
            mismatch=(obs-predicted).abs()
            assert bool(torch.all(mismatch <= 2e-5+.05*obs.abs())), (mismatch.tolist(),obs.tolist())
            parity=dict(predicted=predicted.tolist(),observed=obs.tolist(),abs_error=mismatch.tolist(),h=h)
        else:
            parity=None
        self.project_log.append(dict(before=dict(zip(self.labels,actual.tolist())),
            remaining=dict(zip(self.labels,room.tolist())), raw_linear=dict(zip(self.labels,(a@original).tolist())),
            corrected_linear=dict(zip(self.labels,linear.tolist())), active=[self.labels[i] for i in active],
            kkt_violation=resid, step_norm_scale=scale, raw_norm=float(original.norm()),
            projected_norm=float(update.norm()), difference_norm=float((original-update).norm()), fd=parity))
        return final


def one_case(runtime,job,lane):
    before_forwards=runtime.forwards
    start=time.monotonic()
    bundle,receipt,_=select_data(job,lane)
    med=runtime.checkpoint('MED',bundle['owner'])
    learner=Budgeted(runtime,bundle,med)
    row=bundle['held']
    states,logs={'med':med},{}
    for arm in ARMS:
        learner.use_projection=arm=='projected'
        states[arm],logs[arm]=learner.walk(row,SCALES,fine=True,max_steps=MAX_STEPS)
        if arm=='projected':
            assert len(learner.project_log)==len(logs[arm]['iterations'])
            for d,it in zip(learner.project_log,logs[arm]['iterations'],strict=True):
                alpha=it['accepted_alpha']
                if alpha is not None:
                    actual=it['candidates'][-1]['changes']
                    d['accepted_linear_kl_error']={
                        k:actual[k]-d['before'][k]-alpha*d['corrected_linear'][k] for k in actual}
            logs[arm]['projection']=learner.project_log
        print('ARM_COMPLETE',lane,arm,len(logs[arm]['iterations']),flush=True)
    actual={k:greedy(runtime,runtime.expert(bundle['owner'],s),row) for k,s in states.items()}
    local,r0=preservation(runtime,bundle,receipt,states)
    assert r0 and actual['med']['refusal'] and not actual['med']['exact']
    accepted={k:actual[k]['exact'] and local[k]['locality'] for k in ARMS}
    return dict(case=lane+1,greedy=actual,preservation=local,pass_by_arm=accepted,r0=r0,fit=logs,
                forwards=runtime.forwards-before_forwards,seconds=time.monotonic()-start)


def run(directory):
    job=read(directory/'job.json')
    arch=Path(job['screen_run'])/'sealed.private.json'
    assert digest(arch)==job['sealed_digest']
    check_projection()
    runtime=runtime_for(directory,job,15000,130)
    cases=[]
    for i in range(2):
        record=one_case(runtime,job,i)
        save(directory/f'case{i}.json',record)
        cases.append(record)
        print('CASE_COMPLETE',i,flush=True)
    save(directory/'result.json',dict(prereg=job['prereg'],cases=cases,gpu=7,
                                      peak_memory=torch.cuda.max_memory_reserved(),
                                      forwards=runtime.forwards,generations=runtime.generations))


if __name__=='__main__':
    run(Path(sys.argv[1]))
