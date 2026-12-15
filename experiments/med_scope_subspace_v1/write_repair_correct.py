"""Matched scalar and minimum-H-norm correction. Training roles only."""
import time

import numpy as np
import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .analytic_mdu_integrated import CORES
from .directional_views_data import norm
from .runtime import load
from .sequence_mass_data import digest, freeze, read
from .write_repair import minimum
from .write_repair_fit import IDS, CAPS, TOL
from .write_repair_measure import assess, margins, open_case, screened

ARMS=('B','C')
GAP_TOL=1.e-5
TRUST_TOL=1.e-6


def linear_limits(value, jac, point):
    """Linearize c(x)<=0 at point, retaining a cushion only on violated rows."""
    return jac@point - value - .1*np.maximum(value,0.)


def direction_stats(d,v,metric):
    """Measured core displacement relative to U, removed radial part counted separately."""
    scale=float(v@v)
    assert scale>0.
    alpha=float(d@v)/scale
    size=metric.norm(d)/metric.norm(v)
    return dict(radius_ratio=size,parallel=float(alpha),
                orthogonal=float(np.linalg.norm(d-alpha*v)/np.sqrt(scale)),
                movement=float(np.linalg.norm(d)))


def descending_grid():
    return (k/64. for k in range(64,-1,-1))


class Problem:
    def __init__(self,case,record,item):
        self.case=case
        self.v=case.put('U')
        self.origin=[p.detach().double().clone() for p in case.guard.params]
        self.anchor=[p.double().clone() for p in case.guard.initial]
        self.metric=case.metric
        self.radius=self.metric.norm(self.v)
        assert self.radius>0 and abs(self.radius-record['radius'])<1.e-10
        self.caps=np.array([*CAPS,*[q['cap'] for q in record['questions']]])
        values,gaps=case.exact()
        self.floors=[np.minimum(x,1.) for x in gaps]
        assert (values>self.caps+TOL).any()
        assert list(CORES)==['G1','G2','G3','G4']
        b=item['bundle']
        self.prompts=[b['native'],*b['fit'],item['hard']]
        assert len(self.prompts)==6
        assert {r['question'] for r in self.prompts}=={p['question'] for p in case.prompts}

    @torch.no_grad()
    def place(self,*,alpha=None,step=None):
        """Round each full candidate once, then read the stored FP32 displacement."""
        assert (step is None)!=(alpha is None)
        guard=self.case.guard
        k=0
        for p,x,y,scale in zip(guard.params,self.origin,self.anchor,guard.scales,strict=True):
            assert p.dtype==torch.float32
            n=p.numel()
            if step is None:
                w=y+float(alpha)*(x-y)
            else:
                w=x+torch.as_tensor(step[k:k+n],device=p.device).reshape_as(x)*scale
            p.copy_(w)
            k+=n
        assert k==len(self.v)
        point=guard.point().numpy()-self.v
        assert np.isfinite(point).all()
        return point

    @property
    def gradient_count(self):
        return len(self.caps)+sum(map(len,self.floors))

    @property
    def forward_count(self):
        return len(self.caps)+len(self.floors)

    def linearize(self,point):
        guard=self.case.guard
        defects,derivatives=[],[]
        with self.case.attach() as hook:
            for constraint,bound in zip(guard.constraints,self.caps,strict=True):
                c=guard.value(constraint)
                defects.append(float(c.detach())-bound)
                derivatives.append(guard.gradient(c).numpy())
            for batch,floors in zip(self.case.pos,self.floors,strict=True):
                gaps=margins(self.case.rt,hook,batch)
                assert len(gaps)==len(floors)
                for j,base in enumerate(floors):
                    defects.append(base-float(gaps[j].detach()))
                    derivatives.append(-guard.gradient(gaps[j],retain=j+1<len(gaps)).numpy())
        assert len(derivatives)==self.gradient_count
        jac=np.stack(derivatives)
        return jac,linear_limits(np.array(defects),jac,point)

    def check(self,point):
        values,gaps=self.case.exact()
        v=values-self.caps
        gap=min(float(np.min(g-h)) for g,h in zip(gaps,self.floors,strict=True))
        stats=direction_stats(point,self.v,self.metric)
        ok=bool(max(v)<=TOL and gap>=-GAP_TOL and stats['radius_ratio']<=1.+TRUST_TOL)
        stats.update(values=values.tolist(),max_excess=float(v.max()),gap=gap,
                     min_margin=float(min(x.min() for x in gaps)),passed=ok)
        return stats

    def confirm(self):
        responses=[decode(self.case.rt,q,self.case.expert) for q in self.prompts]
        good=[bool(r['eos'] and len(r['tokens'])<128 and norm(r['answer'])==norm(q['answer']))
              for q,r in zip(self.prompts,responses,strict=True)]
        return good,responses


def search(problem,arm):
    """The comparison uses the same FP32 feasibility and greedy tests for both arms."""
    assert arm in ARMS
    case=problem.case
    rt=case.rt
    before=(rt.forwards,rt.generations,case.back['budget_backwards'])
    trials,decoded=[],[]
    case.put('U')
    point=np.zeros_like(problem.v)
    status='grid_exhausted' if arm=='B' else 'round_limit'
    step=None
    for k,alpha in enumerate(descending_grid() if arm=='B' else [None]*16):
        remaining=2000-(rt.forwards-before[0])
        nback=case.back['budget_backwards']-before[2]
        if (remaining<problem.forward_count*(1+(arm=='C')) or
                nback+problem.gradient_count*(arm=='C')>4096):
            status='work_limit'
            break
        row=dict(attempt=k+1)
        if arm=='B':
            row.update(alpha=alpha)
            point=problem.place(alpha=alpha)
        else:
            jac,b=problem.linearize(point)
            solution=minimum(problem.metric,jac,b,problem.radius)
            row.update(local=solution.status,qp=solution.diagnostics)
            if solution.step is None:
                trials.append(row)
                status=solution.status
                break
            previous=point
            step=solution.step
            point=problem.place(step=step)
            row['rounding']=float(np.linalg.norm(step-point))
            row['stationary']=bool(np.array_equal(previous,point))
        row.update(problem.check(point))
        trials.append(row)
        if row['passed']:
            flags,raw=problem.confirm()
            decoded.append(dict(attempt=k+1,outputs=raw))
            row['greedy_hits']=sum(flags)
            if all(flags):
                status='accepted'
                break
        if arm=='C' and row['stationary']:
            status='stationary'
            break
    cost=dict(forwards=rt.forwards-before[0],generations=rt.generations-before[1],
              backwards=case.back['budget_backwards']-before[2])
    assert len(trials)<=65 and cost['forwards']<=2000 and cost['backwards']<=4096
    ok=status=='accepted'
    if not ok:
        case.put('U')
    return dict(status=status,accepted=ok,trials=trials,**cost),decoded


def select(root,i,arm,problem):
    info,raw=search(problem,arm)
    rt=problem.case.rt
    file=root/f'greedy{i}.{arm}.private.json'
    freeze(file,raw)
    info['decoded']=digest(file)
    case=problem.case
    state={k:v.detach().cpu().clone() for k,v in case.expert.state_dict().items()}
    info['fingerprint']=rt.state_digest(state)
    if info['accepted']:
        file=root/f'choice{i}.{arm}.pt'
        if not file.exists():
            tmp=file.with_suffix('.pending')
            torch.save(state,tmp)
            tmp.replace(file)
        assert rt.state_digest(load(file))==info['fingerprint']
        info['state']=digest(file)
    else:
        assert info['fingerprint']==rt.state_digest(case.states['U'])
    return info


def run(root):
    start=time.time()
    (cfg,old,panel,groups),t=screened(root)
    assert t['advance']
    seal=digest(root/'trigger.lock.json')
    rt=runtime_for(root,cfg,30000,1000)
    records=[]
    total_back=0
    for r,flag in zip(t['rows'],t['flags'],strict=True):
        i=r['index']
        file=root/f'selection{i}.json'
        if not file.exists():
            if flag['viable']:
                with open_case(root,rt,panel[i],i,groups[i]) as case:
                    # Check the prior training-only gate against the same tensors.
                    q=assess(root,i,case,groups[i])
                    assert q==r
                    problem=Problem(case,r,panel[i])
                    selection={}
                    for a in ARMS:
                        selection[a]=select(root,i,a,problem)
                        value=selection[a]
                        print('SOLVED',i+1,a,value['status'],len(value['trials']),flush=True)
                    total_back+=case.back['budget_backwards']
                    del problem
                del case
            else:
                status=('unavailable' if not flag['valid'] else
                        'unreachable' if flag['triggered'] else 'no_trigger')
                selection={a:dict(status=status,accepted=False,trials=[]) for a in ARMS}
            freeze(file,dict(index=i,trigger=seal,arms=selection))
        assert read(file)['trigger']==seal
        records.append(digest(file))
    rt.budget()
    freeze(root/'choices.lock.json',dict(trigger=seal,files=records,forwards=rt.forwards,
           backwards=total_back,generations=rt.generations,elapsed=time.time()-start,
           peak=torch.cuda.max_memory_reserved()))
    chosen(root)
    print('CHOICES_LOCKED',len(records),flush=True)


def chosen(root):
    setup,t=screened(root)
    lock=read(root/'choices.lock.json')
    assert t['advance'] and lock['trigger']==digest(root/'trigger.lock.json')
    choices={}
    for i,mark,flag in zip(IDS,lock['files'],t['flags'],strict=True):
        file=root/f'selection{i}.json'
        assert digest(file)==mark
        record=read(file)
        assert record['index']==i and record['trigger']==lock['trigger']
        entries=record['arms']
        for a in ARMS:
            info=entries[a]
            assert info['accepted']==(info['status']=='accepted')
            if flag['viable']:
                assert info['decoded']==digest(root/f'greedy{i}.{a}.private.json')
            if info['accepted']:
                assert flag['viable'] and info['state']==digest(root/f'choice{i}.{a}.pt')
                assert info['trials'][-1]['greedy_hits']==6 and info['trials'][-1]['passed']
        choices[i]=entries
    return setup,t,choices
