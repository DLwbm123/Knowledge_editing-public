"""Check actual KL at fixed training boundaries using a frozen per-query proxy."""
from copy import deepcopy
import math
from pathlib import Path

import torch

from .analytic_mdu_integrated import (ARMS, Budget, CAP, DECAY, STEPS, check_projection,
                                     digest, fit_case, project_direction, read, runtime_for, save, test)

SOURCES = (1, 2)
BLOCK = 40
SLACK = (.9, .5, .25)


def scalar_limit(quadratic, linear, slack):
    """Largest scale in [0,1] in the feasible interval containing zero."""
    if bool(((quadratic + linear) <= slack).all()):
        return 1.
    use = quadratic + linear > slack
    q, l, s = quadratic[use], linear[use], slack[use]
    root = torch.sqrt(l.square() + 4*q*s)
    positive = 2*s/(root+l).clamp_min(1e-30)
    negative = (root-l)/(2*q).clamp_min(1e-30)
    return float(torch.where(l >= 0, positive, negative).clamp(0,1).min())


def check_scalar():
    t = lambda entries: torch.tensor(entries,dtype=torch.float64)
    assert math.isclose(scalar_limit(t([2.,1.]),t([-1.,2.]),t([1.,1.])), math.sqrt(2)-1)
    assert math.isclose(scalar_limit(t([2.]),t([-1.]),t([0.])), .5)
    assert scalar_limit(t([0.]),t([1.]),t([0.])) == 0.


class WindowBudget(Budget):
    def __init__(self, runtime, expert, hook, protected, base, rows, counters):
        self.sketches = []
        super().__init__(runtime, expert, hook, protected, base, rows, True, counters)
        self.sketches = torch.stack(self.sketches)
        self.initial = [p.detach().clone() for p in self.params]
        zeros = torch.zeros(sum(self.sizes),dtype=torch.float64)
        self.linear = torch.stack([zeros if target is None else self.gradient(self.value(c))
                                   for c,target in zip(self.constraints,base,strict=True)])

    def sketch(self, logits, seed):
        result = super().sketch(logits, seed)
        self.sketches.append(result)
        return result

    def point(self):
        return torch.cat([(p.detach().double()-initial.double()).reshape(-1).cpu()/scale
                          for p,initial,scale in zip(self.params,self.initial,self.scales,strict=True)])

    @torch.no_grad()
    def exact(self):
        values = torch.tensor([float(self.value(c)) for c in self.constraints],dtype=torch.float64)
        if not torch.isfinite(values).all():
            raise ValueError('Nonfinite checkpoint KL')
        return values

    def prediction(self, point):
        return self.linear @ point + .5 * (self.sketches @ point).square().sum(-1)

    def proposal(self, optimizer, offset, ceiling, project):
        point = self.point()
        old = [p.detach().clone() for p in self.params]
        optimizer.step()
        direction = self.point()-point
        used = (self.prediction(point)+offset)
        slack = (ceiling-used).clamp_min(0.)
        gradients = self.linear + torch.einsum('qrd,qr->qd', self.sketches,self.sketches @ point)
        triggered = bool((self.prediction(point+direction)+offset > ceiling+1e-12).any())
        changed = False
        if triggered and project:
            corrected,_,_ = project_direction(direction,gradients,.9*slack, math.sqrt(DECAY)*self.fisher,
                                              self.damping)
            changed = float((corrected-direction).norm()) > 1e-8*max(float(direction.norm()),1e-12)
            direction = corrected
        if triggered:
            scale = scalar_limit(.5*(self.sketches @ direction).square().sum(-1),
                                 gradients @ direction, slack)
            self.place(old,direction,scale)
        else:
            scale = 1.
        return dict(trigger=triggered, changed=changed, alpha=scale, applied=any(
            not torch.equal(p, before) for p,before in zip(self.params,old,strict=True)))


def fit_windows(runtime, expert, hook, protected, base, rows, arm, counters, optimizer, objective, index):
    guard = WindowBudget(runtime,expert,hook,protected,base,rows,counters)
    trace, attempts = [], []
    exact = guard.exact()
    assert float(exact.max()) <= CAP + 1e-9
    for first in range(1,STEPS+1,BLOCK):
        state = deepcopy(expert.state_dict())
        momentum = deepcopy(optimizer.state_dict())
        offset = exact-guard.prediction(guard.point())
        stop = min(first+BLOCK-1,STEPS)
        records = []
        for trial, fraction in enumerate(SLACK):
            ceiling = exact + fraction*(CAP-exact).clamp_min(0.)
            records = []
            for step in range(first,stop+1):
                record = objective(step)
                record.update(guard.proposal(optimizer,offset,ceiling,arm=='projected'))
                records.append(record)
                if step == first or step % 10 == 0:
                    print('FIT_PROGRESS',index+1,arm,step,'attempt',trial+1,flush=True)
            observed = guard.exact()
            passes = float(observed.max()) <= CAP + 1e-9
            attempts.append(dict(start=first, stop=stop, fraction=fraction, passes=passes,
                                 actual_kl=observed.tolist(), accepted_candidates=sum(r['applied'] for r in records)))
            print('BLOCK_CHECK',index+1,arm,stop,trial+1,int(passes),flush=True)
            if passes:
                exact = observed
                trace.extend(records)
                break
            expert.load_state_dict(state)
            optimizer.load_state_dict(deepcopy(momentum))
        else:
            trace.extend(dict(step=r['step'],applied=False,trigger=r['trigger'],changed=False,
                              alpha=0.,skipped_block=True) for r in records)
    final = guard.exact()
    assert float(final.max()) <= CAP + 1e-9 and torch.equal(exact,final)
    assert len(trace)==STEPS
    return trace,float(final.max()),dict(attempts=attempts, terminal_by_query=final.tolist())


def bind(out, job):
    previous = Path(job['previous'])
    panel = read(previous/'panel.json')
    assert panel['prereg']==job['previous_prereg'] and panel['train']==digest(previous/'train.private.json')
    roster = read(previous/'train.private.json')
    assert len(roster)==4
    selected = [roster[i] for i in SOURCES]
    assert len({s['bundle']['native']['image_sha256'] for s in selected})==len(SOURCES)
    save(out/'train.private.json',selected)
    save(out/'panel.json',dict(prereg=job['prereg'], train=digest(out/'train.private.json'),
                               selected=[panel['selected'][i] for i in SOURCES], evaluation=panel['evaluation']))
    print('PANEL_LOCKED',len(selected),flush=True)


def main(mode, out, lane):
    job = read(out/'job.json')
    if mode == 'bind':
        bind(out,job)
        return
    panel = read(out/'panel.json')
    assert panel['prereg']==job['prereg'] and panel['train']==digest(out/'train.private.json')
    train = read(out/'train.private.json')
    if mode == 'fit':
        check_scalar()
        check_projection()
        runtime = runtime_for(out,job,25000,1)
        item = train[lane]
        med = runtime.checkpoint('MED',item['bundle']['owner'])
        fit_case(runtime,item,out,lane,med,compact_fit=fit_windows,replay_all=True)
        save(out/f'fit_lane{lane}.json',dict(forwards=runtime.forwards,generations=runtime.generations,
                                            peak_bytes=torch.cuda.max_memory_reserved()))
    elif mode == 'lock':
        states = {str(i): {a:read(out/f'fit{i}.{a}.json')['state'] for a in (*ARMS,'replay')}
                  for i in range(len(SOURCES))}
        assert all(digest(out/f's{i}.{a}.pt')==sig for i,by_arm in states.items() for a,sig in by_arm.items())
        save(out/'weights.lock.json',dict(prereg=job['prereg'],panel=digest(out/'panel.json'),states=states))
        print('WEIGHTS_LOCKED',len(SOURCES),flush=True)
    elif mode == 'test':
        test(out,job,panel,lane,train,count=len(SOURCES))
    else:
        assert mode == 'collect'
        save(out/'result.json',dict(prereg=job['prereg'],gpus=job['gpus'],sources=[i+1 for i in SOURCES],
             cases=[read(out/f'case{i}.json') for i in range(len(SOURCES))],
             fits=[{a:read(out/f'fit{i}.{a}.json') for a in (*ARMS,'replay')} for i in range(len(SOURCES))],
             lanes=[read(out/f'fit_lane{i}.json') for i in range(len(SOURCES))]))
