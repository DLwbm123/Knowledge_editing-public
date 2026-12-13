"""Train with the original BV schedule, filtering only the omitted displacement."""
from pathlib import Path
import time

import numpy as np
import torch

from .analytic_mdu_qcqp5 import prepare, runtime_for, window_fit
from .analytic_qcqp_scale import fixed_task
from .directional_views_prefix import frozen_prefix, parity
from .directional_views_run import metric_digest
from .g0_t1g import digest, read, save
from .null_multiview import Inspected, caps, setup_for
from .prefix_direction_restore import inputs as parent_inputs, PREREG as PARENT
from .prefix_direction_train import change
from .qcqp_protocol import chosen_views, fp32_candidate
from .scope_transfer import once
from .task_cone import algebra_check, generators, displacements
from .train_value import mounted, shifted_scores

PREREG = '2335506da97b9c47aa4094b3345c680fd92aea84'
ARMS = ('M','U')
METHODS = ('med','mdu','BV',*ARMS)
TARGETS = [(i,a) for i in range(5) for a in ARMS]


def inputs(root):
    job = read(root/'job.json')
    previous = Path(job['previous'])
    assert job['prereg']==PREREG and read(previous/'job.json')['prereg']==PARENT
    assert read(previous/'exit.json')['code']==0 and (previous/'bound.json').is_file()
    _,_,panel,links = parent_inputs(previous)
    lock = read(previous/'anchor.lock.json')
    assert lock['bound']==digest(previous/'bound.json') and len(lock['states'])==5
    for i,x in enumerate(lock['states']):
        assert x['trace']==digest(previous/f'fit{i}.BV.json')
        row = read(previous/f'fit{i}.BV.json')
        assert row['initial']==panel[i]['initial'] and row['fixed_metric']==links[i]['metric']
        assert row['train_caps']==caps('BV') and row['first_trigger'] is not None
    once(root/'bound.json',dict(prereg=PREREG,parent=digest(previous/'bound.json'),
                                 anchor=digest(previous/'anchor.lock.json')))
    return job,previous,panel,links


class Filter(Inspected):
    """Keep all optimizer/rounding/rollback behavior in the original window driver."""

    def basis(self, step):
        G = []
        with torch.random.fork_rng(devices=[0]):
            for view in self.setup[0]:
                batch = view.forward_kwargs()
                self.hook.set_teacher_routing(batch['labels'])
                logits,y = shifted_scores(self.runtime,batch)
                assert y[-1]==self.runtime.eos and len(y)>1 and (y==self.runtime.eos).sum()==1
                value = logits.double().log_softmax(-1).gather(1,y[:,None]).mean()
                G.append(self.gradient(value).numpy())
        self.A,norms = generators(self.geo.constraint_basis,np.stack(G))
        self.history.append(dict(step=step,columns=len(self.A),norms=norms))

    def refresh(self,rows,exact,next_step):
        record = super().refresh(rows,exact,next_step)
        self.basis(next_step)
        return record

    def step(self,optimizer,offset,ceiling,arm,shadow):
        self.old = [p.detach().clone() for p in self.params]
        try:
            stat,_ = super().step(optimizer,offset,ceiling,arm,shadow)
            if stat['trigger']:
                # Fallback or rejection writes no additional component.
                stored = stat['paired']['stored_'+self.label]
                stat['added'] = stored if stat['status']==self.label else 0.
            return stat,None
        finally:
            self.old = None

    def candidates(self,z,d,slack,arms):
        assert tuple(arms)==('N',)
        steps,info = displacements(self.geo,z,d,slack,self.A)
        stored = {a:fp32_candidate(self.old,self.scales,u)[1] for a,u in steps.items()}
        for a in ARMS:
            info['stored_'+a] = float(np.linalg.norm(stored[a]-stored['B']))
        info['stored_difference'] = float(np.linalg.norm(stored['U']-stored['M']))
        self.diagnostic = info
        if self.audit is None:
            self.first = steps
        # N is only the driver's slot for a non-scalar candidate.
        return {'B':(steps['B'],'scalar',None,dict(alpha=info['alpha'])),
                'N':(steps[self.label],self.label,None,dict(alpha=info['alpha']))}

    @torch.no_grad()
    def inspect(self, old):
        keep = [p.detach().clone() for p in self.params]
        result = {}
        def place(values):
            for p, v in zip(self.params, values, strict=True):
                p.copy_(v)
        try:
            with torch.random.fork_rng(devices=[0]):
                for label in ('start','B','M','U'):
                    tensors = old if label == 'start' else fp32_candidate(
                        old, self.scales, self.first[label])[0]
                    place(tensors)
                    measured = self.exact().tolist()
                    loss = fixed_task(self.runtime, self.hook, self.setup)['mean']
                    result[label] = dict(loss=loss, kl=measured)
        finally:
            place(keep)
        assert all(torch.equal(p, v) for p, v in zip(self.params, keep, strict=True))
        return result


def fit_arm(rt, root, i, arm, item, full, links, *, keep_zero=False):
    from experiments.med_mdu150_v1.matched_train import train_step
    from structures import optimizer_for

    assert arm in ARMS
    writer = 'N'
    start = time.monotonic()
    start_forwards = rt.forwards
    owner = item['bundle']['owner']
    task = item['task']
    assert (task['edit_id'],task['seed']) == (rt.by_order[owner]['edit_id'],rt.by_order[owner]['seed'])
    med = rt.checkpoint('MED', owner)
    assert rt.state_digest(med) == item['initial']
    rt.seed(task['seed'])
    expert = rt.expert(owner, med).requires_grad_(True)
    assert sum(p.numel() for p in expert.parameters()) == 7168
    optimizer = optimizer_for(expert, rt.model)
    counters = dict(backwards=0, budget_backwards=0)
    setup = setup_for(full, 'BV')
    batches, rows, lock, protected, base, items = setup
    assert len(protected) == len(base) == len(items) == len(caps('BV'))
    with mounted(rt, expert) as hook:
        def objective(step):
            rt.budget()
            pair = chosen_views(writer, step)
            note = train_step(rt.runtime,hook,expert,batches,rows,lock,'MDU',step,counters,
                              chosen=pair)
            rt.forwards += 4
            return dict(note, view=pair[1])
        before = fixed_task(rt, hook, setup)
        guard = Filter(rt,expert,hook,protected,base,items,counters,7)
        guard.keep_zero = keep_zero
        guard.setup, guard.audit, guard.calls = setup, None, 0
        guard.history,guard.label = [],arm
        guard.basis(1)
        metric = metric_digest(guard.initial_metric)
        assert metric == links['metric']
        trial = window_fit(rt,expert,optimizer,guard,objective,writer,160,block=10,
                           refresh_rows=items,train_caps=caps('BV'))
        assert metric_digest(guard.geo) == metric
        after = fixed_task(rt, hook, setup)
        assert guard.calls*2 == counters['backwards']
        assert guard.calls == sum(len(a['notes']) for a in trial['attempts'])
        trial.update(baseline=before, terminal_task=after, first_step=guard.first_step,
                     first_trigger=guard.audit, fixed_metric=metric, cones=guard.history)
    state = {k:v.detach().cpu().clone() for k,v in expert.state_dict().items()}
    path = root/f's{i}.{arm}.pt'
    if path.exists():
        raise FileExistsError(path.name)
    temp = path.with_suffix('.pending')
    with temp.open('xb') as stream:
        torch.save(state, stream)
    assert rt.state_digest(torch.load(temp, map_location='cpu',weights_only=True)) == rt.state_digest(state)
    temp.rename(path)
    trial.update(**counters, state=digest(path), seconds=time.monotonic()-start,
                 fingerprint=rt.state_digest(state),relative_med=change(state,med),
                 forwards=rt.forwards-start_forwards, initial=item['initial'])
    save(root/f'fit{i}.{arm}.json', trial)
    print('SAVED', i+1, arm, len(trial['attempts']), round(trial['seconds'],1), flush=True)


def check_file(root, i, arm, item, reference, *, keep_zero=False):
    assert arm in ARMS
    t = read(root/f'fit{i}.{arm}.json')
    assert t['fixed_metric'] == reference['metric'] and t['initial'] == item['initial']
    assert t['state'] == digest(root/f's{i}.{arm}.pt')
    assert t['train_caps'] == caps('BV') and len(t['trace']) == 160
    assert [v['step'] for v in t['trace']] == list(range(1,161))
    assert all(y <= cap+1e-9 for y,cap in zip(t['terminal_kl'],caps('BV'),strict=True))
    for a in t['attempts']:
        if a['passed']:
            assert len(a['notes']) == 10
            assert all(y <= cap+1e-9 for y,cap in zip(a['measured'],caps('BV'),strict=True))
    if not any(a['applied'] for a in t['trace']):
        if keep_zero:
            assert all(a.get('skipped') or a['norm']==0. for a in t['trace'])
        else:
            assert all(a.get('skipped') for a in t['trace'])
    return t


def bind(root,previous,panel,links,i):
    ref = read(previous/f'fit{i}.BV.json')
    records = []
    first = None
    for a in ARMS:
        row = check_file(root,i,a,panel[i],links[i])
        assert all(row[k]==ref[k] for k in ('initial','first_step','baseline','fixed_metric'))
        audit = row['first_trigger']
        reference = ref['first_trigger']
        assert all(audit[k]==reference[k] for k in ('call','alpha','rank','start','B'))
        assert abs(audit['radius']-reference['restored_norm'])<1.e-12
        assert first is None or first==audit
        first = audit
        assert len(row['cones'])==len(row['refreshes'])+1
        assert [r['step'] for r in row['cones']]==[1]+[q['next_step'] for q in row['refreshes']]
        records.append(dict(index=i,arm=a,state=row['state'],trace=digest(root/f'fit{i}.{a}.json')))
    return records


def fit(root):
    job,previous,panel,links = inputs(root)
    cpu = algebra_check()
    print('ALGEBRA',cpu,flush=True)
    rt = runtime_for(root,job,125000,0)
    locks = []
    for i,item in enumerate(panel):
        missing = [a for a in ARMS if not (root/f'fit{i}.{a}.json').exists()]
        if missing:
            setup = prepare(rt,item)
            assert [q['role'] for q in setup[-1]]==['native']+['fit']*4+['train_ind']*8
            assert len(setup[0])==6 and setup[1][-1]['question']==item['hard']['question']
            with frozen_prefix(rt,setup) as stats:
                owner = item['bundle']['owner']
                probe = rt.expert(owner,rt.checkpoint('MED',owner)).requires_grad_(True)
                with mounted(rt,probe) as hook:
                    for batch in (setup[3][0],setup[0][-1].forward_kwargs(),setup[3][10]):
                        parity(rt,batch,probe,hook)
                del probe
                for a in missing:
                    print('FIT',i+1,a,flush=True)
                    fit_arm(rt,root,i,a,item,setup,links[i])
            del setup
            if not (root/f'cache{i}.json').exists():
                save(root/f'cache{i}.json',stats)
        locks.extend(bind(root,previous,panel,links,i))
        print('MATCHED',i+1,flush=True)
    assert len(locks)==10 and not rt.generations
    once(root/'fits.lock.json',dict(bound=digest(root/'bound.json'),records=locks,cpu=cpu,
         generations=0,forwards=rt.forwards,peak=torch.cuda.max_memory_reserved()))
    print('LOCKED',len(locks),flush=True)


def locked(root):
    job,previous,panel,links = inputs(root)
    lock = read(root/'fits.lock.json')
    assert lock['bound']==digest(root/'bound.json') and lock['generations']==0
    assert lock['records']==[r for i in range(5) for r in bind(root,previous,panel,links,i)]
    return job,previous,panel
