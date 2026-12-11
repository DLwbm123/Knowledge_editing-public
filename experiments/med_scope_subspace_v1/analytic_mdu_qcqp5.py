"""Five fixed source images, six matched MED continuations, one locked evaluation."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from .analytic_budget_projection import project_direction, check_projection
from .analytic_hard_budget import CAP, evaluate, make_batch
from .analytic_mdu_integrated import CORES, DECAY, RIDGE
from .analytic_mdu_pilot import accuracy_rows
from .analytic_mdu_window import BLOCK, SLACK, STEPS, WindowBudget
from .analytic_protection_coverage import hold_metrics
from .analytic_qcqp import Geometry, scalar_alpha
from .analytic_single_core import kl, seed_for, teacher
from .g0_prepare import norm
from .g0_t1g import digest, read, save
from .analytic_adam_rejection import runtime_for
from .qcqp_protocol import ARMS, chosen_views, fp32_candidate, paired, check as check_protocol
from .train_value import mounted

GUARDED = ('B', 'C', 'N', 'D')
SOURCES = 5
ARCHIVES = ('med-mdu-boundary-v1-20261105', 'med-medinit-101-v1-20261104', 'med-mdu150-v1-20261105')


def bind(out, job):
    previous = Path(job['previous'])
    assert read(previous/'exit.json')['code'] == 0
    expected = read(previous/'result.json')
    assert expected['prereg'] == job['previous_prereg']
    assert len(expected['cases']) == SOURCES
    entries = []
    for lane in range(2):
        shard = previous/str(lane)
        panel = read(shard/'panel.json')
        assert panel['prereg'] == job['previous_prereg']
        assert panel['train'] == digest(shard/'train.private.json')
        assert panel['eval'] == digest(shard/'eval.private.json')
        entries.extend(zip(read(shard/'mapping.json'),read(shard/'train.private.json'),
                           read(shard/'eval.private.json'),strict=True))
    assert len(entries)==len({i for i,_,_ in entries})==SOURCES
    banks = []
    for name in ARCHIVES:
        archive = Path(job['outputs'])/name/'run/MDU'
        rows = {r['task']['order']:r for r in read(archive/'TRAIN_SOURCE_BOUND_PRIVATE.json')}
        locks = {r['order']:r for r in read(archive/'TOKEN_LOCK.private.json')['records']}
        initial = read(archive/'STATE_BINDING.private.json')
        assert initial['status']=='STATE_BINDING_PASS'
        banks.append((archive,rows,locks,initial['initial_digests']))
    train, test, images = [], [], set()
    for _,item,evaluation in sorted(entries,key=lambda row:row[0]):
        bundle = item['bundle']
        assert 'hold_ind' not in bundle
        owner = bundle['owner']
        positives = [bundle['native'],*bundle['fit']]
        independent = bundle['train_ind']
        hard, = item['train']
        image = positives[0]['image_sha256']
        assert image not in images and len(positives)==5 and len(independent)==2
        images.add(image)
        assert hard['role']=='train_eq' and all(r['image_sha256']==image for r in [*positives,*independent,hard])
        assert all(r['role']=='train_ind' and r['relation']=='independent' and r.get('base_tokens') for r in independent)
        assert hard['answer'].strip() == positives[0]['answer'].strip()
        assert len({norm(r['question']) for r in [*positives,*independent,hard]})==8
        hold = [*evaluation['hold'],*evaluation['held'],*evaluation['official']]
        assert len({r['id'] for r in hold})==len(hold)
        assert not {norm(r['question']) for r in hold} & {norm(r['question']) for r in [*positives,*independent,hard]}
        archive, rows, locks, initial = next(b for b in banks if (b[0]/'weights'/f'{owner}_MDU.pt').is_file())
        linked = rows[owner]
        lock = locks[owner]
        assert lock['status']=='TOKEN_BOUND' and len(lock['views'])==5
        assert {(r['question'],r['reference'].strip(),r['image_sha256']) for r in linked['source_rows']} == {
            (r['question'],r['answer'].strip(),r['image_sha256']) for r in positives}
        train.append(dict(bundle=bundle,hard=hard,task=linked['task'],rows=linked['source_rows'],
                          token_lock=lock,initial=initial[str(owner)]))
        test.append(evaluation)
    save(out/'train.private.json',train)
    save(out/'eval.private.json',test)
    save(out/'panel.json',dict(prereg=job['prereg'], train=digest(out/'train.private.json'),
                               eval=digest(out/'eval.private.json'), counts=[
        dict(fit=4,hard=1,train_ind=2,hold=len(e['hold']),held=len(e['held']),official=len(e['official'])) for e in test]))
    print('PANEL_LOCKED',SOURCES,flush=True)


def prepare(runtime, item):
    bundle = item['bundle']
    original = [bundle['native'],*bundle['fit']]
    by_question = {r['question']:r for r in original}
    rows = [by_question[r['question']] for r in item['rows']]
    hard = item.get('hard')
    queries = rows+[hard] if hard else rows
    with torch.no_grad(), runtime.tokenize_images():
        batches = [runtime.runtime.build_edit_batch(runtime.record(r)) for r in queries]
    assert all(b.image_sha256==r['image_sha256'] for b,r in zip(batches,queries,strict=True))
    batches = [replace(b,inputs_embeds=b.inputs_embeds.float()) for b in batches]
    labels, lock = item['rows'], item['token_lock']
    if hard:
        model = runtime.runtime
        target = labels[0]['reference']
        n = lock['answer_tokens']
        ref_ids = model._tokenize_prompt(model.adapter._prompt(labels[0]['question'],target))[0]
        ref = lock['views'][0]
        answer = ref_ids[ref['answer_start_label']:ref['answer_end_label']].cpu()
        raw = model._tokenize_prompt(model.adapter._prompt(hard['question'],target))[0].cpu()
        prefix = model._tokenize_prompt(model.adapter._prompt(hard['question'],None))[0].cpu()
        assert torch.equal(raw[:len(prefix)], prefix) and len(answer)==n
        start, = [i for i in range(len(prefix),len(raw)-n+1) if torch.equal(raw[i:i+n],answer)]
        suffix = batches[-1].raw_labels.reshape(-1).cpu()
        assert torch.equal(suffix[start:start+n],answer) and not bool((answer==runtime.eos).any())
        assert int((suffix[suffix!=-100]==runtime.eos).sum())==1
        assert model.adapter.tokenizer.decode(answer.tolist(),skip_special_tokens=False).strip()==target.strip()
        labels = [*labels,dict(hard,reference=target)]
        lock = dict(lock, views=[*lock['views'],dict(answer_start_label=start,answer_end_label=start+n)])
    independent = bundle['train_ind']
    protected = [b.forward_kwargs() for b in batches[:5]]+[make_batch(runtime,r,'base') for r in independent]
    with torch.no_grad():
        base = [None]*5+[teacher(runtime,b)[0].double().log_softmax(-1) for b in protected[5:]]
    return batches, labels, lock, protected, base, rows+independent


class Solvers(WindowBudget):
    def __init__(self, runtime, expert, hook, protected, base, rows, counters, metric_count=None):
        super().__init__(runtime,expert,hook,protected,base,rows,counters)
        j, g = self.sketches.numpy(), self.linear.numpy()
        if metric_count is None or metric_count == len(rows):
            self.geo = self.initial_metric = Geometry(j,g,decay=DECAY,ridge=self.damping)
        else:
            assert 5 < metric_count < len(rows)
            original = self.sketches[:metric_count]
            self.fisher = torch.cat((original[:5].flatten(0,1)/math.sqrt(5),
                                     original[5:].flatten(0,1)/math.sqrt(metric_count-5)))
            self.damping = max(1e-5, RIDGE*float(self.fisher.square().sum()))
            self.initial_metric = Geometry(j[:metric_count],g[:metric_count],decay=DECAY,
                                           ridge=self.damping)
            self.geo = Geometry(j,g,decay=DECAY,ridge=self.damping,metric_F=self.initial_metric.F)
        self.center = None

    def point(self):
        absolute = super().point()
        return absolute if self.center is None else absolute-self.center

    def refresh(self, rows, exact, next_step):
        self.center = super().point()
        self.sketches = []
        linear = []
        for (batch, reference, baseline), row, accepted in zip(self.constraints, rows, exact, strict=True):
            logits, _ = teacher(self.runtime,batch,self.hook)
            risk = kl(logits.double(),reference)-baseline
            assert abs(float(risk.detach())-float(accepted))<=1e-9
            linear.append(self.gradient(risk,retain=True))
            self.sketch(logits,seed_for(row))
        self.linear = torch.stack(linear)
        self.sketches = torch.stack(self.sketches)
        metric = self.initial_metric
        self.geo = Geometry(self.sketches.numpy(),self.linear.numpy(),decay=metric.decay,
                            ridge=metric.ridge,metric_F=metric.F)
        maximum_rank = len(metric.F) + len(self.linear)*(1 + self.sketches.shape[1])
        assert np.array_equal(self.geo.F,metric.F) and self.geo.k<=maximum_rank
        return dict(next_step=next_step,dimension=self.geo.k,risk=exact.tolist(),
                    center_norm=float(self.center.norm()))

    def candidates(self, z, d, slack, arms):
        geo = self.geo
        initial_direction = torch.from_numpy(d)
        g = geo.g+np.einsum('qrp,qr->qp',geo.J,geo.J@z)
        b,n,a = geo.scalar_null(z,d,slack)
        solutions = dict(B=(b,'scalar',None,dict(alpha=a)))
        if 'N' in arms or 'D' in arms:
            solutions['N'] = n,'null',None,dict(alpha=a)
        if 'C' in arms:
            c,active,_ = project_direction(initial_direction,torch.from_numpy(g),
                 torch.from_numpy(.9*slack),math.sqrt(DECAY)*self.fisher,self.damping)
            c = c.numpy()
            c_scale = scalar_alpha(g@c,.5*np.sum((geo.J@c)**2,axis=1),slack)
            solutions['C'] = c_scale*c,'linear_then_scalar',None,dict(alpha=c_scale,active=active)
        if 'D' in arms:
            r = geo.direct(z,d,slack)
            # In the degenerate case, preserve the same proxy-cost null step if FP32 permits.
            solutions['D'] = (n if r.status=='fallback_scalar' else r.u,
                              'fallback_N' if r.status=='fallback_scalar' else r.status,r.dual,r.info)
        return solutions

    def candidate_audit(self, old, z, u, slack, d, grad):
        trial, stored = fp32_candidate(old,self.scales,u)
        proxy = self.geo.costs(z,stored)
        dual_cost = .5*np.sum((self.geo.J@stored)**2,axis=1)
        return trial, dict(slack=slack.tolist(), linear=(proxy-dual_cost).tolist(),
            quadratic=dual_cost.tolist(), raw_proxy=self.geo.costs(z,u).tolist(),
            raw_distance=self.geo.distance(d,u), stored_distance=self.geo.distance(d,stored),
            norm=float(np.linalg.norm(stored)), task_progress=float(-grad@stored),
            rounded_residual=float(np.max(proxy-slack)), applied=bool(np.any(stored)))

    def step(self, optimizer, offset, ceiling, arm, shadow):
        old = [p.detach().clone() for p in self.params]
        z = self.point().numpy()
        grad = np.concatenate([(p.grad.detach().double().cpu().numpy()*s).ravel()
                               for p,s in zip(self.params,self.scales,strict=True)])
        slack = (ceiling - (self.prediction(torch.from_numpy(z))+offset)).numpy()
        if np.min(slack)<-1e-9:
            return dict(proxy_start_outside=True),None
        optimizer.step()
        d = self.point().numpy()-z
        if float(np.max(self.geo.costs(z,d)-slack))<=1e-12:
            return dict(trigger=False,applied=bool(np.any(d)),norm=float(np.linalg.norm(d)),
                        task_progress=float(-grad@d)),None
        u_candidates = self.candidates(z,d,slack.clip(0.),GUARDED if shadow else (arm,))
        tested = {}
        for name,(u,status,dual,info) in u_candidates.items():
            trial, metrics = self.candidate_audit(old,z,u,slack,d,grad)
            tested[name] = trial,dict(metrics,status=status,dual=None if dual is None else dual.tolist(),solver=info)
        trial, record = tested[arm]
        if record['rounded_residual']>1e-9:
            trial,b = tested['B']
            original = record
            record = dict(b,status='fallback_B',original=original)
            if b['rounded_residual']>1e-9:
                trial=old
                record=dict(record,status='rejected_fp32',applied=False,norm=0.,task_progress=0.)
        with torch.no_grad():
            for param,weight in zip(self.params,trial,strict=True):
                param.copy_(weight)
        shadow_data = None
        if shadow:
            b,n = tested['B'][1],tested['N'][1]
            assert np.max(np.abs(np.array(b['raw_proxy'])-n['raw_proxy']))<=1e-10
            de = tested['D'][1]
            if de['status']=='qcqp_certified':
                for u in ('B','C','N'):
                    ref = tested[u][1]
                    if max(np.array(ref['raw_proxy'])-slack.clip(0.))<=1e-10:
                        assert de['raw_distance'] <= ref['raw_distance']+1e-9*max(1.,ref['raw_distance'])
            shadow_data = dict(z=z,d=d,grad=grad,slack=slack,statistics={k:v[1] for k,v in tested.items()})
        return dict(record,trigger=True),shadow_data

    def reduced_audit(self, item):
        z,d,s = item['z'],item['d'],item['slack'].clip(0.)
        omit = {}
        for name,active,inactive in [('independent',slice(0,5),slice(5,7)),('same_target',slice(5,7),slice(0,5))]:
            r = self.geo.direct(z,d,s,active=active)
            omit[name] = dict(status=r.status,distance=self.geo.distance(d,r.u),
                              omitted_max=float(np.max((self.geo.costs(z,r.u)-s)[inactive])))
        return dict(step=item['step'],criteria=item['criteria'],statistics=item['statistics'],
                    null_fraction=float(np.linalg.norm(d-self.geo.Q@(self.geo.Q.T@d))**2 /
                                        max(float(d@d),1e-60)),omissions=omit)


def snapshot(expert, optimizer):
    return (deepcopy(expert.state_dict()),deepcopy(optimizer.state_dict()),torch.random.get_rng_state(),
            torch.cuda.get_rng_state(),random.getstate(),np.random.get_state())


def restore(state,expert,optimizer):
    weights,adam,cpu,cuda,random_state,np_state = state
    expert.load_state_dict(weights)
    optimizer.load_state_dict(deepcopy(adam))
    torch.random.set_rng_state(cpu)
    torch.cuda.set_rng_state(cuda)
    random.setstate(random_state)
    np.random.set_state(np_state)


def window_fit(r, expert, optimizer, guard, objective, arm, total, *,
               first_attempt=None, block=BLOCK, refresh_rows=None, train_caps=None):
    assert first_attempt is None or (total == BLOCK and block == BLOCK and refresh_rows is None)
    exact = guard.exact()
    caps = torch.full_like(exact,CAP) if train_caps is None else torch.as_tensor(train_caps,dtype=exact.dtype)
    if caps.shape!=exact.shape or not bool((torch.isfinite(caps)&(caps>0)&(caps<=CAP)).all()):
        raise ValueError('Invalid training caps')
    if not bool((exact<=caps+1e-9).all()):
        raise ValueError('Training segment starts over its global budget')
    accepted, attempts, shadow = [], [], []
    refreshes = []
    for first in range(1,total+1,block):
        start = snapshot(expert,optimizer)
        stop = min(total,first+block-1)
        offset = exact-guard.prediction(guard.point())
        for trial,fraction in enumerate(SLACK,1):
            notes, points = [], {}
            ceiling = exact+fraction*(caps-exact).clamp_min(0.)
            for step in range(first,stop+1):
                if float((guard.prediction(guard.point())+offset-ceiling).max())>1e-9:
                    break
                report = objective(step)
                stat, comparison = guard.step(optimizer,offset,ceiling,arm,arm=='C')
                assert not stat.get('proxy_start_outside')
                notes.append(dict(report,**stat))
                if comparison is not None:
                    comparison['step']=step
                    points.setdefault('first_trigger',comparison)
                    points['last_trigger']=comparison
                    if comparison['statistics']['C']['solver']['alpha']<1e-5:
                        points.setdefault('first_small_alpha',comparison)
                if step==first or step%10==0:
                    print('FIT_PROGRESS',arm,step,'attempt',trial,flush=True)
            complete = len(notes)==stop-first+1
            observed = guard.exact() if complete else None
            passes = complete and bool((observed<=caps+1e-9).all())
            attempts.append(dict(start=first,stop=stop,fraction=fraction,passed=passes,
                measured=observed.tolist() if complete else None, notes=notes,
                proxy_error=(observed-guard.prediction(guard.point())-offset).tolist() if complete else None))
            if train_caps is not None:
                attempts[-1]['ceiling'] = ceiling.tolist()
            print('BLOCK_CHECK',arm,stop,trial,int(passes),flush=True)
            if first_attempt is not None:
                first_attempt(guard, attempts[-1])
            if passes:
                exact = observed
                accepted.extend(notes)
                identified = {}
                for name,point in points.items():
                    if point['step'] not in identified:
                        identified[point['step']] = dict(point,criteria=[])
                    identified[point['step']]['criteria'].append(name)
                for item in identified.values():
                    shadow.append(guard.reduced_audit(item))
                if refresh_rows is not None and stop<total and any(
                        not torch.equal(start[0][key],getattr(expert,key)) for key in CORES):
                    refreshes.append(guard.refresh(refresh_rows,exact,stop+1))
                    print('GEOMETRY_REFRESHED',stop+1,flush=True)
                break
            restore(start,expert,optimizer)
            if first_attempt is not None:
                break
        if not passes:
            accepted.extend(dict(step=i,skipped=True,applied=False) for i in range(first,stop+1))
    final = guard.exact()
    assert torch.equal(final,exact) and bool((final<=caps+1e-9).all())
    assert len(accepted)==total
    result = dict(trace=accepted,attempts=attempts,shadow=shadow,terminal_kl=final.tolist())
    if train_caps is not None:
        result.update(train_caps=caps.tolist(),terminal_training_slack=(caps-final).tolist())
    if refresh_rows is not None:
        result['refreshes'] = refreshes
    return result


def train_one(runtime,item,setup,out,index,arm,limit=STEPS, *, first_attempt=None,
              block=BLOCK, refresh=False, assess=None, train_caps=None, metric_count=None, state_arm=None):
    from experiments.med_mdu150_v1.matched_train import train_step
    from structures import optimizer_for

    bundle = item['bundle']
    owner = bundle['owner']
    task = item['task']
    assert (task['edit_id'],task['seed']) == (runtime.by_order[owner]['edit_id'],runtime.by_order[owner]['seed'])
    med = runtime.checkpoint('MED',owner)
    assert runtime.state_digest(med)==item['initial']
    batches, rows, token_lock, protected, base, guard_rows = setup
    runtime.seed(task['seed'])
    expert = runtime.expert(owner,med).requires_grad_(True)
    optimizer = optimizer_for(expert,runtime.model)
    counters = dict(backwards=0,budget_backwards=0)
    opened = time.monotonic()
    initial_forwards = runtime.forwards
    with mounted(runtime,expert) as hook:
        def objective(step):
            runtime.budget()
            chosen = chosen_views(arm,step) if item.get('hard') and arm!='A0' else None
            result = train_step(runtime.runtime,hook,expert,batches,rows,token_lock,'MDU',step,counters,
                                chosen=chosen)
            runtime.forwards += 4
            return dict(result,view=(chosen or chosen_views('A0',step))[1])
        baseline = assess(runtime,hook,setup) if assess is not None else None
        if arm in GUARDED:
            guard = Solvers(runtime,expert,hook,protected,base,guard_rows,counters,metric_count)
            if metric_count is not None:
                metric = guard.initial_metric
                metric_digest = sha256(metric.F.tobytes() +
                                       np.asarray([metric.ridge,metric.decay]).tobytes()).hexdigest()
            result = window_fit(runtime,expert,optimizer,guard,objective,arm,limit,first_attempt=first_attempt,
                                block=block,refresh_rows=guard_rows if refresh else None,train_caps=train_caps)
        else:
            result = dict(trace=[])
            for step in range(1,limit+1):
                result['trace'].append(objective(step))
                optimizer.step()
                if step==1 or step%40==0:
                    print('FIT_PROGRESS',arm,step,flush=True)
        if assess is not None:
            result.update(baseline=baseline,terminal_task=assess(runtime,hook,setup))
    if metric_count is not None:
        result['fixed_metric'] = metric_digest
    result.update(counters, seconds=time.monotonic()-opened, forwards=runtime.forwards-initial_forwards)
    if limit==STEPS:
        state = {k:v.detach().cpu().clone() for k,v in expert.state_dict().items()}
        result_arm = state_arm or arm
        path = out/f's{index}.{result_arm}.pt'
        pending = path.with_suffix('.pt.pending')
        if path.exists():
            raise FileExistsError(path)
        with pending.open('xb') as file:
            torch.save(state,file)
        loaded = torch.load(pending,map_location='cpu',weights_only=True)
        assert runtime.state_digest(state)==runtime.state_digest(loaded)
        pending.rename(path)
        if arm=='A0':
            mdu = runtime.checkpoint('MDU',owner)
            direction = torch.cat([(mdu[k].double()-med[k]).flatten() for k in CORES])
            error = torch.cat([(loaded[k].double()-mdu[k]).flatten() for k in CORES])
            delta = float(error.norm()/direction.norm().clamp_min(1e-30))
            result['replay'] = dict(weight_equal=bool(torch.count_nonzero(error)==0),error=delta)
            assert delta<=.01, 'A0 historical reproduction difference exceeds 1%'
        result['state'] = digest(path)
        save(out/f'fit{index}.{result_arm}.json',result)
        print('ARM_LOCKED',index+1,result_arm,flush=True)
    return result


def fit(out,job,lane,train):
    runtime = runtime_for(out,job,140000,1)
    for i in range(lane,SOURCES,2):
        setup = prepare(runtime,train[i])
        for a in ARMS:
            if (out/f'fit{i}.{a}.json').is_file():
                assert digest(out/f's{i}.{a}.pt')==read(out/f'fit{i}.{a}.json')['state']
                continue
            train_one(runtime,train[i],setup,out,i,a)
    save(out/f'fit_lane{lane}.json',dict(forwards=runtime.forwards,generations=runtime.generations,
                                       peak_bytes=torch.cuda.max_memory_reserved()))


def score(out,job,panel,lane,train):
    weights = read(out/'weights.lock.json')
    assert weights['prereg']==job['prereg'] and weights['train']==panel['train'] and weights['eval']==panel['eval']
    path = out/'eval.private.json'
    assert digest(path)==weights['eval']
    evaluation = read(path)
    runtime = runtime_for(out,job,30000,800)
    comparisons = [('A0','A1'),('A1','B'),('B','C'),('B','N'),('C','N'),
                   ('N','D'),('B','D'),('C','D')]
    for i in range(lane,SOURCES,2):
        rec = evaluation[i]
        item = train[i]
        bundle = dict(item['bundle'],hold_ind=rec['hold'])
        owner=bundle['owner']
        states = {'med':runtime.checkpoint('MED',owner)}
        for a in ARMS:
            file = out/f's{i}.{a}.pt'
            assert digest(file)==weights['states'][i][a]
            states[a]=torch.load(file,map_location='cpu',weights_only=True)
        experts={label:runtime.expert(owner,state) for label,state in states.items()}
        with (out/f'evaluation{i}.started').open('x') as marker:
            marker.write(str(time.time()))
        groups, private = {}, {}
        for name, data in [('official',rec['official']),('held_family',rec['held']),('hard',[item['hard']])]:
            events,private[name]=accuracy_rows(runtime,owner,experts,data)
            groups[name]=events
        observed = evaluate(runtime,bundle,None,states,include_held=False)
        held = [e for e in observed if e['role']=='hold_ind']
        locality={}
        for arm in states:
            keep = all(e['arms'][arm]['hit'] or not e['arms']['A0']['hit'] for e in observed)
            result = hold_metrics(held,arm)
            result.update(anchor='med',original_correct_kept=keep,
                          locality_pass=bool(result['passes'] and keep))
            locality[arm] = result
        contrasts={}
        for left,right in comparisons:
            contrasts[f'{right}_vs_{left}']={name:paired(
                {j:r['arms'][left]['exact'] for j,r in enumerate(events)},
                {j:r['arms'][right]['exact'] for j,r in enumerate(events)})
                for name,events in groups.items()}
        save(out/f'answers{i}.private.json',private)
        save(out/f'case{i}.json',dict(case=i+1,events=groups,protected=observed,
                                     comparisons=contrasts,locality=locality))
        print('CASE_COMPLETE',i+1,flush=True)
    save(out/f'eval_lane{lane}.json',dict(forwards=runtime.forwards,generations=runtime.generations,
                                        peak_bytes=torch.cuda.max_memory_reserved()))


def cpu_checks():
    check_protocol()
    check_projection()
    j=np.array([[[1.,0.,0.],[0.,1.,0.]],[[0.,0.,0.],[0.,0.,0.]]])
    geo=Geometry(j,np.zeros((2,3)),positive_count=1,ridge=1.,decay=0.)
    d=np.array([0.,1.,2.]); z=np.array([1.,0.,0.]); s=np.zeros(2)
    b,n,_=geo.scalar_null(z,d,s)
    result=geo.direct(z,d,s)
    assert result.status=='qcqp_certified'
    np.testing.assert_allclose(result.u,[math.sqrt(.5)-1,math.sqrt(.5),2.],atol=1e-10)
    assert geo.distance(d,result.u)<geo.distance(d,n)<geo.distance(d,b)
    removed=geo.direct(z,d,s,active=slice(1,None))
    np.testing.assert_array_equal(removed.u,d)
    assert geo.direct(np.zeros(3),d,s).info['reason']=='singular_zero_radius'
    lin=Geometry(np.zeros((2,1,2)),np.array([[1.,1.],[0.,0.]]),positive_count=1)
    z=np.zeros(2); d=np.array([2**-22,0.])
    _,n,_=lin.scalar_null(z,d,s)
    _,stored=fp32_candidate([torch.tensor([1.,2.25],dtype=torch.float32)],[1.],n)
    assert lin.costs(z,n).max()<1e-10 and lin.costs(z,stored).max()>1e-9
    # Newton polishing must not change which physical constraints are certified.
    rng = np.random.default_rng(0)
    probes = .15*rng.normal(size=(7,4,15))
    linear = np.zeros((7,15))
    linear[-2:] = .07*rng.normal(size=(2,15))
    z = .12*rng.normal(size=15)
    d = .3*rng.normal(size=15)
    s = rng.uniform(.001,.018,size=7)
    coupled = Geometry(probes,linear)
    for selected in (slice(None),slice(0,5),slice(5,7)):
        step = coupled.direct(z,d,s,active=selected)
        assert step.status == 'qcqp_certified'
        assert step.dual.shape == s[selected].shape
        assert np.max((coupled.costs(z,step.u)-s)[selected])<=1e-10
    print('CPU_GATES_PASS',flush=True)


def main(mode,out,lane):
    job=read(out/'job.json')
    if mode=='bind':
        cpu_checks()
        bind(out,job)
        return
    panel=read(out/'panel.json')
    assert panel['prereg']==job['prereg'] and panel['train']==digest(out/'train.private.json')
    if mode=='pilot':
        old=Path(job['pressure'])
        old_panel=read(old/'panel.json')
        assert old_panel['train']==digest(old/'train.private.json')
        item=read(old/'train.private.json')[1]
        runtime=runtime_for(out,job,20000,1)
        result=train_one(runtime,item,prepare(runtime,item),out,0,'C',limit=40)
        save(out/'pilot.json',result)
        print('PILOT_COMPLETE',len(result['shadow']),flush=True)
    elif mode=='fit':
        assert (out/'pilot.json').is_file()
        fit(out,job,lane,read(out/'train.private.json'))
    elif mode=='lock':
        states=[{a:read(out/f'fit{i}.{a}.json')['state'] for a in ARMS} for i in range(SOURCES)]
        assert all(digest(out/f's{i}.{a}.pt')==h for i,s in enumerate(states) for a,h in s.items())
        save(out/'weights.lock.json',dict(prereg=job['prereg'],train=panel['train'],eval=panel['eval'],states=states))
        print('WEIGHTS_LOCKED',len(states)*len(ARMS),flush=True)
    elif mode=='test':
        score(out,job,panel,lane,read(out/'train.private.json'))
    else:
        assert mode=='collect'
        save(out/'result.json',dict(prereg=job['prereg'],cases=[read(out/f'case{i}.json') for i in range(SOURCES)],
               gpus=job['gpus'],fit=[read(out/f'fit_lane{i}.json') for i in range(2)],
               evaluation=[read(out/f'eval_lane{i}.json') for i in range(2)]))
