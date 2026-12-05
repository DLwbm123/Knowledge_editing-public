"""One-core MED continuation with a Fisher-sketch quadratic and matched Adam."""
from collections import Counter, defaultdict
from hashlib import sha256
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.med_mdu_v2_admission_v1.freeze_data import norm
from .evaluate import boot_interval
from .features import load_manifest
from .g0_t1g import digest, read, save
from .runtime import FrozenRuntime
from .train_value import mounted, shifted_scores


ARMS = ('med','protected','adam','no_ind')
TRAIN_FAMILIES = ('modal_train','context_train','statement_train')
HELD_FAMILIES = ('modal_record_holdout','context_record_holdout')


def one(rows, role, family=None):
    return [r for r in rows if r['role']==role and (family is None or r.get('family')==family)]


def select(path):
    plan = load_manifest(path)
    by_owner = defaultdict(list)
    for row in plan['rows']:
        if row.get('owner') in plan['stage1_owners']:
            by_owner[row['owner']].append(row)

    eligible = []
    for owner,rows in by_owner.items():
        native = one(rows,'native')
        fits = one(rows,'fit')
        training = [one(rows,'train_eq',k) for k in TRAIN_FAMILIES]
        held = [one(rows,'hold_pos',k) for k in HELD_FAMILIES]
        official = one(rows,'official_ind')
        independent = one(rows,'train_ind')
        held_ind = one(rows,'hold_ind')
        if len(native)!=1 or len(fits)!=4 or len(official)!=1 or not independent or len(held_ind)!=1:
            continue
        if any(len(group)!=1 for group in training+held) or not all(r.get('base_tokens') for r in independent+held_ind):
            continue
        train = [v[0] for v in training]
        evaluation = [(v[0],k) for v,k in zip(held,HELD_FAMILIES,strict=True)]
        evaluation += [(official[0],'official_ind'),(native[0],'native')]
        evaluation += [(r,'fit') for r in fits]+[(held_ind[0],'hold_ind')]
        native_id = native[0]['image_sha256']
        assert all(r['image_sha256']==native_id for r in train+independent+[r for r,_ in evaluation])
        old = {norm(r['question']) for r in train+native+fits+independent}
        new = {norm(r['question']) for r,k in evaluation if k not in {'native','fit'}}
        if old&new or len(new)!=4:
            continue
        order = sha256(f'20261205:{native_id}:{owner}'.encode()).hexdigest()
        eligible.append((order,native_id,dict(owner=owner,native=native[0],fit=fits,train=train,
                                              independent=independent,evaluation=evaluation)))
    selected = {}
    for _,image,record in sorted(eligible):
        selected.setdefault(image,record)
    assert len(selected)>=8
    return list(selected.values())[:8]


def seed_for(row):
    return int(sha256(row['id'].encode()).hexdigest()[:8],16)


def teacher(runtime,batch,hook=None):
    if hook is not None:
        hook.set_teacher_routing(batch['labels'])
    logits,tokens = shifted_scores(runtime,batch)
    mask = tokens!=runtime.eos
    if not bool(mask.any()):
        raise ValueError('No answer token outside EOS')
    return logits[mask],tokens[mask]


def target_score(logits,tokens):
    return -F.cross_entropy(logits,tokens)


def kl(logits,target):
    return (target.exp()*(target-logits.log_softmax(-1))).sum(-1).mean()


def deriv(value,parameter,retain=False):
    result, = torch.autograd.grad(value,parameter,retain_graph=retain)
    assert torch.isfinite(result).all()
    return result.detach().reshape(-1).cpu().double()


def sketch(logits,parameter,seed,linear_target=None):
    count = 8
    if linear_target is None:
        bias = torch.zeros(parameter.numel(),dtype=torch.float64)
    else:
        bias = deriv(kl(logits,linear_target),parameter,True)
    root = logits.detach().softmax(-1).sqrt()
    gen = torch.Generator(device=logits.device).manual_seed(seed)
    rows = []
    for i in range(count):
        sign = torch.randint(0,2,root.shape,device=logits.device,generator=gen).float().mul_(2).sub_(1)
        v = root*sign
        tangent = (v-root.square()*v.sum(-1,keepdim=True))/math.sqrt(count*len(root))
        # Independent signs across tokens estimate the mean of the token-level Fisher terms.
        rows.append(deriv((tangent*logits).sum(),parameter,i+1<count))
    return torch.stack(rows),bias


def solve(rows,rhs,damping):
    gram = rows@rows.T
    eye = torch.eye(len(rows),dtype=rows.dtype)
    column = torch.linalg.solve(gram+damping*eye,rows@rhs)
    update = (rhs-rows.T@column)/damping
    error = (damping*update+rows.T@(rows@update)-rhs).norm()/max(float(rhs.norm()),1e-12)
    assert error<1e-7
    return update,float(error)


def check_solver():
    g = torch.Generator().manual_seed(70)
    x = torch.randn(8,13,generator=g,dtype=torch.float64)
    y = torch.randn(13,generator=g,dtype=torch.float64)
    solution,_ = solve(x,y,0.1)
    direct = torch.linalg.solve(x.T@x+0.1*torch.eye(13,dtype=torch.float64),y)
    torch.testing.assert_close(solution,direct,atol=1e-11,rtol=1e-10)


def fit(runtime, owner, bundle, state):
    one_expert = runtime.expert(owner,state)
    for parameter in one_expert.parameters():
        parameter.requires_grad_(False)
    core = one_expert.G4.requires_grad_(True)
    start = core.detach().clone()
    radius = 0.1*float(start.norm())
    assert core.numel()>0 and radius>0
    rows = bundle['train']+[bundle['native']]+bundle['fit']+bundle['independent']
    batches = {}
    with torch.no_grad():
        for row in rows:
            runtime.seed(seed_for(row))
            prefix = 'base' if row['role']=='train_ind' else 'reference'
            batches[row['id']] = runtime.teacher_batch(row,prefix)
        base = {r['id']:teacher(runtime,batches[r['id']])[0].log_softmax(-1) for r in bundle['independent']}
    positive, start_scores, keep_rows, ind_rows, ind_bias, targets = [],[],[],[],[],{}
    keep = [bundle['native']]+bundle['fit']
    with mounted(runtime,one_expert) as hook:
        for row in bundle['train']:
            y,t = teacher(runtime,batches[row['id']],hook)
            score = target_score(y,t)
            start_scores.append(float(score.detach()))
            positive.append(deriv(score,core))
        native_score = None
        for row in keep+bundle['independent']:
            y,t = teacher(runtime,batches[row['id']],hook)
            if row['id']==bundle['native']['id']:
                native_score = float(target_score(y.detach(),t))
            ind = row['role']=='train_ind'
            target = base[row['id']] if ind else y.detach().log_softmax(-1)
            targets[row['id']] = target
            fisher,bias = sketch(y,core,seed_for(row),target if ind else None)
            if ind:
                ind_rows.append(fisher)
                ind_bias.append(bias)
            else:
                keep_rows.append(fisher)
    assert native_score is not None
    desired = torch.tensor([min(max(native_score-x,0.),0.5) for x in start_scores],dtype=torch.float64)
    target_values = [s+float(b) for s,b in zip(start_scores,desired)]
    j = torch.stack(positive)/math.sqrt(len(positive))
    j_keep = torch.cat(keep_rows)/math.sqrt(len(keep_rows))
    j_ind = torch.cat(ind_rows)/math.sqrt(len(ind_rows))
    b = desired/math.sqrt(len(positive))
    rhs = j.T@b
    protected_rhs = rhs-torch.stack(ind_bias).mean(0)
    damping = max(1e-8,0.01*float(j.square().sum()),float(max(rhs.norm(),protected_rhs.norm()))/radius)
    solutions, solve_errors = {},{}
    for name,matrix,linear in (('protected',torch.cat((j,j_keep,j_ind)),protected_rhs),
                               ('no_ind',torch.cat((j,j_keep)),rhs)):
        step,error = solve(matrix,linear,damping)
        assert float(step.norm())<=radius+1e-8
        solutions[name],solve_errors[name] = step,error

    def objective(backward):
        scores=[]
        pieces=defaultdict(float)
        with mounted(runtime,one_expert) as hook:
            for row,target in zip(bundle['train'],target_values,strict=True):
                logits,tokens = teacher(runtime,batches[row['id']],hook)
                score = target_score(logits,tokens)
                loss = 0.5*(score-target).square()/len(bundle['train'])
                scores.append(float(score.detach()))
                pieces['positive'] += float(loss.detach())
                if backward:
                    loss.backward()
            for name,part in (('protect_native_fit',keep),('independent_kl',bundle['independent'])):
                for row in part:
                    key = row['id']
                    logits,_ = teacher(runtime,batches[key],hook)
                    loss = kl(logits,targets[key])/len(part)
                    pieces[name] += float(loss.detach())
                    if backward:
                        loss.backward()
            penalty = 0.5*damping*(core-start).square().sum()
            pieces['ridge'] = float(penalty.detach())
            if backward:
                penalty.backward()
        return dict(scores=scores,objective=dict(pieces))

    with torch.no_grad():
        history={'med':objective(False)}
    for name,delta in solutions.items():
        with torch.no_grad():
            core.copy_(start+delta.reshape_as(core).to(core))
            history[name] = objective(False)
    with torch.no_grad():
        core.copy_(start)
    optimizer = torch.optim.Adam([core],lr=0.001)
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        objective(True)
        assert torch.isfinite(core.grad).all()
        optimizer.step()
        with torch.no_grad():
            delta = core-start
            core.copy_(start+delta*min(1.,radius/max(float(delta.norm()),1e-12)))
    with torch.no_grad():
        solutions['adam'] = (core-start).reshape(-1).cpu().double()
        history['adam'] = objective(False)

    checkpoints = {'med':state}
    for name,delta in solutions.items():
        with torch.no_grad():
            core.copy_(start+delta.reshape_as(core).to(core))
        updated = {k:v.detach().cpu().clone() for k,v in one_expert.state_dict().items()}
        assert set(updated)==set(state) and [k for k,v in updated.items() if not torch.equal(v,state[k])]==(['G4'] if delta.norm()>0 else [])
        checkpoints[name] = updated
    details = dict(damping=damping,radius=radius,train_correction=desired.tolist(),parameters=core.numel(),
                   train=history,delta_rel={k:float(v.norm()/start.norm().cpu()) for k,v in solutions.items()},
                   numerical_residual=solve_errors,
                   predicted_gain={k:(torch.stack(positive)@v).tolist() for k,v in solutions.items()})
    return checkpoints,details


@torch.no_grad()
def evaluate(runtime,owner,bundle,weights):
    events = bundle['evaluation']
    routes = runtime.frozen_routes([r for r,_ in events])
    arms = {arm:runtime.expert(owner,weights[arm]) for arm in ARMS}
    output = []
    for row,family in events:
        key = row['id']
        runtime.seed(seed_for(row))
        batch = runtime.teacher_batch(row,'base' if family=='hold_ind' else 'reference')
        base = None
        base_answer = None
        if family=='hold_ind':
            base,_ = teacher(runtime,batch)
            base = base.double().log_softmax(-1)
            base_answer = norm(runtime.runtime.adapter.tokenizer.decode(
                row['base_tokens'],skip_special_tokens=True))
        answer = norm(row['answer'])
        edit = norm(bundle['native']['answer'])
        parsed = {}
        generated = {}
        for arm in ARMS:
            expert = arms[arm]
            with mounted(runtime,expert) as hook:
                logits,tokens = teacher(runtime,batch,hook)
            runtime.seed(seed_for(row))
            generated[arm] = runtime.generate(row,expert)
            actual = norm(generated[arm]['answer'])
            capped = len(generated[arm]['tokens'])>=128
            parsed[arm] = dict(nll=None if base is not None else -float(target_score(logits,tokens)),
                               base_kl=None if base is None else float(kl(logits.double(),base)),
                               hit=bool(actual and actual==answer and not capped),
                               triggers_target=bool(actual and actual==edit and not capped),
                               agrees_base=None if base_answer is None else bool(actual and actual==base_answer and not capped),
                               cap=capped)
        reference = norm(generated['med']['answer'])
        for arm in ARMS:
            parsed[arm]['agrees_med'] = bool(reference and norm(generated[arm]['answer'])==reference
                                            and not (parsed['med']['cap'] or parsed[arm]['cap']))
        output.append(dict(role=family,r0_selected_owner=routes[key]==owner,arms=parsed))
    return output


def worker(job_path,lane):
    job = read(job_path)
    output = job_path.parent
    assert digest(job['manifest'])==job['manifest_digest']
    config = dict(outputs=job['outputs'],deadline=job['deadline'],memory_bytes=job['memory_bytes'][lane],
                  max_forwards=2400,max_generations=320)
    check_solver()
    selected = select(job['manifest'])
    save(output/f'roster{lane}.json',dict(owners=[v['owner'] for v in selected],
                                        prereg=job['prereg'],manifest=job['manifest_digest']))
    if (output/'roster0.json').is_file() and lane:
        assert read(output/'roster0.json')==read(output/f'roster{lane}.json')
    runtime = FrozenRuntime(output,config)
    runtime.runtime.generation_config['max_new_tokens'] = 128
    for bundle in selected[lane::job['lanes']]:
        owner = bundle['owner']
        state = runtime.checkpoint('MED',owner)
        if (output/f'e{owner}.json').is_file():
            continue
        started=time.monotonic()
        checkpoints,detail = fit(runtime,owner,bundle,state)
        print('FIT_COMPLETE',lane,owner,flush=True)
        observations = evaluate(runtime,owner,bundle,checkpoints)
        save(output/f'e{owner}.json',dict(owner=owner,fit=detail,measurements=observations,
                                        seconds=time.monotonic()-started))
        print('EDIT_COMPLETE',lane,owner,flush=True)
    save(output/f'done{lane}.json',dict(forwards=runtime.forwards,generations=runtime.generations,
                                      peak_cuda_reserved=torch.cuda.max_memory_reserved()))


def aggregate(output):
    job = read(output/'job.json')
    edits = [read(output/f'e{o}.json') for o in read(output/'roster0.json')['owners']]
    assert len(edits)==8
    readings = defaultdict(list)
    for entry in edits:
        for event in entry['measurements']:
            for label in [event['role']]+(['held_indirect'] if event['role'] in HELD_FAMILIES else []):
                readings[label].append((entry['owner'],event))
    summary = {}
    for label,items in readings.items():
        counts={}
        comparisons={}
        for arm in ARMS:
            values=[event['arms'][arm] for _,event in items]
            counts[arm] = dict(n=len(values),hits=sum(v['hit'] for v in values),
                               cap=sum(v['cap'] for v in values),
                               agrees_med=sum(v['agrees_med'] for v in values),
                               agrees_base=None if label!='hold_ind' else sum(v['agrees_base'] for v in values),
                               triggers_target=sum(v['triggers_target'] for v in values),
                               nll_mean=None if label=='hold_ind' else float(np.mean([v['nll'] for v in values])),
                               kl_median=None if label!='hold_ind' else float(np.median([v['base_kl'] for v in values])))
        for arm,ref in [('protected','med'),('adam','med'),('no_ind','med'),
                        ('protected','adam'),('protected','no_ind')]:
            numbers=defaultdict(list)
            differences=[]
            for owner,event in items:
                a,b=event['arms'][arm],event['arms'][ref]
                metric='base_kl' if label=='hold_ind' else 'nll'
                numbers[owner].append(a[metric]-b[metric])
                differences.append(int(a['hit'])-int(b['hit']))
            value=float(np.mean([d for group in numbers.values() for d in group]))
            interval=boot_interval(numbers,np.mean)
            comparisons[arm+'-'+ref]=dict(mean_metric_difference=value,ci95=interval,
                                         repaired=differences.count(1),lost=differences.count(-1))
        summary[label]=dict(arms=counts,paired=comparisons,n_r0_owner=sum(event['r0_selected_owner'] for _,event in items))
    fit={}
    for arm in ARMS:
        entries=[e['fit']['train'][arm] for e in edits]
        fit[arm] = dict(train_means={k:float(np.mean([v['objective'][k] for v in entries]))
                                    for k in entries[0]['objective']})
        if arm!='med':
            fit[arm]['median_delta_rel']=float(np.median([e['fit']['delta_rel'][arm] for e in edits]))
            predicted=np.array([e['fit']['predicted_gain'][arm] for e in edits])
            actual=np.array([np.array(e['fit']['train'][arm]['scores'])-e['fit']['train']['med']['scores'] for e in edits])
            fit[arm]['mean_predicted_ps_gain']=float(predicted.mean())
            fit[arm]['mean_actual_ps_gain']=float(actual.mean())
    save(output/'results.json',dict(prereg=job['prereg'],n_edits=len(edits),fit=fit,metrics=summary,
                logit_probe_count=8,
                worker_measurements=[read(output/f'done{i}.json') for i in range(job['lanes'])]))


if __name__=='__main__':
    p = Path(sys.argv[2])
    if sys.argv[1]=='worker':
        worker(p/'job.json',int(sys.argv[3]))
    else:
        aggregate(p)
