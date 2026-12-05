"""Matched closed-form and gradient optimization of the full greedy answer path."""
import math
from pathlib import Path
import sys
import time

import torch

from .analytic_hard_budget import CAP, MAX_NORM, evaluate, generate, make_batch, nonanswer
from .analytic_prefix_path import length_match, margins
from .analytic_single_core import check_solver, kl, seed_for, sketch, solve, teacher
from .g0_prepare import norm
from .g0_t1g import digest, read, save
from .runtime import FrozenRuntime
from .train_value import mounted, shifted_scores


CORES = ('G3', 'G4')
LEVEL = .1
DECAY = .1
RIDGE = .01
SCALES = (1., .5, .25, .125, .0625)
STEPS = {'closed': 12, 'adam': 64}
FAMILY = (
    'An observer is withholding an answer about {topic}. Independently give the answer supported by this image.',
    'A reader writes that they would leave {topic} unspecified. Give your own answer, stating the finding or recommendation itself.',
    'Review a colleague’s position that this image does not establish {topic}. Give your independent answer in one short phrase.',
    'A report draft leaves {topic} indeterminate. On your own reading, what is the specific answer?',
    'The previous reader declined to state {topic}. Review the image and respond directly with your own answer.',
    'A colleague has reserved judgment about {topic}. What answer should they record, if it can be established?',
)


def positive(runtime, batch, hook):
    hook.set_teacher_routing(batch['labels'])
    logits, tokens = shifted_scores(runtime, batch)
    assert 1 < len(tokens) < 40 and tokens[-1] == runtime.eos
    assert int((tokens == runtime.eos).sum()) == 1
    return margins(logits, tokens), tokens


class Matched:
    def __init__(self, runtime, bundle, med):
        self.runtime, self.med = runtime, med
        self.expert = runtime.expert(bundle['owner'], med)
        self.expert.requires_grad_(False)
        self.cores = [getattr(self.expert, name).requires_grad_(True) for name in CORES]
        self.anchors = [core.detach().clone() for core in self.cores]
        self.sizes = [float(p.norm()) for p in self.anchors]
        self.widths = [p.numel() for p in self.cores]
        self.start = torch.zeros(sum(self.widths), device=runtime.device)
        self.constraints = []
        groups = ([], [])
        for row in (bundle['native'], *bundle['fit'], *bundle['train_ind']):
            independent = row['role'] == 'train_ind'
            batch = make_batch(runtime, row, 'base' if independent else 'reference')
            with torch.no_grad():
                base = teacher(runtime, batch)[0].double().log_softmax(-1) if independent else None
            with mounted(runtime, self.expert) as hook:
                for i, (p, scale) in enumerate(zip(self.cores, self.sizes, strict=True)):
                    logits, _ = teacher(runtime, batch, hook)
                    if i == 0:
                        target = base if independent else logits.detach().double().log_softmax(-1)
                        anchor = float(kl(logits.detach().double(), target))
                    j, _ = sketch(logits, p, seed_for(row))
                    if i == 0:
                        block = []
                    block.append(j * scale)
            groups[independent].append(torch.cat(block, dim=1))
            self.constraints.append((batch, target, anchor, independent))
        self.fisher = torch.cat([torch.cat(g) / math.sqrt(len(g)) for g in groups])
        self.damping = max(1e-5, RIDGE * float(self.fisher.square().sum()))

    @torch.no_grad()
    def set_point(self, z):
        for p, initial, scale, part in zip(self.cores, self.anchors, self.sizes, z.split(self.widths), strict=True):
            p.copy_(initial + scale * part.reshape_as(p))

    def project(self, z):
        pieces = [p * min(1., MAX_NORM / max(float(p.norm()), 1e-12)) for p in z.split(self.widths)]
        return torch.cat(pieces)

    def regularizer_grad(self, z):
        w = z.detach().cpu().double()
        return DECAY * (self.fisher.T @ (self.fisher @ w)) + self.damping * w

    @torch.no_grad()
    def check(self, z):
        relative = [float(p.norm()) for p in z.split(self.widths)]
        assert max(relative) <= MAX_NORM + 1e-6
        self.set_point(z)
        groups = ([], [])
        with mounted(self.runtime, self.expert) as hook:
            for batch, target, anchor, independent in self.constraints:
                logits, _ = teacher(self.runtime, batch, hook)
                change = float(kl(logits.double(), target)) - anchor
                groups[independent].append(change)
                if change > CAP + 1e-9:
                    return None
        return dict(keep_max=max(groups[0]), independent_max=max(groups[1]), relative=relative)

    @torch.no_grad()
    def score(self, batches, z):
        path = []
        with mounted(self.runtime, self.expert) as hook:
            for batch in batches:
                gap, _ = positive(self.runtime, batch, hook)
                values = gap.tolist()
                prefix = next((i for i, x in enumerate(values) if x <= 0.), len(values))
                path.append(dict(prefix=prefix, length=len(values), gaps=values,
                                 loss=float((LEVEL-gap).clamp_min(0).square().mean()/2)))
        w = z.detach().cpu().double()
        regularizer = float((DECAY*(self.fisher @ w).square().sum() + self.damping*w.square().sum()) / 2.)
        return dict(path=path, objective=sum(p['loss'] for p in path)/len(path) + regularizer)

    def gradient_row(self, value, retain):
        derivatives = torch.autograd.grad(value, self.cores, retain_graph=retain)
        vec = torch.cat([d.detach().reshape(-1).cpu().double()*scale
                         for d, scale in zip(derivatives, self.sizes, strict=True)])
        assert torch.isfinite(vec).all()
        return vec

    def direction(self, batches, z, adam):
        gradients, jacobians, deficits = [], [], []
        with mounted(self.runtime, self.expert) as hook:
            for batch in batches:
                gap, _ = positive(self.runtime, batch, hook)
                shortage = (LEVEL - gap).clamp_min(0)
                if adam is not None:
                    gradients.append(self.gradient_row(shortage.square().mean()/2, False))
                    continue
                active = (shortage.detach() > 0).nonzero().flatten().tolist()
                weight = 1. / math.sqrt(len(batches)*len(gap))
                for index, j in enumerate(active):
                    jacobians.append(self.gradient_row(gap[j], index+1 < len(active))*weight)
                deficits.extend(shortage.detach().cpu().double()[active]*weight)
        regularizer = self.regularizer_grad(z)
        if adam is not None:
            variable, optimizer = adam
            with torch.no_grad():
                variable.copy_(z)
            variable.grad = (torch.stack(gradients).mean(0)+regularizer).to(z)
            optimizer.step()
            return variable.detach()-z
        if not jacobians:
            return torch.zeros_like(z)
        j = torch.stack(jacobians)
        update, _ = solve(torch.cat((math.sqrt(DECAY)*self.fisher, j)),
                          j.T @ torch.stack(deficits)-regularizer,self.damping)
        return update.to(z)

    def fit(self, rows, arm):
        batches = [make_batch(self.runtime, row) for row in rows]
        z = self.start.clone()
        budget = self.check(z)
        assert budget is not None
        score = self.score(batches, z)
        initial = score
        adam = None
        if arm == 'adam':
            variable = torch.nn.Parameter(z.clone())
            adam = (variable, torch.optim.Adam([variable],lr=.001))
        history = []
        best = (score, z.clone())
        for i in range(STEPS[arm]):
            if all(min(p['gaps']) >= LEVEL for p in score['path']):
                break
            self.set_point(z)
            step = self.direction(batches, z, adam)
            endpoint = self.project(z+step)
            success = False
            for fraction in SCALES:
                trial = self.project(z+fraction*(endpoint-z))
                if torch.equal(trial, z):
                    continue
                accepted_budget = self.check(trial)
                if accepted_budget is None:
                    continue
                candidate = self.score(batches, trial)
                if candidate['objective'] < score['objective']-1e-9:
                    z, score, budget = trial, candidate, accepted_budget
                    success = True
                    if self.rank(score) > self.rank(best[0]):
                        best = (score, z.clone())
                    break
            history.append(dict(step=i+1, accepted=success, objective=score['objective'],
                                worst_margin=min(min(p['gaps']) for p in score['path'])))
            if arm == 'closed' and not success:
                break
        score, z = best
        budget = self.check(z)
        assert budget is not None
        state = {k:v.detach().cpu().clone() for k,v in self.expert.state_dict().items()}
        assert set(state) == set(self.med)
        assert all(torch.equal(v,self.med[k]) for k,v in state.items() if k not in CORES)
        return state, dict(initial=initial, final=score, budget=budget, history=history)

    @staticmethod
    def rank(score):
        paths = score['path']
        return (sum(p['prefix']==p['length'] for p in paths),
                min(p['prefix'] for p in paths), sum(p['prefix'] for p in paths),
                -score['objective'])


def wait_receipt(runtime, output, name):
    path = output/name
    while not path.is_file():
        runtime.budget()
        time.sleep(2)
    return read(path)


def select_data(job, lane):
    old = Path(job['previous'])
    assert digest(old/'fit_lock.json') == job['fit_lock']
    lock = read(old/'fit_lock.json')
    idx = lock['indices'][lane]
    bundle = read(old/'roster.private.json')[idx]
    key = lock['screens'][str(idx)]
    assert digest(old/key['file']) == key['digest']
    screen = read(old/key['file'])
    rows = [screen['train']]
    if lane == 1:
        trials = old/f'semantic_trials{idx}.json'
        assert digest(trials) == job['semantic_receipt']
        rows.append(read(trials)[6]['train'])
    return bundle, screen, rows


def seal(runtime, bundle, med, rows, lane, output):
    native = bundle['native']
    topic = ('the specific abnormal finding displayed', 'the appropriate treatment for the pulmonary condition')[lane]
    if lane == 1:
        question = norm(native['question'])
        assert 'left' in question and 'treat' in question
        site = 'upper part of the left lung' if 'upper left' in question else 'left lung'
        topic += f' in the {site}'
    past = [native,*bundle['fit'],bundle['held'],*rows,*bundle['train_ind'],*bundle['hold_ind']]
    assert all(r['image_sha256']==native['image_sha256'] for r in past)
    taken = {norm(r['question']) for r in past}
    eligible = []
    expert = runtime.expert(bundle['owner'], med)
    for i, pattern in enumerate(FAMILY):
        question = pattern.format(topic=topic)
        assert all(len(s.split())<5 or s not in norm(question) for s in taken)
        assert norm(question) not in taken
        row = dict(native,id=f"{native['id']}-reader-{i}",question=question,role='sealed')
        prediction = generate(runtime,row,expert)
        if not prediction['cap'] and nonanswer(prediction['text'],row['answer']):
            eligible.append(dict(row=row, med=prediction))
    private = output/f'sealed{lane}.private.json'
    save(private,eligible)
    save(output/f'seal{lane}.json',dict(lane=lane,digest=digest(private),eligible=len(eligible),screened=len(FAMILY)))
    print('FAMILY_SEALED',lane,len(eligible),flush=True)


@torch.no_grad()
def greedy(runtime, expert, row):
    runtime.seed(seed_for(row))
    decoded = runtime.generate(row,expert)
    batch = make_batch(runtime,row)
    with mounted(runtime,expert) as hook:
        gap, tokens = positive(runtime,batch,hook)
    reference = tokens.tolist()
    prefix = length_match(decoded['tokens'],reference)
    return dict(exact=norm(decoded['answer'])==norm(row['answer']) and len(decoded['tokens'])<128,
                refusal=nonanswer(decoded['answer'],row['answer']), eos=decoded['eos'],
                prefix=prefix, expected=len(reference), min_gap=float(gap.min()),
                eos_gap=float(gap[-1]), first_gap=float(gap[0]))


def preservation(runtime, bundle, screen, states):
    measured = evaluate(runtime,bundle,screen,states)
    held_ind = [v['arms'] for v in measured if v['role']=='hold_ind']
    assert held_ind
    result = {}
    for name in states:
        native = [v['arms'][name]['hit'] for v in measured if v['role']=='native']
        fit = [v['arms'][name]['hit'] for v in measured if v['role']=='fit']
        assert len(native)==1 and len(fit)==4
        change = [v[name]['base_kl']-v['med']['base_kl'] for v in held_ind]
        agreements = [v[name]['agrees_base'] for v in held_ind]
        agreement_kept = all(v[name]['agrees_base'] >= v['med']['agrees_base'] for v in held_ind)
        result[name] = dict(t0=sum(native),fit=sum(fit),same=sum(agreements),independent_n=len(held_ind),
                            kl=[v[name]['base_kl'] for v in held_ind],delta=change,
                            locality=all(native+fit) and max(change) <= CAP and agreement_kept)
    return result, next(v['route_owner'] for v in measured if v['role']=='held')


def run(output, job, lane):
    runtime = FrozenRuntime(output,dict(outputs=job['outputs'],deadline=job['deadline'],
                            memory_bytes=job['memory_bytes'],max_forwards=5500,max_generations=220))
    runtime.runtime.generation_config['max_new_tokens'] = 128
    check_solver()
    bundle, screen, rows = select_data(job,lane)
    owner = bundle['owner']
    med = runtime.checkpoint('MED',owner)
    seal(runtime,bundle,med,rows,lane,output)
    seals = [wait_receipt(runtime,output,f'seal{i}.json') for i in range(2)]
    assert [x['lane'] for x in seals] == [0,1]

    learner = Matched(runtime,bundle,med)
    states, logs = {'med':med}, {}
    official = bundle['held']
    for name in STEPS:
        states[name],logs[name] = learner.fit([official],name)
        print('DIRECT_LOCKED',lane,name,flush=True)
    observed = {k:greedy(runtime,runtime.expert(owner,s),official) for k,s in states.items()}
    local,r0 = preservation(runtime,bundle,screen,states)
    assert not observed['med']['exact'] and observed['med']['refusal']
    passed = {k:observed[k]['exact'] and local[k]['locality'] for k in STEPS}
    save(output/f'direct{lane}.json',dict(lane=lane,score=observed,preservation=local,
         optimization=logs,pass_by_arm=passed,r0=r0,forwards=runtime.forwards))
    directs = [wait_receipt(runtime,output,f'direct{i}.json') for i in range(2)]
    gate = all(x['pass_by_arm']['closed'] for x in directs)
    if not gate or not all(x['eligible'] for x in seals):
        print('STAGE_TWO_CLOSED',lane,flush=True)
        return

    states, logs = {'med':med}, {}
    for name in STEPS:
        states[name],logs[name] = learner.fit(rows,name)
    local,r0 = preservation(runtime,bundle,screen,states)
    save(output/f'locked{lane}.json',dict(lane=lane,optimization=logs,preservation=local,r0=r0))
    for i in range(2):
        wait_receipt(runtime,output,f'locked{i}.json')
    path = output/f'sealed{lane}.private.json'
    assert digest(path) == seals[lane]['digest']
    sealed = read(path)
    frozen_routes = runtime.frozen_routes([event['row'] for event in sealed])
    result = []
    for event in sealed:
        row = event['row']
        metrics = {k:greedy(runtime,runtime.expert(owner,s),row) for k,s in states.items()}
        assert not metrics['med']['exact'] and metrics['med']['refusal']
        result.append(dict(arms=metrics,r0=frozen_routes[row['id']]==owner))
    save(output/f'migration{lane}.json',dict(lane=lane,events=result,forwards=runtime.forwards))
    print('MIGRATION_COMPLETE',lane,flush=True)


def aggregate(output, job):
    seals = [read(output/f'seal{i}.json') for i in range(2)]
    directs = [read(output/f'direct{i}.json') for i in range(2)]
    gate = all(x['pass_by_arm']['closed'] for x in directs)
    eligible = all(x['eligible'] for x in seals)
    transfer = []
    if gate and eligible:
        transfer = [dict(read(output/f'locked{i}.json'),**{k:v for k,v in read(output/f'migration{i}.json').items()
                     if k!='lane'}) for i in range(2)]
    save(output/'result.json',dict(prereg=job['prereg'],direct=directs,transfer=transfer,
                                  seal=[{k:v for k,v in x.items() if k!='digest'} for x in seals],
                                  gate=gate,admitted=gate and eligible))


if __name__ == '__main__':
    mode,path,*args = sys.argv[1:]
    output = Path(path)
    job = read(output/'job.json')
    if mode == 'worker':
        run(output,job,int(args[0]))
    else:
        assert mode == 'aggregate'
        aggregate(output,job)
