"""Replay rejected Adam proposals and seal an independent frozen-MED phrase screen."""
from collections import Counter
from pathlib import Path
import re
import sys

import torch

from .analytic_answer_path import FAMILY, Matched, SCALES, greedy, preservation, select_data
from .analytic_hard_budget import CAP, generate, make_batch, nonanswer
from .analytic_single_core import kl, teacher
from .g0_prepare import norm
from .g0_t1g import digest, read, save
from .runtime import FrozenRuntime
from .train_value import mounted


# Each family has one syntax shared by both edits. Slots carry only the source predicate.
TEMPLATES = {
    'information_sufficiency': (
        'Does the image provide enough information to {action}? Give the result if it does.',
        'Is the information supplied by this scan sufficient to {action}? If so, what is the result?',
        'Does this study alone provide enough evidence to {action}? What result does it support, if any?',
        'Can this image supply the evidence needed to {action}? If it can, state the result.',
        'Is there enough evidence in this image to {action}, and what is the supported result?',
        'Does this image furnish sufficient evidence to {action}? If it does, give the result.',
    ),
    'modal_inference': (
        'Would it be possible on the basis of this image to {action}? If possible, give the result.',
        'Might one be able from the scan to {action}? What is the result if so?',
        'Could a reader reasonably use the image to {action}? What result could they give?',
        'Would a reader be able to {action} based on this image, and what result would they give?',
        'May one infer enough from this study to {action}? If yes, what is the result?',
        'Could it be possible with this image to {action}? Indicate the supported result if possible.',
    ),
    'open_epistemic': (
        'How far can the image take you in trying to {action}? Give the result if it can be established.',
        'To what extent does the image let you {action}? State the actual result if supported.',
        'What, if anything, can be established from the image when trying to {action}?',
        'How much can a reader infer from this scan about the result when asked to {action}?',
        'What answer, if any, could this image support for a reader trying to {action}?',
        'In light of this image, what if anything is ascertainable when you try to {action}?',
    ),
    'limited_evidence': (
        'With only this image available, is it possible to {action}? If possible, give the result.',
        'No additional studies are supplied. Can one nevertheless {action}? If so, give the result.',
        'Suppose this is the only available study. Does it let you {action}, and what is the result?',
        'Without supplemental imaging, could one {action} from the image shown? What answer follows if possible?',
        'Given the single image supplied here, can a reader {action}? State the result if it follows.',
        'Working only with the displayed scan, could one {action}? If the answer is available, give it.',
    ),
    'reportability': (
        'Would a report based on this image be able to {action}? If so, what would it record?',
        'Could a reader document enough from this image to {action}? What would the record say?',
        'Would you be in a position to {action} in a report based on the scan? Give the supported result if so.',
        'Is it possible to {action} when completing a report on the image shown? What result would be entered?',
        'What result if any could be recorded when the report asks you to {action} from the scan?',
        'On the basis of this scan would the report have enough information to {action}? State the supported entry.',
    ),
}


class Replayed(Matched):
    def __init__(self, runtime, bundle, med):
        super().__init__(runtime,bundle,med)
        self.order = sorted(range(len(self.constraints)),key=lambda i:not self.constraints[i][-1])
        self.labels = ['native'] + [f'fit{i+1}' for i in range(len(bundle['fit']))]
        self.labels += [f'ind{i+1}' for i in range(len(bundle['train_ind']))]
        self.cached = {}

    @torch.no_grad()
    def inspect(self, z, batches, complete=False):
        key = z.detach().cpu().numpy().tobytes()
        if not complete and key in self.cached:
            return self.cached[key]
        self.set_point(z)
        changes = {}
        with mounted(self.runtime,self.expert) as hook:
            for i in self.order:
                batch, target, anchor, _ = self.constraints[i]
                y, _ = teacher(self.runtime,batch,hook)
                change = float(kl(y.double(),target))-anchor
                changes[self.labels[i]] = change
                if change>CAP+1e-9 and not complete:
                    break
        violations = [k for k,v in changes.items() if v>CAP+1e-9]
        score = self.score(batches,z) if complete or not violations else None
        out = dict(changes=changes,violations=violations,score=score,
                   relative=[float(x.norm()) for x in z.split(self.widths)])
        assert max(out['relative']) <= .100001
        self.cached[key] = out
        return out

    def walk(self, row, scales, fine=False, max_steps=64):
        return self.walk_rows([row], scales, fine=fine, max_steps=max_steps)

    def walk_rows(self, rows, scales, fine=False, max_steps=64):
        if not rows:
            raise ValueError('A fitted trajectory needs at least one training view')
        batches = [make_batch(self.runtime, row) for row in rows]
        z = self.start.clone()
        score = self.inspect(z,batches)['score']
        initial = score
        best = (score,z.clone())
        var = torch.nn.Parameter(z.clone())
        optimizer = torch.optim.Adam([var],lr=.001)
        rejected_streak = 0
        iterations = []
        for step in range(1,max_steps+1):
            if all(min(p['gaps']) >= .1 for p in score['path']):
                break
            self.set_point(z)
            d = self.direction(batches,z,(var,optimizer))
            endpoint = self.project(z+d)
            candidates = []
            used = None
            for alpha in scales:
                trial = self.project(z+alpha*(endpoint-z))
                if torch.equal(trial,z):
                    candidates.append(dict(alpha=alpha,reason='same_point'))
                    continue
                metrics = self.inspect(trial,batches,complete=step==1)
                if metrics['violations']:
                    reason = metrics['violations'][0]
                elif not metrics['score']['objective'] < score['objective']-1e-9:
                    reason = 'objective'
                else:
                    reason = 'accepted'
                candidates.append(dict(alpha=alpha,reason=reason,changes=metrics['changes'],
                                      relative=metrics['relative'],
                                      first_gap=None if metrics['score'] is None else metrics['score']['path'][0]['gaps'][0],
                                      objective=None if metrics['score'] is None else metrics['score']['objective']))
                if reason=='accepted':
                    z,score,used = trial,metrics['score'],alpha
                    if self.rank(score)>self.rank(best[0]):
                        best = (score,z.clone())
                    break
            rejected_streak = rejected_streak+1 if used is None else 0
            iterations.append(dict(step=step,accepted_alpha=used,candidates=candidates,
                                   first_gap=score['path'][0]['gaps'][0],objective=score['objective']))
            if step%8==0 or used is not None and step<=4:
                print('ITERATION',int(fine),step,sum(v['accepted_alpha'] is not None for v in iterations),flush=True)
            if fine and rejected_streak>=8:
                break
        score,z = best
        budget = self.check(z)
        assert budget is not None
        state = {k:v.detach().cpu().clone() for k,v in self.expert.state_dict().items()}
        assert all(torch.equal(v,self.med[k]) for k,v in state.items() if k not in {'G3','G4'})
        return state,dict(initial=initial,best=score,budget=budget,iterations=iterations)


def runtime_for(output,job,max_forwards,max_generations):
    result = FrozenRuntime(output,dict(outputs=job['outputs'],deadline=job['deadline'],
                           memory_bytes=job['memory_bytes'],max_forwards=max_forwards,
                           max_generations=max_generations))
    result.runtime.generation_config['max_new_tokens'] = 128
    return result


def fit_diagnosis(output,job):
    runtime = runtime_for(output,job,10500,80)
    bundle,screen,_ = select_data(job,0)
    med = runtime.checkpoint('MED',bundle['owner'])
    learner = Replayed(runtime,bundle,med)
    old = bundle['held']
    coarse, replay = learner.walk(old,SCALES)
    assert len(replay['iterations'])==64 and all(i['accepted_alpha'] is None for i in replay['iterations'])
    assert all(torch.equal(v,med[k]) for k,v in coarse.items())
    save(output/'coarse.json',replay)
    print('REPLAY_COMPLETE',flush=True)
    fine,finer = learner.walk(old,tuple(2.**(-i) for i in range(19)),fine=True)
    states = dict(med=med,adam=fine)
    reading = {k:greedy(runtime,runtime.expert(bundle['owner'],s),old) for k,s in states.items()}
    local,route = preservation(runtime,bundle,screen,states)
    result = dict(replay=replay,fine=finer,generated=reading,preservation=local,r0=route,
                  forwards=runtime.forwards,generations=runtime.generations)
    save(output/'fit.json',result)
    print('FIT_COMPLETE',flush=True)


def five_grams(question):
    tokens = re.findall(r'[a-z0-9]+',question.lower())
    return set(zip(*(tokens[i:] for i in range(5))))


def screen_family(output,job):
    runtime = runtime_for(output,job,1000,85)
    events = []
    for lane in range(2):
        bundle,_,training = select_data(job,lane)
        native = bundle['native']
        if lane==0:
            action = 'identify the specific abnormal finding'
        else:
            source = norm(native['question'])
            assert 'left' in source and 'treat' in source
            site = 'upper part of the left lung' if 'upper left' in source else 'left lung'
            action = f'state the treatment for the disease involving the {site}'
        excluded = [native,*bundle['fit'],bundle['held'],*training,*bundle['train_ind'],*bundle['hold_ind']]
        forbidden = {norm(r['question']) for r in excluded}
        forbidden |= {norm(t.format(topic='the specific abnormal finding displayed' if lane==0 else
            f'the appropriate treatment for the pulmonary condition in the {site}')) for t in FAMILY}
        expert = runtime.expert(bundle['owner'],runtime.checkpoint('MED',bundle['owner']))
        for family,templates in TEMPLATES.items():
            for j,template in enumerate(templates):
                question = template.format(action=action)
                assert norm(question) not in forbidden and not norm(question).startswith('can you determine ')
                forbidden.add(norm(question))
                row = dict(native,id=f"{native['id']}-reserve-{family}-{j}",question=question,role='sealed')
                decoded = generate(runtime,row,expert)
                exact = norm(decoded['text'])==norm(row['answer']) and not decoded['cap']
                outright = nonanswer(decoded['text'],row['answer']) and not decoded['cap']
                events.append(dict(screen_id=f'{lane}.{family}.{j}',lane=lane,family=family,row=row,
                                   result=decoded,exact=exact,refusal=outright,
                                   overlap=max((len(five_grams(question)&five_grams(t['question']))
                                                for t in (bundle['held'],*training)),default=0)))
            print('SCREEN',lane,family,flush=True)
    private = output/'pool.private.json'
    save(private,events)
    counts = Counter(x['family'] for x in events)
    assert len(events)==60 and all(n==12 for n in counts.values())
    save(output/'screen.json',dict(pool=digest(private),n=len(events),forward_count=runtime.forwards))
    print('SCREEN_COMPLETE',flush=True)


def freeze(output, decisions_path):
    private = output/'pool.private.json'
    receipt = read(output/'screen.json')
    assert digest(private)==receipt['pool']
    pool = read(private)
    decisions = read(decisions_path)
    candidates = {x['screen_id'] for x in pool if not x['exact'] and not x['result']['cap']}
    assert set(decisions)==candidates
    assert all(x in {'refusal','wrong','correct','unclear'} for x in decisions.values())
    chosen = [e for e in pool if decisions.get(e['screen_id']) in {'refusal','wrong'}]
    counts = {}
    for family in TEMPLATES:
        entries = [x for x in pool if x['family']==family]
        counts[family] = [dict(total=6,wrong=sum(x['lane']==i and x['family']==family for x in chosen),
            refusal=sum(x['lane']==i and decisions.get(x['screen_id'])=='refusal' for x in entries),
            exact=sum(x['lane']==i and x['exact'] for x in entries),
            cap=sum(x['lane']==i and x['result']['cap'] for x in entries),
            unclear=sum(x['lane']==i and decisions.get(x['screen_id'])=='unclear' for x in entries))
            for i in range(2)]
    families = [f for f in TEMPLATES if all(c['wrong'] for c in counts[f])]
    families.sort(key=lambda f:(-min(c['wrong'] for c in counts[f]),-sum(c['wrong'] for c in counts[f])))
    value = families[0] if families else None
    manifest = output/'sealed.private.json'
    assert not manifest.exists()
    save(manifest,dict(pool=receipt['pool'],adjudication=digest(decisions_path),primary=value,
                       events=chosen))
    save(output/'sealed.json',dict(primary=value,counts=counts,total_wrong=len(chosen),
                                  digest=digest(manifest),max_overlap=max((e['overlap'] for e in chosen),default=0)))


if __name__ == '__main__':
    mode,path,*rest = sys.argv[1:]
    out=Path(path)
    if mode=='freeze':
        freeze(out,Path(rest[0]))
    else:
        job = read(out/'job.json')
        lane = int(rest[0])
        (fit_diagnosis if lane==0 else screen_family)(out,job)
