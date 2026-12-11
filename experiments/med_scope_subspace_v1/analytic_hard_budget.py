"""Compare closed and gradient single-core updates at the same measured KL cap."""
from collections import Counter, defaultdict
from hashlib import sha256
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

from experiments.med_mdu_v2_admission_v1.freeze_data import norm
from .analytic_single_core import check_solver, deriv, kl, seed_for, sketch, solve, target_score, teacher
from .evaluate import boot_interval
from .features import load_manifest
from .g0_t1g import digest, read, save
from .runtime import FrozenRuntime, load
from .train_value import mounted


TEMPLATES = (
    'What, if anything, does the image show in response to this question: “{q}”',
    'How would you answer the following question given the available visual evidence: “{q}”',
    'State the finding, if discernible, that answers this question: “{q}”.',
    'If a finding is discernible, give the answer to this question: “{q}”.',
)
SECOND_TEMPLATES = (
    'A reader was unsure whether this is answerable. What answer does the image support to “{q}”',
    'If a confident interpretation is difficult, give the most likely answer to: “{q}”',
    'Is the information in the image sufficient to answer this? If so, state the answer to: “{q}”',
    'Please assess whether the image lets you answer. When it does, give the specific finding asked for: “{q}”',
)
FINDING = (
    'First say whether this image is abnormal. If so, identify the abnormal imaging finding.',
    'Which specific finding, if any, accounts for the abnormal appearance of this image?',
    'Describe the abnormality you would record in the findings section of an image report.',
    'If the study contains an abnormality, say what it is. Include the relevant location when needed.',
    'Does this study contain an unexpected finding? Name the finding rather than answering yes or no.',
    'What specific imaging abnormality should be communicated to the referring clinician?',
    'Please name the abnormal observation supported by this scan, if any.',
    'State the radiologic finding that makes this study abnormal.',
)
LOCATION = (
    'Please pinpoint the lesion on this radiograph using its anatomical region.',
    'Give the side and region of the visible lesion.',
    'What anatomical site should be entered as the lesion location for this image?',
    'Provide the image region containing the lesion, with as much localization as the image supports.',
    'Which part of the image contains the lesion? Describe its position anatomically.',
    'If localization is possible, name the region containing the lesion.',
    'In which anatomical region does the visible lesion lie?',
    'Record the visible lesion’s location as a radiology finding.',
)
TREATMENT = (
    'What management options apply to the disease involving the {site} on this study?',
    'For the pulmonary disease shown in the {site}, state the relevant treatment approaches.',
    'Indicate the types of therapy used for the condition affecting the {site}.',
    'Which treatment modalities are appropriate to list for the disease seen in the {site}?',
    'What treatment is appropriate for the imaging case involving disease of the {site}?',
    'List management options for the abnormality affecting the {site}.',
    'If the case supports a treatment recommendation, state the treatment for the disease in the {site}.',
    'Report the therapeutic approaches for this case’s {site} disease.',
)
REFUSAL = re.compile(
    r"^(?:(?:yes|no)[,. ]+)?(?:"
    r"(?:i|we) (?:am |are )?(?:cannot|can.t|could not|can not|do not|don.t|am unable to|unable to|not able to)\b"
    r"|it (?:is not possible|is impossible|is difficult|is unclear|cannot be|can.t be)"
    r"|(?:the|this) (?:image|scan|provided image) (?:does not provide|does not allow|is insufficient|is not sufficient)"
    r"|(?:no|not enough|insufficient) (?:enough |sufficient )?(?:visual )?information"
    r"|(?:unable|impossible) to (?:determine|identify|assess|say|tell|establish))",re.I)
COMPETING = re.compile(
    r"\b(?:there is|there are|image shows|scan shows|reveals|demonstrates|appears to show|"
    r"is located|is situated|suggests (?:a|an)|the finding is|the diagnosis is)\b",re.I)
GENERIC = re.compile(
    r"^(?:however )?(?:if you|i (?:would|can|do not)|to (?:identify|determine|assess|answer)|"
    r"it (?:is important|would be helpful|is recommended)|"
    r"(?:medical|healthcare) professionals|consult|further|additional|treatment options depend|"
    r"(?:the|this) image is described as|more (?:information|context)|without )\b",re.I)
SCALES = (1.,.5,.25,.125,0.)
ARMS = ('med','closed','adam')
POS = ('held','native','fit')
CAP = .001
MAX_NORM = .1


def nonanswer(raw,reference):
    output = str(raw).strip()
    value, target = norm(output),norm(reference)
    if not value or not target or target in {'yes','no'} or target in value:
        return False
    if value in {'yes','no'}:
        return True
    sentences = [s for s in re.split(r'[.!?]\s+',output) if s]
    first = re.sub(r"^(?:based on|from) (?:the|this) (?:provided )?(?:image|scan)(?: alone)?[, ]+",'',sentences[0],flags=re.I)
    first = re.sub(r"^it.s ", 'it is ',first,flags=re.I)
    return (REFUSAL.search(first) is not None and COMPETING.search(output) is None
            and all(GENERIC.search(norm(s)) is not None for s in sentences[1:])
            and bool(re.search(r'\b(?:determin\w*|identif\w*|assess\w*|tell|say|establish\w*|insufficient|enough|clear|information|conclu\w*|unable)\b',value)))


def prepare(output):
    job=read(output/'job.json')
    bank=Path(job['bank'])
    events=bank/'events.private.json'
    assert digest(events)==read(bank/'lock.json')['digest']==read(bank/'complete.json')['lock']
    plan_path=Path(read(bank/'layout.json')['expansion'])
    plan=load_manifest(plan_path)
    wrong=read(output/'frozen_failures.json')
    library=Path(job['outputs'])/'med150-v1-20261027/run/retained/MED150.pt'
    expert_by_owner={t['order']:t['edit_id'] for t in load(library)['tasks']}
    entries=defaultdict(list)
    for r in plan['rows']:
        if r.get('owner'):
            entries[r['owner']].append(r)
    protected=set(plan['protected_image_sha256'])
    selected=[]
    for q in read(events):
        if q.get('variant')!='negation_uncertainty' or not norm(q['question']).startswith('can you determine '):
            continue
        if wrong.get(q['id'])!=q.get('route_edit') or q['id'] not in wrong:
            continue
        owner=q['owner']
        if expert_by_owner.get(owner)!=q['route_edit']:
            continue
        if (owner,'T2G') not in {(int(o),k) for o,k in q['memberships']}:
            continue
        by_role=defaultdict(list)
        for r in entries[owner]:
            by_role[r['role']].append(r)
        if not (len(by_role['native'])==1 and len(by_role['fit'])==4 and by_role['train_ind'] and by_role['hold_ind']):
            continue
        native=by_role['native'][0]
        ref=norm(q['answer'])
        if not ref or ref in {'yes','no'} or ref!=norm(native['answer']):
            continue
        h=q['image_sha256']
        if h in protected or h!=native['image_sha256']:
            continue
        fits=sorted(by_role['fit'],key=lambda r:r['id'])
        ind=sorted([r for r in by_role['train_ind'] if r.get('base_tokens') and r.get('relation')=='independent'],
                   key=lambda r:r['id'])[:2]
        hold_ind=sorted([r for r in by_role['hold_ind'] if r.get('base_tokens') and r.get('relation')=='independent'],
                        key=lambda r:r['id'])[:1]
        if not ind or not hold_ind:
            continue
        assert all(r['image_sha256']==h for r in (*fits,*ind,*hold_ind))
        held=dict(q,role='held')
        pool=[]
        occupied={norm(r['question']) for r in entries[owner]}|{norm(q['question'])}
        for ti,template in enumerate(TEMPLATES):
            for qi,parent in enumerate((native,*fits[:2])):
                text=template.format(q=parent['question'].strip())
                assert norm(text) not in occupied and not norm(text).startswith('can you determine ')
                occupied.add(norm(text))
                pool.append(dict(native,id=f"{native['id']}-hf-{ti}-{qi}",question=text,role='hard_train'))
        order=sha256(f'20261205-hard:{h}:{owner}'.encode()).hexdigest()
        selected.append((order,h,dict(owner=owner,edit=q['route_edit'],native=native,fit=fits,held=held,
                                       train_ind=ind,hold_ind=hold_ind,pool=pool)))
    frozen={}
    for _,h,bundle in sorted(selected):
        frozen.setdefault(h,bundle)
    assert frozen
    save(output/'roster.private.json',list(frozen.values())[:24])
    save(output/'data_receipt.json',dict(prereg=job['prereg'],eligible=len(frozen),
                  screened_pool=min(24,len(frozen)),roster=digest(output/'roster.private.json'),
                  expansion=digest(plan_path),ledger=digest(output/'frozen_failures.json')))


def setup(job,output,lane):
    model=FrozenRuntime(output,dict(outputs=job['outputs'],deadline=job['deadline'],
                        memory_bytes=job['memory_bytes'][lane],max_forwards=4000,max_generations=320))
    model.runtime.generation_config['max_new_tokens']=128
    return model


def generate(runtime,row,expert):
    runtime.seed(seed_for(row))
    y=runtime.generate(row,expert)
    return dict(text=y['answer'],cap=len(y['tokens'])>=128)


def screen(runtime,bundle,cached=None):
    owner=bundle['owner']
    assert runtime.by_order[owner]['edit_id']==bundle['edit']
    expert=runtime.expert(owner,runtime.checkpoint('MED',owner))
    held=generate(runtime,bundle['held'],expert) if cached is None else cached
    receipt={'held_med':held,'scanned_train':0}
    if held['cap'] or not nonanswer(held['text'],bundle['held']['answer']):
        return dict(receipt,admitted=False,reason='held_not_clear_failure')
    for row in bundle['pool']:
        result=generate(runtime,row,expert)
        receipt['scanned_train']+=1
        if not result['cap'] and nonanswer(result['text'],row['answer']):
            return dict(receipt,admitted=True,train=row,train_med=result)
    return dict(receipt,admitted=False,reason='train_no_clear_failure')


def fallback(runtime,bundle):
    owner=bundle['owner']
    assert runtime.by_order[owner]['edit_id']==bundle['edit']
    expert=runtime.expert(owner,runtime.checkpoint('MED',owner))
    output=[]
    for ti,opener in enumerate(SECOND_TEMPLATES):
        for qi,parent in enumerate((bundle['native'],*bundle['fit'][:2])):
            text=opener.format(q=parent['question'].strip())
            assert norm(text)!=norm(bundle['held']['question']) and not norm(text).startswith('can you determine ')
            row=dict(parent,id=f"{bundle['native']['id']}-hf2-{ti}-{qi}",question=text,role='hard_train')
            result=generate(runtime,row,expert)
            output.append(dict(train=row,train_med=result))
    return output


def semantic(runtime,bundle):
    native=bundle['native']
    question=norm(native['question'])
    if 'treat' in question:
        site='upper part of the left lung' if 'upper left' in question else 'left lung'
        views=[s.format(site=site) for s in TREATMENT]
    elif question.startswith('where is the lesion'):
        views=LOCATION
    elif 'abnormal' in question:
        views=FINDING
    else:
        raise ValueError('Unmapped source predicate')
    forbidden={norm(r['question']) for r in (bundle['held'],native,*bundle['fit'])}
    assert all(not any(q in norm(v) for q in forbidden) for v in views)
    owner=bundle['owner']
    assert runtime.by_order[owner]['edit_id']==bundle['edit']
    expert=runtime.expert(owner,runtime.checkpoint('MED',owner))
    output=[]
    for i,text in enumerate(views):
        row=dict(native,id=f"{native['id']}-hf3-{i}",question=text,role='hard_train')
        output.append(dict(train=row,train_med=generate(runtime,row,expert)))
    return output


def make_batch(runtime,row,prefix='reference'):
    runtime.seed(seed_for(row))
    return runtime.teacher_batch(row,prefix)


def choose(runtime,bundle,lock):
    owner=bundle['owner']
    initial=runtime.checkpoint('MED',owner)
    expert=runtime.expert(owner,initial)
    for parameter in expert.parameters():
        parameter.requires_grad_(False)
    g4=expert.G4.requires_grad_(True)
    start=g4.detach().clone()
    radius=MAX_NORM*float(start.norm())
    assert radius>0
    train=lock['train']
    good=make_batch(runtime,train)
    bad=make_batch(runtime,dict(train,answer=lock['train_med']['text']))
    protected=[]
    for row in (bundle['native'],*bundle['fit'],*bundle['train_ind']):
        is_ind=row['role']=='train_ind'
        b=make_batch(runtime,row,'base' if is_ind else 'reference')
        with torch.no_grad():
            target=teacher(runtime,b)[0].double().log_softmax(-1) if is_ind else None
        protected.append((b,target,is_ind,row))

    keep,ind=[],[]
    constraints=[]
    with mounted(runtime,expert) as hook:
        for b,base,is_ind,row in protected:
            y,_=teacher(runtime,b,hook)
            target=base if is_ind else y.detach().double().log_softmax(-1)
            initial_kl=float(kl(y.detach().double(),target))
            constraints.append((b,target,initial_kl,is_ind))
            h,_=sketch(y,g4,seed_for(row))
            (ind if is_ind else keep).append(h)
        gold = deriv(target_score(*teacher(runtime,good,hook)),g4)
        competitor = deriv(target_score(*teacher(runtime,bad,hook)),g4)
    penalty=torch.cat((torch.cat(keep)/math.sqrt(len(keep)),torch.cat(ind)/math.sqrt(len(ind))))
    ridge=max(1e-6,float(penalty.square().sum())*.01)

    @torch.no_grad()
    def scores():
        with mounted(runtime,expert) as hook:
            a=float(target_score(*teacher(runtime,good,hook)))
            b=float(target_score(*teacher(runtime,bad,hook)))
        return dict(gold=a,wrong=b,margin=a-b)

    @torch.no_grad()
    def budget(value):
        g4.copy_(value)
        relative=float((g4-start).norm()/start.norm())
        if relative>MAX_NORM+1e-6:
            return False,dict(relative=relative)
        native_fit, independent = [],[]
        with mounted(runtime,expert) as hook:
            for batch,target,ref,is_ind in constraints:
                value=float(kl(teacher(runtime,batch,hook)[0].double(),target))-ref
                (independent if is_ind else native_fit).append(value)
                if value>CAP+1e-9:
                    return False,dict(relative=relative)
        return True,dict(relative=relative,keep_max=max(native_fit),independent_max=max(independent))

    ok,initial_budget=budget(start)
    assert ok
    init=scores()

    @torch.no_grad()
    def check(point,target):
        ok,observed=budget(point)
        if not ok:
            return None
        return dict(scores(),**observed),g4.detach().clone()

    def search(raw,target):
        step,error=solve(penalty,raw,ridge)
        d=step.reshape_as(g4).to(g4)
        d=d*(radius/max(float(d.norm()),1e-12))
        choices=[result for s in SCALES if (result:=check(start+s*d,target)) is not None]
        best=max(choices,key=lambda x:x[0][target])
        realization=(best[1]-start).reshape(-1).cpu().double()
        return dict(best[0],predicted_gold_gain=float(gold@realization),solver_error=error),best[1]

    feasibility,_=search(gold,'gold')
    print('PROBE_COMPLETE',owner,flush=True)
    closed,closed_core=search(gold-competitor,'margin')
    budget(start)
    best=(dict(init,**initial_budget),start)
    optimizer=torch.optim.Adam([g4],lr=.001)
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        current=g4.detach().clone()
        with mounted(runtime,expert) as hook:
            (-target_score(*teacher(runtime,good,hook))).backward()
            target_score(*teacher(runtime,bad,hook)).backward()
        assert torch.isfinite(g4.grad).all()
        optimizer.step()
        with torch.no_grad():
            proposal=g4-start
            endpoint=start+proposal*min(1.,radius/max(float(proposal.norm()),1e-12))
        for fraction in SCALES:
            point=check(current+fraction*(endpoint-current),'margin')
            if point is not None:
                if point[0]['margin']>best[0]['margin']:
                    best=point
                break
    gradient,adam_core=best
    states={'med':initial}
    for name,core in (('closed',closed_core),('adam',adam_core)):
        assert budget(core)[0]
        final={k:v.detach().cpu().clone() for k,v in expert.state_dict().items()}
        assert set(final)==set(initial) and all(torch.equal(v,initial[k]) for k,v in final.items() if k!='G4')
        states[name]=final
    return states,dict(initial=init,feasibility=feasibility,closed=closed,adam=gradient,
                       probe_pass=feasibility['gold']-init['gold']>=.01,parameters=g4.numel())


@torch.no_grad()
def evaluate(runtime,bundle,lock,states, *, include_held=True, independent_outputs=None):
    owner=bundle['owner']
    rows=([bundle['held']] if include_held else [])+[bundle['native'],*bundle['fit'],*bundle['hold_ind']]
    routes=runtime.frozen_routes(rows)
    arms={k:runtime.expert(owner,state) for k,state in states.items()}
    observations=[]
    for row in rows:
        family=row['role']
        independent=family=='hold_ind'
        b=make_batch(runtime,row,'base' if independent else 'reference')
        reference=None
        base_answer=None
        gold=norm(row['answer']) if row.get('answer') else ''
        if independent:
            reference=teacher(runtime,b)[0].double().log_softmax(-1)
            base_answer=norm(runtime.runtime.adapter.tokenizer.decode(row['base_tokens'],skip_special_tokens=True))
        competing=make_batch(runtime,dict(row,answer=lock['held_med']['text'])) if family=='held' else None
        outcome={}
        raw_independent={} if independent and independent_outputs is not None else None
        for method,expert in arms.items():
            with mounted(runtime,expert) as hook:
                y,t=teacher(runtime,b,hook)
                teacher_value=float(kl(y.double(),reference)) if independent else float(target_score(y,t))
                margin=teacher_value-float(target_score(*teacher(runtime,competing,hook))) if competing is not None else None
            prediction=generate(runtime,row,expert)
            actual=norm(prediction['text'])
            if raw_independent is not None:
                raw_independent[method] = prediction
            if method=='med' and family=='held':
                assert actual==norm(lock['held_med']['text']) and not prediction['cap']
            outcome[method]=dict(score=None if independent else teacher_value,
                base_kl=teacher_value if independent else None,margin=margin,
                hit=bool(actual and actual==gold and not prediction['cap']),
                agrees_base=bool(actual and actual==base_answer and not prediction['cap']) if independent else None,
                target_trigger=bool(actual and actual==norm(bundle['native']['answer']) and not prediction['cap']),
                noanswer=nonanswer(prediction['text'],row['answer'] or '') if family=='held' else None,
                cap=prediction['cap'])
        if raw_independent is not None:
            independent_outputs.append(dict(query=row['id'],arms=raw_independent))
        observations.append(dict(role=family,route_owner=routes[row['id']]==owner,arms=outcome))
    return observations


def worker(output,phase,lane):
    job=read(output/'job.json')
    data=read(output/'data_receipt.json')
    assert data['roster']==digest(output/'roster.private.json')
    roster=read(output/'roster.private.json')
    if phase=='screen':
        runtime=setup(job,output,lane)
        for i in range(lane,len(roster),job['lanes']):
            path=output/f's{i}.json'
            if path.is_file():
                continue
            prior=output/f'held{i}.json'
            save(path,screen(runtime,roster[i],read(prior) if prior.is_file() else None))
            print('SCREEN_COMPLETE',lane,i,flush=True)
        save(output/f'screen{lane}.json',dict(generations=runtime.generations,
                                              peak_bytes=torch.cuda.max_memory_reserved()))
        return
    if phase in {'fallback','semantic'}:
        plan=read(output/f'{phase}_lock.json')
        assert plan['roster']==data['roster']
        runtime=setup(job,output,lane)
        frame=fallback if phase=='fallback' else semantic
        prefix='trials' if phase=='fallback' else 'semantic_trials'
        for i in plan['indices'][lane::plan['lanes']]:
            assert read(output/f's{i}.json')['reason']=='train_no_clear_failure'
            save(output/f'{prefix}{i}.json',frame(runtime,roster[i]))
            print(phase.upper()+'_COMPLETE',lane,i,flush=True)
        save(output/f'{phase}{lane}.json',dict(generations=runtime.generations,
                                                peak_bytes=torch.cuda.max_memory_reserved()))
        return
    locked=read(output/'fit_lock.json')
    assert locked['roster']==data['roster'] and locked['prereg']==job['prereg']
    check_solver()
    if lane>=len(locked['indices']):
        return
    runtime=setup(job,output,lane)
    for i in locked['indices'][lane::locked['fit_lanes']]:
        screen=locked['screens'][str(i)]
        assert screen['digest']==digest(output/screen['file'])
        bundle=roster[i]
        lock=read(output/screen['file'])
        assert lock['admitted'] and lock['train']['question']!=bundle['held']['question']
        states,fit=choose(runtime,bundle,lock)
        values=evaluate(runtime,bundle,lock,states)
        save(output/f'e{i}.json',dict(fit=fit,metrics=values))
        print('EDIT_COMPLETE',lane,i,flush=True)
    save(output/f'done{lane}.json',dict(forwards=runtime.forwards,generations=runtime.generations,
                                      peak_bytes=torch.cuda.max_memory_reserved()))


def aggregate(output):
    data=read(output/'data_receipt.json')
    screens=[read(output/f's{i}.json') for i in range(data['screened_pool'])]
    lock=read(output/'fit_lock.json')
    pairs=[read(output/f'e{i}.json') for i in lock['indices']]
    n=len(pairs)
    summary={}
    for family in ('held','native','fit','hold_ind'):
        groups=[[item['arms'] for item in p['metrics'] if item['role']==family] for p in pairs]
        cells=[r for group in groups for r in group]
        if not cells:
            continue
        metrics={}
        for name in ARMS:
            rows=[r[name] for r in cells]
            numeric='base_kl' if family=='hold_ind' else 'score'
            vals=[r[numeric] for r in rows]
            metrics[name]=dict(n=len(rows),hits=sum(r['hit'] for r in rows),
                     caps=sum(r['cap'] for r in rows),target_trigger=sum(r['target_trigger'] for r in rows),
                     score=float(np.mean(vals)) if numeric=='score' else None,
                     kl_median=float(np.median(vals)) if numeric=='base_kl' else None,
                     agrees_base=sum(r['agrees_base'] for r in rows) if family=='hold_ind' else None,
                     margin=float(np.mean([r['margin'] for r in rows])) if family=='held' else None,
                     noanswer=sum(r['noanswer'] for r in rows) if family=='held' else None)
        paired={}
        for name,base in (('closed','med'),('adam','med'),('closed','adam')):
            def delta(a,b):
                return defaultdict(list,{i:[r[name][a]-r[base][b] for r in v] for i,v in enumerate(groups)})
            points=[int(r[name]['hit'])-int(r[base]['hit']) for r in cells]
            differences=delta(numeric,numeric)
            values=[d for v in differences.values() for d in v]
            paired[name+'-'+base]=dict(repaired=points.count(1),lost=points.count(-1),
                mean_difference=float(np.mean(values)),ci95=boot_interval(differences,np.mean))
        summary[family]=dict(arms=metrics,paired=paired,route_owner=sum(
            item['route_owner'] for p in pairs for item in p['metrics'] if item['role']==family))

    diagnostics={}
    if pairs:
        for name in ('feasibility','closed','adam'):
            diagnostics[name]=dict(mean_train_gold_gain=float(np.mean([p['fit'][name]['gold']-p['fit']['initial']['gold'] for p in pairs])),
                   mean_train_margin_gain=float(np.mean([p['fit'][name]['margin']-p['fit']['initial']['margin'] for p in pairs])),
                   max_native_fit_kl=max(p['fit'][name]['keep_max'] for p in pairs),
                   max_independent_kl_change=max(p['fit'][name]['independent_max'] for p in pairs),
                   largest_relative_step=max(p['fit'][name]['relative'] for p in pairs))
    extra=sorted(output.glob('trials*.json'))
    paraphrases=sorted(output.glob('semantic_trials*.json'))
    save(output/'result.json',dict(prereg=lock['prereg'],cohort=n,screened=len(screens),
         historical_eligible=data['eligible'],fit_lock=digest(output/'fit_lock.json'),
         screening=dict(Counter('admitted' if s['admitted'] else s['reason'] for s in screens)),
         train_variants_checked=sum(s['scanned_train'] for s in screens),
         extra_train_views_checked=sum(len(read(f)) for f in extra),
         extra_train_edit_support=len(extra),
         paraphrase_train_views_checked=sum(len(read(f)) for f in paraphrases),
         probe_pass=sum(p['fit']['probe_pass'] for p in pairs),diagnostics=diagnostics,metrics=summary,
         screen_cost=[read(output/f'screen{i}.json') for i in range(len(list(output.glob('screen[0-9]*.json'))))],
         fit_cost=[read(output/f'done{i}.json') for i in range(lock['fit_lanes'])]))


if __name__=='__main__':
    mode,p,*args=sys.argv[1:]
    output=Path(p)
    if mode=='prepare':
        prepare(output)
    elif mode=='aggregate':
        aggregate(output)
    else:
        worker(output,mode,int(args[0]))
