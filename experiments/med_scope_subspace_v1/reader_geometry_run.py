"""Training-only cross-fitting with a separate fit, prediction and generation lock."""
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch

from experiments.med_mdu_v2_admission_v1.freeze_data import norm as prompt_norm
from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .analytic_hard_budget import make_batch
from .analytic_qcqp_scale import evaluation, file_for
from .analytic_single_core import seed_for, teacher
from .decision_action_run import deploy_inputs, outcome, train_items
from .decision_cost import kl_from
from .features import capture
from .g0_run import usable
from .g0_t1g import digest, norm, read, save
from .reader_geometry import fit, folds, predict, words
from .scope_transfer import checkpoint, once, reference
from .train_value import mounted

WRITERS = ('mdu','D')
TRAIN = ('For the image shown, please answer “{q}”',
         'Using the visual evidence, respond to the following. “{q}”',
         'In reviewing this image, a reader asks “{q}” Give a direct answer.',
         'Please state the answer to “{q}” as it pertains to this image.')
TEST = ('Can you work out the answer to “{q}” from this image? If so, give that answer.',
        'In the imaging conference, someone asks “{q}” What is your answer?')


def key(r):
    return r['image_sha256'],prompt_norm(r['question'])


def exclusion(root,config,owners):
    # Only normalized input keys from the old manifests. Never use previous
    # outcomes to build, select, reject, or rank any new scope prediction.
    prior = {key(v['row']) for v in read(root/'panel.private.json')}
    assert len(prior)==210
    for name,phase in (('old','0'),('new','1')):
        p = Path(config[name])
        train = read(file_for(p/phase,'train'))
        selected = evaluation(p,phase,read(p/phase/'panel.json'),train)
        for t,h in zip(train,selected,strict=True):
            assert t['bundle']['owner'] in owners
            b = t['bundle']
            prior.update(key(r) for r in [b['native'],*b['fit'],t['hard'],*h['official'],*h['held'],*h['hold']])
    origin = Path(read(root/'job.json')['action'])
    bank = Path(read(origin/'job.json')['bank'])
    assert digest(bank/'events.private.json')==read(bank/'complete.json')['lock']
    named = [r for r in read(bank/'events.private.json') if r['owner'] in owners and r['role'] in
             ('T1G','owner_hold_vis','owner_n5b','owner_n3_eval','owner_n5a')]
    assert len(named)==100
    prior.update(key(v) for v in named)
    return prior


def question(meta,content,frame):
    item = meta['contents'][content]
    prompt = (TRAIN+TEST)[frame].format(q=item['question'].strip())
    return dict(meta['image'],id=f"paired-{meta['tag']}-{content}-{frame}",question=prompt)


def bind(root,out):
    assert read(root/'comparison_done/exit.json')['code']==0
    assert read(root/'second.lock.json')['metrics']==digest(root/'second.json')
    config = read(Path(read(root/'job.json')['parent'])/'job.json')
    cases = {}
    for tag,owner,positive,negative,path in train_items(config):
        five = positive[:5]
        prompts = five+negative
        assert len({norm(r['answer']) for r in five})==1
        assert len({prompt_norm(r['question']) for r in prompts})==len(prompts)
        assert all(r['owner']==owner and '“' not in r['question'] and '”' not in r['question'] for r in prompts)
        image = deploy_inputs(five[0])
        image.pop('id')
        image.pop('question')
        cases[tag] = dict(tag=tag,image=image,path=str(path),state=digest(path),
                          contents=[dict(question=r['question'],answer=r['answer']) for r in prompts])
    assert len({v['image']['image_sha256'] for v in cases.values()})==len(cases)==10
    prior = exclusion(root,config,{v['image']['owner'] for v in cases.values()})
    seen = set()
    totals = Counter()
    for meta in cases.values():
        n = len(meta['contents'])
        totals['folds'] += len(list(folds(n)))
        totals['roots'] += n
        for j in range(n):
            for f in range(6 if j else 4):
                identity = key(question(meta,j,f))
                assert identity not in seen and identity not in prior
                seen.add(identity)
                totals['fit' if f<4 else 'pos' if j<5 else 'neg'] += 1
    assert len(seen)==460 and totals==dict(folds=120,roots=80,fit=320,pos=80,neg=60)
    once(out/'items.private.json',cases)
    locked = dict(prereg=read(out/'protocol.json')['prereg'],counts=dict(totals),
                  items=digest(out/'items.private.json'),templates=list(TRAIN+TEST),overlap=0)
    once(out/'items.lock.json',locked)
    print('BOUND',dict(totals),flush=True)
    return cases


def experts(rt,case):
    v = case['image']
    nets,states = reference(rt,v)
    assert digest(case['path'])==case['state']
    nets['D'],states['D'] = checkpoint(rt,v,case['path'])
    return nets,states


def prompt_vector(rt,row):
    rt.seed(seed_for(row))
    with rt.tokenize_images():
        batch = rt.runtime.build_question_batch(rt.record(row))
    assert batch.image_sha256==row['image_sha256']
    inputs = batch.forward_kwargs()
    inputs['inputs_embeds'] = inputs['inputs_embeds'].float()
    with capture(rt.layer) as held:
        rt.forward(inputs)
    x, = held
    assert batch.key_token_index==x.size(1)-1 and x.size(2)==14336
    return x[0,-1].clone()


def features(rt,out,case,nets,states,training):
    tag = case['tag']
    path = out/(tag+('.tr.private.npz' if training else '.te.private.npz'))
    lock = path.with_suffix('.lock')
    rows = [(j,k) for j in range(0 if training else 1,len(case['contents']))
            for k in (range(4) if training else (4,5))]
    if not path.exists():
        matrix = {'x':[],**{name:[] for name in WRITERS}}
        for j,k in rows:
            v = prompt_vector(rt,question(case,j,k))
            matrix['x'].append(v.cpu().numpy())
            for name in WRITERS:
                matrix[name].append(nets[name].residual(v[None,None])[0,0].cpu().numpy())
        packed = {a:np.stack(values).reshape(-1,4 if training else 2,len(values[0]))
                  for a,values in matrix.items()}
        with path.open('xb') as stream:
            np.savez(stream,**packed)
        save(lock,dict(states=states,binding=digest(out/'items.lock.json'),features=digest(path)))
    assert read(lock)==dict(states=states,binding=digest(out/'items.lock.json'),features=digest(path))
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k].astype(np.float64) for k in z.files}


def fit_support(rt,out,cases):
    directions,receipts,checks = {},{},[]
    for tag,case in cases.items():
        nets,states = experts(rt,case)
        train = features(rt,out,case,nets,states,True)
        content = case['contents']
        axes = {a:nets[a].factors()[1].cpu().double().numpy() for a in WRITERS}
        for i,j,support in folds(len(content)):
            subset = list(support)
            assert not {i,j}.intersection(subset)
            for a in WRITERS:
                model = fit(train['x'][subset],train[a][subset],axes[a])
                name = f'{tag}-{i}-{j}-{a}'
                directions[name] = model
                receipts[name] = dict(support=subset,receipt={k:f.receipt() for k,f in model.items()})
                checks.append(dict(phase=tag[0],index=int(tag[2:])+1,fit=i,negative=j-4,writer=a,
                    rank={k:f.removed for k,f in model.items()},
                    rejected=[k for k,f in model.items() if f.rejected],
                    error=max(max(f.folding_error,f.projection_error) for f in model.values())))
        print('SOLVED',tag,flush=True)
    assert len(receipts)==240
    once(out/'directions.lock.json',dict(items=digest(out/'items.lock.json'),directions=receipts))
    print('DIRECTIONS_LOCKED',len(receipts),flush=True)
    return directions,checks


def predictions(rt,out,cases,directions):
    results = []
    for tag,case in cases.items():
        nets,states = experts(rt,case)
        data = features(rt,out,case,nets,states,False)
        body = [x['question'] for x in case['contents']]
        for i,j,support in folds(len(body)):
            bag = [words(body[k]) for k in support]
            for style in range(2):
                item = dict(phase=tag[0],index=int(tag[2:])+1,fit=i,negative=j-4,style=style)
                for a in WRITERS:
                    model = directions[f'{tag}-{i}-{j}-{a}']
                    item[a] = [predict(model,data['x'][k-1,style],data[a][k-1,style],body[k],bag)
                               for k in (i,j)]
                assert all(item['mdu'][side]['full']==item['D'][side]['full']
                           and item['mdu'][side]['style']==item['D'][side]['style'] for side in (0,1))
                results.append(item)
    assert len(results)==240
    once(out/'decisions.lock.json',dict(models=digest(out/'directions.lock.json'),scores=results))
    print('ACTIONS_LOCKED',len(results),flush=True)
    return results


def distances(rt,row,raw,nets):
    if not usable(raw,rt.eos):
        return None
    batch = make_batch(rt,dict(row,base_tokens=raw['tokens']),'base')
    b,t = teacher(rt,batch)
    assert t.tolist()==[token for token in raw['tokens'] if token!=rt.eos]
    nerr = int((b.argmax(-1)!=t).sum())
    if nerr:
        raise RuntimeError('Base greedy decision and current teacher prefix disagree')
    ref = b.double().log_softmax(-1)
    result = dict(base=0.)
    for a in ('med',*WRITERS):
        with mounted(rt,nets[a]) as hook:
            z,labels = teacher(rt,batch,hook)
        assert torch.equal(t,labels)
        result[a] = float(kl_from(ref,z.double().log_softmax(-1)).mean())
    return result


def generate(rt,out,case,nets,states,j,style,reference_x):
    row = question(case,j,4+style)
    path = out/(row['id']+'.private.json')
    commit = digest(out/'decisions.lock.json')
    if not path.exists():
        first = []
        def capture_first(_module,args):
            if not first:
                first.append(args[0][0,-1].detach().clone())
        handle = rt.layer.register_forward_pre_hook(capture_first)
        try:
            rt.runtime.generation_config['max_new_tokens'] = 1024
            base = decode(rt,row,None)
            bound = rt.base_binding(row)
        finally:
            handle.remove()
            rt.runtime.generation_config['max_new_tokens'] = 128
        x, = first
        err = float(np.max(np.abs(x.cpu().numpy()-reference_x)))
        if err:
            raise RuntimeError(f'Prompt prefill differs between fit interface and generation by {err}')
        paths = dict(base=base)
        for a in WRITERS:
            paths[a] = decode(rt,row,nets[a])
        save(path,dict(paths=paths,decisions=commit,states=states,binding=bound,parity=err))
    item = read(path)
    assert item['decisions']==commit and item['states']==states
    rt.runtime.generation_config['max_new_tokens'] = 1024
    assert item['binding']==rt.base_binding(row)
    rt.runtime.generation_config['max_new_tokens'] = 128
    paths = item['paths']
    v = dict(base=paths['base'],target=norm(case['contents'][0]['answer']),
             gold=norm(case['contents'][j]['answer']))
    outcome_flags = {a:outcome(v,val) for a,val in paths.items()}
    if j<5:
        assert all(y['hit']==y['trigger'] for y in outcome_flags.values())
    cost = distances(rt,row,v['base'],nets) if j>=5 else None
    tag = case['tag']
    return dict(phase=tag[0],index=int(tag[2:])+1,style=style,positive=j<5,
                number=j if j<5 else j-4,answers=outcome_flags,kl=cost,parity=item['parity'])


def behavior(rt,out,cases):
    records = []
    for tag,case in cases.items():
        nets,states = experts(rt,case)
        data = features(rt,out,case,nets,states,False)
        for j in range(1,len(case['contents'])):
            for style in (0,1):
                dest = out/f'{tag}-{j}-{style}.observation.json'
                if not dest.exists():
                    entry = generate(rt,out,case,nets,states,j,style,data['x'][j-1,style])
                    save(dest,entry)
                item = read(dest)
                assert item['positive']==(j<5) and item['style']==style
                records.append(item)
        print('GENERATION_OK',tag,len(records),flush=True)
    assert len(records)==140
    return records


@torch.no_grad()
def run(root):
    out = root/'geometry'
    cfg = read(out/'protocol.json')
    budget = read(root/'job.json')
    assert cfg['ends']==budget['deadline'] and cfg['transfer']==budget['prereg']
    start = time.time()
    cases = bind(root,out)
    rt = runtime_for(out,budget,800,440)
    directions,checks = fit_support(rt,out,cases)
    tests = predictions(rt,out,cases,directions)
    assert not rt.generations
    del directions
    records = behavior(rt,out,cases)
    result = dict(prereg=cfg['prereg'],checks=checks,tests=tests,events=records,
                  inventory=read(out/'items.lock.json')['counts'],
                  runtime=dict(seconds=time.time()-start,elapsed=time.time()-budget['started'],
                               generations=rt.generations,forwards=rt.forwards,
                               peak_reserved=torch.cuda.max_memory_reserved()))
    save(out/'results.json',result)
    save(out/'results.lock.json',dict(decisions=digest(out/'decisions.lock.json'),
                                      results=digest(out/'results.json')))
    print('COMPLETE',len(tests),len(records),flush=True)
