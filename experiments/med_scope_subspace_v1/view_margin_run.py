"""Bind human-readable inputs privately, then freeze fits and all choices before decoding."""
from pathlib import Path
from collections import Counter
import time

import numpy as np
import torch

from experiments.med_mdu_v2_admission_v1.freeze_data import norm
from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .decision_action_run import outcome, train_items
from .g0_t1g import digest, read, save, norm as answer_norm
from .reader_geometry_run import (TRAIN, TEST, exclusion, experts, prompt_vector, distances)
from .scope_transfer import once
from .view_margin import Metric, fit, score

WRITERS = ('mdu','D')


def bind(root):
    job = read(root/'job.json')
    old = Path(job['previous'])
    geom = old/'geometry'
    assert read(old/'exit.json')['code']==0
    receipt = read(geom/'items.lock.json')
    assert receipt['items']==digest(geom/'items.private.json')
    assert receipt['templates']==list(TRAIN+TEST)
    cases = read(geom/'items.private.json')
    config = read(Path(read(old/'job.json')['parent'])/'job.json')
    prior = exclusion(old,config,{t['image']['owner'] for t in cases.values()})
    pool = {tag:{} for tag in cases}
    for p in read(old/'panel.private.json'):
        if p['family']=='original' and p['kind']=='unused':
            v = cases[p['tag']]
            assert v['image']['image_sha256']==p['row']['image_sha256']
            assert v['image']['owner']==p['owner']
            pool[p['tag']][str(p['ordinal'])]=p['row']['question']
    inputs = read(root/'rewrites.private.json')
    assert len(inputs)==10 and set(inputs)==set(cases)
    for tag,owner,pos,neg,path in train_items(config):
        meta = cases[tag]
        c = meta['contents']
        assert owner==meta['image']['owner'] and meta['state']==digest(path)
        assert [t['question'] for t in c]==[t['question'] for t in pos[:5]+neg]
        assert len({answer_norm(t['answer']) for t in c[:5]})==1
        image = meta['image']['image_sha256']
        for t in c+pos:
            prior.add((image,norm(t['question'])))
            for form in TRAIN+TEST:
                prior.add((image,norm(form.format(q=t['question'].strip()))))
        assert inputs[tag]['unused'].keys()==pool[tag].keys()
        assert len(inputs[tag]['lines'])==1+len(neg)
    seen = set()
    counts = Counter()
    collisions = []
    for tag,case in sorted(cases.items()):
        spec = inputs[tag]
        ids = [0,*range(5,len(case['contents']))]
        case['train'] = []
        case['queries'] = []
        def register(text,part,i,f):
            identity = case['image']['image_sha256'],norm(text)
            assert identity[1] and len(text)<256 and text==text.strip()
            if identity in prior or identity in seen:
                collisions.append((tag,part,i,f))
            seen.add(identity)
            counts[part]+=1
        for j,idx in enumerate(ids):
            original = case['contents'][idx]['question'].strip()
            training,*variants = spec['lines'][j]
            assert len(variants)==3
            register(training,'train',j,0)
            case['train'].append([original,training,*[s.format(q=original) for s in TRAIN]])
            for f,text in enumerate(variants):
                role='pos' if j==0 else 'neg'
                register(text,role,j,f)
                case['queries'].append([role,j,f,text])
        for i in sorted(spec['unused'],key=int):
            assert len(spec['unused'][i])==3
            for f,text in enumerate(spec['unused'][i]):
                register(text,'extra',int(i),f)
                case['queries'].append(['extra',int(i),f,text])
    assert counts==dict(train=40,pos=30,neg=90,extra=75)
    assert not collisions,collisions
    assert len(seen)==235
    once(root/'items.private.json',cases)
    once(root/'items.lock.json',dict(prereg=job['prereg'],training=digest(geom/'items.lock.json'),
        counts=dict(counts),overlap=0,items=digest(root/'items.private.json'),
        inputs=digest(root/'rewrites.private.json')))
    print('BOUND',dict(counts),flush=True)
    return cases




def row(case,role,i,f,text):
    return dict(case['image'],question=text,id=f"scope-{case['tag']}-{role}-{i}-{f}")


def cached_vectors(rt,root,case,states,training):
    tag = case['tag']
    src = 'support' if training else 'query'
    path = root/f'{tag}.{src}.private.npy'
    lock = root/f'{tag}.{src}.lock.json'
    if training:
        questions = [('support',j,f,text) for j,g in enumerate(case['train'])
                     for f,text in enumerate(g[:2])]
    else:
        questions = case['queries']
    if not path.exists():
        values = [prompt_vector(rt,row(case,*u)).cpu().numpy() for u in questions]
        with path.open('xb') as out:
            np.save(out,np.stack(values),allow_pickle=False)
        save(lock,dict(states=states,items=digest(root/'items.lock.json'),cache=digest(path)))
    assert read(lock)==dict(states=states,items=digest(root/'items.lock.json'),cache=digest(path))
    values = np.load(path,allow_pickle=False)
    assert values.shape==(len(questions),14336)
    return values


def freeze_directions(rt,root,cases):
    old = Path(read(root/'job.json')['previous'])/'geometry'
    features = {}
    for tag,case in cases.items():
        _,states = experts(rt,case)
        previous = old/f'{tag}.tr.private.npz'
        assert read(previous.with_suffix('.lock'))==dict(states=states,
            binding=digest(old/'items.lock.json'),features=digest(previous))
        with np.load(previous,allow_pickle=False) as raw:
            frozen = raw['x'][[0,*range(5,len(case['contents']))]]
        assert frozen.shape==(len(case['train']),4,14336)
        current = cached_vectors(rt,root,case,states,True).reshape(len(frozen),2,14336)
        features[tag] = np.concatenate((current,frozen),axis=1)
    once(root/'support.lock.json',dict(items=digest(root/'items.lock.json'),
         states={k:digest(root/f'{k}.support.lock.json') for k in cases}))
    print('SUPPORT_LOCKED',len(features),rt.forwards,flush=True)
    models,receipts,checks = {},{},[]
    for tag,case in cases.items():
        others = sorted(set(features)-{tag})
        assert len(others)==9 and all(cases[k]['image']['image_sha256']!=case['image']['image_sha256']
                                      for k in others)
        metric = Metric([features[k] for k in others])
        for held in range(len(case['train'])):
            # Index zero denotes the full local support used in the extra panel.
            ids = [i for i in range(len(case['train'])) if held==0 or i!=held]
            assert ids[0]==0 and (held==0 or held not in ids)
            model = fit(features[tag][ids],[case['train'][i] for i in ids],metric)
            models[tag,held] = model
            receipts[f'{tag}-{held}'] = dict(support=ids,others=others,
                  rules={k:v.receipt() for k,v in model[0].items()})
            checks.append(dict(source=tag,held=held,negative=len(ids)-1,
                  **{k:v.audit for k,v in model[0].items() if v.audit}))
    assert len(models)==40 and not rt.generations
    once(root/'directions.lock.json',dict(support=digest(root/'support.lock.json'),rules=receipts))
    print('DIRECTIONS_LOCKED',len(models),flush=True)
    return models,checks


def freeze_actions(rt,root,cases,models):
    tests = []
    for tag,case in cases.items():
        _,states = experts(rt,case)
        vectors = cached_vectors(rt,root,case,states,False)
        indexed = {(role,j,f):(v,text) for (role,j,f,text),v in zip(case['queries'],vectors,strict=True)}
        for role,i,f,text in case['queries']:
            if role=='pos':
                continue
            held = i if role=='neg' else 0
            model = models[tag,held]
            tests.append(dict(source=tag,kind=role,number=i,style=f,
                 scores=[score(model,*indexed[key]) for key in (('pos',0,f),(role,i,f))]))
    assert len(tests)==165 and not rt.generations
    once(root/'decisions.lock.json',dict(directions=digest(root/'directions.lock.json'),tests=tests))
    print('ACTIONS_LOCKED',len(tests),rt.forwards,flush=True)
    return tests


def decode_one(rt,root,case,nets,states,spec,vector,seal):
    role,j,f,text = spec
    query = row(case,*spec)
    private = root/(query['id']+'.private.json')
    if not private.exists():
        first = []
        def capture(_module,args):
            if not first:
                first.append(args[0][0,-1].detach().clone())
        handle = rt.layer.register_forward_pre_hook(capture)
        try:
            rt.runtime.generation_config['max_new_tokens'] = 1024
            base = decode(rt,query,None)
            binding = rt.base_binding(query)
        finally:
            handle.remove()
            rt.runtime.generation_config['max_new_tokens'] = 128
        x, = first
        err = float(np.max(np.abs(x.cpu().numpy()-vector)))
        if err:
            raise RuntimeError(f'Prefill discrepancy {err}')
        outputs = dict(base=base)
        for name in WRITERS:
            outputs[name] = decode(rt,query,nets[name])
        save(private,dict(outputs=outputs,states=states,binding=binding,parity=err,seal=seal))
    entry = read(private)
    assert entry['seal']==seal and entry['states']==states
    rt.runtime.generation_config['max_new_tokens'] = 1024
    assert entry['binding']==rt.base_binding(query)
    rt.runtime.generation_config['max_new_tokens'] = 128
    outputs = entry['outputs']
    target = answer_norm(case['contents'][0]['answer'])
    v = dict(base=outputs['base'],target=target,gold=target if role=='pos' else '')
    flags = {a:outcome(v,path) for a,path in outputs.items()}
    kl = None if role=='pos' else distances(rt,query,v['base'],nets)
    return dict(source=case['tag'],kind=role,number=j,style=f,answers=flags,kl=kl,
                parity=entry['parity'])


def observe(rt,root,cases):
    seal = digest(root/'decisions.lock.json')
    events = []
    for tag,case in cases.items():
        nets,states = experts(rt,case)
        vectors = cached_vectors(rt,root,case,states,False)
        for index,(spec,vector) in enumerate(zip(case['queries'],vectors,strict=True)):
            dest = root/f'{tag}-{index}.observation.json'
            if not dest.exists():
                entry = decode_one(rt,root,case,nets,states,spec,vector,seal)
                save(dest,dict(seal=seal,event=entry))
            stored = read(dest)
            assert stored['seal']==seal
            e = stored['event']
            assert e['source']==tag and [e['kind'],e['number'],e['style']]==spec[:3]
            events.append(e)
        print('GENERATED',tag,len(events),rt.generations,rt.forwards,flush=True)
    assert len(events)==195
    return events


@torch.no_grad()
def run(root):
    start = time.time()
    job = read(root/'job.json')
    cases = bind(root)
    rt = runtime_for(root,job,1000,600)
    models,checks = freeze_directions(rt,root,cases)
    tests = freeze_actions(rt,root,cases,models)
    del models
    events = observe(rt,root,cases)
    result = dict(prereg=job['prereg'],events=events,tests=tests,checks=checks,
        inventory=read(root/'items.lock.json')['counts'],
        runtime=dict(seconds=time.time()-start,elapsed=time.time()-job['started'],
                     peak_reserved=torch.cuda.max_memory_reserved(),
                     generations=rt.generations,forwards=rt.forwards))
    once(root/'results.json',result)
    once(root/'results.lock.json',dict(decisions=digest(root/'decisions.lock.json'),
                                       results=digest(root/'results.json')))
    print('COMPLETE',len(events),len(tests),flush=True)
