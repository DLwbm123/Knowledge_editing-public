"""Bounded execution. Acquire only train views until the trained decision is sealed."""
import os
import time

import torch

from . import amplitude_calibration_queue as queue
from .amplitude_calibration_core import expert_for, logits, prepare, read_response, teacher_input, verify_states
from .prefix_budget150 import digest, norm, read, save
from .response_certificate_train import origin
from .runtime import load
from .scope_factorial_core import REG as PARENT
from .scope_factorial_fit import train_context as old_context, training
from .scope_factorial_math import solve
from .scope_free_queue import stable_usage
from .scope_pivot_math import kl

REG = '1b62148cf81e54f68efda47703e42f0013769cd7'
SIZES = dict(train=150, policy=3278, decode=3278)


def guard(root):
    path = root/'clock.json'
    if not path.exists():
        start = time.time()
        save(path, dict(reg=REG, started=start, deadline=start+43200, initial_bytes=stable_usage(root),
                        expected_bytes=850000000, reserve=9*2**30, cards={s:queue.info(s)[0] for s in (5,6)}))
    cfg = read(path)
    assert cfg['reg']==REG and time.time()<cfg['deadline']-150
    return cfg


def supervise(root,stage):
    guard(root)
    queue.REG = REG
    queue.size = stable_usage
    queue.supervise(root,stage)


def train_context(root):
    old = origin(root)
    dataset,_ = old_context(old)
    records,seal = training(old)
    assert seal['reg']==PARENT
    return dataset,{r['order']:r for r in records}


def features(b,a,u,y,reference):
    dist,cost,parts,winner = solve(b,a,u,y)
    before = kl(b,a)
    assert all(abs(cost[k]-reference[k])<1e-9 for k in 'KP')
    assert winner==reference['best']
    for k,v in parts.items():
        z = reference['parts'][k]
        assert (v is None and z is None) or abs(v-z)<1e-9
    absolute = {k:kl(b,q) for k,q in dist.items()}
    vectors = {k:(2*(q.sqrt()-b.sqrt())).float() for k,q in dist.items()}
    assert all(torch.isfinite(x).all() for x in vectors.values())
    return dict(before=before,D=absolute),vectors


@torch.no_grad()
def train_one(rt,ctx,i):
    (locked,sig,negatives,prior),history = ctx
    t = rt.by_order[i]
    src = t['native']
    rec = locked[i]
    rt.seed(t['seed'])
    expert = expert_for(rt,i)
    assert rec['state']==rt.cal_bank.lookup[i][1]
    assert rec['source']==src['image_sha256']==history[i]['image']
    basis = load(prior/'train'/f'{i}.pt')
    assert basis['order']==i and basis['state']==rec['state'] and basis['native']==src['question']
    left,right = t['fit_questions'][0].split(src['question'])
    questions = [src['question'],*t['fit_questions']]
    for text,img in negatives[i]:
        assert img==rec['source']
        questions.extend([text,left+text+right])
    assert [digest([rec['source'],norm(s)]) for s in questions]==basis['seen']
    y = rec['y'][0]
    samples = []
    values = {k:[] for k in 'KP'}
    anchor = rec['anchor'].to(rt.device).double().norm()
    views = history[i]['pos']+history[i]['neg']
    for text,ref in zip(questions,views,strict=True):
        prep = prepare(rt,dict(src,question=text))
        batch = teacher_input(rt,prep,[y])
        b = logits(rt,batch)[0].double().softmax(0).cpu()
        a = logits(rt,batch,expert)[0].double().softmax(0).cpu()
        r = read_response(rt,expert,prep)
        scale = max(1.,float(anchor)/float(r.double().norm()))
        u = a if scale==1. else logits(rt,batch,expert,scale)[0].double().softmax(0).cpu()
        assert (int(a.argmax())!=y)==ref['mismatch']
        info,vec = features(b,a,u,y,ref)
        samples.append(dict(info,mismatch=ref['mismatch']))
        for k in values:
            values[k].append(vec[k])
    return dict(reg=REG,order=i,training=sig,image=rec['source'],samples=samples,
                vectors={k:torch.stack(v) for k,v in values.items()})


def worker(root):
    from .first_response_binding import BoundBank
    from .runtime import FrozenRuntime
    slot = int(os.environ['SLOT'])
    stage = os.environ['PHASE']
    clock = guard(root)
    assert slot in (5,6) and os.environ['CUDA_VISIBLE_DEVICES']==clock['cards'][str(slot)]
    pending = read(root/'pending.json')
    assert pending['stage']==stage and stage in SIZES
    start = time.time()
    rt = FrozenRuntime(root,dict(clock,outputs=str(root.parent),memory_bytes=46*2**30,
                                 max_forwards=50000,max_generations=16000,deadline=clock['deadline']-180))
    assert rt.model.model.layers[21].mlp.down_proj is rt.layer
    rt.cal_bank = BoundBank(root.parent)
    rt.verified_experts = {}
    if stage=='train':
        ctx = train_context(root)
    else:
        from .scope_direction_policy import context, policy
        ctx = context(root,rt,stage)
        if stage=='decode':
            from .scope_direction_decode import decode
    print('READY',slot,len(pending['indices']),flush=True)
    done = []
    while True:
        rt.budget()
        j = queue.take(root,pending['indices'])
        if j is None:
            break
        path = root/stage/(str(j)+('.pt' if stage=='train' else '.json'))
        assert not path.exists()
        if stage=='train':
            tmp = path.with_suffix('.tmp')
            torch.save(train_one(rt,ctx,j),tmp)
            tmp.replace(path)
        else:
            row = ctx['rows'][j-1]
            binding = digest([ctx['lock'],row])
            if stage=='policy':
                result = policy(rt,ctx,row,j)
            else:
                action = read(root/'policy'/path.name)
                assert digest(action)==ctx['actions'][j-1] and action['binding']==binding
                result = decode(rt,ctx,row,j,action)
                result['action'] = digest(action)
            save(path,dict(result,binding=binding))
        done.append(j)
        if len(done)==1 or len(done)%(5 if stage=='train' else 60)==0:
            print('DONE',len(done),round(time.time()-start,2),flush=True)
    verify_states(rt)
    save(root/f'{stage}.{slot}.end.json',dict(reg=REG,completed=done,slot=slot,
         elapsed=time.time()-start,peak=torch.cuda.max_memory_allocated(),gen=rt.generations,forwards=rt.forwards))
    print('SEALED',len(done),flush=True)
