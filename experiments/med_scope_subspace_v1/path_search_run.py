"""GPU queue for the bounded path study. No new edit weights or evaluation answers."""
import os
import time

import torch

from . import amplitude_calibration_queue as queue
from .amplitude_calibration_core import expert_for, logits, prepare, read_response, teacher_input, verify_states
from .first_response_binding import BoundBank
from .prefix_budget150 import read, save, digest
from .response_certificate_train import origin
from .runtime import FrozenRuntime
from .scope_direction_run import train_context
from .scope_factorial_math import solve
from .scope_free_queue import stable_usage
from .scope_pivot_math import kl

REG = '84d5510193667ef631e89b7bc0921993fd38bc25'
WIDTH = 16
STRESS = 'Could you give an answer to the following question about this image?\n'


def guard(root):
    now = time.time()
    path = root/'clock.json'
    if not path.exists():
        save(path,dict(reg=REG,started=now,deadline=now+43200,initial_bytes=stable_usage(root),
                       expected_bytes=910000000,reserve=9*2**30,
                       cards={s:queue.info(s)[0] for s in (5,6)}))
    cfg = read(path)
    assert cfg['reg']==REG and now<cfg['deadline']-150
    return cfg


def supervise(root,stage):
    guard(root)
    queue.REG = REG
    queue.size = stable_usage
    queue.supervise(root,stage)


def distributions(rt,prep,e,ratio,tokens):
    batch = teacher_input(rt,prep,tokens)
    def get(*args):
        return logits(rt,batch,*args).double().softmax(-1).cpu()
    a = get(e)
    return get(),a,get(e,ratio) if ratio>1 else a


def intervention(b,a,u,y,t):
    assert int(a.argmax())!=y
    _,delta,_,best = solve(b,a,u,y)
    assert delta['P']<=delta['K']+1.e-9
    return dict(at=t,before=kl(b,a),P=delta['P'],K=delta['K'],best=best)


def stress(rt,ctx,i):
    (bank,sig,negatives,_),_history = ctx
    item = rt.by_order[i]
    src,rec = item['native'],bank[i]
    assert rec['state']==rt.cal_bank.lookup[i][1] and rec['source']==src['image_sha256']
    questions = [src['question']]
    if negatives[i]:
        q,img = negatives[i][0]
        assert img==rec['source']
        questions.append(q)
    expert = expert_for(rt,i)
    target = rec['y'][:WIDTH]
    result = []
    for q in questions:
        rt.seed(item['seed'])
        prompt = dict(src,question=STRESS+q)
        prep = prepare(rt,prompt)
        anchor = float(rec['anchor'].double().norm())
        original = float(read_response(rt,expert,prep).double().norm())
        b,a,u = distributions(rt,prep,expert,max(1.,anchor/original),target)
        positions = [j for j,y in enumerate(target) if int(a[j].argmax())!=y]
        changes = [intervention(b[j],a[j],u[j],target[j],j) for j in positions[:2]]
        result.append(dict(view=digest([rec['source'],prompt['question']]),n=len(target),
                           mismatches=len(positions),steps=changes))
    return dict(reg=REG,order=i,train=sig,image=rec['source'],views=result)


def worker(root):
    stage,slot = os.environ['PHASE'],int(os.environ['SLOT'])
    cfg = guard(root)
    assert slot in (5,6) and os.environ['CUDA_VISIBLE_DEVICES']==cfg['cards'][str(slot)]
    tasks = read(root/'pending.json')
    assert tasks['stage']==stage
    t0 = time.time()
    rt = FrozenRuntime(root,dict(cfg,outputs=str(root.parent),memory_bytes=46*2**30,
                                 max_forwards=60000,max_generations=28000,deadline=cfg['deadline']-180))
    assert rt.model.model.layers[21].mlp.down_proj is rt.layer
    rt.cal_bank = BoundBank(root.parent)
    rt.verified_experts = {}
    if stage=='train':
        ctx = train_context(origin(root))
    else:
        from .path_search_screen import context, handle
        ctx = context(root,rt,stage)
    print('READY',slot,len(tasks['indices']),flush=True)
    completed = []
    while True:
        rt.budget()
        i = queue.take(root,tasks['indices'])
        if i is None:
            break
        if stage=='train':
            dest = root/stage/f'{i}.pt'
            assert not dest.exists()
            record = stress(rt,ctx,i)
            torch.save(record,dest.with_suffix('.part'))
            dest.with_suffix('.part').replace(dest)
        else:
            dest = root/stage/f'{i}.json'
            assert not dest.exists()
            save(dest,handle(rt,ctx,i,stage))
        completed.append(i)
        if len(completed)==1 or len(completed)%(5 if stage=='train' else 25)==0:
            print('DONE',len(completed),round(time.time()-t0,2),flush=True)
    verify_states(rt)
    save(root/f'{stage}.{slot}.end.json',dict(reg=REG,slot=slot,completed=completed,
         elapsed=time.time()-t0,peak=torch.cuda.max_memory_allocated(),gen=rt.generations,forwards=rt.forwards))
    print('SEALED',len(completed),flush=True)
