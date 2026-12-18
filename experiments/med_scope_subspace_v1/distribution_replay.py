"""Matched paths for the four interventions. Parent artifacts are read only."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import time

import torch

from . import amplitude_calibration_queue as queue
from .amplitude_calibration_collect import check_output
from .amplitude_calibration_core import expert_for, logits, prepare, teacher_input, verify_states
from .amplitude_calibration_decode import divergence, greedy
from .first_response_binding import BoundBank
from .prefix_budget150 import digest, project, read, save
from .response_certificate_train import origin
from .runtime import FrozenRuntime
from .scope_direction_core import actions
from .scope_direction_policy import context, first, prior_action, roster
from .scope_direction_run import REG as PRIOR
from .scope_factorial_math import scalar
from .scope_free_decode import free
from .scope_free_queue import stable_usage
from .scope_pivot_decode import with_head
from .scope_pivot_math import kl

REG = 'b25049d9db0cdad405831d9d243b2ccc4cb15536'
ARMS = 'ABKP'


def schedule(d):
    assert d['hard'] and d['suffix'] and d['ratio'] > 1.
    return {k:(k if k in 'AB' or d['cost'][k] <= .001 else 'B') for k in ARMS}


def register(root):
    """Audit even inherited outcomes. No references or previous correctness bits decide entry."""
    parent = origin(root)
    data, lock, trained = roster(parent)
    choices, archive = [read(parent/name) for name in ('decisions.json', 'sealed.json')]
    assert data['reg'] == choices['reg'] == archive['reg'] == PRIOR
    assert lock == choices['lock'] == archive['lock']
    older = origin(parent)
    proof = read(older/'decisions.json')
    assert digest(proof) == data['parent_policy']
    public = read(parent/'indicators.json')
    assert public['registration'] == PRIOR
    groups = defaultdict(list)
    for event in public['records']:
        groups[event['index']].append(event)
    todo, protected, paths = [], set(), Counter()
    for j, row in enumerate(data['rows'], 1):
        policy = read(parent/'policy'/f'{j}.json')
        outcome = read(parent/'decode'/f'{j}.json')
        old = read(older/'policy'/f'{j}.json')
        assert digest(outcome) == archive['receipts'][j-1]
        assert digest(policy) == outcome['action'] == choices['receipts'][j-1]
        assert policy['binding'] == outcome['binding'] == digest([lock,row])
        assert policy['routes'] == old['routes'] and digest(old) == policy['prior'] == proof['receipts'][j-1]
        assert groups[j]
        for event in groups[j]:
            sid = str(policy['routes'][event['mode']])
            rec, d = policy['decisions'][sid], old['decisions'][sid]
            assert actions(d, rec['feature'], trained['training']) == rec['choice'] == event['choice']
            a = rec['choice']['KD']
            out = outcome['outcomes'][sid]
            if 'kl' in event['arms']['A']:
                assert a == 'A' and out['kl']['A'] == event['arms']['A']['kl']
                assert out['base']['ids'] and out['arms']['A']['ids']
                paths['protected'] += 1
                protected.add(event['input'])
            if a != 'A':
                assert event['mode'] == 'r0' and schedule(d)['K'] == a and out['kl'] is None
                todo.append(j)
            paths['all'] += 1
    assert paths == dict(all=3643, protected=1514) and len(protected) == 984
    assert len(todo) == len(set(todo)) == 186
    assert sum(data['rows'][j-1]['kind'] == 'T2G' for j in todo) == 75
    body = dict(reg=REG, parent=lock, archive=digest(archive), rows=todo, check=dict(paths),
                distinct=len(protected))
    record = dict(body, lock=digest(body))
    for name, value in [('inputs',record),('trained',dict(parent=data['trained']))]:
        path = root/(name+'.json')
        if path.exists():
            assert read(path) == value
        else:
            save(path,value)
    print('BOUND',len(todo),dict(paths),len(protected),flush=True)


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, (time.perf_counter()-start)*1000


def candidates(rt, prep, e, d, target):
    def common():
        batch,a,u = first(rt,prep,e,target,d['ratio'])
        base = logits(rt,batch)[0].double().softmax(0).cpu()
        return base,a,u
    (base,a,u), ms = timed(common)
    assert int(a.argmax()) == d['a0'] != target == d['b0'] == int(u.argmax())
    (k,dk,_,_), tk = timed(lambda: scalar(base,a,u,target))
    def projected():
        p = project(base[None], torch.tensor([target]))[0]
        return p, kl(base,p)-kl(base,a)
    (p,dp), tp = timed(projected)
    assert dp <= dk + 1e-9
    assert abs(dp-d['cost']['P']) < 1e-9 and abs(dk-d['cost']['K']) < 1e-9
    return dict(K=k,P=p),dict(common=ms,K=tk,P=tp)


def trace(rt, prep, e, ids, ratio, plans, q, reference):
    """Use the same teacher-forced prefix in every arm, including the emitted end token."""
    batch = teacher_input(rt,prep,ids)
    def lp(*args):
        return logits(rt,batch,*args).double().log_softmax(1)
    a = lp(e)
    ref = a if reference == 'A' else lp()
    before = divergence(ref,a)
    shifted = divergence(ref,lp(e,ratio))
    result = {}
    for k, act in plans.items():
        if act in 'AB':
            path = before if act == 'A' else shifted
        else:
            # This is the actual FP32 lm_head substitution. No hidden state is changed.
            updated = q[act].log().float().to(a.device).double().log_softmax(0)
            path = before.clone()
            path[0] = divergence(ref[:1],updated[None])[0]
        result[k] = dict(total=float(path.sum()), first=float(path[0]), rest=float(path[1:].sum()))
    return result


@torch.no_grad()
def unit(rt, parent, ctx, j, ix, slot, archive):
    row = ctx['rows'][j-1]
    policy = read(parent/'policy'/f'{j}.json')
    dec = read(parent/'decode'/f'{j}.json')
    assert digest(dec)==archive['receipts'][j-1] and digest(policy)==ctx['actions'][j-1]==dec['action']
    old = prior_action(ctx,row,j)
    i = policy['routes']['r0']
    sid = str(i)
    d, out = old['decisions'][sid], dec['outcomes'][sid]
    plans = schedule(d)
    assert plans['K'] == policy['decisions'][sid]['choice']['KD']
    rt.seed(rt.by_order[i]['seed'])
    e = expert_for(rt,i)
    bank = ctx['bank'][i]
    anchor = bank['anchor'].to(rt.device)
    target = bank['y'][0]
    prep = prepare(rt,row['prompt'])
    geom = dict(a=d['a'],b=d['b'],scale=d['ratio'])
    q, setup = candidates(rt,prep,e,d,target)
    def generate(act):
        def run(which='A'):
            return greedy(rt,prep,e,anchor,geom,which)
        if act == 'A':
            return run()
        if act == 'B':
            return run('P')  # archived Scaled wrapper with ratio b/a
        return with_head(rt,run,0,d['a0'],q[act])[1]
    answers, timing, peak = {}, {}, {}
    start = (ix-1)%4
    for arm in ARMS[start:]+ARMS[:start]:
        rt.seed(rt.by_order[i]['seed'])
        torch.cuda.reset_peak_memory_stats()
        ans,timing[arm] = timed(lambda: generate(plans[arm]))
        peak[arm] = torch.cuda.max_memory_allocated()
        check_output(ans)
        answers[arm] = ans
    original = out['arms']['A']
    kd = out['arms']['Y' if plans['K']=='K' else 'B']
    for arm, past in [('A',original),('K',kd)]:
        assert answers[arm]['ids']==past['ids'] and answers[arm]['raw']==past['raw']
    assert all(answers[k]['ids'][0]==target for k in 'BKP')
    ref = kd['ids']
    base = out.get('base') or free(rt,row['prompt'])
    check_output(base)
    main = trace(rt,prep,e,ref,d['ratio'],plans,q,'A')
    secondary = trace(rt,prep,e,base['ids'],d['ratio'],plans,q,'base')
    for arm,act in plans.items():
        if act in 'KP':
            realized = secondary[arm]['first'] - secondary['A']['first']
            assert abs(realized-d['cost'][act]) < .001
        if act == 'B':
            assert answers[arm]['ids']==answers['B']['ids']
    stats = {k:dict(n=len(v['ids']),cap=v['cap'],eos=v['eos'],
                     same_k=v['ids']==ref, same_text=v['raw']==kd['raw'],
                     same_a=v['raw']==original['raw'],ms=timing[k],peak=peak[k]) for k,v in answers.items()}
    summary = dict(index=j, slot=slot, actions=plans, start=start, n=len(ref),
                   base_n=len(base['ids']), base_cap=base['cap'], base_eos=base['eos'],
                   answers=stats, setup=setup, drift=main, base=secondary)
    return dict(summary=summary, outputs=answers, base=base)


def worker(root):
    stage = os.environ['PHASE']
    slot = int(os.environ['SLOT'])
    cfg = read(root/'clock.json')
    assert cfg['reg']==REG and slot in (5,6) and cfg['cards'][str(slot)]==os.environ['CUDA_VISIBLE_DEVICES']
    pending = read(root/'pending.json')
    assert stage==pending['stage']=='policy'
    todo = read(root/'inputs.json')
    lock = todo.pop('lock')
    assert digest(todo)==lock
    rt = FrozenRuntime(root,dict(cfg,outputs=str(root.parent),memory_bytes=46*2**30,
                       max_forwards=6000,max_generations=1500,deadline=cfg['deadline']-160))
    assert rt.layer is rt.model.model.layers[21].mlp.down_proj
    rt.cal_bank = BoundBank(root.parent)
    rt.verified_experts = {}
    parent = origin(root)
    ctx = context(parent,rt,'decode')
    archive = read(parent/'sealed.json')
    assert digest(archive)==todo['archive'] and ctx['lock']==todo['parent']
    t0 = time.time()
    done = []
    print('READY',slot,flush=True)
    while True:
        rt.budget()
        ix = queue.take(root,pending['indices'])
        if ix is None:
            break
        path = root/stage/f'{ix}.json'
        assert not path.exists()
        row = unit(rt,parent,ctx,todo['rows'][ix-1],ix,slot,archive)
        save(path,dict(row,lock=lock,reg=REG))
        done.append(ix)
        if len(done)==1 or len(done)%10==0:
            print('DONE',len(done),round(time.time()-t0,2),flush=True)
    verify_states(rt)
    save(root/f'{slot}.end.json',dict(completed=done,forwards=rt.forwards,calls=rt.generations,
                                      elapsed=time.time()-t0))
    print('SEALED',len(done),flush=True)


def export(root):
    record = read(root/'inputs.json')
    exit_status = read(root/'policy.exit.json')
    assert exit_status['code']=={'5':0,'6':0} and exit_status['all']==exit_status['done']==186
    rows, receipts = [], []
    for ix,j in enumerate(record['rows'],1):
        v = read(root/'policy'/f'{ix}.json')
        assert v['reg']==REG and v['lock']==record['lock'] and v['summary']['index']==j
        receipts.append(digest(v))
        rows.append(v['summary'])
    save(root/'sealed.json',dict(reg=REG, receipts=receipts, lock=record['lock']))
    save(root/'metrics.json',dict(registration=REG, parent=PRIOR, records=rows,
         check=record['check'], distinct=record['distinct'], elapsed=exit_status['elapsed'],
         bytes_before_export=stable_usage(root)))
    print('EXPORTED',len(rows),flush=True)


def supervise(root):
    assert Path.cwd()==root
    queue.REG = REG
    queue.size = stable_usage
    cfg = read(root/'clock.json')
    assert cfg['reg']==REG and time.time()<cfg['deadline']-200
    register(root)
    queue.supervise(root,'policy')
    export(root)
