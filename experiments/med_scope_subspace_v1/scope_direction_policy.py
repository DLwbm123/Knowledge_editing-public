"""Freeze image-cross-fitted score thresholds before reading any evaluation inputs."""
from collections import Counter
import numpy as np
import torch

from .amplitude_calibration_core import expert_for, logits, prepare
from .prefix_budget150 import digest, read, save
from .response_certificate_train import origin
from .runtime import load
from .scope_direction_core import actions, calibrate, crossfit, eligible, observations
from .scope_direction_run import REG, PARENT, SIZES, features, guard, train_context
from .scope_factorial_fit import roster as prior_roster
from .scope_factorial_policy import context as previous_context, first


def complete(root,stage):
    status = read(root/(stage+'.exit.json'))
    assert status['code']=={'5':0,'6':0} and status['done']==status['all']==SIZES[stage]


def fit(root):
    guard(root)
    complete(root,'train')
    (bank,signature,_,_),history = train_context(root)
    folds = {key:i%5 for i,key in enumerate(sorted({r['image'] for r in history.values()}))}
    assert len(folds)==129
    rows,parts = [],{k:[] for k in 'KP'}
    for i in range(1,151):
        record = load(root/'train'/f'{i}.pt')
        assert record['training']==signature and record['order']==i and record['reg']==REG
        assert bank[i]['source']==record['image']==history[i]['image']
        data = record['samples']
        keep = []
        for j,(v,ref) in enumerate(zip(data,history[i]['pos']+history[i]['neg'],strict=True)):
            assert v['mismatch']==ref['mismatch']
            assert all(abs(v['D'][k]-v['before']-ref[k])<1.e-9 for k in 'KP')
            keep.append(j<5 or v['mismatch'])
            v['score'] = {}
        for k in parts:
            parts[k].append(record['vectors'][k][keep].numpy())
        rows.append(dict(order=i,image=record['image'],fold=folds[record['image']],pos=data[:5],neg=data[5:]))
    images,y,fold,items = zip(*observations(rows))
    assert len(items)==1245 and sum(map(len,[r['neg'] for r in rows]))==526
    models,stats = {},{}
    for k in ('K','P'):
        model,score,stats[k] = crossfit(np.concatenate(parts.pop(k)),images,y,fold)
        models[k] = None if model is None else [model[0].tolist(),model[1]]
        for i,v in enumerate(items):
            v['score'][k] = None if score is None else float(score[i])
    table = calibrate(rows)
    save(root/'trained.json',dict(reg=REG,source=signature,models=models,rows=rows,
                                  stats=stats,training=table))
    print('TRAIN_LOCKED',len(rows),table,flush=True)


def assemble(root):
    guard(root)
    train = read(root/'trained.json')
    assert train['reg']==REG and train['training']==calibrate(train['rows'])
    prev = origin(root)
    history,seal = prior_roster(prev)
    decisions = read(prev/'decisions.json')
    assert decisions['reg']==PARENT==history['reg'] and decisions['lock']==seal
    assert len(history['rows'])==SIZES['policy']
    body = dict(reg=REG,trained=digest(train),previous=seal,parent_policy=digest(decisions),rows=history['rows'])
    save(root/'inputs.json',dict(body,lock=digest(body)))
    print('INPUTS_BOUND',len(body['rows']),flush=True)


def roster(root):
    data = read(root/'inputs.json')
    lock = data.pop('lock')
    train = read(root/'trained.json')
    assert data['reg']==train['reg']==REG and digest(data)==lock and digest(train)==data['trained']
    return data,lock,train


def context(root,rt,stage):
    data,lock,train = roster(root)
    prior = origin(root)
    past = previous_context(prior,rt,'policy')
    assert data['previous']==past['lock'] and data['rows']==past['rows']
    frozen = read(prior/'decisions.json')
    assert digest(frozen)==data['parent_policy']
    models = {k:None if v is None else (np.asarray(v[0],dtype=np.float64),v[1])
              for k,v in train['models'].items()}
    ctx = dict(rows=data['rows'],lock=lock,bank=past['bank'],training=train['training'],models=models,
               prior=prior,previous=data['previous'],frozen=frozen['receipts'])
    if stage=='decode':
        choices = read(root/'decisions.json')
        outputs = read(prior/'sealed.json')
        assert choices['reg']==REG and choices['lock']==lock and outputs['reg']==PARENT
        assert outputs['lock']==data['previous']
        ctx.update(actions=choices['receipts'],archive=outputs['receipts'])
    return ctx


def prior_action(ctx,r,j):
    record = read(ctx['prior']/'policy'/f'{j}.json')
    assert record['binding']==digest([ctx['previous'],r]) and digest(record)==ctx['frozen'][j-1]
    return record


@torch.no_grad()
def policy(rt,ctx,r,j):
    previous = prior_action(ctx,r,j)
    decisions = {}
    prep = None
    for sid,d in previous['decisions'].items():
        f = None
        if eligible(d):
            i = int(sid)
            rt.seed(rt.by_order[i]['seed'])
            y = ctx['bank'][i]['y'][0]
            if prep is None:
                prep = prepare(rt,r['prompt'])
            batch,a,u = first(rt,prep,expert_for(rt,i),y,d['ratio'])
            b = logits(rt,batch)[0].double().softmax(0).cpu()
            assert d['a0']==int(a.argmax())!=int(u.argmax())==d['b0']==y
            f,vec = features(b,a,u,y,dict(d['cost'],best=d['best'],parts=d['parts']))
            f['score'] = {}
            for k,m in ctx['models'].items():
                f['score'][k] = None if m is None else float(m[0]@vec[k].numpy()+m[1])
        decisions[sid] = dict(feature=f,choice=actions(d,f,ctx['training']))
    return dict(routes=previous['routes'],decisions=decisions,prior=ctx['frozen'][j-1])


def seal(root,stage):
    complete(root,stage)
    data,lock,train = roster(root)
    previous = origin(root)
    policy_lock = read(previous/'decisions.json')
    assert digest(policy_lock)==data['parent_policy']
    if stage=='decode':
        decision = read(root/'decisions.json')
        assert decision['lock']==lock and decision['reg']==REG
    receipts,seen,stats = [],{},Counter()
    for j,r in enumerate(data['rows'],1):
        old = read(previous/'policy'/f'{j}.json')
        entry = read(root/stage/f'{j}.json')
        assert digest([lock,r])==entry['binding'] and digest(old)==policy_lock['receipts'][j-1]
        if stage=='policy':
            assert entry['routes']==old['routes'] and entry['prior']==digest(old)
            assert set(entry['decisions'])==set(old['decisions'])
            for sid,d in old['decisions'].items():
                out = entry['decisions'][sid]
                assert eligible(d)==(out['feature'] is not None)
                assert actions(d,out['feature'],train['training'])==out['choice']
                stats['features'] += int(eligible(d))
            sid = str(entry['routes']['r0'])
            check = (sid,entry['decisions'][sid])
        else:
            step = read(root/'policy'/f'{j}.json')
            assert digest(step)==decision['receipts'][j-1]==entry['action']
            assert set(entry['outcomes'])==set(step['decisions'])
            for sid,value in entry['outcomes'].items():
                stats.update(value['work'])
                assert all(('Y' if x in 'PK' else x) in value['arms']
                           for x in step['decisions'][sid]['choice'].values())
            item = entry['outcomes'][str(step['routes']['r0'])]
            check = {k:digest(v) for k,v in item['arms'].items()}
        key = (r['prompt']['image_sha256'],r['prompt']['question'])
        assert seen.setdefault(key,check)==check
        receipts.append(digest(entry))
    save(root/('decisions.json' if stage=='policy' else 'sealed.json'),
         dict(reg=REG,lock=lock,receipts=receipts,report=dict(stats)))
    print('SEALED',stage,len(receipts),dict(stats),flush=True)
