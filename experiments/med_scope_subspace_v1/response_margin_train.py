"""Calibrate a one-dimensional support margin on frozen training views only."""
import math

import torch

from .amplitude_calibration_core import (
    expert_for, fit_setup, prepare, project_amplitude, read_response, teacher_input,
)
from .amplitude_calibration_inputs import inputs, validated
from .first_response_binding import BoundBank
from .prefix_budget150 import digest, norm, read, save
from .response_certificate_train import origin, score, training, signature
from .runtime import FrozenRuntime, load

REG='911d678b890b2dc308fad7fb454d7bb16286db47'


def log_odds(nll):
    if not math.isfinite(nll) or nll<=0:
        raise ValueError('Indeterminate sequence confidence')
    return -nll-math.log(-math.expm1(-nll))


def boundaries(values,negatives):
    positive=log_odds(max(values))
    anchor=max([0.,*map(log_odds,negatives)])
    return dict(positive=positive,anchor=anchor,zero=positive*.5,
                margin=(positive+anchor)*.5 if positive>anchor else None)


def make_runtime(root):
    clock=read(root/'clock.json')
    assert clock['reg']==REG
    rt=FrozenRuntime(root,dict(clock,outputs=str(root.parent),memory_bytes=46*2**30,
                     max_forwards=10000,max_generations=2000,deadline=clock['deadline']-180))
    assert rt.model.model.layers[21].mlp.down_proj is rt.layer
    rt.cal_bank=BoundBank(root.parent)
    rt.verified_experts={}
    return rt


def fit_context(root):
    prev=origin(root)
    base=origin(prev)
    train,proof=training(prev)
    orig,binding=validated(base)
    assert binding==proof['prior']
    negatives=fit_setup(base)
    return train,proof,orig,negatives


@torch.no_grad()
def fit_one(rt,context,i):
    train,proof,orig,negatives=context
    t=rt.by_order[i]
    a=orig[i]
    assert a['state']==train[i]['state']==rt.cal_bank.lookup[i][1]
    q=t['native']
    rt.seed(t['seed'])
    e=expert_for(rt,i)
    assert a['source']==q['image_sha256']==train[i]['image']
    anchor=a['anchor'].to(rt.device)
    values=[]
    for j,(s,image) in enumerate(negatives[i]):
        assert image==a['source'] and digest([image,norm(s)])==a['seen'][5+j]
        p=prepare(rt,dict(q,question=s))
        g=project_amplitude(read_response(rt,e,p),anchor)['proposed']
        batch=teacher_input(rt,p,a['y']+[rt.eos])
        values.append(score(rt,batch,e,g))
    assert len(values)==len(a['negative'])
    criteria=boundaries(train[i]['values'],values)
    return dict(owner=i,state=a['state'],prior=proof['lock'],reg=REG,
                negatives=values,**criteria)


def freeze_fit(root):
    end=read(root/'train.exit.json')
    assert end['code']=={'5':0,'6':0} and end['done']==end['all']==150
    previous=origin(root)
    base=origin(previous)
    prev_proof=read(previous/'trained.json')
    rows={i:load(root/'train'/f'{i}.pt') for i in range(1,151)}
    assert sum(len(r['negatives']) for r in rows.values())==263
    assert sum(not r['negatives'] for r in rows.values())==8
    for i,r in rows.items():
        assert r['owner']==i and r['prior']==prev_proof['lock'] and r['reg']==REG
        assert r['positive']>0 and r['zero']>0
    proof=dict(reg=REG,prior=prev_proof['lock'],lock=signature(rows),owners=len(rows))
    torch.save(rows,root/'locked.pt.tmp')
    (root/'locked.pt.tmp').replace(root/'locked.pt')
    save(root/'trained.json',proof)
    records,lease=inputs(base)
    actions=read(base/'decisions.json')
    old=read(previous/'decisions.json')
    assert actions['lock']==lease and old['lock']==digest(read(previous/'inputs.json'))
    save(root/'inputs.json',dict(reg=REG,old_actions=digest(actions),training=proof['lock'],
         rows=[r['key'] for r in records],old_inputs=lease,previous=digest(old)))
    print('SEALED',len(rows),len(records))


def margin_training(root):
    proof=read(root/'trained.json')
    rows=load(root/'locked.pt')
    assert proof['reg']==REG and signature(rows)==proof['lock'] and len(rows)==150
    return rows,proof
