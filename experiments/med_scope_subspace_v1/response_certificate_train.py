"""Training-only whole-path loss envelopes and local visual support."""
import math
from pathlib import Path

import torch

from .amplitude_calibration_core import (
    expert_for, prepare, answer_tokens, loss, teacher_input, read_response,
)
from .amplitude_calibration_inputs import validated
from .first_response_binding import BoundBank
from .prefix_budget150 import digest, read, save
from .runtime import FrozenRuntime, load

REG = 'f64c826f09623e0c1b4ddefa7be19bd817534395'
HALF = math.log(2.)


def origin(root):
    name = (root/'origin').read_text().strip()
    assert name == Path(name).name and name not in ('', '.', '..', root.name)
    return root.parent/name


def make_runtime(root):
    clock=read(root/'clock.json')
    assert clock['reg']==REG
    settings=dict(clock,outputs=str(root.parent),memory_bytes=46*2**30,
                  max_forwards=10000,max_generations=2000,deadline=clock['deadline']-180)
    rt=FrozenRuntime(root,settings)
    assert rt.model.model.layers[21].mlp.down_proj is rt.layer
    rt.cal_bank=BoundBank(root.parent)
    rt.verified_experts={}
    return rt


def quadrants(prep):
    raw,expanded=prep
    start,=(raw['input_ids'][0]<0).nonzero().flatten().tolist()
    e=expanded[4][0]
    assert e.shape[0]-raw['input_ids'].shape[1]+1==576
    grid=e[start:start+576].double().reshape(2,12,2,12,-1)
    v=grid.mean((1,3)).reshape(4,-1)
    lens=v.norm(dim=-1,keepdim=True)
    assert torch.isfinite(lens).all() and (lens>0).all()
    return v/lens


def score(rt,batch,expert,g):
    mean,matches=loss(rt,batch,expert,g)
    s=mean*len(matches)
    assert math.isfinite(s) and s>=0
    if s<HALF:
        assert all(matches)
    return s


@torch.no_grad()
def fit_one(rt,context,i):
    old,binding=context
    r=old[i]
    t=rt.by_order[i]
    e=expert_for(rt,i)
    assert r['state']==rt.cal_bank.lookup[i][1]
    rt.seed(t['seed'])
    q=t['native']
    assert q['image_sha256']==r['source']
    p=prepare(rt,q)
    y,_=answer_tokens(rt,q,p[0])
    assert y==r['y']
    z=read_response(rt,e,p).cpu()
    assert torch.equal(z,r['anchor'])
    values=[]
    for k,s in enumerate([q['question'],*t['fit_questions']]):
        prep=prepare(rt,dict(q,question=s)) if k else p
        batch=teacher_input(rt,prep,y+[rt.eos])
        values.append(score(rt,batch,e,1.))
    assert len(values)==5
    return dict(owner=i,state=r['state'],image=r['source'],prior=binding,reg=REG,
                values=values,bound=min(HALF,max(values)),grid=quadrants(p).cpu(),
                native_norm=float(z.double().norm()),native_anchor_identical=True)


def signature(rows):
    return digest({i:{k:v.tolist() if torch.is_tensor(v) else v for k,v in row.items()}
                   for i,row in rows.items()})


def freeze_fit(root):
    from .amplitude_calibration_inputs import inputs
    check=read(root/'train.exit.json')
    assert check['code']=={'5':0,'6':0} and check['done']==check['all']==150
    previous=origin(root)
    _,binding=validated(previous)
    rows={i:load(root/'train'/f'{i}.pt') for i in range(1,151)}
    centers={}
    for i,r in rows.items():
        assert r['owner']==i and r['prior']==binding and r['reg']==REG
        assert torch.equal(centers.setdefault(r['image'],r['grid']),r['grid'])
    assert len(centers)==129
    images=list(centers)
    all_grids=torch.stack(list(centers.values()))
    radii={}
    for j,k in enumerate(images):
        dist=(all_grids-centers[k]).norm(dim=-1)
        dist[j]=torch.inf
        radii[k]=dist.amin(0)/2
    for r in rows.values():
        r['radii']=radii[r['image']]
    proof=dict(reg=REG,prior=binding,lock=signature(rows),owners=150,images=len(images))
    torch.save(rows,root/'locked.pt.tmp')
    (root/'locked.pt.tmp').replace(root/'locked.pt')
    save(root/'trained.json',proof)
    # Only after sealing the model-dependent training statistics.
    records,inp=inputs(previous)
    actions=read(previous/'decisions.json')
    assert actions['lock']==inp
    save(root/'inputs.json',dict(reg=REG,old_actions=digest(actions),training=proof['lock'],
                                  rows=[r['key'] for r in records],old_inputs=inp))
    print('SEALED',len(rows),len(records))


def training(root):
    proof=read(root/'trained.json')
    rows=load(root/'locked.pt')
    assert proof['reg']==REG and signature(rows)==proof['lock'] and len(rows)==150
    return rows,proof
