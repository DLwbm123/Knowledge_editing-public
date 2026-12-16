"""Choose all actions from frozen model probes, then seal before decoding."""
import math

import torch

from .amplitude_calibration_core import (
    expert_for, image_center, prepare, teacher_input,
)
from .amplitude_calibration_eval import step_key
from .amplitude_calibration_inputs import inputs, validated
from .prefix_budget150 import digest, read, save
from .response_certificate_train import REG, HALF, origin, quadrants, score, training

VARIANTS='JEVQS'


def confident(s,c):
    assert 0<=c<=HALF and math.isfinite(s) and s>=0
    return s<HALF and s<=c


def secant(a,b,c,g):
    assert g>1 and confident(b,c) and not confident(a,c) and a>b
    proposed=1+(g-1)*min(1.,max(0.,(a-c)/(a-b)))
    return min(g,max(1.,proposed))


def multipliers(g,visual,a,b,c,probe):
    """The probe maps a proposed multiplier to a whole-answer NLL."""
    j=(b<HALF and a>=HALF)
    e=confident(b,c) and not confident(a,c)
    assert not e or j or a<HALF
    q=e and visual
    attempt=trial=None
    final=g if q else 1.
    if q:
        attempt=secant(a,b,c,g)
        trial=b if attempt==g else a if attempt==1. else probe(attempt)
        if confident(trial,c):
            final=attempt
    scales=dict(J=g if j else 1.,E=g if e else 1.,V=g if visual else 1.,
                Q=g if q else 1.,S=final)
    return dict(scales=scales,attempt=attempt,trial=trial)


@torch.no_grad()
def decide(rt,prep,old,train,g,expert):
    scales=dict.fromkeys(VARIANTS,1.)
    if g==1.:
        return dict(scales=scales)
    assert g>1.
    current=quadrants(prep).cpu()
    distance=(current-train['grid']).norm(dim=-1)
    inside=distance<train['radii']
    visual=bool(inside.all())
    assert float((image_center(prep).cpu()-old['vision']).norm())<old['radius']
    batch=teacher_input(rt,prep,old['y']+[rt.eos])
    def probe(multiplier):
        return score(rt,batch,expert,multiplier)
    a,b=probe(1.),probe(g)
    c=train['bound']
    result=multipliers(g,visual,a,b,c,probe)
    return dict(**result,a=a,b=b,c=c,inside=inside.tolist())


def setup(rt,root,stage):
    prev=origin(root)
    train,proof=training(root)
    old,binding=validated(prev)
    rows,lease=inputs(prev)
    ids=read(root/'inputs.json')
    prior=read(prev/'decisions.json')
    assert ids['old_actions']==digest(prior) and ids['reg']==proof['reg']==REG
    assert ids['training']==proof['lock'] and binding==proof['prior']
    assert ids['old_inputs']==lease==prior['lock']
    assert [r['key'] for r in rows]==ids['rows'] and len(rows)==986
    for k,r in train.items():
        assert r['state']==rt.cal_bank.lookup[k][1]==old[k]['state']
    decisions=previous=None
    if stage=='decode':
        decisions=read(root/'decisions.json')
        assert decisions['lock']==digest(ids) and decisions['reg']==REG
        previous=read(prev/'sealed.json')
        assert previous['lock']==lease and previous['reg']==prior['reg']
    return prev,train,old,rows,lease,prior,decisions,previous


def execute(rt,context,i,stage):
    prev,train,old,rows,lease,prior,decisions,previous=context
    record=rows[i-1]
    choice=read(prev/'policy'/f'{i}.json')
    proof=digest(choice)
    assert proof==prior['receipts'][i-1] and choice['binding']==step_key(record,lease)
    if stage=='policy':
        prep=None
        actions={}
        for sid,action in choice['actions'].items():
            k=int(sid)
            g=action['scale']
            assert (g>1)==(action['reason']=='apply')
            if g>1:
                rt.seed(rt.by_order[k]['seed'])
                if prep is None:
                    prep=prepare(rt,record['prompt'])
                actions[sid]=decide(rt,prep,old[k],train[k],g,expert_for(rt,k))
            else:
                actions[sid]=dict(scales=dict.fromkeys(VARIANTS,1.))
        return dict(binding=proof,actions=actions)
    from .response_certificate_replay import replay
    current=read(rt.run/'policy'/f'{i}.json')
    assert current['binding']==proof
    assert digest(current)==decisions['receipts'][i-1]
    past=read(prev/'decode'/f'{i}.json')
    assert digest(past)==previous['receipts'][i-1] and past['policy']==proof
    return dict(binding=digest(current),past=digest(past),
                checks=replay(rt,record,old,choice,current,past))


def seal_stage(root,stage):
    assert stage in ('policy','decode')
    done=read(root/(stage+'.exit.json'))
    assert done['code']=={'5':0,'6':0} and done['done']==done['all']==986
    prev=origin(root)
    ids=read(root/'inputs.json')
    prior=read(prev/'decisions.json')
    assert digest(prior)==ids['old_actions'] and ids['reg']==REG
    receipts=prior if stage=='policy' else read(root/'decisions.json')
    proofs=[]
    for j,expected in enumerate(receipts['receipts'],1):
        data=read(root/stage/f'{j}.json')
        assert data['binding']==expected
        if stage=='policy':
            earlier=read(prev/'policy'/f'{j}.json')
            assert digest(earlier)==expected and set(data['actions'])==set(earlier['actions'])
            for k,action in data['actions'].items():
                g=earlier['actions'][k]['scale']
                s=action['scales']
                assert set(s)==set(VARIANTS) and all(1.<=v<=g for v in s.values())
                assert 1<=s['S']<=s['Q']==min(s['V'],s['E'])
        proofs.append(digest(data))
    assert len(proofs)==986
    dest='decisions.json' if stage=='policy' else 'sealed.json'
    save(root/dest,dict(reg=REG,lock=digest(ids),receipts=proofs))
    print('LOCKED',stage,len(proofs))
