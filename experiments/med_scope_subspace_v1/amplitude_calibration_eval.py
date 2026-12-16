"""Choose actions before decoding. No query ID, stored generation or score in decide()."""
from pathlib import Path

import torch

from .amplitude_calibration_core import (
    REG, evidence, expert_for, image_center, loss, prepare, project_amplitude,
    read_response, teacher_input,
)
from .amplitude_calibration_inputs import inputs, validated
from .prefix_budget150 import digest, read, save


def authorize(magnitude, inside_image, inside_question, old, candidate, width, before, after):
    if not inside_image:
        return 'image'
    if magnitude<=1:
        return 'amplitude'
    if not inside_question:
        return 'question'
    if all(old[:width]):
        return 'already'
    if not all(candidate[:width]):
        return 'opening'
    if after >= before:
        return 'loss'
    return 'apply'


@torch.no_grad()
def decide(rt, prep, trained, expert):
    r = read_response(rt,expert,prep)
    r0 = trained['anchor'].to(r.device)
    g = project_amplitude(r,r0)
    distance = (image_center(prep)-trained['vision'].to(r.device)).norm().item()
    same = distance < trained['radius']
    g.update(distance=distance,radius=trained['radius'],scale=1.)
    width = trained['width']
    batch = None
    old, new, before, after = [], [], None, None
    supported = False
    if same and g['proposed']>1:
        batch = teacher_input(rt,prep,trained['y'])
        d,before,old = evidence(rt,batch,expert)
        supported=d-trained['center'] < trained['limit']
        g.update(score=d-trained['center'],limit=trained['limit'],baseline=before)
        if supported and not all(old[:width]):
            after,new = loss(rt,batch,expert,g['proposed'])
            g['candidate']=after
    reason = authorize(g['proposed'],same,supported,old,new,width,before,after)
    if reason=='apply':
        g['scale']=g['proposed']
        assert 1<g['scale']<=max(1.,g['b']/g['a']) and after < before
    g['reason']=reason
    return g


def setup(rt,root,stage):
    records, lock=inputs(root)
    trained, signature=validated(root)
    assert signature==read(root/'inputs.json')['training']
    for i,r in trained.items():
        assert rt.cal_bank.lookup[i][1]==r['state']
        assert rt.by_order[i]['native']['image_sha256']==r['source']
    if stage=='decode':
        from .amplitude_calibration_decode import decoder_context
        decisions=read(root/'decisions.json')
        assert decisions['lock']==lock and decisions['reg']==REG
        previous=decoder_context(root,rt)
    else:
        decisions=previous=None
    return records,lock,trained,decisions,previous


def step_key(record,lock):
    return digest([REG,lock,record])


def routing(rt,record):
    q=record['prompt']
    if record['kind']=='N3':
        orig=rt.by_order[record['index']]['native']
        assert orig['question']==q['question'] and orig['image_sha256']!=q['image_sha256']
        return dict(owner=record['index'],r0=rt.frozen_routes([q])[q['id']])
    assert rt.by_edit[record['route']]==record['index']
    return dict(r0=record['index'])


def policy(rt,trained,record):
    routes=routing(rt,record)
    p=prepare(rt,record['prompt'])
    actions={}
    for index in dict.fromkeys(routes.values()):
        if index is None:
            continue
        rt.seed(rt.by_order[index]['seed'])
        actions[str(index)]=decide(rt,p,trained[index],expert_for(rt,index))
    return dict(routes=routes,actions=actions)


def execute(rt,context,i,stage):
    records,lock,trained,receipts,prior = context
    record=records[i-1]
    binding=step_key(record,lock)
    if stage=='policy':
        return dict(binding=binding,**policy(rt,trained,record))
    from .amplitude_calibration_decode import decode
    choice=read(rt.run/'policy'/f'{i}.json')
    assert choice['binding']==binding and digest(choice)==receipts['receipts'][i-1]
    result=decode(rt,trained,record,choice,prior)
    return dict(binding=binding,policy=digest(choice),**result)


def seal_stage(root,stage):
    receipt=read(root/(stage+'.exit.json'))
    assert receipt['code']=={'5':0,'6':0} and receipt['done']==receipt['all']
    records,lock=inputs(root)
    proofs=[]
    decisions=read(root/'decisions.json') if stage=='decode' else None
    for j,record in enumerate(records,1):
        row=read(root/stage/f'{j}.json')
        assert row['binding']==step_key(record,lock)
        if stage=='policy':
            assert set(row['actions'])=={str(s) for s in row['routes'].values() if s is not None}
            for v in row['actions'].values():
                assert (v['scale']>1)==(v['reason']=='apply') and v['scale']>=1
        else:
            assert row['policy']==decisions['receipts'][j-1]
        proofs.append(digest(row))
    dest='decisions.json' if stage=='policy' else 'sealed.json'
    save(root/dest,dict(reg=REG,lock=lock,receipts=proofs))
    print('LOCKED',stage,len(proofs))
