"""Two-worker shared-admission run. Freeze decisions globally before any decoding."""
import os
import time

from . import amplitude_calibration_queue as parent
from .matched_response_inputs import REG, GROUPS, check_inputs, frozen
from .prefix_budget150 import digest, read, save


def supervise(root,stage):
    assert stage in ('policy','decode')
    parent.REG=REG
    parent.supervise(root,stage)
    seal(root,stage)


def seal(root,stage):
    assert stage in ('policy','decode')
    body,lock=check_inputs(root)
    done=read(root/(stage+'.exit.json'))
    assert done['code']=={'5':0,'6':0} and done['done']==done['all']==len(body['rows'])
    proofs=[]
    if stage=='decode':
        decisions=read(root/'decisions.json')
        assert decisions['lock']==lock and decisions['reg']==REG
    repeated={}
    for j,r in enumerate(body['rows'],1):
        val=read(root/stage/f'{j}.json')
        assert val['binding']==digest([lock,r])
        p=r['prompt']
        key=(p['image_sha256'],p['question'])
        if stage=='policy':
            check=[val['route'],val['scales']]
            assert (val['scales']['M']>1)==val['admit']
            assert all(g>1 if val['admit'] else g==1 for g in val['scales'].values())
        else:
            assert val['action']==decisions['receipts'][j-1]
            check=val['arms']
            assert set(check)==set('ARBKM')
            if not val['admit']:
                assert all(a==check['A'] for a in check.values())
        assert repeated.setdefault(key,check)==check
        proofs.append(digest(val))
    dst='decisions.json' if stage=='policy' else 'sealed.json'
    save(root/dst,dict(reg=REG,lock=lock,receipts=proofs))
    print('LOCKED',stage,len(proofs),flush=True)


def context(root,stage):
    import torch
    from .first_response_binding import BoundBank
    from .runtime import FrozenRuntime
    clock=read(root/'clock.json')
    assert clock['reg']==REG
    body,lock=check_inputs(root)
    paths,weights,proof=frozen(root)
    assert digest(proof)==body['training']
    for path,expected in zip(paths,body['prior']):
        assert digest(read(path/'decisions.json'))==expected
    receipts=None
    if stage=='decode':
        data=read(root/'decisions.json')
        assert data['reg']==REG and data['lock']==lock
        receipts=data['receipts']
    rt=FrozenRuntime(root,dict(clock,outputs=str(root.parent),memory_bytes=46*2**30,
                     max_forwards=40000,max_generations=8500,deadline=clock['deadline']-180))
    assert rt.model.model.layers[21].mlp.down_proj is rt.layer
    rt.cal_bank=BoundBank(root.parent)
    rt.verified_experts={}
    assert os.environ['CUDA_VISIBLE_DEVICES']==clock['cards'][os.environ['SLOT']]
    for i,a in weights[0].items():
        assert rt.cal_bank.lookup[i][1]==a['state']
        assert rt.by_order[i]['native']['image_sha256']==a['source']
    return rt,weights,body['rows'],lock,receipts


def decide(rt,weights,prompt,index):
    from .amplitude_calibration_core import prepare, expert_for
    from .amplitude_calibration_eval import decide as project
    from .response_certificate_policy import decide as certify
    from .response_margin_policy import decide as calibrate
    from .response_margin_train import log_odds
    none=dict.fromkeys('BKM',1.)
    if index is None:
        return dict(route=None,admit=False,reason='off',scales=none)
    rt.seed(rt.by_order[index]['seed'])
    prep=prepare(rt,prompt)
    expert=expert_for(rt,index)
    base,quad,marg=[t[index] for t in weights]
    g=project(rt,prep,base,expert)
    result=dict(route=index,admit=False,reason=g['reason'],geometry=g,scales=none)
    if g['scale']==1.:
        return result
    evidence=certify(rt,prep,base,quad,g['scale'],expert)
    choice=calibrate(rt,prompt,base,marg,g['scale'],evidence,index)
    scale=choice['scales']['M']
    result.update(evidence=evidence,choice=choice)
    if scale>1.:
        z=log_odds(evidence['b']) if scale==g['scale'] else choice['measured']
        assert z>=choice['margin']>0 and all(evidence['inside'])
        result.update(admit=True,reason='admit',z=z,scales=dict(B=g['b']/g['a'],K=2.,M=scale))
    else:
        result.update(reason='region' if not all(evidence['inside']) else 'odds')
    return result


def worker(root):
    import torch
    from .amplitude_calibration_core import verify_states
    stage=os.environ['PHASE']
    slot=int(os.environ['SLOT'])
    pending=read(root/'pending.json')
    assert pending['stage']==stage and slot in (5,6)
    t0=time.time()
    rt,weights,rows,lock,receipts=context(root,stage)
    if stage=='decode':
        from .matched_response_decode import decode
    completed=[]
    while True:
        rt.budget()
        batch=[]
        for _ in range(8 if stage=='policy' else 1):
            j=parent.take(root,pending['indices'])
            if j is None:
                break
            batch.append(j)
        if not batch:
            break
        if stage=='policy':
            routes=rt.frozen_routes([rows[j-1]['prompt'] for j in batch])
        for j in batch:
            record=rows[j-1]
            p=record['prompt']
            dest=root/stage/f'{j}.json'
            assert not dest.exists()
            binding=digest([lock,record])
            if stage=='policy':
                result=decide(rt,weights,p,routes[p['id']])
            else:
                action=read(root/'policy'/f'{j}.json')
                assert action['binding']==binding and digest(action)==receipts[j-1]
                result=decode(rt,weights[0],record,action)
            save(dest,dict(binding=binding,**result))
            completed.append(j)
            if len(completed)==1 or len(completed)%25==0:
                print('DONE',len(completed),round(time.time()-t0,1),flush=True)
    verify_states(rt)
    save(root/f'{stage}.{slot}.end.json',dict(completed=completed,slot=slot,elapsed=time.time()-t0,
         peak=torch.cuda.max_memory_allocated(),gen=rt.generations,reg=REG))
    print('SEALED',len(completed),flush=True)
