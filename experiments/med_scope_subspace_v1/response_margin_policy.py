"""Use the two locked teacher-forced endpoints. Probe at most one new strength."""
import torch

from .amplitude_calibration_core import expert_for, prepare, teacher_input
from .amplitude_calibration_eval import step_key
from .amplitude_calibration_inputs import inputs, validated
from .prefix_budget150 import digest, read, save
from .response_certificate_train import origin, score
from .response_margin_train import REG, log_odds, margin_training

VARIANTS='FZDWM'


def classify(z0,z1,g,visual,train,probe):
    assert g>1 and train['zero']>0
    c=train['margin']
    accepted=c is not None and z0<c<=z1
    paired=visual and accepted
    final=g if paired else 1.
    trial=measured=None
    if paired:
        trial=min(g,max(1.,1.+(g-1)*(c-z0)/(z1-z0)))
        measured=z1 if trial==g else z0 if trial==1. else probe(trial)
        if measured>=c:
            final=trial
    scales=dict(F=g if visual and z0<=0.<z1 else 1.,
                Z=g if visual and z0<train['zero']<=z1 else 1.,
                D=g if paired else 1.,W=g if accepted else 1.,M=final)
    return dict(scales=scales,trial=trial,measured=measured,margin=c,
                zero=train['zero'],anchor=train['anchor'],count=len(train['negatives']))


@torch.no_grad()
def decide(rt,prompt,old,train,g,evidence,index):
    if g==1.:
        return dict(scales=dict.fromkeys(VARIANTS,1.))
    assert g>1 and evidence['c']>0
    def probe(scale):
        rt.seed(rt.by_order[index]['seed'])
        p=prepare(rt,prompt)
        batch=teacher_input(rt,p,old['y']+[rt.eos])
        return log_odds(score(rt,batch,expert_for(rt,index),scale))
    z0,z1=log_odds(evidence['a']),log_odds(evidence['b'])
    return classify(z0,z1,g,all(evidence['inside']),train,probe)


def setup(rt,root,stage):
    prev=origin(root)
    base=origin(prev)
    train,proof=margin_training(root)
    old,binding=validated(base)
    rows,lease=inputs(base)
    ids=read(root/'inputs.json')
    parent=read(base/'decisions.json')
    earlier=read(prev/'decisions.json')
    old_train=read(prev/'trained.json')
    assert ids['old_actions']==digest(parent) and ids['reg']==proof['reg']==REG
    assert ids['training']==proof['lock'] and ids['previous']==digest(earlier)
    assert binding==old_train['prior'] and proof['prior']==old_train['lock']
    assert ids['old_inputs']==lease==parent['lock']
    assert [r['key'] for r in rows]==ids['rows'] and len(rows)==986
    for k,r in train.items():
        assert r['state']==rt.cal_bank.lookup[k][1]==old[k]['state']
    decisions=outputs=None
    if stage=='decode':
        decisions=read(root/'decisions.json')
        assert decisions['lock']==digest(ids) and decisions['reg']==REG
        outputs=read(base/'sealed.json')
        assert outputs['lock']==lease and outputs['reg']==parent['reg']
    return prev,base,train,old,rows,lease,parent,earlier,decisions,outputs


def execute(rt,context,i,stage):
    prev,base,train,old,rows,lease,parent,earlier,decisions,outputs=context
    record=rows[i-1]
    choice=read(base/'policy'/f'{i}.json')
    proof=digest(choice)
    assert proof==parent['receipts'][i-1] and choice['binding']==step_key(record,lease)
    evidence=read(prev/'policy'/f'{i}.json')
    lock=digest(evidence)
    assert lock==earlier['receipts'][i-1] and evidence['binding']==proof
    if stage=='policy':
        actions={}
        for sid,action in choice['actions'].items():
            k=int(sid)
            actions[sid]=decide(rt,record['prompt'],old[k],train[k],action['scale'],
                                evidence['actions'][sid],k)
        return dict(binding=proof,prior=lock,actions=actions)
    from .response_certificate_replay import replay
    current=read(rt.run/'policy'/f'{i}.json')
    assert current['binding']==proof and current['prior']==lock
    assert digest(current)==decisions['receipts'][i-1]
    past=read(base/'decode'/f'{i}.json')
    assert digest(past)==outputs['receipts'][i-1] and past['policy']==proof
    # The common replay engine names its only non-endpoint arm S.
    view=dict(actions={k:dict(scales={'S':v['scales']['M']}) for k,v in current['actions'].items()})
    return dict(binding=digest(current),past=digest(past),
                checks=replay(rt,record,old,choice,view,past))


def seal_stage(root,stage):
    assert stage in ('policy','decode')
    done=read(root/(stage+'.exit.json'))
    assert done['code']=={'5':0,'6':0} and done['done']==done['all']==986
    prev=origin(root)
    base=origin(prev)
    ids=read(root/'inputs.json')
    parent=read(base/'decisions.json')
    earlier=read(prev/'decisions.json')
    assert digest(parent)==ids['old_actions'] and ids['reg']==REG and digest(earlier)==ids['previous']
    receipts=parent if stage=='policy' else read(root/'decisions.json')
    proofs=[]
    for j,expected in enumerate(receipts['receipts'],1):
        data=read(root/stage/f'{j}.json')
        assert data['binding']==expected
        if stage=='policy':
            assert data['prior']==earlier['receipts'][j-1]
            original=read(base/'policy'/f'{j}.json')
            assert digest(original)==expected and set(data['actions'])==set(original['actions'])
            for k,action in data['actions'].items():
                g=original['actions'][k]['scale']
                s=action['scales']
                assert set(s)==set(VARIANTS) and all(1.<=v<=g for v in s.values())
                assert 1<=s['M']<=s['D']<=s['W'] and s['D']<=s['Z']<=s['F']
        proofs.append(digest(data))
    assert len(proofs)==986
    dest='decisions.json' if stage=='policy' else 'sealed.json'
    save(root/dest,dict(reg=REG,lock=digest(ids),receipts=proofs))
    print('LOCKED',stage,len(proofs))
