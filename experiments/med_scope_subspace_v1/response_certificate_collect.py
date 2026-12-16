"""Bind replay to the earlier sealed decode and the original T0 ledger, post-lock only."""
from hashlib import sha256

from .amplitude_calibration_collect import check_output
from .amplitude_calibration_core import REG as PARENT
from .amplitude_calibration_inputs import inputs, validated
from .first_response_binding import BoundBank
from .first_response_review import contract
from .prefix_budget150 import digest, read, save
from .response_certificate_policy import VARIANTS
from .response_certificate_train import REG, origin, training
from .runtime import load


def check_native(root,trained):
    history=read(root.parent/'med-mdu150-v1-20261105/run/MDU/BANK_INPUTS_PRIVATE.json')['records']
    bank=BoundBank(root.parent)
    native={t['edit_id']:t for t in load(root.parent/'med150-v1-20261027/run/retained/MED150.pt')['tasks']}
    checks={}
    for item in history:
        q=item['query']
        if q['query_id'] not in native:
            continue
        t=native[q['query_id']]
        i=t['order']
        r=trained[i]
        assert item['route']['activated'] and q['query_id']==item['route']['logical_edit_id']==item['effective_expert']
        assert t['native']['question']==q['question'] and q['image_sha256']==r['image']
        key=sha256(item['consumer_id'].encode()).hexdigest()
        prior=bank.prior(dict(index=i,key=key))
        assert q['query_id']==prior['query_id'] and prior['original_route']==item['route']
        assert prior['question']==q['question'] and prior['image_sha256']==q['image_sha256']
        assert r['native_anchor_identical']
        assert abs(r['native_norm']/prior['trace'][0]['active_residual_norm']-1)<1.e-6
        assert i not in checks
        checks[i]=dict(query=digest(q['query_id']),consumer=key,cap=prior['at_cap'],
                      key=contract(q['question'],t['native']['reference'],prior['raw_answer']))
    assert len(checks)==150
    return checks


def status(root,train):
    stages={}
    for phase in ('train','policy','decode'):
        s=read(root/(phase+'.exit.json'))
        assert s['code']=={'5':0,'6':0} and s['done']==s['all']
        cards={}
        done=[]
        for slot in (5,6):
            t=read(root/f'{phase}.{slot}.end.json')
            assert t['reg']==REG
            done.extend(t['completed'])
            cards[str(slot)]=dict(n=len(t['completed']),seconds=t['elapsed'],peak=t['peak'],generated=t['gen'])
        assert sorted(done)==list(range(1,s['all']+1))
        stages[phase]=dict(cards=cards,units=s['all'],seconds=s['seconds'])
    return dict(seconds_total=s['elapsed'],bytes_before_join=s['used'],stages=stages,
                bounds=sorted(r['bound'] for r in train.values()),
                zero_radius=sum(bool((r['radii']==0).any()) for r in train.values()))


def collect(root):
    prev=origin(root)
    ids=read(root/'inputs.json')
    records,lease=inputs(prev)
    trained,proof=training(root)
    old,oldproof=validated(prev)
    assert oldproof==proof['prior'] and proof['lock']==ids['training']
    prior=read(prev/'decisions.json')
    cap=read(prev/'sealed.json')
    current=read(root/'decisions.json')
    seal=read(root/'sealed.json')
    assert all(x['reg']==PARENT and x['lock']==lease for x in (prior,cap))
    assert all(x['reg']==REG and x['lock']==digest(ids) for x in (current,seal))
    assert digest(prior)==ids['old_actions']
    t0=check_native(root,trained)
    out={}
    for j,record in enumerate(records,1):
        choice=read(prev/'policy'/f'{j}.json')
        earlier=read(prev/'decode'/f'{j}.json')
        now=read(root/'policy'/f'{j}.json')
        result=read(root/'decode'/f'{j}.json')
        assert digest(choice)==prior['receipts'][j-1]==now['binding']==earlier['policy']
        assert digest(earlier)==cap['receipts'][j-1]==result['past']
        assert digest(now)==current['receipts'][j-1]==result['binding']
        assert digest(result)==seal['receipts'][j-1]
        row={}
        for mode,index in choice['routes'].items():
            sid=str(index)
            g=choice['actions'].get(sid,{'scale':1.})['scale']
            action=now['actions'].get(sid,dict(scales=dict.fromkeys(VARIANTS,1.)))
            assert index is not None or g==1.
            item=dict(index=index,parent=g,**action)
            if g>1.:
                check=result['checks'][sid]
                item['endpoint_match']=check['endpoint_tokens_match']
                if 'new' in check:
                    answer=check['new']
                    check_output(answer)
                    p=earlier['experts'][sid]['arms']['P']
                    item.update(new_match=check['new_tokens_match'],same_endpoint=(answer==p))
                    if answer!=p:
                        item['different']=answer
                    if earlier['base'] is not None:
                        item['kl']={k:v for k,v in check['kl'].items() if k!='positions'}
                assert ('new' in check)==(1.<item['scales']['S']<g)
            row[mode]=item
        out[record['key']]=row
    assert len(out)==986
    summary=dict(reg=REG,lock=digest(seal),previous=digest(cap),t0=t0,rows=out,stats=status(root,trained))
    save(root/'delta.private.json',summary)
    print('DELTA',len(out),len(t0),sum('different' in a for r in out.values() for a in r.values()))
