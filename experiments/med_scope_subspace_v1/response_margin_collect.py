"""Join only after locking action and generation receipts."""
from .amplitude_calibration_core import REG as PARENT
from .amplitude_calibration_inputs import inputs, validated
from .amplitude_calibration_collect import check_output
from .prefix_budget150 import digest, read, save
from .response_certificate_collect import check_native
from .response_certificate_train import origin, training
from .response_margin_train import REG, margin_training
from .response_margin_policy import VARIANTS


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
                positive=sorted(r['positive'] for r in train.values()),
                anchors=sorted(r['anchor'] for r in train.values()),
                boundaries=sorted(r['margin'] for r in train.values() if r['margin'] is not None),
                missing=sum(not r['negatives'] for r in train.values()),
                negatives=sum(len(r['negatives']) for r in train.values()))


def collect(root):
    cert=origin(root)
    prev=origin(cert)
    ids=read(root/'inputs.json')
    records,lease=inputs(prev)
    anchors,prior_proof=training(cert)
    trained,proof=margin_training(root)
    _,oldproof=validated(prev)
    assert oldproof==prior_proof['prior'] and proof['prior']==prior_proof['lock']
    assert proof['lock']==ids['training']
    support=read(cert/'decisions.json')
    assert ids['previous']==digest(support)
    prior=read(prev/'decisions.json')
    cap=read(prev/'sealed.json')
    current=read(root/'decisions.json')
    seal=read(root/'sealed.json')
    assert all(x['reg']==PARENT and x['lock']==lease for x in (prior,cap))
    assert all(x['reg']==REG and x['lock']==digest(ids) for x in (current,seal))
    assert digest(prior)==ids['old_actions']
    t0=check_native(root,anchors)
    out={}
    for j,record in enumerate(records,1):
        choice=read(prev/'policy'/f'{j}.json')
        earlier=read(prev/'decode'/f'{j}.json')
        now=read(root/'policy'/f'{j}.json')
        result=read(root/'decode'/f'{j}.json')
        assert digest(choice)==prior['receipts'][j-1]==now['binding']==earlier['policy']
        assert digest(earlier)==cap['receipts'][j-1]==result['past']
        assert digest(now)==current['receipts'][j-1]==result['binding']
        assert now['prior']==support['receipts'][j-1]
        assert digest(result)==seal['receipts'][j-1]
        row={}
        for mode,index in choice['routes'].items():
            sid=str(index)
            g=choice['actions'].get(sid,{'scale':1.})['scale']
            action=now['actions'].get(sid,dict(scales=dict.fromkeys(VARIANTS,1.)))
            assert index is not None or g==1.
            item=dict(index=index,parent=g,no_independent=index is not None and not trained[index]['negatives'],
                      **action)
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
                assert ('new' in check)==(1.<item['scales']['M']<g)
            row[mode]=item
        out[record['key']]=row
    assert len(out)==986
    summary=dict(reg=REG,lock=digest(seal),previous=digest(cap),t0=t0,rows=out,stats=status(root,trained))
    save(root/'delta.private.json',summary)
    print('DELTA',len(out),len(t0),sum('different' in a for r in out.values() for a in r.values()))
