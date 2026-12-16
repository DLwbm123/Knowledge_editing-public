"""Verify all sealed raw generations before joining any original reference."""
from pathlib import Path
import math

from .first_response_data import REG, digest, read, sha256
from .first_response_binding import BoundBank, check_a
from .prefix_budget150 import save


def validate(root):
    p=read(root/'panel.json')
    assert p['lock']==digest(p['job']) and p['job']['reg']==REG
    guard=read(root/'exit.json')
    assert guard['codes']=={'5':0,'6':0}
    outputs={}
    summaries={}
    bank=BoundBank(root.parent)
    errors=[]
    groups=[0,0,0]
    for idx,entries in enumerate(p['job']['batches'],5):
        receipt=read(root/f'{idx}.lock.json')
        assert receipt['panel']==p['lock'] and len(receipt['events'])==len(entries)
        assert receipt['generation_count']==4*len(entries)
        summaries[idx]=dict(count=len(entries),anchors=len({q['index'] for q in entries}),
                            generated=receipt['generation_count'],peak_bytes=receipt['peak'],
                            worker_seconds=receipt['elapsed'])
        for n,(item,proof) in enumerate(zip(entries,receipt['events'],strict=True),1):
            r=read(root/str(idx)/f'{n}.json')
            key=item['key']
            assert r['key']==key and key not in outputs
            assert r['panel']==p['lock'] and digest(r)==proof
            geom=r['geometry']
            assert all(math.isfinite(x) for x in geom.values())
            assert geom['actual']>0 and geom['anchor']>0 and geom['max_error']<1e-6
            assert list(r['outputs'])==list('ABCD')
            for t in r['outputs'].values():
                assert t['ids'] and len(t['ids'])<=1024 and t['cap']==(len(t['ids'])>=1024)
                assert t['cap'] or t['eos']
            prior=bank.prior(item)
            check_a(prior,r['outputs']['A'],geom['actual'])
            errors.append(abs(geom['actual']/prior['trace'][0]['active_residual_norm']-1))
            groups[bank.lookup[item['index']][0]]+=1
            outputs[key]=r
    assert len(outputs)==557 and groups==[98,292,167]
    recovery=read(root/'recovery.json') if (root/'recovery.json').is_file() else {}
    return outputs,dict(cards=summaries,total_seconds=guard['elapsed'],worker_bytes=guard['storage'],
                        by_ledger=groups,max_a_norm_error=max(errors),recovery=recovery)


def collect(root):
    outputs,stats=validate(root)
    lock=digest(outputs)
    save(root/'sealed.json',dict(outputs=lock,run=stats,reg=REG))
    o=root.parent
    bank=o/'med-mdu150-v1-20261105/run/MDU'
    records=read(bank/'BANK_INPUTS_PRIVATE.json')['records']
    data={}
    for r in records:
        key=sha256(r['consumer_id'].encode()).hexdigest()
        if key not in outputs:
            continue
        assert key not in data
        row=outputs[key]
        old=read(o/'med150-v1-20261027/run/eval_outputs'/r['original_filename'])
        m=old['binding']['input']
        assert all(m[k]==r['query'][k] for k in ('query_id','question','image_sha256'))
        pred=read(bank/'predictions'/(key+'.json'))
        a=row['outputs']['A']
        assert pred['query_id']==m['query_id'] and pred['original_route']==r['route']
        assert (a['raw'],a['ids'],a['cap'],a['eos'])==(pred['raw_answer'],pred['raw_token_ids'],pred['at_cap'],pred['eos'])
        def summary(y):
            return dict(raw=y['raw'],cap=y['cap'],eos=y['eos'],n=len(y['ids']),
                        first=digest(y['ids'][0]),tokens=digest(y['ids']),
                        suffix_same=(a['ids'][1:]==y['ids'][1:]))
        data[key]=dict(query=digest(m['query_id']),question=m['question'],reference=m['reference'],
                       geometry=row['geometry'],responses={k:summary(t) for k,t in row['outputs'].items()})
    assert set(data)==set(outputs)
    save(root/'frozen.private.json',dict(reg=REG,lock=lock,stats=stats,rows=data))
    print('FROZEN',len(data),sum(t['generated'] for t in stats['cards'].values()))
