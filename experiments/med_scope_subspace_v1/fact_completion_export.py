"""Export only anonymous structural evidence after all blind searches are sealed."""
from .fact_completion_core import REG, public_steps, verdict
from .fact_completion_run import guard
from .fact_completion_screen import PARENT, inputs
from .path_search_export import resources
from .prefix_budget150 import read, save, digest
from .scope_free_queue import stable_usage


def public(t):
    row={k:t[k] for k in ('reason','visual','above','won','N','Q','stable','original','pick','different')
         if k in t}
    row['paths']=[dict({k:v[k] for k in ('arms','gain','phrase','complete','coverage')},
                       steps=public_steps(v['steps'])) for v in t['paths']]
    row['parents']=[]
    for x in t['parents']:
        parent={k:x[k] for k in ('depth','prior','arms','proposed','mismatch')}
        parent['edges']=[dict(public_steps([e['step']])[0],ok=e['ok'],take=e['take'])
                         for e in x['edges']]
        row['parents'].append(parent)
    return row


def export(root):
    guard(root)
    data,sig=inputs(root)
    seal=read(root/'decisions.json')
    assert seal['lock']==sig and seal['reg']==REG and len(seal['receipts'])==571
    paths=[read(root/'policy'/f'{i}.json') for i in range(1,572)]
    assert [digest(t) for t in paths]==seal['receipts']
    # This is the first join with prior K-Dir labels.
    reference=read(root/'bound.json')
    assert reference['parent']==PARENT
    records=[]
    for j,rec,item in zip(data['rows'],paths,reference['rows'],strict=True):
        assert set(item)=={'index','query','edit','image','kd','correct'}
        assert item['index']==rec['index']==j and item['kd']==rec['kd']
        records.append(dict(public(rec),**item))
    train=read(root/'trained.json')
    images={v:i for i,v in enumerate(sorted({t['image'] for t in train['rows']}),1)}
    assert len(images)==129
    fit=[dict(fold_image=images[r['image']],views=[
         {k:v[k] for k in ('n','cap','mismatches','steps','coverage')} for v in r['views']])
         for r in train['rows']]
    gate=verdict(records)
    out=dict(registration=REG,parent=PARENT,fit=fit,screen=records,usage=resources(root),decision=gate)
    save(root/'indicators.json',out)
    print('VERIFIED',len(records),'OPPORTUNITIES',gate['wrong']['possible'],'ADVANCE',int(gate['advance']),
          'STORAGE',stable_usage(root),flush=True)
    return gate
