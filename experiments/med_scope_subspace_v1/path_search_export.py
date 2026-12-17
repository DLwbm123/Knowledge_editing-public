"""Release costs and anonymized counts only after checking the blinded path seal."""
from .path_search_run import REG, guard
from .path_search_screen import inputs, PARENT
from .path_search_core import verdict
from .prefix_budget150 import read, save, digest
from .scope_free_queue import stable_usage


def resources(root):
    hours={}
    for stage in ('train','policy'):
        status=read(root/(stage+'.exit.json'))
        cards={}
        for s in (5,6):
            t=read(root/f'{stage}.{s}.end.json')
            cards[str(s)]=dict(n=len(t['completed']),peak=t['peak'],seconds=t['elapsed'],
                               forwards=t['forwards'],calls=t['gen'])
        hours[stage]=dict(cards=cards,seconds=status['seconds'])
    return dict(stages=hours,elapsed=status['elapsed'],used=stable_usage(root))


def export(root):
    guard(root)
    data,sig=inputs(root)
    seal=read(root/'decisions.json')
    assert seal['lock']==sig and seal['reg']==REG and len(seal['receipts'])==571
    paths=[read(root/'policy'/f'{i}.json') for i in range(1,572)]
    assert [digest(t) for t in paths]==seal['receipts']
    # No reference, score, or previous failure identifier is accessed by the workers.
    reference=read(root/'bound.json')
    assert reference['parent']==PARENT
    public=[]
    for j,rec,item in zip(data['rows'],paths,reference['rows'],strict=True):
        assert item['index']==rec['index']==j and item['kd']==rec['kd']
        row={k:rec[k] for k in ('reason','visual','above','won','N','Q','stable','cache_differences') if k in rec}
        row.update(item)
        row['paths']=[dict(tag=p['tag'],steps=p['steps'])for p in rec['paths']]
        public.append(row)
    train=read(root/'trained.json')
    images={v:i for i,v in enumerate(sorted({t['image'] for t in train['rows']}),1)}
    assert len(images)==129
    fit=[dict(fold_image=images[r['image']],views=[
         {k:v[k] for k in ('n','mismatches','steps')} for v in r['views']])for r in train['rows']]
    gate=verdict(public)
    out=dict(registration=REG,parent=PARENT,fit=fit,screen=public,usage=resources(root),decision=gate)
    save(root/'indicators.json',out)
    print('VERIFIED',len(public),'EXTRA',gate['wrong']['events'],'ADVANCE',int(gate['advance']),
          'STORAGE',stable_usage(root),flush=True)
    return gate
