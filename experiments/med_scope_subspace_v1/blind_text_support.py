"""Blind text-only support audits. Raw text never leaves the private run as a public file."""
from collections import Counter,defaultdict

from .blind_scope_core import hit
from .prefix_budget150 import digest,read,save


def blind(root,name,records,salt,known=None):
    # tag is hidden from the reviewer and is used only after votes are locked.
    known=known or {}
    fixed={}
    grouped=defaultdict(list)
    for tag,q,ref,answer in records:
        tag=str(tag)
        identity=(q,ref,answer['raw'])
        if hit(answer,ref):
            fixed[tag]=1
        elif answer['cap'] or not answer['eos'] or not answer['raw'].strip():
            fixed[tag]=0
        elif digest(identity) in known:
            fixed[tag]=known[digest(identity)]
        else:
            grouped[identity].append(tag)
    keys=sorted(grouped,key=lambda x:digest([salt,name,x]))
    sheet=[dict(idx=i,q=q,ref=y,reply=v) for i,(q,y,v) in enumerate(keys,1)]
    hidden=[dict(keys=grouped[form],signature=digest(form)) for form in keys]
    meta=dict(fixed=fixed,items=hidden,lock=digest(sheet))
    assert not (root/(name+'.votes.json')).exists()
    save(root/(name+'.sheet.json'),sheet)
    save(root/(name+'.binding.json'),meta)
    print('SHEET',len(sheet),'bound',len(fixed)+sum(map(len,grouped.values())),meta['lock'])


def vote(root,name,lock,correct,uncertain,wrong=None):
    items=read(root/(name+'.sheet.json'))
    b=read(root/(name+'.binding.json'))
    assert b['lock']==lock==digest(items)
    ids=set(range(1,len(items)+1))
    if wrong is None:
        wrong=sorted(ids-set(correct+uncertain))
    assert sorted(correct+uncertain+wrong)==sorted(ids)
    values=b['fixed'].copy()
    known={}
    for row,h in zip(items,b['items'],strict=True):
        j=row['idx']
        identity=digest([row['q'],row['ref'],row['reply']])
        assert identity==h['signature']
        z=1 if j in correct else 2 if j in uncertain else 0
        known[identity]=z
        for tag in h['keys']:
            assert tag not in values
            values[tag]=z
    path=root/(name+'.votes.json')
    assert not path.exists()
    save(path,dict(lock=lock,answers=values,known=known,binding=digest(b)))
    print('SIGNED',name,len(items),Counter(values.values()))


def load_votes(root,name):
    data=read(root/(name+'.votes.json'))
    assert digest(read(root/(name+'.binding.json')))==data['binding']
    return data
