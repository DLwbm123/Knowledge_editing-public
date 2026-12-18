"""Blind audit of frozen A answers, followed by de-identified numeric export."""
from collections import defaultdict
import time

from .blind_scope_core import hit,tidy
from .cf_decision import REG,parse,choose,calibrate
from .cf_lock import collected
from .prefix_budget150 import digest,read,save
from .scope_free_queue import stable_usage


def sheet(root):
    # Review only A. No admission, routing, candidate text or candidate metrics in the sheet.
    blind=defaultdict(list)
    base=[]
    for j,row,l,x in collected(root):
        if row.get('replay'):
            continue
        a=x['out']['answers']['A']
        base.append(a)
        if not l['pos'] or hit(a,l['ref']):
            continue
        text=row['prompt']['question']
        parts=parse(text)
        request=parts[0] if parts else text
        blind[(request,l['ref'],a['raw'])].append(j)
    locked=read(root/'sealed.json')
    assert digest(base)==locked['base']
    keys=sorted(blind,key=lambda k:digest([REG,k]))
    public=[dict(n=j,q=q,ref=y,a=a) for j,(q,y,a) in enumerate(keys,1)]
    tag=dict(base=locked['base'],forms=digest(public),ids=[blind[k] for k in keys])
    save(root/'review.private.json',public)
    save(root/'review.key.json',tag)
    print('A LOCK',len(base),sum(map(len,tag['ids'])),len(keys),tag['forms'])


def sign(root,signature,wrong,equivalent,unknown):
    path=root/'audit.lock.json'
    assert not path.exists()
    sheet=read(root/'review.private.json')
    tag=read(root/'review.key.json')
    assert tag['base']==read(root/'sealed.json')['base']
    assert signature==tag['forms']==digest(sheet)
    assert sorted(wrong+equivalent+unknown)==list(range(1,len(sheet)+1))
    mapping={}
    for j,ids in enumerate(tag['ids'],1):
        for ix in ids:
            mapping[str(ix)]=1 if j in wrong else 2 if j in equivalent else 3
    save(path,dict(base=tag['base'],binding=digest(tag),mapping=mapping))
    print('REVIEW SEALED',len(sheet),len(mapping))


def export(root):
    audit=read(root/'audit.lock.json')
    tag=read(root/'review.key.json')
    assert audit['base']==read(root/'sealed.json')['base'] and digest(tag)==audit['binding']
    train=read(root/'trained.json')
    model=read(root/'fit.lock.json')
    assert digest(model)==train['model'] and model['rule']==calibrate(model['risks'])
    prior=root.parent/(root/'prior').read_text().strip()
    checked=read(prior/'sealed.json')
    images={}
    result=[]
    for j,row,l,x in collected(root):
        p=x['policy']
        i=p['i']
        choices=p['choice']
        assert choose(choices['D'],choices['E'],p['pair'],p['ev'],p['cost'],model['rule'])==choices
        r={k:p[k] for k in ('pair','ev','missing','cost','choice','path','expanded')}
        r['gate_flags']=r.pop('path')
        r.update(index=j,source=i in l['owners'],off=i is None)
        if row.get('replay'):
            old=read(prior/'decode'/f'{j}.json')
            assert digest(old)==checked['receipts'][j-1] and row['replay']==j and x['out'] is None
        else:
            img=row['prompt']['image_sha256']
            cluster=images.setdefault(img,len(images)+1)
            out=x['out']
            a=out['answers']['A']
            audit_code=audit['mapping'].get(str(j),0)
            assert bool(audit_code)==bool(l['pos'] and not hit(a,l['ref']))
            flags={}
            for k,ans in out['answers'].items():
                flags[k]=dict(ok=hit(ans,l['ref']),copy=tidy(ans['raw'])==tidy(l['target']),
                          same=a['raw']==ans['raw'],delta=out['delta'][k],cap=ans['cap'])
            r.update(cluster=cluster,pos=l['pos'],cell=l['cell'],audit=audit_code,
                     flags=flags,base_cap=bool(out['base'] and out['base']['cap']))
        result.append(r)
    usage=[]
    for folder in (root/'cal',root):
        exit_status=read(folder/'policy.exit.json')
        s=[read(folder/f'policy.{slot}.end.json') for slot in (5,6)]
        assert sorted([j for row in s for j in row['completed']])==list(range(1,exit_status['all']+1))
        usage.append(dict(seconds=exit_status['seconds'],counts=[len(row['completed']) for row in s],
                          peaks=[row['peak'] for row in s],calls=sum(row['calls'] for row in s)))
    record=dict(registration=REG,cal=model['risks'],cut=model['rule'],records=result,
                inputs=len(images),reviews=len(tag['ids']),usage=usage,
                missing=sum(len(t)==1 for t in read(root/'proto.json').values()),
                bytes=stable_usage(root),elapsed=read(root/'policy.exit.json')['elapsed'])
    save(root/'numeric.json',record)
    print('EXPORTED',len(result),len(images),usage,stable_usage(root))
