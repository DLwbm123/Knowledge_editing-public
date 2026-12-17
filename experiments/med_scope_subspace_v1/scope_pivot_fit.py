"""Reconstruct the training question bank without labels and suppress within-fact variation."""
from collections import Counter
from hashlib import sha256
import os
import time
import torch

from .amplitude_calibration_core import fit_setup
from .amplitude_calibration_queue import info
from .prefix_budget150 import digest,norm,read,save
from .response_certificate_train import origin
from .runtime import load
from .scope_free_core import representation,statistics
from .scope_free_fit import check_fit,folders
from .scope_free_policy import roster as previous
from .scope_free_queue import stable_usage

REG='aa242f7ba31f616a1fd9502c067bfbe8ee7997ec'
WRAP='A colleague is unsure about the following point. From this examination, what is the specific answer?\n'
COUNTS={'new_pos':150,'new_ind':123}


def guard(root):
    now=time.time()
    path=root/'clock.json'
    if not path.exists():
        save(path,dict(reg=REG,started=now,deadline=now+43200,initial_bytes=stable_usage(root),
                       reserve_bytes=9*2**30,expected_bytes=950000000,
                       cards={s:info(s)[0] for s in (5,6)}))
    cfg=read(path)
    assert cfg['reg']==REG and time.time()<cfg['deadline']-150
    return cfg


def unit(x):
    length=x.norm(dim=-1,keepdim=True)
    assert torch.isfinite(x).all() and (length>0).all()
    return x/length


def solve(x,groups):
    residual=torch.cat([x[lo:hi]-x[lo:hi].mean(0) for lo,hi in groups])
    n=len(residual)
    assert len(x)==n
    ridge=float(residual.square().sum()/n)
    assert ridge>0
    chol=torch.linalg.cholesky(residual@residual.T+ridge*torch.eye(n,dtype=x.dtype))
    basis=torch.linalg.solve_triangular(chol,residual,upper=False)
    whitened=x-(x@basis.T)@basis
    denom=(x*whitened).sum(1)
    assert denom.min()>0
    return dict(x=x,basis=basis,keys=whitened/denom.sqrt()[:,None],ridge=ridge)


def scores(f,x):
    z=unit(x-f['center'])
    ref=f['x']
    norm2=1-(f['basis']@z).square().sum()
    assert norm2>0
    result=torch.stack((ref@z,(f['keys']@z)/norm2.sqrt()))
    assert torch.isfinite(result).all() and result.abs().max()<1+1e-8
    return result


def competition(f,x,idx):
    val=scores(f,x)
    pos=val[:,f['own'][idx]:f['own'][idx]+5].amax(1)
    neg=val[:,f['against'][idx]].amax(1)
    return {k:dict(positive=float(p),negative=float(n),admit=bool(p>max(n,0.)))
            for k,p,n in zip('NQ',pos,neg)}


def signature(f):
    return digest({k:sha256(v.contiguous().numpy().tobytes()).hexdigest() if torch.is_tensor(v)
                   else v for k,v in f.items()})


def build(root):
    guard(root)
    old=origin(root)
    pack,summary=check_fit(old)
    train={i:load(old/'train'/f'{i}.pt') for i in range(1,151)}
    stats=statistics(train)
    assert torch.equal(stats['center'],pack['statistics']['center'])
    first,_,_=folders(old)
    local=fit_setup(first)
    negatives={}
    raw=[]
    own={}
    groups=[]
    unwrapped=[]
    seen=set()
    for i,r in train.items():
        t=pack['records'][i]
        assert r['order']==i and r['state']==t['state'] and r['native']==t['native']
        assert r['binding']==pack['binding'] and r['reg']==pack['reg']
        assert torch.equal(r['views'][0]['vectors'],t['anchor']['vectors'])
        own[i]=len(raw)
        assert len(r['views'])==5+2*len(local[i])
        groups.append((len(raw),len(raw)+5))
        unwrapped.append(len(raw))
        seen.add(norm(r['native']))
        for k,(q,_) in enumerate(local[i]):
            j=own[i]+5+2*k
            assert r['seen'][5+2*k]==digest([_,norm(q)])
            groups.append((j,j+2))
            unwrapped.append(j)
            negatives[j]=negatives[j+1]=norm(q)
            seen.add(norm(q))
        raw.extend(representation(v,stats).mean(0) for v in r['views'])
    assert len(raw)==1276 and len(groups)==len(unwrapped)==413 and len(negatives)==526
    data=torch.stack(raw)
    center=data[unwrapped].mean(0)
    against={i:[k for k,q in negatives.items() if q!=norm(r['native'])] for i,r in train.items()}
    f=solve(unit(data-center),groups)
    f.update(reg=REG,old=digest(summary),center=center,own=own,against=against,
             seen=sorted(digest(q) for q in seen))
    # Check the dual inverse, including normalization, on training views only.
    for i in (1,50,100,150):
        v=scores(f,data[own[i]])
        assert (v[:,own[i]]-1.).abs().max()<1.e-8
    torch.save(f,root/'model.tmp')
    (root/'model.tmp').replace(root/'frozen.pt')
    report=dict(reg=REG,old=digest(summary),lock=signature(f),training_groups=len(groups),
                views=len(raw),dimension=data.size(1),ridge=f['ridge'],
                rival_range=[min(map(len,against.values())),max(map(len,against.values()))])
    save(root/'trained.json',report)
    print('training frozen',len(groups),len(raw),report['ridge'],stable_usage(root),flush=True)


def rebind(root):
    f=load(root/'frozen.pt')
    proof=read(root/'trained.json')
    assert f['reg']==proof['reg']==REG and signature(f)==proof['lock']
    return f,proof


def assemble(root):
    guard(root)
    f,proof=rebind(root)
    old=origin(root)
    existing,binding=previous(old)
    assert existing['training']==proof['old']
    prior=read(old/'decisions.json')
    assert prior['lock']==binding
    records=list(existing['rows'])
    assert len(records)==2459
    exposure=set(read(old/'exposure.json'))
    def key(q):
        return digest([q['image_sha256'],norm(q['question'])])
    old_inputs={key(r['prompt']) for r in records}
    assert len(old_inputs)==2345
    stats={}
    for tag,source in [('new_pos','native'),('new_ind','hold_ind')]:
        known=set()
        images=set()
        text=joint=overlap=0
        for j,r in enumerate(existing['rows'],1):
            if r['kind']!=source:
                continue
            parent=r['prompt']
            text+=int(digest(norm(parent['question'])) in f['seen'])
            joint+=int(key(parent) in exposure)
            p=dict(parent,id=digest([REG,j]),question=WRAP+parent['question'])
            overlap+=int(key(p) in exposure or key(p) in old_inputs)
            known.add(key(p))
            images.add(p['image_sha256'])
            records.append(dict(source='fresh',position=j,prompt=p,kind=tag))
        count=sum(r['kind']==tag for r in records)
        assert count==COUNTS[tag]
        stats[tag]=dict(n=count,unique=len(known),images=len(images),previous_input=overlap,
                        parent_text_seen=text,parent_input_seen=joint)
    assert len(records)==2732 and len(set(r['prompt']['id'] for r in records))==2732
    data=dict(reg=REG,training=proof['lock'],prior=binding,actions=digest(prior),
              rows=records,stats=stats,unique=len({key(r['prompt']) for r in records}))
    save(root/'inputs.json',dict(data,lock=digest(data)))
    print('bound',len(records),data['unique'],stats,flush=True)


def roster(root):
    d=read(root/'inputs.json')
    lock=d.pop('lock')
    assert digest(d)==lock and d['reg']==REG and len(d['rows'])==2732
    return d,lock
