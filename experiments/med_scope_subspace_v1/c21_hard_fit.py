"""Matched centered ridge fits. Only the frozen training panel is available here."""
from pathlib import Path
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_hard_budget import make_batch
from .c21_hard_data import ARMS, IDS, selection
from .counterfactual_read import ridge
from .counterfactual_read_data import view
from .features import normalized_positions
from .prefix_direction_screen import gold
from .runtime import load
from .sequence_mass_data import read,freeze,digest


class ReachedInput(Exception):
    pass


def read_states(rt,batch):
    """Only the input to the edited block is needed for the background."""
    result=[]
    def stop(_,args):
        result.append(normalized_positions(args[0],batch['labels']).clone())
        raise ReachedInput()
    h=rt.layer.register_forward_pre_hook(stop)
    try:
        rt.forward(batch)
    except ReachedInput:
        pass
    finally:
        h.remove()
    x,=result
    assert x.ndim==2 and x.shape[-1]==14336 and torch.isfinite(x).all()
    return x


def single(rt,q):
    return read_states(rt,make_batch(rt,dict(q,answer='',base_tokens=[rt.eos]),'base'))[0].cpu()


def solve(rows,bg,b,a):
    rows,b,a=rows.double(),b.double(),a.double()
    means={k:w.double().mean(1) for k,w in bg.items()}
    order=list(range(6))+[12]+list(range(6,12))
    question=list(range(6))+[0]+list(range(6,12))+[0]*4+[5]*4+[0]
    y=rows[order[:7]]@a.T
    scale=float((y[:5]@b.T).norm(dim=1).median())
    y=torch.cat((y,y.new_zeros(15,4)))
    operators,trace={},{}
    for arm in ARMS:
        center,negative=arm
        swaps=bg[negative][[0,5]].flatten(0,1).double()
        z=torch.cat((rows[order],swaps,rows[13:14]))-means[center][question]
        assert z.shape==(22,14336)
        h,err,lam=ridge(z,y)
        operators[arm]=h
        errors=((z@h-y)@b.T).norm(dim=1)/scale
        trace[arm]=dict(dual_error=err,ridge=lam,fit_max=float(errors[:7].max()),
                        guard_max=float(errors[7:13].max()),swap_max=float(errors[13:21].max()))
    return dict(operators=operators,b=b,a=a,scale=scale),trace


@torch.no_grad()
def fit(root):
    start=time.time()
    (cfg,source,_,_,panel,_,data),near=selection(root)
    rt=runtime_for(root,cfg,900,0)
    receipt=[]
    for i in IDS:
        k=str(i)
        d=data[k]
        native=d['prompts'][0]
        owner=native['owner']
        med=rt.checkpoint('MED',owner)
        assert rt.state_digest(med)==panel[i]['initial']
        expert=rt.expert(owner,med)
        b,a=[v.cpu() for v in expert.factors()]
        assert b.shape==(4096,4) and a.shape==(4,14336) and abs(expert.epsilon-1e-6)<1e-12
        rows=torch.stack([single(rt,q) for q in [*d['prompts'],d['gamma'],d['blur']]])
        batch=make_batch(rt,native)
        y=gold(rt,batch,native)
        assert len(y)<128
        ref=read_states(rt,batch)[0].cpu()
        gap=float((ref-rows[0]).norm()/ref.norm())
        assert gap<1.e-4
        bg={}
        for label,pool in [('O',d['background']),('H',near[k])]:
            bg[label]=torch.stack([torch.stack([single(rt,view(q,r)) for r in pool]) for q in d['prompts']])
            assert bg[label].shape==(12,4,14336)
        case,trace=solve(rows,bg,b,a)
        centers={key:w.double().mean(1) for key,w in bg.items()}
        out=root/f'w{i}.pt'
        temp=out.with_suffix('.pending')
        torch.save(dict(**case,target=y,train_x=rows,center=centers),temp)
        temp.replace(out)
        saved=load(out)
        assert all(torch.equal(saved['operators'][arm],v) for arm,v in case['operators'].items())
        receipt.append(dict(index=i,file=digest(out),trace=trace,gap=gap))
        print('SOLVED',i+1,rt.forwards,round(time.time()-start,1),flush=True)
    assert rt.forwards==777 and rt.generations==0
    freeze(root/'train.lock.json',dict(near=digest(root/'near.lock.json'),records=receipt,
           forwards=rt.forwards,generations=rt.generations,peak=torch.cuda.max_memory_reserved(),
           elapsed=time.time()-start))
    print('LOCKED',len(receipt)*len(ARMS),flush=True)


def locked(root):
    inputs=selection(root)
    seal=read(root/'train.lock.json')
    assert seal['near']==digest(root/'near.lock.json') and seal['forwards']==777
    for i,v in zip(IDS,seal['records'],strict=True):
        assert v['index']==i and v['file']==digest(root/f'w{i}.pt')
    return inputs
