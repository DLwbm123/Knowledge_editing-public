"""Post hoc verification using only native training prompts after all arms finish."""
from statistics import median
import time
import torch

from .analytic_adam_rejection import runtime_for
from .analytic_hard_budget import make_batch
from .c21_hard_data import IDS, ARMS
from .c21_hard_fit import locked
from .counterfactual_read_data import view
from .runtime import load
from .sequence_mass_data import read,freeze,digest
from .train_value import mounted

CHECK='7cc45c1984f4f418a8e3dd69d76b67618194243d'


def slots(batch,tokens):
    labels=batch['labels'][0]
    indices=(labels!=-100).nonzero().flatten()
    assert labels[indices].tolist()==tokens
    start=int(indices[0])-1
    positions=slice(start,start+len(tokens))
    assert start>=0 and positions.stop==int(indices[-1]) and len(indices)==len(tokens)
    return positions


def sample(rt,batch,positions,med=None):
    saved=[]
    def collect(_,args):
        z=args[0][:,positions,:].float()
        x=z[0].double()
        saved.append(x/(x.square().mean(dim=-1,keepdim=True).sqrt()+1.e-6))
        if med is not None:
            saved.append(med.residual(args[0])[0,positions,:].double())
    handle=rt.layer.register_forward_pre_hook(collect)
    try:
        z=rt.forward(batch)[0,positions].clone()
    finally:
        handle.remove()
    return z,saved


def inject(rt,batch,positions,r):
    def write(_,args,out):
        result=out.clone()
        result[0,positions,:]+=r.to(out.dtype)
        return result
    handle=rt.layer.register_forward_hook(write)
    try:
        return rt.forward(batch)[0,positions,:].clone()
    finally:
        handle.remove()


def inspect(z,t,ref):
    logits=z.double()
    sel=logits.gather(1,t[:,None]).flatten()
    margins=sel-logits.scatter(1,t[:,None],-torch.inf).amax(1)
    nll=float((logits.logsumexp(-1)-sel).mean())
    wrong=(logits.argmax(-1)!=t).nonzero().flatten()
    j=int(wrong[0]) if wrong.numel() else len(t)
    return dict(prefix=j,expected=ref['prefix'],nll_gap=abs(nll-ref['nll'])),margins


def one(rt,case,d,near,record):
    native=d['prompts'][0]
    tokens=case['target']
    tensor=torch.tensor(tokens,device=rt.device)
    med=rt.expert(native['owner'],rt.checkpoint('MED',native['owner'])).requires_grad_(False)
    def build(r):
        return make_batch(rt,dict(r,answer='',base_tokens=tokens),'base')
    batch=build(native)
    reference=make_batch(rt,native)
    positions=slots(batch,tokens)
    assert positions==slots(reference,tokens)
    gap=float((batch['inputs_embeds'][:,:positions.stop]-reference['inputs_embeds'][:,:positions.stop]).abs().max())
    assert gap<1.e-5
    z0,(x,raw)=sample(rt,batch,positions,med)
    a,b=case['a'].to(rt.device),case['b'].to(rt.device)
    r=(x@a.T)@b.T
    err=float((r-raw).norm()/raw.norm())
    assert err<1.e-4
    with mounted(rt,med) as hook:
        hook.set_teacher_routing(batch['labels'])
        assert torch.where(hook.token_mask[0])[0].tolist()==list(range(positions.start,positions.stop))
        orig=rt.forward(batch)[0,positions].clone()
    test=inject(rt,batch,positions,r)
    base,mb=inspect(z0,tensor,record['base'])
    full,mm=inspect(orig,tensor,record['med'])
    check,_=inspect(test,tensor,record['med'])
    centers={}
    for name,imgs in [('O',d['background']),('H',near)]:
        alt=[]
        for img in imgs:
            temp=build(view(native,img))
            assert positions==slots(temp,tokens)
            _,(state,)=sample(rt,temp,positions)
            alt.append(state)
        centers[name]=torch.stack(alt).mean(0)
    result={}
    for arm in ARMS:
        # Multiply in FP64 after normalization in FP64, in contrast to the
        # production FP32 normalization. Do not use the original Reader hook.
        h=case['operators'][arm].double().to(rt.device)
        value=((x-centers[arm[0]])@h)@b.T
        logits=inject(rt,batch,positions,value)
        row,delta=inspect(logits,tensor,record[arm])
        ratio=value.norm(dim=-1)/raw.norm(dim=-1)
        comp=(value*raw).sum(dim=-1)/raw.square().sum(dim=-1)
        row.update(start_ratio=float(ratio[0]),later_ratio=median(ratio[1:].tolist()),
                   start_component=float(comp[0]),later_component=median(comp[1:].tolist()),
                   start_margin=float(delta[0]),later_margin=median(delta[1:].tolist()))
        if row['expected']<len(tokens):
            j=row['expected']
            row.update(fork_ratio=float(ratio[j]),fork_component=float(comp[j]),
                       fork_margin=float(delta[j]),base_margin=float(mb[j]),med_margin=float(mm[j]))
        result[arm]=row
    return dict(length=len(tokens),embedding_gap=gap,med_error=err,
                med_logits=float((test-orig).abs().max()),base=base,med=full,dense=check,arms=result)


@torch.no_grad()
def run(root):
    start=time.time()
    assert read(root/'exit.json')['code']==0 and read(root/'check_config.json')['commit']==CHECK
    outcome=read(root/'anonymous.json')
    assert digest(root/'anonymous.json')==read(root/'results.lock.json')['release']
    (cfg,_,_,_,_,_,data),near=locked(root)
    budget=12000-outcome['train_forwards']-outcome['test_forwards']
    rt=runtime_for(root,cfg,min(300,budget),0)
    rows=[]
    for i,c in zip(IDS,outcome['cases'],strict=True):
        first=c['events'][0]
        assert first['role']=='native' and c['source']==i+1
        values=one(rt,load(root/f'w{i}.pt'),data[str(i)],near[str(i)],first['target']['values'])
        rows.append(dict(source=i+1,**values))
        print('VERIFIED',i+1,rt.forwards,round(time.time()-start,1),flush=True)
    assert rt.forwards==105 and not rt.generations
    freeze(root/'verification.json',dict(commit=CHECK,rows=rows,forwards=rt.forwards,
           generations=0,peak=torch.cuda.max_memory_reserved(),elapsed=time.time()-start))
    freeze(root/'verification.lock.json',dict(results=digest(root/'results.lock.json'),
           report=digest(root/'verification.json')))
