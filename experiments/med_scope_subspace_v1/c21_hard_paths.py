"""Frozen causal-path measurements. Only same-prefix background states are shared."""
import torch

from .analytic_hard_budget import make_batch
from .analytic_single_core import kl
from .c21_hard_data import ARMS
from .c21_hard_fit import read_states
from .counterfactual_read_data import view
from .directional_views_prefix import frozen_prefix
from .features import capture, normalized_positions
from .train_value import mounted, shifted_scores


def batch_for(rt,q,tokens):
    return make_batch(rt,dict(q,base_tokens=tokens,answer=''),'base')


class Reader:
    """FP64 contraction on the original experts' active positions only."""
    def __init__(self,mask,b,h,mu):
        self.mask,self.b,self.h,self.mu=mask,b,h,mu

    def residual(self,activation):
        x=activation[self.mask].float()
        x=x/(x.square().mean(-1,keepdim=True).sqrt()+1e-6)
        assert x.shape==self.mu.shape
        y=((x.double()-self.mu)@self.h)@self.b.T
        out=activation.new_zeros((*self.mask.shape,self.b.shape[0]))
        out[self.mask]=y.to(out.dtype)
        return out


def probe(rt,batch,net):
    with mounted(rt,net) as hook:
        hook.set_teacher_routing(batch['labels'])
        z,_=shifted_scores(rt,batch)
    return z


def path_values(z,y,ref):
    # Avoid indexing the reference at EOS for the locality metric.
    log=z.double().log_softmax(-1)
    vals=-log.gather(1,y.view(-1,1)).flatten()
    mismatches=z.argmax(-1)!=y
    prefix=int(mismatches.int().argmax()) if mismatches.any() else len(y)
    out=dict(hit=prefix==len(y),prefix=prefix,nll=float(vals.mean()))
    out['kl']=float(kl(z[:-1].double(),ref)) if ref is not None else None
    return out


class Panel:
    def __init__(self,rt,case,data,near):
        self.rt=rt
        owner=data['prompts'][0]['owner']
        self.med=rt.expert(owner,rt.checkpoint('MED',owner)).requires_grad_(False)
        self.b=case['b'].to(rt.device)
        self.a=case['a'].to(rt.device)
        self.hh={k:w.to(rt.device) for k,w in case['operators'].items()}
        self.y=case['target']
        self.scale=case['scale']
        self.pool={'O':data['background'],'H':near}
        self.cache={}
        self.checks=[]
        self.extra=0
        self.repeated=0
        self.fills=0
        self.reuse=0

    def centers(self,q,tokens):
        # This cache is source-local. Both arm-specific image pools are immutable.
        key=(q['question'],tuple(tokens))
        if key in self.cache:
            self.repeated+=1
            return self.cache[key]
        values={}
        for name,images in self.pool.items():
            states=[read_states(self.rt,batch_for(self.rt,view(q,img),tokens)) for img in images]
            values[name]=torch.stack(states).double().mean(0)
        self.extra+=8
        if tokens==self.y:
            self.cache[key]=values
        return values

    def first(self,x,mu):
        med=self.b@(self.a@x.double())
        assert med.norm()>0
        result={}
        for arm,h in self.hh.items():
            r=self.b@((x.double()-mu[arm[0]])@h)
            result[arm]=dict(size=float(r.norm()/self.scale),error=float((r-med).norm()/med.norm()),
                             component=float((r@med)/med.square().sum()),
                             cosine=float(torch.nn.functional.cosine_similarity(r,med,dim=-1)))
        return result

    def eos_first(self,q):
        dummy=[self.rt.eos]
        x=read_states(self.rt,batch_for(self.rt,q,dummy))[0]
        return self.first(x,{k:w[0] for k,w in self.centers(q,dummy).items()})

    def measure(self,q,tokens,kind,parity=False):
        assert kind in ('target','base') and tokens[-1]==self.rt.eos
        assert len(tokens)>1 and self.rt.eos not in tokens[:-1]
        mu=self.centers(q,tokens)
        rt=self.rt
        batch=batch_for(rt,q,tokens)
        mask=torch.zeros_like(batch['labels'],dtype=torch.bool)
        mask[:,:-1]=batch['labels'][:,1:]!=-100
        readers={k:Reader(mask,self.b,h,mu[k[0]]) for k,h in self.hh.items()}
        with frozen_prefix(rt,([],None,None,[batch])) as cache:
            with capture(rt.layer) as activations:
                base,y=shifted_scores(rt,batch)
            assert y.tolist()==tokens
            x=normalized_positions(activations.pop(),batch['labels'])[0]
            first=self.first(x,{k:w[0] for k,w in mu.items()})
            med=probe(rt,batch,self.med)
            anchor=base if kind=='base' else med
            ref=anchor[:-1].double().log_softmax(-1)
            result={'base':path_values(base,y,ref),'med':path_values(med,y,ref)}
            for arm,net in readers.items():
                z=probe(rt,batch,net)
                result[arm]=path_values(z,y,ref)
                if parity and arm=='OH':
                    saved=z.detach().clone()
            self.fills+=cache['fills']
            self.reuse+=cache['reused']
            assert cache['fills']==1 and cache['reused']==5
        if parity:
            full=probe(rt,batch,readers['OH'])
            gap=float((full-saved).abs().max())
            assert torch.equal(full,saved),gap
            self.checks.append(gap)
        return first,dict(length=len(tokens),values=result)


def metric_delta(current,prior):
    return max(abs(current['OO'][k]-prior[k]) for k in ('size','error','cosine','component'))


def exact_first(panel,q,first,prior):
    """Audit the old control. Use its original EOS batch for sensitive decisions."""
    repeat = first is None
    diff=0.
    if not repeat:
        diff=metric_delta(first,prior)
        repeat = diff>5.e-4 or any(abs(v[k]-.5)<=5.e-4 for v in first.values()
                                   for k in ('size','error'))
    if repeat:
        first=panel.eos_first(q)
    verified=metric_delta(first,prior)
    assert verified<=5.e-4,verified
    for k in ('size','error'):
        assert (first['OO'][k]<=.5)==(prior[k]<=.5)
    return first,dict(rechecked=repeat,before=diff,after=verified)
