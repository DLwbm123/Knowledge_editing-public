"""In-memory reuse of the frozen prefix on a fixed teacher batch.

Only the first 21 decoder layers are bypassed, never the edited layer.
No reuse across image preparation, evaluation, tensor mutation or decoding.
"""
from contextlib import contextmanager
import torch

from .analytic_single_core import teacher


@contextmanager
def frozen_prefix(rt,setup):
    layers = list(rt.model.model.layers[:21])
    assert len(layers)==21 and rt.model.model.layers[21].mlp.down_proj is rt.layer
    assert not rt.model.training and not any(p.requires_grad for p in rt.model.parameters())
    batches = [v.forward_kwargs() for v in setup[0]] + setup[3]
    allowed = {id(b['inputs_embeds']):b['inputs_embeds'] for b in batches}
    records, state = {}, {}
    stats = dict(fills=0,reused=0,disabled=0)
    previous = []
    def wrapper(i,forward):
        def cached(x,*args,**kwargs):
            if i==0:
                state.clear()
                # An unknown or non-teacher call always uses the original layers.
                if (allowed.get(id(x)) is not x or x.requires_grad or args or kwargs.get('use_cache')
                        or kwargs.get('past_key_value') is not None or kwargs.get('output_attentions')):
                    stats['disabled']+=1
                else:
                    key = (id(x),x._version)
                    state['key'] = key
                    pos,mask = kwargs.get('position_ids'),kwargs.get('attention_mask')
                    if key in records:
                        stored,p,m = records[key]
                        for a,b in ((pos,p),(mask,m)):
                            assert (a is None and b is None) or (a is not None and b is not None and
                                a.dtype==b.dtype and torch.equal(a,b))
                        state['hit'] = stored
                        stats['reused']+=1
                    else:
                        state['params'] = tuple(k.detach().clone() if k is not None else None
                                                for k in (pos,mask))
            last = i==len(layers)-1
            if 'hit' in state:
                return (state['hit'] if last else x,)
            output = forward(x,*args,**kwargs)
            if last and 'key' in state:
                assert isinstance(output,tuple) and len(output)==1 and not output[0].requires_grad
                records[state['key']] = (output[0].detach().clone(),*state['params'])
                stats['fills']+=1
            return output
        return cached
    try:
        for i,layer in enumerate(layers):
            previous.append(('forward' in layer.__dict__,layer.forward))
            layer.forward=wrapper(i,layer.forward)
        yield stats
    finally:
        for layer,(changed,original) in zip(layers,previous):
            if changed:
                layer.forward=original
            else:
                del layer.forward
        records.clear()
        state.clear()


def reference(rt,batch,expert,hook):
    y,t = teacher(rt,batch,hook)
    value = -y.log_softmax(-1).gather(1,t[:,None]).mean()
    grad = torch.autograd.grad(value,tuple(expert.parameters()))
    return y.detach().cpu(),torch.cat([g.detach().flatten().cpu() for g in grad])


def parity(rt,batch,expert,hook):
    a,g = reference(rt,batch,expert,hook)
    b,h = reference(rt,batch,expert,hook)
    assert torch.equal(a,b) and torch.equal(g,h)
    assert torch.isfinite(g).all() and g.norm()>0
