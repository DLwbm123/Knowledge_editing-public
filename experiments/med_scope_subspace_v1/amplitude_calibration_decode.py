"""Independent greedy continuations and paired KL on the same unedited Base path."""
from hashlib import sha256
from pathlib import Path

import torch

from .amplitude_calibration_core import (
    expert_for, logits, prepare, project_amplitude, read_response, teacher_input,
)
from .first_response_binding import check_a
from .first_response_run import Response, generate
from .prefix_budget150 import digest, read


def decoder_context(root,rt):
    earlier=Path(read(root/'paths.json')['earlier'])
    panel=read(earlier/'panel.json')
    assert digest(panel['job'])==panel['lock']
    slots={}
    for index,items in enumerate(panel['job']['batches'],5):
        receipt=read(earlier/f'{index}.lock.json')
        assert receipt['panel']==panel['lock']
        for n,(item,proof) in enumerate(zip(items,receipt['events'],strict=True),1):
            slots[item['key']]=(earlier/str(index)/f'{n}.json',item,proof)
    assert len(slots)==557
    return slots


def archive(rt,record,slots,prep,g):
    if record['kind']=='N3':
        return None,None
    prior=rt.cal_bank.prior(record)
    k=record['key']
    assert sha256(prior['consumer_id'].encode()).hexdigest()==k
    q=record['prompt']
    raw=prep[0]
    assert prior['question']==q['question'] and prior['image_sha256']==q['image_sha256']
    assert prior['prompt_ids']==raw['input_ids'][0].tolist()
    assert prior['attention_mask']==raw['attention_mask'][0].tolist()
    assert prior['generation']==rt.runtime.generation_config
    assert digest(prior['query_id'])==record['query'] and prior['original_route']['logical_edit_id']==record['route']
    if k not in slots:
        return prior,None
    path,item,proof=slots[k]
    old=read(path)
    assert old['key']==k and digest(old)==proof and item['index']==record['index']
    assert item['query']==record['query'] and item['anchor']==digest(record['route'])
    geom=old['geometry']
    assert abs(g['a']/geom['actual']-1)<1.e-7 and abs(g['b']/geom['anchor']-1)<1.e-7
    assert abs(g['cosine']-geom['cosine'])<1.e-7
    check_a(prior,old['outputs']['A'],g['a'])
    return prior,{a:old['outputs'][a] for a in 'AB'}


class Scaled:
    def __init__(self,expert,n,scale):
        self.arm='P'
        self.expert,self.length,self.scale=expert,n,scale
        self.calls=self.changed=0

    def residual(self,x):
        val=self.expert.residual(x)
        self.calls+=1
        if self.calls==1:
            assert x.shape[1]==self.length
            self.initial=val[0,-1].clone()
            self.applied=(self.initial.double()*self.scale).to(val.dtype)
            val[0,-1].copy_(self.applied)
            self.changed+=1
        else:
            assert x.shape[1]==1
        return val


def greedy(rt,prep,e,r0,g,arm):
    length=prep[1][4].shape[1]
    w=Scaled(e,length,g['scale']) if arm=='P' else Response(e,arm,length,r0)
    answer=generate(rt,w,prep)
    factor=dict(A=1.,B=g['b']/g['a'],P=g['scale'])[arm]
    assert abs(float(w.initial.double().norm())/g['a']-1)<1.e-7
    assert float((w.applied.double()-w.initial.double()*factor).norm())<1.e-6*g['a']*factor
    return answer


def divergence(logp,logq):
    v=(logp.exp()*(logp-logq)).sum(-1)
    assert torch.isfinite(v).all() and float(v.min())>-1.e-8
    return v


def on_base_path(rt,batch,base,expert,g):
    lengths=len(base)
    def distribution(scale):
        z=logits(rt,batch,expert,scale)
        assert len(z)==lengths
        return z.double().log_softmax(-1)
    a=distribution(1.)
    original=divergence(base,a)
    stats={}
    for arm,multiplier in [('A',1.),('B',g['b']/g['a']),('P',g['scale'])]:
        p=a if multiplier==1. else distribution(multiplier)
        ka=original if p is a else divergence(base,p)
        delta=ka-original
        shift=torch.zeros_like(ka) if p is a else divergence(a,p)
        stats[arm]=dict(kl=float(ka.mean()),increase=float(delta.mean()),peak=float(delta.max()),
                        a_kl=float(shift.mean()),a_peak=float(shift.max()),positions=lengths)
        del p
    return stats


@torch.no_grad()
def decode(rt,trained,record,choice,slots):
    q=record['prompt']
    prep=prepare(rt,q)
    need_kl=record['kind']!='T2G'
    base,distributions=None,{}
    if need_kl:
        generated=rt.generate(q)
        base=dict(raw=generated['answer'],ids=generated['tokens'],cap=generated['at_cap'],eos=generated['eos'])
        batch=teacher_input(rt,prep,base['ids'])
        lb=logits(rt,batch).double().log_softmax(-1)
        assert len(lb)==len(base['ids'])
    by_index={}
    for sid,g in choice['actions'].items():
        i=int(sid)
        e=expert_for(rt,i)
        task=rt.by_order[i]
        rt.seed(task['seed'])
        anchor=trained[i]['anchor'].to(rt.device)
        original,replay=archive(rt,record,slots,prep,g)
        responses={} if replay is None else replay
        if replay is None:
            for arm in 'AB':
                responses[arm]=greedy(rt,prep,e,anchor,g,arm)
                if arm=='A' and original is not None:
                    check_a(original,responses[arm],g['a'])
        responses['P']=responses['A'] if g['scale']==1. else greedy(rt,prep,e,anchor,g,'P')
        if need_kl:
            distributions[sid]=on_base_path(rt,batch,lb,e,g)
        by_index[sid]=dict(arms=responses,reused=replay is not None)
    if None in choice['routes'].values():
        assert base is not None and record['kind']=='N3'
        by_index['None']=dict(arms=dict.fromkeys('ABP',base),reused=False)
        distributions['None']=dict.fromkeys('ABP',dict(kl=0.,increase=0.,peak=0.,a_kl=0.,a_peak=0.,
                                                        positions=len(base['ids'])))
    return dict(base=base,experts=by_index,kl=distributions)
