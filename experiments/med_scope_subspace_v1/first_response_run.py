"""Intervene in the image-question expert's rank-four output span at prefill only."""
from pathlib import Path
import json
import os
import time

import torch

from .first_response_data import REG, digest, sha256, read
from .prefix_budget150 import save
from .runtime import FrozenRuntime
from .first_response_binding import BoundBank, check_a


def inputs(o, panel):
    path = o/'med-mdu150-v1-20261105/run/MDU'
    bank = read(path/'BANK_INPUTS_PRIVATE.json')['records']
    by_key = {sha256(r['consumer_id'].encode()).hexdigest():r for r in bank}
    by_id = {digest(r['query']['query_id']):r for r in bank}
    assert len(by_key)==len(by_id)==2148
    data = []
    for item in panel:
        k = item['key']
        rec = by_key[k]
        anchor = by_id[item['anchor']]
        u = read(path/'predictions'/(k+'.json'))
        assert u['consumer_id']==rec['consumer_id']
        assert u['original_route']==rec['route'] and rec['route']['activated']
        assert anchor['query']['query_id']==anchor['effective_expert']==rec['effective_expert']
        assert rec['route']['logical_edit_id']==rec['effective_expert']
        assert u['query_id']==rec['query']['query_id'] and item['query']==digest(u['query_id'])
        assert all(u[a]==rec['judge_input'][a] for a in
                   ('question','image_sha256','prompt_ids','attention_mask','generation'))
        data.append((item,rec,anchor,u))
    return data


@torch.no_grad()
def prepare(rt,record):
    q=record['query']
    name=q['image_path']
    if '/DataP/' in name:
        p=Path(os.environ['FROZEN_IMAGE_ROOT']) / name.split('/DataP/',1)[1]
    else:
        p=rt.outputs / name.split('/outputs/',1)[1]
    model=rt.runtime.llava_model()
    rt.budget()
    with rt.tokenize_images():
        raw=rt.runtime.adapter.prepare_inputs(p,q['question'],None)
        assert raw['image_sha256']==q['image_sha256']
        prior=record['judge_input']
        assert prior['image_sha256']==raw['image_sha256'] and prior['question']==q['question']
        assert raw['input_ids'][0].tolist()==prior['prompt_ids']
        assert raw['attention_mask'][0].tolist()==prior['attention_mask']
        assert rt.runtime.generation_config==prior['generation']
        expanded=model.prepare_inputs_labels_for_multimodal(raw['input_ids'],None,raw['attention_mask'],
                                                            None,None,raw['images'],image_sizes=None)
        assert expanded[4].dtype==torch.float16 and expanded[4].shape[0]==1
        emb=tuple(x.float() if isinstance(x,torch.Tensor) and x.is_floating_point() else x for x in expanded)
    return raw,emb


class GotAnchor(Exception):
    pass


def change(r,target,arm):
    if arm=='A':
        return r
    if arm=='D':
        return target
    u,v=r.double(),target.double()
    a,b=u.norm(),v.norm()
    if arm=='B':
        return (u*(b/a)).to(r.dtype)
    assert arm=='C'
    return (v*(a/b)).to(r.dtype)


class Response:
    def __init__(self,expert,arm,length,target=None):
        self.expert,self.arm,self.length,self.target=expert,arm,length,target
        self.calls=0
        self.changed=0

    def residual(self,x):
        val=self.expert.residual(x)
        self.calls+=1
        if self.calls>1:
            assert x.shape[1]==1
            return val
        assert x.shape==(1,self.length,14336) and self.length>1
        assert val.dtype==torch.float32 and val.shape==(1,self.length,4096)
        self.initial=val[0,-1].clone()
        if self.arm=='anchor':
            raise GotAnchor()
        self.applied=change(self.initial,self.target,self.arm)
        if self.arm!='A':
            val[0,-1].copy_(self.applied)
            self.changed+=1
        return val


@torch.no_grad()
def generate(rt,worker,prep):
    raw,emb=prep
    model=rt.runtime.llava_model()
    original=model.prepare_inputs_labels_for_multimodal
    calls=0
    def prepared(*args,**kwargs):
        nonlocal calls
        if args[0] is not None and torch.equal(args[0],raw['input_ids']):
            calls+=1
            return tuple(v.clone() if isinstance(v,torch.Tensor) else v for v in emb)
        return original(*args,**kwargs)
    rt.budget()
    hook=rt.hook_type(rt.layer,worker)
    hook.attach()
    model.prepare_inputs_labels_for_multimodal=prepared
    try:
        with hook.generation_request():
            ans=rt.runtime.adapter.generate_prepared_with_result(raw,rt.runtime.generation_config)
    except GotAnchor:
        assert worker.arm=='anchor' and worker.calls==calls==1
        assert torch.isfinite(worker.initial).all() and worker.initial.double().norm()>0
        return worker.initial
    finally:
        hook.detach()
        model.prepare_inputs_labels_for_multimodal=original
    rt.generations+=1
    tokens=list(ans.raw_token_ids)
    trace=hook.last_generation_trace
    assert calls==1 and worker.calls==len(tokens)==len(trace) and tokens
    assert trace[0]['first_active_predictor']==worker.length-1
    assert all(v['active_predictor_count']==1 for v in trace)
    assert worker.changed==int(worker.arm!='A')
    assert tokens[-1]==rt.eos or len(tokens)==1024
    return dict(raw=ans.decoded_text,ids=tokens,eos=tokens[-1]==rt.eos,cap=len(tokens)>=1024)


def check_geometry(workers,target):
    origin=workers['A'].initial
    assert all(torch.equal(w.initial,origin) for w in workers.values())
    a,b=origin.double().norm(),target.double().norm()
    assert torch.isfinite(a+b) and min(a,b)>0
    u,v=origin.double()/a,target.double()/b
    errors=[]
    for k,w in workers.items():
        vec=w.applied.double()
        amp=b if k in 'BD' else a
        direction=v if k in 'CD' else u
        errors.append([float(abs(vec.norm()/amp-1)),float((vec/vec.norm()-direction).norm())])
    assert all(max(pair)<1.e-6 for pair in errors)
    return dict(actual=float(a),anchor=float(b),cosine=float(u@v),max_error=max(map(max,errors)),
                length=workers['A'].length)


def run(root):
    started=time.time()
    index=int(os.environ['SLOT'])
    cfg=read(root/'job.json')
    f=read(root/'panel.json')
    assert digest(f['job'])==f['lock'] and f['job']['reg']==REG
    panel=f['job']['batches'][index-5]
    assert len(panel)=={5:279,6:278}[index]
    out=root/str(index)
    out.mkdir(exist_ok=True)
    rt=FrozenRuntime(root,dict(cfg,deadline=cfg['deadline']-120,max_forwards=5000,max_generations=4*len(panel)))
    assert rt.model.model.layers[21].mlp.down_proj is rt.layer
    bound=BoundBank(rt.outputs)
    data=inputs(rt.outputs,panel)
    targets,experts,receipts={},{},[]
    elapsed0=0.
    for n,(entry,record,native,prior) in enumerate(data,1):
        start=time.time()
        assert bound.prior(entry)==prior
        code=entry['key']
        order=entry['index']
        task=rt.by_order[order]
        assert task['edit_id']==record['effective_expert']
        assert task['native']['question']==native['query']['question']
        assert task['native']['image_sha256']==native['query']['image_sha256']
        dest=out/f'{n}.json'
        if dest.exists():
            event=read(dest)
            assert event['key']==code and event['panel']==f['lock']
        else:
            if order not in targets:
                state=bound.checkpoint(rt,order)
                expert=rt.expert(order,state).requires_grad_(False).eval()
                assert sum(p.numel() for p in expert.parameters())==7168
                assert rt.state_digest(expert.state_dict())==rt.state_digest(state)
                experts[order]=expert
                rt.seed(task['seed'])
                orig=prepare(rt,native)
                targets[order]=generate(rt,Response(expert,'anchor',orig[1][4].shape[1]),orig)
                del orig
            expert=experts[order]
            r0=targets[order]
            rt.seed(task['seed'])
            prep=prepare(rt,record)
            workers={}
            answers={}
            for k in 'ABCD':
                rt.seed(task['seed'])
                workers[k]=Response(expert,k,prep[1][4].shape[1],r0)
                answers[k]=generate(rt,workers[k],prep)
                if k=='A':
                    check_a(prior,answers[k],float(workers[k].initial.double().norm()))
            geometry=check_geometry(workers,r0)
            event=dict(key=code,panel=f['lock'],outputs=answers,geometry=geometry,seconds=time.time()-start)
            save(dest,event)
            del prep,workers
        check_a(prior,event['outputs']['A'],event['geometry']['actual'])
        elapsed0+=event['seconds']
        receipts.append(digest(event))
        if n==1 or n%5==0 or n==len(panel):
            tick=dict(done=n,total=len(panel),generations=rt.generations,seconds=elapsed0,
                      elapsed=time.time()-started,peak=torch.cuda.max_memory_allocated(),anchors=len(targets))
            save(root/f'{index}.progress.json',tick)
            print('DONE',n,len(panel),round(elapsed0,2),flush=True)
    for owner,expert in experts.items():
        assert rt.state_digest(expert.state_dict())==rt.state_digest(bound.checkpoint(rt,owner))
    save(root/f'{index}.lock.json',dict(panel=f['lock'],events=receipts,elapsed=time.time()-started,
                                       generation_count=4*len(receipts),peak=torch.cuda.max_memory_allocated()))
    print('LOCKED',len(receipts),flush=True)
