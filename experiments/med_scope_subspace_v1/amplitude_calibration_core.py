"""Training-only response calibration. The decision function never sees evaluation labels."""
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re

import torch

from .first_response_binding import BoundBank
from .first_response_run import Response, generate
from .prefix_budget150 import digest, norm, read, save
from .runtime import FrozenRuntime, load

REG = 'bfe4411b319be89f2dd1d6416e6ce078b0d53761'


def local_path(name):
    p = Path(name)
    if '/DataP/' in name:
        p = Path(os.environ['FROZEN_IMAGE_ROOT'])/name.split('/DataP/',1)[1]
    assert p.is_file()
    return p


def make_runtime(root):
    clock = read(root/'clock.json')
    assert clock['reg']==REG
    settings = dict(clock, outputs=str(root.parent), memory_bytes=46*2**30,
                    max_forwards=40000, max_generations=8500, deadline=clock['deadline']-180)
    rt = FrozenRuntime(root,settings)
    assert rt.model.model.layers[21].mlp.down_proj is rt.layer
    rt.cal_bank = BoundBank(root.parent)
    rt.verified_experts = {}
    return rt


def expert_for(rt,i):
    if i not in rt.verified_experts:
        state = rt.cal_bank.checkpoint(rt,i)
        expert = rt.expert(i,state).eval().requires_grad_(False)
        assert rt.state_digest(expert.state_dict()) == rt.state_digest(state)
        assert sum(v.numel() for v in expert.parameters()) == 7168
        rt.verified_experts[i] = expert
    return rt.verified_experts[i]


def verify_states(rt):
    for i,expert in rt.verified_experts.items():
        assert rt.state_digest(expert.state_dict()) == rt.state_digest(rt.cal_bank.checkpoint(rt,i))


@torch.no_grad()
def prepare(rt,q):
    rt.budget()
    with rt.tokenize_images():
        raw = rt.runtime.adapter.prepare_inputs(local_path(q['image_path']),q['question'],None)
        assert raw['image_sha256'] == q['image_sha256']
        expanded = rt.runtime.llava_model().prepare_inputs_labels_for_multimodal(
            raw['input_ids'], None, raw['attention_mask'], None, None, raw['images'], image_sizes=None)
        assert expanded[4].dtype == torch.float16 and expanded[4].shape[0] == 1
        emb = tuple(x.float() if isinstance(x,torch.Tensor) and x.is_floating_point() else x for x in expanded)
    return raw, emb


def image_center(prep):
    raw,expanded = prep
    image, = (raw['input_ids'][0] < 0).nonzero().flatten().tolist()
    e = expanded[4][0]
    n = e.shape[0]-raw['input_ids'].shape[1]+1
    assert n == 576
    v = e[image:image+n].double().mean(0)
    assert v.norm() > 0
    return v/v.norm()


def read_response(rt, expert, prep):
    return generate(rt, Response(expert,'anchor',prep[1][4].shape[1]), prep)


def answer_tokens(rt,native,raw):
    q, y = native['question'], native['reference']
    adapter = rt.runtime.adapter
    ids = rt.runtime._tokenize_prompt(adapter._prompt(q,y))
    if isinstance(ids,torch.Tensor):
        ids = ids.flatten().tolist()
    head = raw['input_ids'][0].tolist()
    assert list(ids[:len(head)]) == head
    tail = list(ids[len(head):])
    if tail and tail[-1] == rt.eos:
        tail.pop()
    assert tail and rt.eos not in tail and min(tail) >= 0
    decode = lambda seq: adapter.tokenizer.decode(seq,skip_special_tokens=True)
    text = decode(tail)
    assert norm(text)==norm(y)
    match = re.search(r'\w+',text)
    assert match is not None
    word = text[:match.end()]
    width = next(j for j in range(1,len(tail)+1) if decode(tail[:j]).startswith(word))
    return tail,width


class Once:
    """Teacher-forced intervention at the final prompt position only."""
    def __init__(self,expert,index,scale):
        self.expert, self.index, self.scale, self.calls = expert,index,scale,0

    def residual(self,x):
        self.calls += 1
        assert self.calls == 1
        val = self.expert.residual(x)
        if self.scale != 1:
            val[0,self.index].copy_((val[0,self.index].double()*self.scale).to(val.dtype))
        return val


@torch.no_grad()
def teacher_input(rt,prep,tokens):
    assert 0 < len(tokens) <= 1024
    y = torch.tensor(tokens,dtype=torch.long,device=rt.device)[None]
    prefix = prep[1][4]
    emb = torch.cat((prefix,rt.model.model.embed_tokens(y).float()),1)
    labels = torch.full(emb.shape[:2],-100,dtype=torch.long,device=rt.device)
    labels[:,prefix.shape[1]:] = y
    return dict(inputs_embeds=emb,attention_mask=torch.ones_like(labels),labels=labels,
                use_cache=False,return_dict=True)


@torch.no_grad()
def logits(rt,batch,expert=None,scale=1.):
    n = int((batch['labels']!=-100).sum())
    start = batch['labels'].shape[-1]-n-1
    worker = Once(expert,start,scale) if expert is not None else None
    if worker is not None:
        hook = rt.hook_type(rt.layer,worker)
        hook.attach()
        hook.set_teacher_routing(batch['labels'])
    try:
        scores = rt.forward(batch)[0,start:start+n,:].contiguous()
    finally:
        if worker is not None:
            hook.detach()
    assert (worker is None or worker.calls == 1) and torch.isfinite(scores).all()
    return scores


def loss(rt,batch,expert=None,scale=1.):
    z = logits(rt,batch,expert,scale)
    ids = batch['labels'][0,-len(z):]
    nll = torch.nn.functional.cross_entropy(z.double(),ids).item()
    return nll, (z.argmax(1)==ids).tolist()


def evidence(rt,batch,expert):
    base,_ = loss(rt,batch)
    a,matches = loss(rt,batch,expert)
    return base+a, a, matches


def project_amplitude(r,r0):
    u,v = r.double(), r0.double()
    a,b = float(u.norm()),float(v.norm())
    assert min(a,b)>0 and math.isfinite(a+b)
    inner = float((u/a) @ v)
    t = min(max(a,b), max(a,inner))
    return dict(a=a,b=b,cosine=inner/b,proposed=t/a)


def fit_setup(root):
    src = read(root/'paths.json')
    plan = read(Path(src['training']))
    negatives = defaultdict(list)
    for r in plan['rows']:
        if r['role'] == 'train_ind':
            assert r['relation'] == 'independent'
            negatives[r['owner']].append((r['question'], r['image_sha256']))
    assert len(negatives)==142 and sum(map(len,negatives.values()))==263
    return negatives


@torch.no_grad()
def fit_one(rt,negatives,i):
    e=expert_for(rt,i)
    task = rt.by_order[i]
    rt.seed(task['seed'])
    q=task['native']
    p=prepare(rt,q)
    r0=read_response(rt,e,p)
    ids,width=answer_tokens(rt,q,p[0])
    visual=image_center(p)
    fit=task['fit_questions']
    assert len(fit)==4
    assert all(sha==q['image_sha256'] for _,sha in negatives[i])
    questions = [q['question'],*fit,*[s for s,_ in negatives[i]]]
    distances=[]
    for j,s in enumerate(questions):
        current = prepare(rt,dict(q,question=s)) if j else p
        batch=teacher_input(rt,current,ids)
        d,_,_=evidence(rt,batch,e)
        distances.append(d)
    assert all(math.isfinite(x) for x in distances)
    center=max(distances[:5])
    limit=min(distances[5:])-center if len(distances)>5 else None
    return dict(owner=i, source=q['image_sha256'], y=ids, width=width, anchor=r0.cpu(),
                vision=visual.cpu(), positive=distances[:5], negative=distances[5:],
                center=center, limit=limit, state=rt.state_digest(e.state_dict()),
                seen=[digest([q['image_sha256'],norm(s)]) for s in questions])


def freeze_fit(root):
    rows = {i:load(root/'train'/f'{i}.pt') for i in range(1,151)}
    thresholds = sorted(r['limit'] for r in rows.values() if r['limit'] is not None)
    assert len(thresholds)==142 and sum(len(r['negative']) for r in rows.values())==263
    fallback=thresholds[math.floor(.05*(len(thresholds)-1))]
    centers={}
    for i,r in rows.items():
        assert r['owner']==i
        center=centers.setdefault(r['source'],r['vision'])
        assert torch.allclose(center,r['vision'],atol=1.e-7,rtol=1.e-6)
    for r in rows.values():
        r['pooled']=r['limit'] is None
        if r['pooled']:
            r['limit']=fallback
        r['radius']=.5*min(float((r['vision']-v).norm()) for k,v in centers.items() if k!=r['source'])
        assert r['radius']>0 and all(d-r['center']>=r['limit'] for d in r['negative'])
    encoded = {i:{k:(v.tolist() if torch.is_tensor(v) else v) for k,v in r.items()} for i,r in rows.items()}
    receipt=dict(reg=REG,digest=digest(encoded),owners=150,images=len(centers),neg=263,pooled=8,
                 fallback=fallback,nonpositive=sum(t<=0 for t in thresholds))
    torch.save(rows,root/'locked.pt.tmp')
    (root/'locked.pt.tmp').replace(root/'locked.pt')
    save(root/'trained.json',receipt)
    return receipt
