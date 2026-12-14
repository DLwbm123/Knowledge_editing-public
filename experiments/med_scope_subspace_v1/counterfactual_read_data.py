"""Bind the exposed development panel. Acquire prompt-end states with no edits."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import time

import torch
from PIL import Image, ImageFilter

from .analytic_adam_rejection import runtime_for
from .analytic_hard_budget import make_batch
from .directional_views_data import norm
from .features import capture, normalized_positions, prepare_image
from .runtime import load
from .sequence_mass_data import bound, digest, read, freeze
from .task_cone20_data import inputs, contracts
from .v0dprime_data import image_path

PREREG = 'e8e9d07c1be9a069be65cb7b14cacc94db8f7dd2'
IDS = [0,1,2,3,4,9,13]
LAYERS = (13,21,29)


def setup(root):
    cfg = read(root/'job.json')
    prev = Path(cfg['previous'])
    _,old,indices = bound(prev)
    assert cfg['prereg']==PREREG and indices==IDS and read(prev/'exit.json')['code']==0
    _,panel = inputs(old)
    bank = Path(read(contracts(old)[2]/'job.json')['bank'])
    assert digest(bank/'events.private.json')==read(bank/'complete.json')['lock']
    return cfg,prev,old,panel,bank


def background(bank):
    layout = read(bank/'layout.json')
    expansion = read(Path(layout['expansion']))
    exclude = set(expansion['development_image_sha256']) | set(expansion['protected_image_sha256'])
    forbidden = set(expansion['protected_image_sha256'])
    for f in (bank/'events.private.json',Path(layout['challenge'])):
        for r in read(f):
            for k in ('image_sha256','source_sha256'):
                if k in r:
                    exclude.add(r[k])
                    forbidden.add(r[k])
    pool = {}
    for row in expansion['rows']:
        if row['role']=='bg' and not {row['image_sha256'],row['source_sha256']}&exclude:
            pool.setdefault(row['image_sha256'],row)
    assert len(pool)>=4
    return list(pool.values()),forbidden


def view(q, image):
    r = dict(q,answer='',image_path=image['image_path'],image_sha256=image['image_sha256'])
    r.pop('original_image_path',None)
    r.pop('base_tokens',None)
    return r


def change(root, i, q, kind):
    f = root/f'patch{i}-{kind}.png'
    path = image_path(q)
    assert digest(path)==q['image_sha256']
    if not f.exists():
        if kind=='gamma':
            prepare_image(path,f,'gamma',0)
        else:
            assert kind=='blur'
            with Image.open(path) as source:
                im = source.convert('RGB')
                im.filter(ImageFilter.GaussianBlur(min(im.size)/5)).save(f,format='PNG')
    return view(q,dict(image_path=str(f),image_sha256=digest(f)))


def training(root):
    cfg,_,_,panel,bank = setup(root)
    pool,blocked = background(bank)
    data = {}
    for i in IDS:
        item = panel[i]
        b = item['bundle']
        n = b['native']
        bg = sorted(pool,key=lambda r:(r['dataset']!=n['dataset'],r['image_sha256']))[:4]
        prompts = [n,*b['fit'],item['hard'],*b['train_ind'],*item['extra']]
        assert len(prompts)==len({norm(r['question']) for r in prompts})==12
        assert all(r['image_sha256']==n['image_sha256'] and r['owner']==b['owner'] for r in prompts)
        gamma,blur = [change(root,i,n,k) for k in ('gamma','blur')]
        new = [gamma,blur,*bg]
        assert len({r['image_sha256'] for r in new})==6
        assert all(r['image_sha256'] not in blocked for r in new)
        data[str(i)] = dict(prompts=prompts,background=bg,gamma=gamma,blur=blur,
                            matched=sum(r['dataset']==n['dataset'] for r in bg))
    freeze(root/'inputs.private.json',data)
    freeze(root/'inputs.lock.json',dict(job=digest(root/'job.json'),rows=digest(root/'inputs.private.json'),
           pool=len(pool),indices=IDS,prereg=PREREG))
    return cfg,panel,data


def checked(root):
    seal = read(root/'inputs.lock.json')
    assert seal['job']==digest(root/'job.json') and seal['indices']==IDS
    assert seal['rows']==digest(root/'inputs.private.json') and seal['prereg']==PREREG
    return read(root/'inputs.private.json')


@torch.no_grad()
def capture_one(rt, row, check=False):
    if check:
        batch = make_batch(rt,row)
    else:
        batch = make_batch(rt,dict(row,answer='',base_tokens=[rt.eos]),'base')
    result = []
    with ExitStack() as contexts:
        found = [contexts.enter_context(capture(rt.runtime.get_module(
            f'model.layers.{l}.mlp.down_proj'))) for l in LAYERS]
        rt.forward(batch)
        for (x,) in found:
            z = normalized_positions(x,batch['labels'])[0].clone()
            result.append(z)
    stacked = torch.stack(result).cpu()
    assert stacked.shape==(3,14336) and torch.isfinite(stacked).all()
    return stacked


def same_question(rt, q, bg):
    return torch.stack([capture_one(rt,view(q,b)) for b in bg])


@torch.no_grad()
def collect(root):
    start = time.time()
    cfg,panel,data = training(root)
    print('BOUND',len(data),torch.__version__,torch.version.cuda,flush=True)
    rt = runtime_for(root,cfg,500,0)
    receipt = []
    for i in IDS:
        d = data[str(i)]
        n = d['prompts'][0]
        owner = n['owner']
        med = rt.checkpoint('MED',owner)
        assert rt.state_digest(med)==panel[i]['initial']
        states = [med,rt.checkpoint('MDU',owner)]
        factors = []
        for state in states:
            expert = rt.expert(owner,state)
            assert abs(expert.epsilon-1e-6)<1e-12
            b,a = expert.factors()
            assert b.shape==(4096,4) and a.shape==(4,14336)
            factors.append((b.cpu(),a.cpu()))
        first = capture_one(rt,n)
        true = capture_one(rt,n,True)
        gap = float((first-true).norm()/true.norm())
        print('PARITY',i+1,gap,flush=True)
        assert gap<1e-4
        prompts = d['prompts']
        rows = torch.stack([first,*[capture_one(rt,q) for q in prompts[1:]],
                            capture_one(rt,d['gamma']),capture_one(rt,d['blur'])])
        background = torch.stack([same_question(rt,q,d['background']) for q in prompts])
        f = root/f'z{i}.pt'
        temp = f.with_suffix('.pending')
        torch.save(dict(rows=rows,background=background,factors=factors),temp)
        temp.replace(f)
        receipt.append(dict(index=i,parity=gap,matched=d['matched'],data=digest(f)))
        print('TRAIN_STATES',i+1,rt.forwards,round(time.time()-start,1),flush=True)
    assert rt.forwards==441 and rt.generations==0
    freeze(root/'train.lock.json',dict(inputs=digest(root/'inputs.lock.json'),cases=receipt,
           forwards=rt.forwards,generations=0,elapsed=time.time()-start,peak=torch.cuda.max_memory_reserved()))
