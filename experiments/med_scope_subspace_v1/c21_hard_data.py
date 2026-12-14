"""Image-only hard negative selection. No retrieval on held-out queries."""
from collections import Counter, defaultdict
from pathlib import Path
import time

from PIL import Image
import torch

from .counterfactual_read_data import IDS, background, checked, image_path, setup
from .sequence_mass_data import read, freeze, digest
from .v0dprime_data import vision_pooler

REG = '5126ea8f84e32ffa95fa4d671abfe30e3cc217b8'
ARMS = ('OO','OH','HO','HH')


def bound(root):
    job = read(root/'job.json')
    assert job['prereg']==REG
    source = Path(job['previous'])
    _,extra,old,panel,bank = setup(source)
    assert read(source/'exit.json')['code']==0
    prior = checked(source)
    return job,source,extra,old,panel,bank,prior


def folder(r):
    return image_path(r).parent.name


def rgb(r):
    f = image_path(r)
    assert digest(f)==r['image_sha256']
    with Image.open(f) as im:
        return im.convert('RGB')


def fields(pool):
    base = next(p for p in image_path(pool[0]).parents if (p/'train.json').is_file())
    parts,mods = defaultdict(set),defaultdict(set)
    for part in ('train','validation','test'):
        for r in read(base/(part+'.json')):
            k = Path(r['img_name']).parent.name
            parts[k].add(part)
            mods[k].add(str(r['modality']).strip().lower())
    return parts,mods


def select(root):
    start=time.time()
    job,source,_,_,panel,bank,data=bound(root)
    pool,forbidden=background(bank)
    parts,mods=fields(pool)
    def modality(r):
        m,=mods[folder(r)]
        assert m and r['dataset']=='SLAKE'
        return m
    assert len(pool)==330
    old=data['0']['background']
    assert all(d['background']==old for d in data.values()) and len(old)==4
    assert [r['image_sha256'] for r in old]==sorted(r['image_sha256'] for r in pool)[:4]
    anchors = {str(i):data[str(i)]['prompts'][0] for i in IDS}
    assert all(q==panel[int(k)]['bundle']['native'] for k,q in anchors.items())
    eligible=[r for r in pool if parts[folder(r)]=={'train'}]
    assert len(eligible)==233 and all(parts[folder(r)]=={'train'} for r in old)
    groups = {modality(r) for r in anchors.values()}
    blocked = {*forbidden,*(r['image_sha256'] for r in old)}
    protected_dir = {folder(r) for r in [*old,*anchors.values()]}
    options=sorted((r for r in eligible if modality(r) in groups and
                    folder(r) not in protected_dir and r['image_sha256'] not in blocked),
                   key=lambda r:r['image_sha256'])
    uniq={r['image_sha256']:r for r in [*anchors.values(),*old,*options]}
    assert len(uniq)<=250
    print('POOL',len(pool),len(eligible),len(options),flush=True)
    embed=vision_pooler({'vision_memory':job['memory_bytes']},'VP')
    vectors,pixels={},{}
    # Exact RGB equality is a selection exclusion, not a learned similarity cutoff.
    for h,r in uniq.items():
        img=rgb(r)
        pixels[h]=(img.size,img.tobytes())
        v=embed(img).double()
        assert v.shape==(1024,) and torch.isfinite(v).all() and v.norm()>0
        vectors[h]=v/v.norm()
    fixed={pixels[r['image_sha256']] for r in [*anchors.values(),*old]}
    choices,stats={},[]
    for k,n in anchors.items():
        v=vectors[n['image_sha256']]
        def sim(r):
            return float(v@vectors[r['image_sha256']])
        same=[r for r in options if modality(r)==modality(n)]
        seen=set(fixed)
        folders=set(protected_dir)
        clean=[]
        for r in sorted(same,key=lambda x:(-sim(x),x['image_sha256'])):
            key=pixels[r['image_sha256']]
            if key in seen or folder(r) in folders:
                continue
            seen.add(key)
            folders.add(folder(r))
            clean.append(r)
        top=clean[:4]
        assert len(top)==4
        choices[k]=top
        stats.append(dict(source=int(k)+1,eligible=len(same),distinct=len(clean),
                          old_match=sum(modality(r)==modality(n) for r in old),
                          new_match=sum(modality(r)==modality(n) for r in top),
                          old_sim=list(map(sim,old)),hard_sim=list(map(sim,top)),
                          pool_mean=sum(map(sim,clean))/len(clean)))
    assert all(x['new_match']==4 for x in stats)
    freeze(root/'near.private.json',choices)
    freeze(root/'near.lock.json',dict(job=digest(root/'job.json'),old=digest(source/'inputs.lock.json'),
            selection=digest(root/'near.private.json'),pool=len(pool),strict=len(eligible),probes=len(uniq),
            distinct=len({r['image_sha256'] for rows in choices.values() for r in rows}),stats=stats,
            elapsed=time.time()-start,peak=torch.cuda.max_memory_reserved()))
    print('SELECTED',len(stats),len(uniq),round(time.time()-start,1),flush=True)


def selection(root):
    cfg=bound(root)
    lock=read(root/'near.lock.json')
    assert lock['job']==digest(root/'job.json') and lock['old']==digest(cfg[1]/'inputs.lock.json')
    assert lock['selection']==digest(root/'near.private.json')
    return cfg,read(root/'near.private.json')
