"""Bind frozen image pairs and collect separated train/evaluation representations."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import os
import random
import sys
import time

from .g0_t1g import digest, read, save
from .v0_data import TRANSFORMS, augment
from .v0prime_inputs import original, roster


SCALES = (1.5, 3.)
SEED = 20261205


def save_torch(path, value):
    import torch
    with Path(path).open('xb') as stream:
        torch.save(value, stream)


def image_path(row):
    path = Path(row['image_path'])
    if not path.is_file() and '/DataP/' in str(path):
        path = Path(os.environ['FROZEN_IMAGE_ROOT']) / str(path).split('/DataP/',1)[1]
    return path


def prepare(config):
    base,previous = (Path(config[name]) for name in ('base','prime'))
    lock = original(base)
    paired = read(previous/'capture.json')
    released = read(previous/'solve_release.json')
    assert released['commit'].startswith('dded7549') and released['digest']==digest(previous/'solve_receipt.json')
    assert paired['roster']==digest(previous/'pairs.private.json') and paired['features']==digest(previous/'added.pt')
    train,bg = roster(base)
    evaluated = read(base/'eval.private.json')
    assert lock['data']['evaluation']==digest(base/'eval.private.json')
    layout = read(base/'layout.json')
    bank = Path(layout['bank'])
    assert read(bank/'lock.json')['digest']==read(bank/'complete.json')['lock']==digest(bank/'events.private.json')
    bank_layout = read(bank/'layout.json')
    expansion = read(bank_layout['expansion'])
    anchors = {row['owner']:row for row in expansion['rows'] if row['role']=='native'}
    pilot = sorted(map(int,train['means']))
    assert len(pilot)==30 and len(anchors)==142 and set(pilot)==set(expansion['stage1_owners'])
    protected = set(expansion['protected_image_sha256'])
    protected.update(read(layout['manifest'])['protected_image_sha256'])
    exclusions = defaultdict_images(bank/'events.private.json')
    challenge = {r['image_sha256'] for r in read(Path(layout['g0'])/'events.private.json')
                 if r['role'] in ('n3_eval','n3_cal')}
    assert len(exclusions['t0_owners'])==150
    barred = protected | challenge | exclusions['t0_images'] | exclusions['n3_images']
    forbidden = protected | exclusions['n3_images'] | exclusions['non_native_images']
    forbidden.update(r['image_sha256'] for r in evaluated)
    draft=read(base/'draft.private.json')
    assert read(base/'draft_receipt.json')['roster']==digest(base/'draft.private.json')
    contrast = {r['image_sha256']:r for owner in draft['editors'].values() for r in owner['case']}
    assert len(contrast)>=8 and not set(contrast)&(barred|set(bg))
    known = {}
    by_id = {r['id']:r for r in train['rows']}

    def image(row):
        key = row['image_sha256']
        known.setdefault(key,{k:row[k] for k in ('id','image_sha256','image_path','dataset','question','owner')
                              if k in row})
        return key

    bg_ids={r['id'] for r in bg.values()}
    old=[(image(by_id[a]),image(by_id[b])) for a,b,kind in train['pairs'] if a in bg_ids and kind=='image']
    new=[(image(by_id[r['parent']]),image(r)) for r in read(previous/'pairs.private.json')]
    assert len(old)==777 and len(new)==518
    assert Counter(a for a,_ in old)=={h:3 for h in bg}
    assert Counter(a for a,_ in new)=={h:2 for h in bg}
    assert not set(known)&(barred|forbidden|set(contrast))

    means = {}
    for owner in pilot:
        slot=train['means'][str(owner)]
        means[owner]={k:[image(by_id[i]) for i in slot[k]] for k in ('positive','case')}

    modalities = {}
    for part in ('train','validation','test'):
        for item in read(Path(layout['data'])/'SLAKE'/f'{part}.json'):
            modalities[Path(item['img_name']).parent.name]=item['modality'].casefold().strip()

    def modality(row):
        return modalities.get(Path(row['image_path']).parent.name,'') if row['dataset']=='SLAKE' else ''

    rng = random.Random(SEED)
    counts = Counter()
    target = Path('perturbations')
    target.mkdir()
    for i,(owner,r) in enumerate(sorted(anchors.items())):
        if owner in means:
            continue
        assert r['image_sha256'] in exclusions['t0_images'] and r['image_sha256'] not in protected
        assert digest(image_path(r))==r['image_sha256']
        positive = [image(r)]*5
        for j,t in enumerate(TRANSFORMS):
            dest = target/f'{i:03d}-{j}.png'
            h = augment(image_path(r),dest,t,SEED+5*i+j)
            assert h not in forbidden|set(contrast)|set(bg)
            positive.append(image(dict(r,id=f'{r["id"]}:v{j}',image_sha256=h,image_path=str(dest.resolve()))))
        pool=sorted(contrast)
        rng.shuffle(pool)
        pool.sort(key=lambda h:(contrast[h]['dataset']!=r['dataset'],modality(contrast[h])!=modality(r)))
        negative=[contrast[h] for h in pool[:8]]
        counts['same_dataset']+=sum(q['dataset']==r['dataset'] for q in negative)
        counts['same_modality']+=sum(bool(modality(r)) and modality(r)==modality(q) for q in negative)
        means[owner]=dict(positive=positive,case=[image(q) for q in negative])
    assert len(means)==142 and all(len(m['positive'])==10 and len(m['case'])==8 for m in means.values())
    cached = {r['image_sha256'] for r in train['rows']}
    cached.update(r['image_sha256'] for r in read(previous/'pairs.private.json'))
    uncached=[h for h in known if h not in cached]
    assert not set(known)&protected
    save('training.private.json',dict(images=known,old=old,new=new,background=list(bg),means=means,
                                     pilot=pilot,raw_missing=uncached))
    save('training_roster.json',dict(digest=digest('training.private.json'),unique_images=len(known),
         raw_missing=len(uncached),base_pairs=len(old),added_pairs=len(new),background_images=len(bg),
         contrast_images=len(contrast),nonpilot_edits=112,match_counts=dict(counts),
         negative_pool_exclusions_checked=True,stage5_overlap=0))


def defaultdict_images(path):
    t0_owners,t0_images,n3,other = set(),set(),set(),set()
    for r in read(path):
        owners={o for o,role in r.get('memberships',[]) if role=='T0'}
        if owners:
            t0_owners.update(owners)
            t0_images.add(r['image_sha256'])
        elif r['role']!='owner_native':
            other.add(r['image_sha256'])
        if r['role'] in ('owner_n3_cal','owner_n3_eval'):
            n3.add(r['image_sha256'])
    return dict(t0_owners=t0_owners,t0_images=t0_images,n3_images=n3,non_native_images=other)


def collect_raw(config):
    from .runtime import FrozenRuntime
    from .v0_features import capture

    training = read('training.private.json')
    assert read('training_roster.json')['digest']==digest('training.private.json')
    keys = training['raw_missing']
    rows = [training['images'][h] for h in keys]
    assert keys and len(keys)==len(set(keys))
    runtime = FrozenRuntime(Path.cwd(),dict(outputs=str(Path.cwd().parent),deadline=config['deadline']-60,
                   memory_bytes=config['full_memory'],max_forwards=len(rows),max_generations=0))
    values = capture(runtime,rows,False)
    save_torch('raw.pt',dict(keys=keys,features={k:values[k] for k in ('VP','IK')}))
    save('raw_receipt.json',dict(forwards=runtime.forwards,generations=runtime.generations,digest=digest('raw.pt')))


def release_valid():
    lock = read('solve_release.json')
    assert lock['commit'] and lock['digest']==digest('solve_receipt.json')
    assert read('solve_receipt.json')['solution']==digest('solve.pt')


def vision_pooler(config,field):
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModel

    assert field in ('VP','VC','tokens')
    sys.path.insert(0,os.environ['M3BENCH_LLAVA_SOURCE'])
    from llava.mm_utils import process_images
    vision=os.environ['M3BENCH_VISION_PATH']
    model=CLIPVisionModel.from_pretrained(vision,local_files_only=True).eval().half()
    processor=CLIPImageProcessor.from_pretrained(vision,local_files_only=True)
    config_file=Path(os.environ['M3BENCH_MODEL_PATH'])/'config.json'
    cfg=SimpleNamespace(image_aspect_ratio=read(config_file).get('image_aspect_ratio'))
    assert torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(config['vision_memory']/torch.cuda.get_device_properties(0).total_memory)
    model.to('cuda:0')

    @torch.inference_mode()
    def embed(image,pool=field):
        pixels=process_images([image],processor,cfg)
        assert isinstance(pixels,torch.Tensor) and pixels.shape[0]==1
        output=model(pixels.to(device='cuda:0',dtype=torch.float16),output_hidden_states=True)
        hidden=output.hidden_states[-2][0]
        if pool=='tokens':
            return hidden[1:].half().cpu()
        clip=hidden.float()
        assert clip.shape[-1]==1024 and clip.size(0)>1
        return (clip[0] if pool=='VC' else clip[1:].mean(0)).half().cpu()

    return embed


def collect_low(config,phase):
    import torch
    from PIL import Image, ImageFilter

    base=Path(config['base'])
    assert config['prereg']
    if phase=='eval':
        release_valid()
        receipt=read(base/'eval_features.json')
        assert receipt['roster']==digest(base/'eval.private.json')==original(base)['data']['evaluation']
        source=read(base/'eval.private.json')
        images={r['image_sha256']:r for r in source}
    else:
        assert read('training_roster.json')['digest']==digest('training.private.json')
        images=read('training.private.json')['images']
    embed=vision_pooler(config,'VP')

    parity=[]
    if phase=='train':
        train=read(base/'train.private.json')
        feats=torch.load(base/'train.pt',weights_only=True,map_location='cpu')
        assert read(base/'train_features.json')['digest']==digest(base/'train.pt')
        cached={rid:i for i,rid in enumerate(feats['ids'])}
        lookup={r['id']:r for r in train['rows']}
        checks=[train['background'][0],train['background'][30],train['background'][90]]
        for rid in checks:
            with Image.open(image_path(lookup[rid])) as frame:
                current=embed(frame.convert('RGB'))
            before=feats['features']['VP'][cached[rid]]
            diff=float((current.float()-before.float()).abs().max())
            parity.append(diff)
            assert torch.equal(current,before), f'VP vision-only parity failed: {diff}'
    print('MODEL_READY',phase,flush=True)
    values={str(s):[] for s in SCALES}
    for i,(h,r) in enumerate(images.items(),1):
        if time.time() >= config['deadline']-60:
            raise TimeoutError('V0 double prime forward deadline')
        assert digest(image_path(r))==h
        with Image.open(image_path(r)) as frame:
            image=frame.convert('RGB')
        for scale,features in zip(SCALES,values.values(),strict=True):
            features.append(embed(image.filter(ImageFilter.GaussianBlur(scale))))
        if i==1 or i%100==0:
            print('PROGRESS',i,len(images),flush=True)
    out=f'low_{phase}.pt'
    save_torch(out,dict(keys=list(images),features={k:torch.stack(v) for k,v in values.items()}))
    save(f'low_{phase}_receipt.json',dict(images=len(images),forwards=2*len(images),parity=parity,
         generations=0,digest=digest(out),peak_bytes=torch.cuda.max_memory_reserved()))


def main():
    phase,=sys.argv[1:]
    config=read('config.json')
    if phase=='prepare':
        prepare(config)
    elif phase=='raw':
        collect_raw(config)
    else:
        assert phase in ('train','eval')
        collect_low(config,phase)


if __name__=='__main__':
    main()
