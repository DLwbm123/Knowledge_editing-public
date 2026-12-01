"""Collect the additional visual covariance pairs and the matched MDU audit outputs."""
from collections import Counter
import json
from pathlib import Path
import random
import sys

from .g0_t1g import digest, outputs, read, save
from .v0_features import VISION, capture


AUDIT_ROLES = {'owner_n3_eval','owner_hold_vis','owner_hold_ind','owner_hold_pos'}
SEED = 20261201
TRANSFORMS = ('blur','noise','contrast','crop')


def original(root):
    frozen = read(root/'solve_receipt.json')
    release = read(root/'solve_release.json')
    assert release['commit'].startswith('9dfdcb0') and release['digest'] == digest(root/'solve_receipt.json')
    assert frozen['solution'] == digest(root/'solve.pt')
    assert frozen['data']['train'] == digest(root/'train.private.json')
    return frozen


def roster(root):
    train = read(root/'train.private.json')
    ids = {r['id']:r for r in train['rows']}
    by_image = {}
    for rid in train['background']:
        row = ids[rid]
        by_image.setdefault(row['image_sha256'],row)
    assert len(by_image) == 259
    return train, by_image


def perturb(path, target, kind, rng, seed):
    import numpy as np
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    if kind == 'blur':
        value = rng.uniform(.5,1.2)
        image = image.filter(ImageFilter.GaussianBlur(value))
    elif kind == 'noise':
        value = rng.uniform(3,8)
        pixels = np.asarray(image,dtype=np.float64)
        n = np.random.default_rng(seed).normal(0,value,pixels.shape[:2])
        image = Image.fromarray(np.clip(np.rint(pixels+n[:,:,None]),0,255).astype('uint8'))
    elif kind == 'contrast':
        value = rng.uniform(1.10,1.25)
        image = ImageEnhance.Contrast(image).enhance(value)
    else:
        value = rng.uniform(.92,.96)
        w,h = image.size
        left, top = int((1-value)*w/2), int((1-value)*h/2)
        image = image.crop((left,top,w-left,h-top)).resize((w,h),Image.Resampling.BICUBIC)
    image.save(target,format='PNG')
    return value


def arm_b(config):
    import torch
    from .runtime import FrozenRuntime

    root = Path(config['v0'])
    original(root)
    train, background = roster(root)
    layout = read(root/'layout.json')
    protected = set(read(layout['manifest'])['protected_image_sha256'])
    frozen_eval = read(root/'eval.private.json')
    blocked = protected | {r[k] for r in frozen_eval for k in ('image_sha256','source_sha256')}
    assert not blocked.intersection(background)
    target = Path('images')
    target.mkdir()
    rng = random.Random(SEED)
    rows,counts = [],Counter()
    for i,row in enumerate(background.values()):
        for j in range(2):
            kind = rng.choice(TRANSFORMS)
            path = target/f'{2*i+j:04d}.png'
            value = perturb(row['image_path'],path,kind,rng,SEED+2*i+j)
            image = digest(path)
            assert image not in blocked
            rows.append(dict(row,id=f'{row["id"]}:p{j}',image_path=str(path.resolve()),
                             image_sha256=image,transform=kind,parameter=value,parent=row['id']))
            counts[kind]+=1
    save('pairs.private.json',rows)
    runtime = FrozenRuntime(Path.cwd(),dict(outputs=str(Path.cwd().parent),deadline=config['deadline']-60,
              memory_bytes=config['memory'],max_forwards=len(rows),max_generations=0))
    values = capture(runtime,rows,legacy=False)
    with Path('added.pt').open('xb') as out:
        torch.save(dict(ids=[r['id'] for r in rows],features={k:values[k] for k in VISION}),out)
    save('capture.json',dict(images=len(background),pairs=len(rows),transforms=dict(counts),
         forwards=runtime.forwards,generations=runtime.generations,features=digest('added.pt'),
         roster=digest('pairs.private.json')))


def bank_data(root):
    layout = read(root/'layout.json')
    bank = Path(layout['bank'])
    lock = read(bank/'lock.json')
    assert digest(bank/'events.private.json') == lock['digest'] == read(bank/'complete.json')['lock']
    rows = read(bank/'events.private.json')
    answers = outputs(bank,{r['id'] for r in rows})
    return layout,bank,rows,answers


def audit(config):
    import torch
    from experiments.med_mdu_v2_admission_v1.reference_scores import PROTOCOL, digest as core_digest
    from .g0_run import usable
    from .runtime import FrozenRuntime

    root = Path(config['v0'])
    layout,bank,all_rows,fe = bank_data(root)
    old = read(root/'eval.private.json')
    pilot = {r['owner'] for r in old if r['role']=='native'}
    anchors = {r['owner']:r['answer'] for r in all_rows if r['role']=='owner_native'}
    natively = {r['owner']:r for r in old if r['role']=='native'}
    bank_rows = [r for r in all_rows if r['role'] in AUDIT_ROLES]
    gamma = [r for r in old if r['role']=='gamma']
    rows = [*bank_rows,*gamma]
    assert len(rows)==921 and len(anchors)==142
    assert len(pilot)==30 and len(gamma)==30
    protected = set(read(layout['manifest'])['protected_image_sha256'])
    assert not protected & {r[k] for r in rows for k in ('image_sha256','source_sha256')}
    manifest = read(layout['manifest'])
    s0_by_id = {r['id']:r for r in manifest['rows']}
    stage = Path(layout['g0'])
    pref = read(stage/'base_prefixes.private.json')
    assert pref['digest'] == FrozenRuntime.digest(pref['outputs'])
    settings = read(bank/'config.json')
    runtime = FrozenRuntime(Path.cwd(),dict(settings,deadline=config['deadline']-60,
              memory_bytes=config['memory'],max_forwards=0,max_generations=len(rows)))
    runtime.model.eval()
    cached, trace = {}, Counter()
    checkpoint_owner, expert = None, None

    with Path('audit.private.jsonl').open('x',buffering=1) as stream:
        for i,row in enumerate(sorted(rows,key=lambda x:(x['owner'],x['id'])),1):
            owner,rid = row['owner'],row['id']
            seed = runtime.by_order[owner]['seed']
            key = (owner,row['image_sha256'],row['question'],seed)
            if key not in cached:
                if checkpoint_owner != owner:
                    expert = runtime.expert(owner,runtime.checkpoint('MDU',owner)).eval()
                    checkpoint_owner = owner
                runtime.seed(seed)
                with torch.inference_mode():
                    cached[key] = runtime.generate(row,expert)
            value = cached[key]
            prior = fe.get(rid)
            reference = None if row['role']=='owner_hold_vis' else row.get('answer')
            if prior is not None:
                assert (prior['owner'],prior['selected'],prior['source_sha256'],prior['question']) == (
                    owner,owner,row['source_sha256'],row['question'])
                prior_arms = {name:v['raw'] for name,v in prior['arms'].items() if name in ('Base','P4')}
                trace['FE'] += 1
            else:
                prior_arms = {}
                old_id = rid.removesuffix(':eval')
                prefix = pref['outputs'].get(old_id)
                row0 = s0_by_id.get(old_id)
                if prefix is not None and row0 is not None and runtime.base_binding(row0)==prefix['binding']:
                    assert (row0['image_sha256'],row0['question'])==(row['image_sha256'],row['question'])
                    prior_arms['Base'] = prefix['answer']
                    trace['G0'] += 1
                else:
                    trace['missing'] += 1
            target = anchors[owner]
            assert owner not in pilot or natively[owner]['answer']==target
            records = {}
            for name,answer in dict(prior_arms,MDU150=value).items():
                valid = usable(answer)
                text = answer['answer']
                score = core_digest([PROTOCOL,row['question'],reference,text]) if valid and reference else None
                records[name] = dict(raw=answer,valid=valid,exact=text==target if valid else None,
                                     score_id=score,output_digest=runtime.digest(answer))
            if prior is not None:
                for name in ('Base','P4'):
                    assert records[name]['score_id']==prior['arms'][name]['score_id']
            out = dict(id=rid,owner=owner,pilot=owner in pilot,role=row['role'],family=row.get('family'),
                       cross_label=row.get('cross_label'),image=row['image_sha256'],
                       source_image=row['source_sha256'],question=row['question'],reference=reference,
                       arms=records,input_digest=runtime.base_binding(row))
            stream.write(json.dumps(out,ensure_ascii=False,allow_nan=False)+'\n')
            if i==1 or i%25==0:
                print('PROGRESS',i,len(rows),runtime.generations,flush=True)
    assert runtime.generations == len(cached)
    save('audit_capture.json',dict(events=len(rows),generations=runtime.generations,
         reused_within_run=len(rows)-len(cached),base_cache=dict(trace),rows=digest('audit.private.jsonl'),
         historical_bank=digest(bank/'outputs.private.jsonl'),
         role_counts=dict(Counter(r['role'] for r in rows))))


def main():
    {'capture':arm_b,'audit':audit}[sys.argv[1]](read('config.json'))


if __name__ == '__main__':
    main()
