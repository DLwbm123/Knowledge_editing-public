"""Construct the V0 question and image splits from the frozen pilot metadata."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys

from experiments.med_mdu_v2_admission_v1.freeze_data import norm
from .g0_prepare import compose, templates
from .g0_t1g import digest, read, save


SEED = 20261130
FORMS = ('synonym','tentative','embedded','polite','incidental')
TRANSFORMS = ('rotation','translation','jpeg','sharpen','elastic')


def languages(question):
    return bool(re.search(r'[\u3400-\u9fff]',question))


def add(row, suffix, role, **extra):
    return dict(row,id=f'{row["id"]}:{suffix}',role=role,**extra)


def prepare():
    cfg=read('layout.json')
    s0=read(cfg['manifest'])
    full=read(Path(cfg['bank'])/'events.private.json')
    g0=read(Path(cfg['g0'])/'events.private.json')
    pilot=set(s0['stage1_owners'])
    assert len(pilot)==30
    groups=defaultdict(list)
    for row in s0['rows']:
        if row['owner'] in pilot:
            groups[row['owner']].append(row)
    anchors={o:next(r for r in v if r['role']=='native') for o,v in groups.items()}
    original={r['image_sha256'] for r in anchors.values()}
    blocked={v for r in full for v in (r['image_sha256'],r['source_sha256'])}
    blocked.update(r['image_sha256'] for r in g0 if r['role'].startswith('n3_'))
    protected=set(s0['protected_image_sha256'])
    blocked|=protected

    predictions={r['id']:r for r in map(json.loads,(Path(cfg['bank'])/'outputs.private.jsonl').open())
                 if r['role']=='T1G' and r['owner'] in pilot}
    evaluation=[]
    for r in full:
        d=predictions.get(r['id'])
        if not d or d['selected'] not in pilot or not all(d['arms'].get(k,{}).get('valid') for k in ('P4','Base')):
            continue
        family,= [k for k in s0['t1g_transforms'] if k in Path(r['original_image_path']).stem]
        for owner,k in r['memberships']:
            if k=='T1G' and owner in pilot:
                evaluation.append(dict(r,id=f'{r["id"]}:t1g:{owner}',owner=owner,
                                       role='T1G',cluster=anchors[owner]['image_sha256'],transform=family))
    assert len(evaluation)==99
    for o,rows in groups.items():
        for r in rows:
            role=r['role']
            if role=='train_eq' and r.get('family')=='gamma_native':
                role='gamma'
            elif role=='hold_pos':
                role=r['family']
            if role in {'native','modal_record_holdout','context_record_holdout','gamma','official_ind',
                        'hold_ind','cal_ind','hold_vis','cal_vis'}:
                evaluation.append(dict(r,**{'id':r['id']+':eval','role':role,
                                             'cluster':anchors[o]['image_sha256']}))
    evaluation.extend(dict(r,cluster=r['image_sha256'] if r['role'].startswith('n3_') else
                          anchors[r['owner']]['image_sha256'])
                      for r in g0 if r['owner'] in pilot and r['role'] in ('n3_cal','n3_eval','n5a','n5b'))
    assert not set(x['image_sha256'] for x in evaluation)&protected
    counts=Counter(x['role'] for x in evaluation)
    assert counts=={'native':30,'modal_record_holdout':30,'context_record_holdout':30,
                    'gamma':30,'T1G':99,'official_ind':29,'hold_ind':15,'cal_ind':15,
                    'n5a':15,'n3_eval':45,'n3_cal':45,'hold_vis':15,'cal_vis':15,'n5b':15}
    held=defaultdict(set)
    for r in evaluation:
        if r['role']!='native' and r['image_sha256'] in original:
            held[r['image_sha256']].add(norm(r['question']))
    source=[r for r in s0['rows'] if r['role']=='bg' and
            {r['image_sha256'],r['source_sha256']}.isdisjoint(blocked)]
    assert source
    lookup={}
    data=Path(cfg['data'])/'SLAKE'
    for name in ('train','validation','test'):
        for row in read(data/f'{name}.json'):
            lookup[Path(row['img_name']).parent.name]=norm(row['modality'])
    def modality(row):
        if row['dataset']!='SLAKE':
            return ''
        return lookup.get(Path(row['image_path']).parent.name,'')
    images={}
    for r in source:
        images.setdefault(r['image_sha256'],r)
    by_modality=defaultdict(list)
    for h,r in images.items():
        by_modality[modality(r)].append(h)
    rng=random.Random(SEED)
    contrast=set()
    for group in sorted(by_modality.values(),key=lambda xs:min(xs)):
        group.sort()
        rng.shuffle(group)
        contrast.update(group[:min(len(group),max(8,round(.20*len(group))))])
    pool=[r for r in source if r['image_sha256'] not in contrast]
    rng.shuffle(pool)
    chosen=[]
    seen=set()
    for r in pool:
        ident=(r['image_sha256'],norm(r['question']))
        if ident not in seen:
            chosen.append(r)
            seen.add(ident)
        if len(chosen)==600:
            break

    proposed=[]
    families=defaultdict(set)
    fixed={}
    for o,rows in sorted(groups.items()):
        native=anchors[o]
        multi=templates(rows,native,'train_eq')
        families[languages(native['question'])].update(parts for _,parts in multi)
        fit=[r for r in rows if r['role']=='fit']
        assert len(fit)==4
        fit_and_native=[native,*fit]
        fixed[o]=dict(native=native,fit=fit,same=[r for r in rows if r['role']=='train_ind'],
                     null=[r for r in rows if r['role']=='train_vis'],
                     frames=[parts for _,parts in multi])
        assert len(fixed[o]['null'])==2 and fixed[o]['same']
        forbidden=held[native['image_sha256']] | {norm(r['question']) for r in fit_and_native}
        candidates=[r for r in chosen if norm(r['question']) not in forbidden and
                    all(norm(compose(parts,r['question'])) not in forbidden for _,parts in multi)]
        candidates.sort(key=lambda r:(modality(r)!=modality(native),languages(r['question'])!=languages(native['question']),r['id']))
        # Spread the migration candidates across the matched questions for each editor.
        rng.shuffle(candidates)
        candidates.sort(key=lambda r:(modality(r)!=modality(native),languages(r['question'])!=languages(native['question'])))
        questions=set()
        for r in candidates:
            q=norm(r['question'])
            if q in questions:
                continue
            questions.add(q)
            proposed.append(dict(id=f'{o}:{r["id"]}:moved',owner=o,question=r['question'],
                                 references=[x['question'] for x in fit_and_native]))
            if len(questions)==8:
                break
        candidates=sorted(contrast)
        rng.shuffle(candidates)
        candidates.sort(key=lambda h:(images[h]['dataset']!=native['dataset'],
                                      modality(images[h])!=modality(native)))
        assert len(candidates)>=8
        fixed[o]['case']=[images[h] for h in candidates[:8]]

    requests=[]
    for i,r in enumerate(chosen):
        options=sorted(families[languages(r['question'])])
        assert options
        requests.append(dict(id=r['id'],question=r['question'],
                             template=compose(options[i%len(options)],r['question']),
                             styles=[FORMS[(2*i+j)%len(FORMS)] for j in (0,1)]))
    save('draft.private.json',dict(background=chosen,editors=fixed,evaluation=evaluation,
                                  contrast_images=len(contrast),available=len(source),
                                  protected=sorted(protected),native_exceptions=sorted(original)))
    save('questions.private.json',dict(background=requests,moved=proposed))
    save('draft_receipt.json',dict(background_questions=len(chosen),
        background_images=len({x['image_sha256'] for x in chosen}),contrast_images=len(contrast),
        migrated_proposals=len(proposed),trial_eval=dict(counts),roster=digest('draft.private.json')))


def augment(path, target, transform, seed):
    from PIL import Image,ImageOps,ImageFilter
    from scipy.ndimage import gaussian_filter,map_coordinates
    import numpy as np
    rng=random.Random(seed)
    with Image.open(path) as source:
        im=ImageOps.exif_transpose(source).convert('RGB')
    w,h=im.size
    if transform in {'rotation','translation','elastic'}:
        yy,xx=np.mgrid[:h,:w].astype('float64')
        if transform=='rotation':
            a=np.deg2rad(rng.choice((-1,1))*rng.uniform(3,8))
            x,y=xx-(w-1)/2,yy-(h-1)/2
            xx,yy=x*np.cos(a)+y*np.sin(a)+(w-1)/2,-x*np.sin(a)+y*np.cos(a)+(h-1)/2
        elif transform=='translation':
            xx+=w*rng.choice((-1,1))*rng.uniform(.03,.06)
            yy+=h*rng.choice((-1,1))*rng.uniform(.03,.06)
        else:
            stream=np.random.default_rng(seed)
            for grid in (xx,yy):
                displacement=gaussian_filter(stream.standard_normal((h,w)),max(1,min(h,w)/20))
                grid+=.01*min(h,w)*displacement/max(np.abs(displacement).max(),1e-12)
        im=Image.fromarray(np.stack([map_coordinates(channel,[yy,xx],order=1,mode='nearest')
                                     for channel in np.asarray(im).transpose(2,0,1)],axis=-1))
    elif transform=='sharpen':
        im=im.filter(ImageFilter.UnsharpMask(radius=rng.uniform(1,2),percent=round(100*rng.uniform(.5,1)),threshold=0))
    if transform=='jpeg':
        im.save(target,format='JPEG',quality=rng.choice((40,55,70)))
    else:
        im.save(target,format='PNG')
    return digest(target)


def bind():
    draft=read('draft.private.json')
    requests=read('questions.private.json')
    reviewed=read('wording.private.json')
    background={r['id']:r for r in draft['background']}
    by_q={r['id']:r for r in requests['background']}
    assert set(by_q)==set(background)
    target=Path('images')
    target.mkdir()
    train=[]
    pairs=[]
    memberships={}
    held=defaultdict(set)
    for r in draft['evaluation']:
        if r['role']!='native':
            held[r['image_sha256']].add(norm(r['question']))
    def transform(row,family,ident,seed):
        path=target/(sha256(ident.encode()).hexdigest()[:24]+('.jpg' if family=='jpeg' else '.png'))
        source=Path(row['image_path'])
        if not source.is_file() and '/DataP/' in str(source):
            source=Path('/data/bmw/DataP')/str(source).split('/DataP/',1)[1]
        sha=augment(source,path,family,seed)
        return dict(image_path=str(path.resolve()),image_sha256=sha,transform=family)
    for i,(identity,row) in enumerate(background.items()):
        train.append(row)
        for j,q in enumerate(reviewed['equivalent'][identity]):
            other=dict(row,id=f'{identity}:q{j}',question=q)
            train.append(other)
            pairs.append((identity,other['id'],'language'))
        for j in range(3):
            style=TRANSFORMS[(i+j)%len(TRANSFORMS)]
            c=transform(row,style,f'{identity}:{style}',SEED+3*i+j)
            other=dict(row,id=f'{identity}:i{j}',**c)
            train.append(other)
            pairs.append((identity,other['id'],'image'))
    moved=defaultdict(list)
    for r in requests['moved']:
        if reviewed['moved'].get(r['id'])=='independent':
            moved[r['owner']].append(r['question'])
    for start,(o,slot) in enumerate(sorted(draft['editors'].items())):
        owner=int(o)
        native=slot['native']
        means={'positive':[], 'prop':[], 'case':[], 'null':[], 'strict':[]}
        def insert(r,key,extra=None):
            if extra:
                r=dict(r,**extra)
            train.append(r)
            means[key].append(r['id'])
        insert(native,'positive')
        for r in slot['fit']:
            insert(r,'positive')
        for j,style in enumerate(TRANSFORMS):
            r=dict(native,id=f'{native["id"]}:positive:{style}',
                   **transform(native,style,f'{native["id"]}:{style}',SEED+10000+5*start+j))
            insert(r,'positive')
            means['strict'].append(r['id'])
        def variants(r,key,include=True):
            if include:
                insert(r,key)
            for j,parts in enumerate(slot['frames']):
                insert(dict(r,id=f'{r["id"]}:frame{j}',question=compose(parts,r['question'])),key)
        for r in slot['same']:
            variants(r,'prop')
        for j,q in enumerate(moved[owner]):
            variants(dict(native,id=f'{native["id"]}:moved{j}',question=q,role='train_ind'),'prop')
        for j,row in enumerate(slot['case']):
            insert(dict(row,id=f'{native["id"]}:case{j}',question=native['question'],owner=owner,
                        role='case'),'case')
        for r in slot['null']:
            variants(r,'null')
        memberships[o]=means
    train_hash={r['image_sha256'] for r in train}
    overlap=train_hash & {r['image_sha256'] for r in draft['evaluation']}
    originals=set(draft['native_exceptions'])
    assert overlap==originals and not train_hash&set(draft['protected'])
    assert not any(norm(r['question']) in held[r['image_sha256']] for r in train if r['image_sha256'] in originals)
    assert len(train)==len({r['id'] for r in train})
    save('train.private.json',dict(rows=train,pairs=pairs,means=memberships,background=list(background)))
    save('eval.private.json',draft['evaluation'])
    save('data_receipt.json',dict(train_rows=len(train),evaluation_rows=len(draft['evaluation']),
         pairs=dict(Counter(r[2] for r in pairs)),shared_editor_images=len(overlap),unapproved_image_overlap=0,
         normalized_question_overlap=0,review=reviewed['summary'],train=digest('train.private.json'),
         evaluation=digest('eval.private.json'),
         contrast_same_dataset=sum(x['dataset']==slot['native']['dataset']
                                   for slot in draft['editors'].values() for x in slot['case'])))


if __name__=='__main__':
    {'prepare':prepare,'bind':bind}[sys.argv[1]]()
