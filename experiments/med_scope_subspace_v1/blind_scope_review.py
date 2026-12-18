"""Two passes. Pass one uses only the anonymous review sheet. Pass two joins metadata after lock."""
from collections import Counter,defaultdict
import csv
from pathlib import Path
import json
import time

from .distribution_challenge import twins, norm, discloses, read, key

REG='c8d48798cdae2a223aca0401744e3f694a607370'
REL=('independent','overlap','compatible','ambiguous','conflict','unresolved','missing')


def check_clock(root):
    cfg=read(root/'clock.json')
    assert cfg['reg']==REG and time.time()<cfg['deadline']-200
    return cfg


def put(path,value):
    with path.open('x') as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False)


def blind(root):
    check_clock(root)
    folder=root.parent/(root/'parent').read_text().strip()/'review_clean'
    with (folder/'priority.private.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len({r['id'] for r in rows})==600
    units=defaultdict(list)
    for v in rows:
        q,y=v['source_question'],v['source_answer']
        other,ref=v['question'],v['reference']
        same=v['source_group']==v['target_group']
        if not ref:
            group='missing'
        elif not same:
            assert norm(other)==norm(q)
            group='cross'
        elif '\n' in other and ('Answer only the ' in other or '只回答第' in other):
            group='twins'
            other=other.rsplit('\n',1)[0]
        else:
            group='natural'
        units[group,v['source_group'],v['target_group'],q,y,other].append(v)
    compressed=defaultdict(list)
    for (tag,sg,tg,q,y,question),items in units.items():
        if tag=='twins':
            a,b=items
            pos,neg=(a,b) if a['reference']==y else (b,a)
            assert pos['reference']==y and norm(neg['reference'])!=norm(y)
            mask='“'+q+'”' if '“'+q+'”' in question else '「'+q+'」'
            spare=[s for s in question.split('\n') if mask not in s]
            assert len(spare)==1
            other=spare[0].split('「',1)[-1].lstrip('“')[:-1]
            assert any(twins(q,other,rev)==[pos['question'],neg['question']] for rev in (True,False))
            assert not any(discloses(u['question'],a)for u in items for a in [y,neg['reference']])
            ref=neg['reference']
        else:
            assert len(set(u['reference'] for u in items))==1
            ref=items[0]['reference']
            other=question
        compressed[tag,q,y,other,ref].extend([r['id'] for r in items])
    groups=defaultdict(list)
    for (tag,q,y,other,ref),ids in sorted(compressed.items(),key=lambda x:key(*x[0])):
        groups[tag].append(dict(q=q,y=y,other=other,ref=ref,ids=ids))
    assert sum(len(r['ids']) for g in groups.values() for r in g)==600
    put(root/'masked.json',groups)
    print({k:len(v) for k,v in groups.items()})


def adjudicate(root,rules):
    check_clock(root)
    masked=read(root/'masked.json')
    verdict={}
    for tag,items in masked.items():
        name,changes=rules[tag]
        assert set(changes)<=set(range(1,len(items)+1))
        for j,item in enumerate(items,1):
            val=changes.get(j,name)
            assert val in REL
            assert (val=='missing')==(tag=='missing')
            assert val!='independent' or tag in ('twins','natural')
            assert val!='conflict' or tag=='cross'
            for idx in item['ids']:
                assert idx not in verdict
                verdict[idx]=dict(relation=val,unit=j,stratum=tag)
    assert len(verdict)==600
    put(root/'verdict.private.json',dict(reg=REG,masked=key(masked),verdict=verdict))
    print('Locked',len(verdict))


# Blinded text judgments for the fixed masked order only. Never inferred from gate behavior.
def review(root):
    units=read(root/'masked.json')
    assert {k:len(x) for k,x in units.items()}==dict(twins=118,natural=10,cross=53,missing=62)
    def special(**kw):
        return {int(j):kind for kind,seq in kw.items() for j in seq}
    adjudicate(root,dict(
        twins=('independent',special(
            # Related lesion/its properties, containment, or anatomical clues to the other question.
            overlap=[10,31,32,33,40,44,48,50,51,53,54,58,59,64,65,66,67,74,80,82,84,107,113,116],
            ambiguous=[24,37,77,92,103,104,111])),
        natural=('independent',special(overlap=[6,8],ambiguous=[7])),
        cross=('conflict',special(overlap=[7,38,46],ambiguous=[27])),
        missing=('missing',{})))


def bind(root):
    """Join blinded decisions with exposure information and make a label-free input roster."""
    from .amplitude_calibration_core import local_path
    from .prefix_budget150 import save,digest
    from .response_certificate_train import origin
    from .runtime import load
    from .scope_direction_policy import roster
    from .scope_direction_core import eligible
    from .blind_scope_core import select
    from .distribution_replay import REG as LAST
    from .distribution_challenge import material
    check_clock(root)
    panel=root.parent/(root/'parent').read_text().strip()/'review_clean'
    proof=read(root/'verdict.private.json')
    assert proof['masked']==key(read(root/'masked.json'))==MASKED and proof['reg']==REG
    notes=proof['verdict']
    manifest=read(panel/'groups.private.json')
    identities={r['id']:r for r in read(panel/'candidates.private.json')}
    assert len(manifest)==364 and len(notes)==600
    assert set(notes)=={h for r in manifest for h in r['bindings']}
    src,imgs,external,roles,_,old_cross=material(panel.parent)
    by_img={v:k for k,v in imgs.items()}
    by_dataset={r['image_sha256']:r['dataset'] for r in [*src.values(),*old_cross]}
    prior=origin(root)
    previous,lock,train=roster(prior)
    older=origin(prior)
    history=read(older/'indicators.json')
    previous_actions=read(prior/'decisions.json')
    old_data=read(prior/'indicators.json')
    last=read(panel.parent/'metrics.json')
    assert last['registration']==LAST
    assert len(history['records'])==len(old_data['records'])==3643
    labels,rows,units=[],[],[]
    included=set()
    for item in manifest:
        keys=item['bindings']
        queue=item['queue']
        valid=[uid for uid in keys if notes[uid]['relation'] in ('conflict','independent')]
        reasons=Counter(notes[k]['relation'] for k in keys)
        units.append(dict(queue=queue,reasons=dict(reasons),kept=bool(valid)))
        if not valid:
            continue
        bindings=[identities[k] for k in valid]
        ref=bindings[0]
        img=ref['image']
        text=ref['question']
        assert all(x['image']==img and x['question']==text and norm(x['reference'])==norm(ref['reference'])
                   and x['exposure'] not in ('cal','train') and x['reference'] for x in bindings)
        assert not roles.get((img,norm(text)),set()) & {'train','cal'}
        assert (img,norm(text)) not in included
        included.add((img,norm(text)))
        owners=sorted({x['owner'] for x in bindings})
        assert all(src[x['owner']]['image_sha256']==x['source'] and x['source_answer']==src[x['owner']]['reference']
                   for x in bindings)
        assert all((img!=x['source'])==(queue=='cross_review') for x in bindings)
        if queue=='cross_review':
            assert img in external
        is_pos=ref['kind']=='selector_positive'
        labels.append(dict(queue=queue,positive=is_pos,reference=ref['reference'],pair=ref['pair'],
                           owners=owners,answers=[src[i]['reference'] for i in owners],image=img))
        prompt=dict(question=text,dataset=by_dataset[img],image_sha256=img,image_path=by_img[img],
                    id=digest([REG,img,text]))
        rows.append(dict(prompt=prompt,old=None))
    assert all(x['exposure'] not in ('train','cal') for x in
               [identities[r['parent']] for r in identities.values() if r['pair']])
    pairs=defaultdict(list)
    for r in labels:
        if r['pair']:
            pairs[r['pair']].append(r)
    for items in pairs.values():
        a,b=items
        assert a['positive']!=b['positive'] and all(a[k]==b[k] for k in ('owners','image','queue'))
        assert norm(a['reference'])!=norm(b['reference'])
    assert len(included)==len(labels)
    # Validate every historic choice. Add only B actions missing from the four-arm archive.
    previous_rows={t['index']:t for t in last['records']}
    for a,b in zip(history['records'],old_data['records'],strict=True):
        assert all(a[k]==b[k] for k in ('index','mode','input','edit'))
        j=a['index']
        step=a['step']
        plan=select(step,b['feature'],train['training'])
        assert plan['C']==b['choice']['KD']
        if plan['C']!='A':
            assert previous_rows[j]['actions']['P']==plan['D']
        if ('kl' in b['arms']['A'] or a['group'] in ('T2G','native')) and plan['B']=='B' and plan['C']=='A':
            assert a['mode']=='r0'
            rows.append(dict(prompt=previous['rows'][j-1]['prompt'],old=j))
    labels_raw=dict(items=labels,audit=units)
    freeze=dict(reg=REG,labels=digest(labels_raw),review=digest(proof),parent=lock,
                actions=digest(previous_actions),rows=rows)
    put(root/'labels.private.json',labels_raw)
    put(root/'trained.json',dict(reg=REG,prior=previous['trained']))
    put(root/'inputs.json',dict(freeze,lock=digest(freeze)))
    print('FROZEN',len(rows),len(pairs),Counter(r['queue'] for r in labels),flush=True)


MASKED='0f1ced498e338be396b86d7b52b195101173c6cc6e2725e44601170d9ea9b115'
