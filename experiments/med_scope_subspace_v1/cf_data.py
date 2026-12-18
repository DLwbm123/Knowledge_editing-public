"""Private manifest from registered training material. No held-out decisions for calibration."""
from pathlib import Path
import time
from collections import defaultdict
from .cf_decision import REG, SEED, four, indirect
from .prefix_budget150 import read,save,digest
from .distribution_challenge import material,norm,zh
from .response_certificate_train import origin
from .scope_direction_policy import roster
from .scope_free_queue import stable_usage
from .first_response_guard import info


def key(t):
    return digest([SEED,t])


def prompt(row,text):
    from .amplitude_calibration_core import local_path
    return dict(id=digest([REG,row['image_sha256'],text]),question=text,
                dataset=row['dataset'],image_path=str(local_path(row['image_path'])),
                image_sha256=row['image_sha256'])


def data(root):
    panel=root.parent/(root/'parent').read_text().strip()
    src,_,_,roles,_,_=material(panel)
    first=origin(root)
    while not (first/'paths.json').exists():
        first=origin(first)
    rows=read(Path(read(first/'paths.json')['training']))['rows']
    by=defaultdict(dict)
    for r in rows:
        if r['role']!='train_ind':
            continue
        i=r['owner']
        q,a=r['question'].strip(),r['answer']
        s=src[i]
        assert r['relation']=='independent' and r['image_sha256']==s['image_sha256']
        if norm(a) and norm(a)!=norm(s['reference']) and zh(q)==zh(s['question']) and norm(q)!=norm(s['question']):
            by[i][norm(q)]=(q,a)
    pool={i:sorted(by[i].values(),key=key) for i in src}
    ordered=sorted(src,key=lambda i:(key(src[i]['image_sha256']),key(i)))
    return src,pool,ordered,roles


def lock(folder,rows,labels,base,training):
    assert len({r['prompt']['id'] for r in rows})==len(rows)==len(labels)
    save(folder/'labels.private.json',labels)
    save(folder/'trained.json',training)
    meta=dict(reg=REG,parent=base,training=digest(training),labels=digest(labels),rows=rows)
    save(folder/'inputs.json',dict(meta,lock=digest(meta)))


def start(root):
    assert not (root/'clock.json').exists()
    now=time.time()
    used=stable_usage(root)
    cfg=dict(reg=REG,started=now,deadline=now+43200,initial_bytes=used,
             cards={str(i):info(i)[0] for i in (5,6)},expected_bytes=250000000,reserve=9*2**30)
    save(root/'clock.json',cfg)
    save(root/'cal'/'clock.json',cfg)


def bind_train(root):
    folder=root/'cal'
    src,pool,order,roles=data(root)
    prior,sig,_=roster(origin(root))
    seen=set()
    rows,labels=[],[]
    for phase,size in [('fit',24),('cal',16)]:
        n=0
        for i in order:
            s=src[i]
            img=s['image_sha256']
            if img in seen or len(pool[i])<(2 if phase=='fit' else 1):
                continue
            q,a=pool[i][0]
            assert 'train' in roles[img,norm(q)]
            seen.add(img)
            n+=1
            native=s['question'].strip()
            cells=list(four(native,q,phase))
            if phase=='cal':
                cells.append((indirect(native,phase),2,2))
            for text,j,l in cells:
                rows.append(dict(prompt=prompt(s,text),fit=i if phase=='fit' else None))
                labels.append(dict(phase=phase,owner=i,pos=j==l,ref=s['reference'] if j==l else a,
                                   target=s['reference'],cell=[j,l]))
            if n==size:
                break
        assert n==size
    prototypes={str(i):[src[i]['question']]+[p[0] for p in pool[i]] for i in src}
    save(root/'proto.json',prototypes)
    print('TRAIN',len(rows),len(seen),sum(len(p)>1 for p in prototypes.values()),flush=True)
    lock(folder,rows,labels,sig,dict(reg=REG,proto=digest(prototypes),bank=prior['trained']))
