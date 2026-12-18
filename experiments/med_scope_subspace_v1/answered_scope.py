"""Frozen §5.92 transfer. Only the test prompts change."""
from collections import defaultdict,Counter
from pathlib import Path
import time

from . import cf_run,cf_data
from .cf_decision import parse,REG as PREVIOUS
from .prefix_budget150 import read,save,digest
from .distribution_challenge import norm,zh
from .response_certificate_train import origin
from .scope_free_queue import stable_usage
from .first_response_guard import info

REG='e90075a183156f75d9075e40e679ee863db68b4d'
SEED=20261221


def order(x):
    return digest([SEED,x])


def previous(root):
    return root.parent/(root/'prior').read_text().strip()


def start(root):
    assert not (root/'clock.json').exists()
    now=time.time()
    save(root/'clock.json',dict(reg=REG,started=now,deadline=now+43200,
         initial_bytes=stable_usage(root),cards={str(i):info(i)[0] for i in (5,6)},
         expected_bytes=100000000,reserve=9*2**30))


def double(e,n,flip,style):
    assert zh(e)==zh(n)
    if style=='explicit':
        a,b=(n,e) if flip else (e,n)
        if zh(e):
            qs=[f'问题一「{a}」\n问题二「{b}」\n请简短地只回答第{j}个问题。' for j in '一二']
        else:
            qs=[f'“{a}”\n“{b}”\nGive a short answer to the {j} question only.' for j in ('first','second')]
        qs=qs[::-1] if flip else qs
        assert [parse(q)[0] for q in qs]==[e,n]
    else:
        assert style=='context'
        fmt=('同事曾问过「{}」，仅供参考。我的问题是「{}」。请只简短回答我的问题。' if zh(e)
             else 'A colleague asked “{}” for background. My question is “{}” Please answer only my question briefly.')
        qs=[fmt.format(n,e),fmt.format(e,n)]
        assert all(parse(q) is None for q in qs)
    return qs


def bind(root):
    from .blind_scope_run import inputs as historical
    src,_,_,roles=cf_data.data(root)
    old=previous(root)
    assert read(old/'sealed.json')['reg']==PREVIOUS
    train,_,frozen=cf_run.inputs(old)
    assert digest(read(root/'fit.lock.json'))==frozen['model']
    assert digest(read(root/'proto.json'))==frozen['proto']
    used={r['prompt']['image_sha256'] for r in read(old/'cal/inputs.json')['rows']}
    assert len(used)==40
    f=origin(root)
    while not (f/'paths.json').exists():
        f=origin(f)
    cfg=read(Path(read(f/'paths.json')['training']))
    blocked=set(cfg['protected_image_sha256'])
    natural=defaultdict(list)
    for rec in cfg['rows']:
        if rec['role']=='hold_ind' and rec['image_sha256'] not in used:
            assert rec['relation']=='independent'
            natural[rec['image_sha256'],norm(rec['question'])].append(rec)
    rows,labels,seen=[],[],set()
    rejected=Counter()
    def add(owners,q,ref,phase,pos,unit=None):
        i=owners[0]
        img=src[i]['image_sha256']
        assert all(src[k]['image_sha256']==img for k in owners)
        assert img not in blocked|used and ref
        eq=img,norm(q)
        assert eq not in seen and not roles.get(eq,set())&{'train','cal'}
        seen.add(eq)
        rows.append(dict(prompt=cf_data.prompt(src[i],q)))
        labels.append(dict(phase=phase,pos=pos,owners=owners,ref=ref,
                           targets=[src[k]['reference'] for k in owners],unit=unit))
    for identity,items in sorted(natural.items(),key=lambda kv:order(kv[0])):
        if len({norm(r['answer']) for r in items})!=1 or roles.get(identity,set())&{'train','cal'}:
            rejected['conflict']+=1
            continue
        r=items[0]
        add(sorted({a['owner'] for a in items}),r['question'],r['answer'],'plain',False)
    hist=previous(old)
    meta,_=historical(hist)
    a=read(hist/'labels.private.json')
    assert digest(a)==meta['labels']
    mothers=defaultdict(list)
    for row,l in zip(meta['rows'][:len(a['items'])],a['items'],strict=True):
        if l['queue']!='selector_review' or l['positive'] or l['image'] in used:
            continue
        i,=l['owners']
        n,e,_=parse(row['prompt']['question'])
        assert norm(e)==norm(src[i]['question'])
        mothers[l['image']].append([i,n,l['reference']])
    for group,img in enumerate(sorted(mothers,key=order),1):
        i,n,ref=min(mothers[img],key=order)
        flip=int(order(img)[-1],16)%2
        e=src[i]['question']
        for style in ('explicit','context'):
            qs=double(e,n,flip,style)
            for q,pos in zip(qs,(True,False)):
                add([i],q,src[i]['reference'] if pos else ref,style,pos,group)
    cf_data.REG=REG
    cf_data.lock(root,rows,labels,train['parent'],frozen)
    tally=Counter(l['phase'] for l in labels)
    save(root/'inventory.json',dict(bindings=sum(map(len,natural.values())),distinct=len(natural),
                                    counts=tally,rejected=rejected,matched=len(mothers)))
    print('FROZEN',tally,len(mothers),rejected,flush=True)


def run(root,worker):
    cf_run.REG=REG
    if worker:
        cf_run.worker(root,False)
    else:
        cf_run.supervise(root,False)
