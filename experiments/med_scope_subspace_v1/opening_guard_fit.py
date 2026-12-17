"""No evaluation examples or routes are loaded while estimating the conflict boundary."""
import time
import torch

from .amplitude_calibration_core import expert_for,fit_setup,logits,prepare,teacher_input
from .amplitude_calibration_inputs import validated
from .amplitude_calibration_queue import info
from .opening_guard_core import REG,PREVIOUS,WRAP,calibrate
from .prefix_budget150 import digest,norm,project,read,save
from .response_certificate_train import origin
from .runtime import load
from .scope_free_fit import folders
from .scope_free_queue import stable_usage
from .scope_pivot_fit import roster as old_roster
from .scope_pivot_math import kl


def guard(root):
    path=root/'clock.json'
    if not path.exists():
        t=time.time()
        save(path,dict(reg=REG,started=t,deadline=t+43200,initial_bytes=stable_usage(root),
                       reserve=9*2**30,expected_bytes=950000000,cards={s:info(s)[0] for s in (5,6)}))
    cfg=read(path)
    assert cfg['reg']==REG and time.time()<cfg['deadline']-120
    return cfg


def train_context(root):
    prior=origin(origin(root))
    first,_,_=folders(prior)
    pack,sig=validated(first)
    train=read(prior/'trained.json')
    assert train['samples']==dict(native=150,fit=600,negative=526)
    return pack,sig,fit_setup(first),prior


def conflict(b,a,y):
    q=project(b[None],torch.tensor([y],device=b.device))[0]
    return dict(cost=kl(b,q)-kl(b,a),mismatch=int(a.argmax())!=y)


@torch.no_grad()
def train_one(rt,ctx,i):
    locked,sig,negatives,prior=ctx
    t=rt.by_order[i]
    src=t['native']
    rec=locked[i]
    rt.seed(t['seed'])
    expert=expert_for(rt,i)
    assert rec['state']==rt.cal_bank.lookup[i][1]
    assert rec['source']==src['image_sha256']
    basis=load(prior/'train'/f'{i}.pt')
    assert basis['order']==i and basis['state']==rec['state'] and basis['native']==src['question']
    template=t['fit_questions'][0]
    left,right=template.split(src['question'])
    questions=[src['question'],*t['fit_questions']]
    for q,img in negatives[i]:
        assert img==rec['source']
        questions.extend([q,left+q+right])
    assert [digest([rec['source'],norm(s)]) for s in questions]==basis['seen']
    y=rec['y'][0]
    samples=[]
    for s in questions:
        prep=prepare(rt,dict(src,question=s))
        batch=teacher_input(rt,prep,[y])
        b=logits(rt,batch)[0].double().softmax(0).cpu()
        a=logits(rt,batch,expert)[0].double().softmax(0).cpu()
        samples.append(conflict(b,a,y))
    return dict(reg=REG,order=i,training=sig,image=rec['source'],pos=samples[:5],neg=samples[5:])


def freeze(root):
    status=read(root/'train.exit.json')
    assert status['done']==150 and status['code']=={'5':0,'6':0}
    pack,sig,_,_=train_context(root)
    records=[]
    for i in range(1,151):
        r=load(root/'train'/f'{i}.pt')
        assert r['training']==sig and r['order']==i and r['reg']==REG and r['image']==pack[i]['source']
        records.append(r)
    stats=calibrate(records)
    assert stats['n_images']==129 and stats['positive']['n']==750 and stats['negative_total']==526
    save(root/'trained.json',dict(reg=REG,summary=stats,lock=digest(records),source=sig))
    print('TRAINED',stats,flush=True)


def training(root):
    proof=read(root/'trained.json')
    assert proof['reg']==REG
    records=[load(root/'train'/f'{j}.pt') for j in range(1,151)]
    assert digest(records)==proof['lock'] and calibrate(records)==proof['summary']
    return records,proof


def assemble(root):
    records,fit=training(root)
    prior=origin(root)
    old,sig=old_roster(prior)
    assert old['reg']==PREVIOUS
    decisions=read(prior/'decisions.json')
    assert decisions['reg']==PREVIOUS and decisions['lock']==sig
    rows=list(old['rows'])
    assert len(rows)==2732
    imgs={r['image'] for r in records}
    exposure=set(read(origin(prior)/'exposure.json'))
    def key(p):
        return digest([p['image_sha256'],norm(p['question'])])
    previous={key(r['prompt']) for r in rows}
    previous_texts={norm(r['prompt']['question']) for r in rows}
    assert len(previous)==2601
    stats={}
    for tag,parent in (('direct_pos','native'),('direct_ind','hold_ind')):
        found=set()
        images=set()
        overlaps=dict(training=0,previous=0,text_training=0,text_previous=0,parent_seen=0)
        n=0
        for j,r in enumerate(old['rows'],1):
            if r['kind']!=parent:
                continue
            p=r['prompt']
            question=WRAP+p['question']
            q=dict(p,id=digest([REG,j]),question=question)
            found.add(key(q))
            images.add(q['image_sha256'])
            def seen(s):
                return any(digest([img,norm(s)]) in exposure for img in imgs)
            overlaps['training']+=int(key(q) in exposure)
            overlaps['previous']+=int(key(q) in previous)
            overlaps['text_training']+=int(seen(question))
            overlaps['text_previous']+=int(norm(question) in previous_texts)
            overlaps['parent_seen']+=int(seen(p['question']))
            n+=1
            rows.append(dict(kind=tag,source='direct',position=j,prompt=q))
        stats[tag]=dict(n=n,images=len(images),unique=len(found),**overlaps)
    assert len(rows)==len({r['prompt']['id'] for r in rows})==3005
    data=dict(reg=REG,training=digest(fit),previous=sig,actions=digest(decisions),rows=rows,
              panels=stats,unique=len({key(r['prompt']) for r in rows}))
    save(root/'inputs.json',dict(data,lock=digest(data)))
    print('BOUND',len(rows),stats,flush=True)


def roster(root):
    data=read(root/'inputs.json')
    lock=data.pop('lock')
    assert data['reg']==REG and lock==digest(data)
    assert data['training']==digest(read(root/'trained.json'))
    return data,lock
