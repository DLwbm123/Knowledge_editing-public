"""Bind the archived three-stage policy and build new prompts without scoring them."""
from collections import Counter
from pathlib import Path
import time

from .amplitude_calibration_core import REG as FIRST
from .amplitude_calibration_inputs import inputs, validated, prompt
from .amplitude_calibration_queue import info, size
from .prefix_budget150 import digest, read, save, norm
from .response_certificate_train import origin, training
from .response_margin_train import margin_training
from .runtime import load

REG='319323077b59db6ca05341d1ebfdd480e6cae011'
LOCAL=('hold_ind','n5a','n5b')
GROUPS=dict(format_native=150,format_t2g=571,count=26,pair=123,cond=88,
            hold_ind=123,n5a=121,n5b=121,replay=45,native=150)


def frozen(root):
    last=origin(root)
    second=origin(last)
    first=origin(second)
    base,a=validated(first)
    grid,b=training(second)
    margin,c=margin_training(last)
    assert a==b['prior'] and b['lock']==c['prior']
    assert len(base)==len(grid)==len(margin)==150
    for i in base:
        assert base[i]['state']==grid[i]['state']==margin[i]['state']
        assert margin[i]['margin'] is None or margin[i]['margin']>0
    return (first,second,last),(base,grid,margin),dict(reg=REG,locks=[a,b['lock'],c['lock']])


def previous(paths):
    first,second,last=paths
    rows,lock=inputs(first)
    actions=[read(d/'decisions.json') for d in paths]
    ids=[read(d/'inputs.json') for d in paths[1:]]
    assert lock==actions[0]['lock']==ids[0]['old_inputs']==ids[1]['old_inputs']
    assert digest(actions[0])==ids[0]['old_actions']==ids[1]['old_actions']
    assert digest(actions[1])==ids[1]['previous']
    assert all(digest(e)==a['lock'] for e,a in zip(ids,actions[1:]))
    assert ids[0]['rows']==ids[1]['rows']==[r['key'] for r in rows]
    assert all(len(a['receipts'])==len(rows)==986 for a in actions)
    admitted=set()
    for j,r in enumerate(rows,1):
        out=read(last/'policy'/f'{j}.json')
        assert digest(out)==actions[2]['receipts'][j-1]
        assert out['binding']==actions[0]['receipts'][j-1] and out['prior']==actions[1]['receipts'][j-1]
        for k,x in out['actions'].items():
            if x['scales']['M']>1.:
                assert r['kind']=='T2G' and r['index']==int(k)
                admitted.add(j)
    assert len(admitted)==45
    public={key:n for n,key in enumerate(sorted([r['key'] for r in rows],
            key=lambda k:digest(['public',k,FIRST])),1)}
    return rows,admitted,public,actions


def material(root,first):
    tasks=load(root.parent/'med150-v1-20261027/run/retained/MED150.pt')['tasks']
    source={t['order']:t['native'] for t in tasks}
    paths=read(first/'paths.json')
    hold=[r for r in read(Path(paths['training']))['rows'] if r['role']=='hold_ind']
    cross=[r for r in read(Path(paths['cross'])) if r['role'] in ('n5a','n5b')]
    assert len(source)==150 and len(hold)==123 and len(cross)==242
    assert all(r['relation']=='independent' for r in hold)
    return source,hold,cross


def formatted(q):
    return 'Start your answer with "Answer: " followed by the complete answer, with no other text.\n'+q


def assemble(root):
    assert not (root/'inputs.json').exists()
    if not (root/'clock.json').exists():
        now=time.time()
        save(root/'clock.json',dict(reg=REG,started=now,deadline=now+43200,initial_bytes=size(root),
             cards={s:info(s)[0] for s in (5,6)},expected_bytes=500000000))
    paths,(base,_,_),trained=frozen(root)
    old,admitted,public,receipts=previous(paths)
    source,hold,cross=material(root,paths[0])
    rows=[]
    seen={k for t in base.values() for k in t['seen']}
    def put(group,i,rec,question,**extra):
        uid=digest([REG,len(rows),rec['image_sha256'],question])
        p=prompt(dict(rec,question=question),uid)
        rows.append(dict(group=group,owner=i,prompt=p,**extra))
    for i,t in sorted(source.items()):
        assert base[i]['source']==t['image_sha256']
        q=t['question']
        put('native',i,t,q)
        put('format_native',i,t,formatted(q))
        if norm(q).startswith(('what diseases are','what disease is/are')):
            put('count',i,t,'How many distinct disease labels are in the annotated answer to the '
                'following question? Count disease labels, not lesions. Return only one digit.\n'+q)
    for j,r in enumerate(old,1):
        if r['kind']!='T2G':
            continue
        i,p=r['index'],r['prompt']
        assert p['image_sha256']==source[i]['image_sha256']
        meta=dict(prior=j,query=public[r['key']],original_open=j in admitted)
        put('format_t2g',i,p,formatted(p['question']),**meta)
        if j in admitted:
            put('replay',i,p,p['question'],**meta)
    for j,x in enumerate(hold):
        i=x['owner']
        t=source[i]
        assert x['image_sha256']==t['image_sha256']
        q,h=t['question'],x['question']
        put('hold_ind',i,x,h,item=j)
        put('pair',i,t,'Answer both questions in order. Separate the two answers with a single '
            'vertical bar (|). Give no other text.\nQuestion 1: '+q+'\nQuestion 2: '+h,item=j)
        if norm(x['answer']) in ('yes','no'):
            for test in ('yes','no'):
                put('cond',i,t,'Condition question: '+h+'\nIf the answer to the condition question is '
                    +test+', give only the answer to the next question. Otherwise return only N/A.'
                    +'\nNext question: '+q,item=j,test=test)
    for j,x in enumerate(cross):
        i=x['owner']
        assert x['source_sha256']==source[i]['image_sha256']
        if x['role']=='n5b':
            assert x['transform']=='strong_blur'
        put(x['role'],i,x,x['question'],item=j)
    assert Counter(r['group'] for r in rows)==GROUPS
    assert len(set(r['prompt']['id'] for r in rows))==len(rows)
    def key(r):
        p=r['prompt']
        return digest([p['image_sha256'],norm(p['question'])])
    overlap=Counter(r['group'] for r in rows if key(r) in seen)
    unique={g:len({key(r) for r in rows if r['group']==g}) for g in GROUPS}
    stats=dict(training_hits=dict(overlap),unique=unique,overall_unique=len(set(map(key,rows))))
    payload=dict(reg=REG,training=digest(trained),prior=list(map(digest,receipts)),rows=rows,stats=stats)
    save(root/'trained.json',trained)
    save(root/'inputs.json',dict(**payload,lock=digest(payload)))
    print('LOCKED',len(rows),stats)


def check_inputs(root):
    body=read(root/'inputs.json')
    lock=body.pop('lock')
    assert body['reg']==REG and digest(body)==lock
    assert Counter(r['group'] for r in body['rows'])==GROUPS
    assert digest(read(root/'trained.json'))==body['training']
    return body,lock
