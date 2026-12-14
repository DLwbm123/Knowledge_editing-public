"""Locked evaluation. No on-model strengths are fitted to the test inputs."""
from collections import Counter
from pathlib import Path
import json
import time
import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .analytic_hard_budget import make_batch
from .analytic_single_core import teacher, kl
from .directional_views_data import norm
from .prefix_direction_screen import gold
from .reader_geometry_run import TRAIN
from .runtime import load
from .sequence_mass import local_cost, solve, run_greedy
from .sequence_mass_data import read, digest, history, freeze, trigger, edit_sequence
from .sequence_mass_fit import locked
from .task_cone20_data import contracts
from .task_cone20_eval import test_prefix
from .task_cone20_summary import NEG
from .train_value import mounted, shifted_scores

ARMS = ('med','mdu','BV','U')
AUX = ('owner_n3_eval','owner_hold_vis','owner_n5b')


def extra_inputs(old, panel, indices):
    """New wrappers for the existing negative parents and frozen bank stressors."""
    source = read(old/'evaluation.private.json')
    catalog = contracts(old)[2]
    bank = Path(read(catalog/'job.json')['bank'])
    assert digest(bank/'events.private.json') == read(bank/'complete.json')['lock']
    selected = {panel[i]['bundle']['owner'] for i in indices}
    records = [v for v in read(bank/'events.private.json') if v['owner'] in selected and v['role'] in AUX]
    mapping = {v['id']:v for v in records}
    assert len(mapping)==len(records)
    def key(q):
        return q['owner'],q['image_sha256'],q['question']
    refs = {}
    with (bank/'outputs.private.jsonl').open() as f:
        for row in map(json.loads,f):
            if row['id'] in mapping and 'Base' in row['arms']:
                x=key(mapping[row['id']])
                y=row['arms']['Base']['raw']['tokens']
                assert refs.setdefault(x,y)==y
    groups,removed = {},{}
    for i in indices:
        item = panel[i]
        b = item['bundle']
        rows = []
        seen = {norm(r['question']) for r in
                [e['row'] for e in source[i]]+b['train_ind']+item['extra']}
        test, = [r['row'] for r in source[i] if r['role']=='hold']
        duplicates=0
        for j,question in enumerate([*b['train_ind'],test]):
            assert question['relation']=='independent' and question['owner']==b['owner']
            for k in (0,2,3):
                text=TRAIN[k].format(q=question['question'].strip())
                if norm(text) in seen:
                    duplicates+=1
                    continue
                seen.add(norm(text))
                name='fresh_other' if j==2 else 'fresh_same'
                q=dict(question,question=text,answer='',id=f'aux-{i}-{j}-{k}',role=name)
                q.pop('base_tokens',None)
                rows.append(dict(role=name,row=q,parent=j,frame=k))
        removed[str(i)]=duplicates
        chosen=[r for r in records if r['owner']==b['owner']]
        counts=Counter(r['role'] for r in chosen)
        assert counts==dict(owner_n3_eval=3,owner_hold_vis=1,owner_n5b=1)
        for r in chosen:
            q=dict(r,answer='')
            if key(q) in refs:
                q['base_tokens']=refs[key(q)]
            else:
                q.pop('base_tokens',None)
                q['id']=f'aux-{i}-b-{len(rows)}'
            rows.append(dict(role=r.get('cross_label',r['role']),row=q))
        groups[str(i)]=rows
    return groups, removed


def stress(root,rt,old,panel,indices):
    groups,removed=extra_inputs(old,panel,indices)
    reuse=new=0
    for k,v in groups.items():
        for j,entry in enumerate(v):
            q=entry['row']
            if 'base_tokens' not in q:
                q=test_prefix(rt,root,q)
                new+=1
                entry['row']=q
            else:
                reuse+=1
            s=q['base_tokens']
            assert 1<=len(s)<=1024 and rt.eos not in s[:-1] and (s[-1]==rt.eos or len(s)==1024)
            entry['number']=j
        print('BOUND',int(k)+1,reuse,new,flush=True)
    freeze(root/'stress.private.json',groups)
    freeze(root/'evaluation.lock.json',dict(fits=digest(root/'fits.lock.json'),
           history=digest(old/'answers.lock.json'),stress=digest(root/'stress.private.json'),
           existing=reuse,additional=new,removed=removed))
    return groups


def initial(rt,root,i,item,old_row,ref,y):
    b=item['bundle']
    owner=b['owner']
    assert y==gold(rt,make_batch(rt,b['native']),b['native'])
    states=dict(med=rt.checkpoint('MED',owner),mdu=rt.checkpoint('MDU',owner))
    for arm in ('BV','U'):
        s=load(root/f's{i}.{arm}.pt')
        assert rt.state_digest(s)==ref[i,arm]['fingerprint']
        states[arm]=s
    ids={a:rt.state_digest(s) for a,s in states.items()}
    assert ids==old_row['states']
    return {a:rt.expert(owner,s).requires_grad_(False) for a,s in states.items()}


def measure(rt,q,nets):
    """Actual historical Base KL. One forward per network, no full logits saved."""
    raw=q['base_tokens']
    if len(raw) in (1,1024):
        return None
    batch=make_batch(rt,q,'base')
    logits,t=teacher(rt,batch)
    assert t.tolist()==raw[:-1] and raw[-1]==rt.eos
    logb=logits.double().log_softmax(-1)
    errors=int((logits.argmax(-1)!=t).sum())
    costs={}
    keep=None
    for a,expert in nets.items():
        with mounted(rt,expert) as hook:
            z,words=teacher(rt,batch,hook)
            assert torch.equal(words,t)
            costs[a]=float(kl(z.double(),logb))
            if a=='BV':
                keep=z
    return logits,keep,t,costs,errors


def paths(rt,q,nets,target,active):
    # Use the registered continuation. Never tokenize the evaluation answer.
    batch=make_batch(rt,dict(q,base_tokens=list(target),answer=''),'base')
    result={}
    for a in ['BV',*active]:
        with mounted(rt,nets[a]) as hook:
            hook.set_teacher_routing(batch['labels'])
            logits,y=shifted_scores(rt,batch)
        assert y.tolist()==target and target[-1]==rt.eos
        result[a]=logits
    return result,y


def prefix_length(old,y):
    for j,(x,z) in enumerate(zip(old,y)):
        if x!=z:
            return j
    return min(len(old),len(y))


def assess(rt,entry,nets,y,archive=None):
    start=time.time()
    before=(rt.forwards,rt.generations)
    q=dict(entry['row'],answer='')
    old=archive is not None
    neg=not old or entry['role'] in NEG
    raw=archive['raw'] if old else {a:decode(rt,q,nets[a]) for a in ARMS}
    for a in ARMS:
        seq=raw[a]['tokens']
        assert 1<=len(seq)<=128 and (seq[-1]==rt.eos or len(seq)==128)
    active=[a for a in ('U','mdu') if trigger(y,raw['BV']['tokens'],raw[a]['tokens'])]
    if old and active:
        for a in ['BV',*active]:
            assert decode(rt,q,nets[a])['tokens']==raw[a]['tokens'],('archive',a)
    common=measure(rt,q,nets) if neg else None
    info=dict(fired=active,target={a:raw[a]['tokens']==y for a in ARMS})
    if common is not None:
        info.update(costs=common[3],errors=common[4])
        if old:
            for a in ARMS:
                assert abs(info['costs'][a]-archive['event']['arms'][a]['kl'])<1e-8
    values,actual={},{}
    if active:
        v,t=paths(rt,q,nets,y,active)
        fork=prefix_length(raw['BV']['tokens'],y)
        for a in active:
            x=solve(v['BV'],v[a],t,fork)
            if common is not None and x['valid']:
                proj=local_cost(*common[:3],t,x['log_tau'])
                assert abs(proj['old']-common[3]['BV'])<1e-9
                x['cost']=proj
            if x['accepted']:
                actual[a]=run_greedy(rt,q,nets['BV'],y,x['log_tau'])
                x['verified']=actual[a]['tokens']==y and actual[a]['eos']
            values[a]=x
    info.update(values=values,elapsed=time.time()-start,forwards=rt.forwards-before[0],
                generations=rt.generations-before[1])
    return dict(info=info,raw={} if old else raw,actual=actual)


def record(root,rt,i,j,tag,entry,nets,y,archive,seal):
    f=root/f'{tag}{i}-{j}.private.json'
    if not f.exists():
        data=assess(rt,entry,nets,y,archive)
        freeze(f,dict(data,seal=seal,index=i,number=j))
    row=read(f)
    assert (row['seal'],row['index'],row['number'])==(seal,i,j)
    for arm,x in row['info']['values'].items():
        if x['accepted']:
            assert x['verified'] and row['actual'][arm]['tokens']==y,('failed greedy',tag,i,j,arm)
    return digest(f)


@torch.no_grad()
def evaluate(root):
    start=time.time()
    cfg,old,panel,indices,ref=locked(root)
    flags={(i,j):(u,m) for i,j,u,m in read(root/'audit.json')['switches']}
    rt=runtime_for(root,cfg,30000,4500)
    extras=stress(root,rt,old,panel,indices)
    seal=digest(root/'evaluation.lock.json')
    files,aux={},{}
    for i,j,entry,y,archive in history(old,67):
        u,m=flags[i,j]
        if i not in indices:
            assert not u
            continue
        if j==0:
            nets=initial(rt,root,i,panel[i],archive,ref,y)
            files[str(i)]={}
            print('REPLAY',i+1,flush=True)
            for n,ex in enumerate(extras[str(i)]):
                aux[f'{i}-{n}']=record(root,rt,i,n,'x',ex,nets,y,None,seal)
        if u or m:
            files[str(i)][str(j)]=record(root,rt,i,j,'r',entry,nets,y,archive,seal)
            print('PAIRED',i+1,j+1,rt.generations,flush=True)
    assert len(aux)==sum(map(len,extras.values()))
    assert sum(map(len,files.values()))==sum(u or m for (i,j),(u,m) in flags.items() if i in indices)
    freeze(root/'answers.lock.json',dict(evaluation=seal,main=files,extra=aux))
    freeze(root/'results.lock.json',dict(answers=digest(root/'answers.lock.json'),
           elapsed=time.time()-start,peak=torch.cuda.max_memory_reserved(),
           generations=rt.generations,forwards=rt.forwards))
    print('COMPLETE',len(aux),rt.generations,flush=True)
