"""All fixed-owner generation after the 20-endpoint lock. Never used by fitting."""
from collections import Counter
from pathlib import Path
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_hard_budget import make_batch
from .analytic_single_core import teacher, kl
from .directional_views_data import norm
from .g0_t1g import read, save, digest
from .margin_risk_data import framed, ARMS, METHODS
from .margin_risk_train import locked
from .prefix_direction_eval import evaluate_one
from .prefix_direction_train import change
from .runtime import load
from .scope_transfer import once
from .task_cone20_eval import archived_answer, missing_reference, test_prefix
from .train_value import mounted

PANEL = dict(native=5,fit=20,practice=5,held=10,official=19,probe=40,hold=5,
             new_same=30,new_cross=15,twin=5,reserve=5,style=10)
NEG = ('hold','new_same','new_cross','style')
PAIRS = [('U','BV'),('S','BV'),('R','BV'),('R','S'),('R','U')]


def questions(root,old,items,rt):
    contract=read(old/'evaluation.lock.json')
    assert contract['questions']==digest(old/'evaluation.private.json')
    groups=read(old/'evaluation.private.json')[:5]
    for i,(item,rows) in enumerate(zip(items,groups,strict=True)):
        b=item['bundle']
        reserve=framed(item,i,3)
        assert next(e['row'] for e in rows if e['role']=='native')==b['native']
        assert next(e['row'] for e in rows if e['role']=='practice')==item['hard']
        for k,q in enumerate(reserve[1:]):
            reserve[k+1]=test_prefix(rt,root,q)
        rows.extend([dict(role='twin',number=0,row=item['twin']),
                     dict(role='reserve',number=0,row=reserve[0]),
                     *[dict(role='style',number=k,row=q) for k,q in enumerate(reserve[1:])]])
        seen=set()
        for r in [e['row'] for e in rows]+b['train_ind']+item['extra']:
            assert r['image_sha256']==b['native']['image_sha256'] and r['owner']==b['owner']
            text=norm(r['question'])
            assert text and text not in seen
            seen.add(text)
        for e in rows:
            if e['role'] in NEG:
                assert 1<=len(e['row']['base_tokens'])<=1024
            else:
                assert norm(e['row']['answer'])==norm(b['native']['answer'])
    assert Counter(e['role'] for g in groups for e in g)==PANEL
    once(root/'evaluation.private.json',groups)
    once(root/'evaluation.lock.json',dict(fits=digest(root/'fits.lock.json'),
            source=contract['questions'],questions=digest(root/'evaluation.private.json')))
    return groups


def nets(rt,root,i,item):
    owner=item['bundle']['owner']
    states=dict(med=rt.checkpoint('MED',owner),mdu=rt.checkpoint('MDU',owner))
    assert rt.state_digest(states['med'])==item['initial']
    for a in ARMS:
        st=load(root/f's{i}.{a}.pt')
        row=read(root/f'fit{i}.{a}.json')
        assert rt.state_digest(st)==row['fingerprint']
        assert abs(change(st,states['med'])-row['relative_med'])<1.e-12
        states[a]=st
    return ({a:rt.expert(owner,s).requires_grad_(False) for a,s in states.items()},
            {a:rt.state_digest(s) for a,s in states.items()})


def shifts(rt,experts,row):
    """Signed drift and distribution movement on one shared Base-token history."""
    batch=make_batch(rt,row,'base')
    b,t=teacher(rt,batch)
    assert t.tolist()==row['base_tokens'][:-1]
    ref=b.double().log_softmax(-1)
    z={}
    for a,expert in experts.items():
        with mounted(rt,expert) as hook:
            h,targets=teacher(rt,batch,hook)
        assert torch.equal(targets,t)
        z[a]=h.double()
    costs={a:float(kl(v,ref)) for a,v in z.items()}
    parts={}
    for a,base in PAIRS:
        log=z[base].log_softmax(-1)
        cross=float(((log.exp()-ref.exp())*(z[a]-z[base])).sum(-1).mean())
        movement=float(kl(z[a],log))
        err=abs(cross+movement-(costs[a]-costs[base]))
        assert err<1.e-10
        parts[a+'-'+base]=dict(linear=cross,movement=movement,error=err)
    return dict(kl=costs,delta={a:v-costs['med'] for a,v in costs.items()},parts=parts)


def common_histories(rt,item,group,experts):
    other=[e['row'] for e in group if e['role']=='style']
    stats=[]
    for j,original in enumerate(item['bundle']['train_ind']):
        for k,row in enumerate([original,item['extra'][j*2+1],item['extra'][4+j],other[j]]):
            fixed=shifts(rt,experts,dict(row,base_tokens=original['base_tokens']))
            if row['base_tokens']==original['base_tokens']:
                own=fixed
            elif len(row['base_tokens']) in (1,1024):
                own=None
            else:
                own=shifts(rt,experts,row)
            stats.append(dict(parent=j,form=k,fixed=fixed,own=own))
    return stats


@torch.no_grad()
def evaluate(root):
    start=time.time()
    job,items=locked(root)
    old=Path(job['previous'])
    rt=runtime_for(root,job,12000,1100)
    groups=questions(root,old,items,rt)
    seal=digest(root/'evaluation.lock.json')
    ids,events,extra=[],[],[]
    for i,(item,group) in enumerate(zip(items,groups,strict=True)):
        experts,states=nets(rt,root,i,item)
        for j,entry in enumerate(group):
            f=root/f'e{i}-{j}.private.json'
            role=entry['role']
            if not f.exists():
                no_ref=role in NEG and len(entry['row']['base_tokens']) in (1,1024)
                if no_ref:
                    ev,raw=missing_reference(rt,i,dict(entry,role='new_same'),experts)
                    ev['role']=role
                elif role=='hold':
                    ev,raw=archived_answer(rt,old,i,entry,experts)
                else:
                    ev,raw=evaluate_one(rt,i,entry,experts)
                if role in NEG and not no_ref:
                    decomposition=shifts(rt,experts,entry['row'])
                    assert all(abs(decomposition['kl'][a]-ev['arms'][a]['kl'])<1.e-9 for a in METHODS)
                    ev['parts']=decomposition['parts']
                save(f,dict(event=ev,raw=raw,seal=seal,states=states))
            rec=read(f)
            e=rec['event']
            assert rec['states']==states and rec['seal']==seal
            assert (e['index'],e['role'],e['number'])==(i,role,entry['number'])
            assert tuple(e['arms'])==METHODS and tuple(rec['raw'])==METHODS
            if role not in ('twin','reserve','style'):
                archive=read(old/f'e{i}-{j}.private.json')
                assert tuple((e[k] for k in ('index','role','number')))==tuple(
                       archive['event'][k] for k in ('index','role','number'))
                for a in ('med','mdu'):
                    assert archive['states'][a]==states[a]
                    assert rec['raw'][a]['tokens']==archive['raw'][a]['tokens']
                    assert rec['event']['arms'][a]['hit']==archive['event']['arms'][a]['hit']
                    if role in NEG and e['arms'][a]['kl'] is not None:
                        assert abs(e['arms'][a]['kl']-archive['event']['arms'][a]['kl'])<1.e-8
            ids.append(digest(f))
            events.append(e)
            if len(events)%10==0:
                print('EVENTS',len(events),rt.generations,flush=True)
        diag=root/f'cross{i}.json'
        if not diag.exists():
            save(diag,dict(seal=seal,states=states,values=common_histories(rt,item,group,experts)))
        r=read(diag)
        assert r['seal']==seal and r['states']==states
        extra.append(r['values'])
        del experts
        print('DONE',i+1,len(events),rt.generations,flush=True)
    assert len(events)==169 and Counter(e['role'] for e in events)==PANEL
    once(root/'answers.lock.json',dict(questions=seal,files=ids,
         cross=[digest(root/f'cross{i}.json') for i in range(5)]))
    runtime=dict(forwards=rt.forwards,generations=rt.generations,seconds=time.time()-start,
                 peak=torch.cuda.max_memory_reserved())
    once(root/'result.private.json',dict(prereg=job['prereg'],events=events,cross=extra,runtime=runtime))
    once(root/'results.lock.json',dict(answers=digest(root/'answers.lock.json'),
                                   results=digest(root/'result.private.json')))
    print('COMPLETE',len(events),rt.generations,flush=True)
