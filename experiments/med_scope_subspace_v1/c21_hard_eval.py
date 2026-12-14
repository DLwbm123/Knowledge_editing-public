"""Evaluate four locked fits against unchanged paired prompts and frozen continuations."""
import time
import torch

from .analytic_adam_rejection import runtime_for
from .c21_hard_data import REG, IDS
from .c21_hard_fit import locked
from .c21_hard_paths import Panel,exact_first
from .counterfactual_read_eval import held_roster
from .counterfactual_read_summary import POS,NEG,STRESS
from .runtime import load
from .sequence_mass_data import read,freeze,digest


def evaluation(root):
    (cfg,source,extra,old,_,bank,data),near=locked(root)
    roster,counts=held_roster(extra,old,bank,data)
    old_lock=read(source/'evaluation.lock.json')
    assert old_lock['counts']==counts and sum(counts.values())==335
    assert old_lock['main']==digest(old/'evaluation.private.json')
    assert old_lock['extras']==digest(extra/'stress.private.json')
    assert old_lock['bank']==digest(bank/'events.private.json')
    assert digest(source/'anonymous.json')==read(source/'results.lock.json')['release']
    old_stats=read(source/'anonymous.json')['cases']
    original,stress=read(old/'evaluation.private.json'),read(extra/'stress.private.json')
    hard={q['image_sha256'] for group in near.values() for q in group}
    groups={}
    for i,ref in zip(IDS,old_stats,strict=True):
        k=str(i)
        assert ref['source']==i+1
        rows=original[i]+stress[k]
        group=[]
        for j,((role,q),event) in enumerate(zip(roster[i],ref['events'],strict=True)):
            assert q['image_sha256'] not in hard and event['role']==role
            if role in NEG:
                prior=rows[j]
                assert prior['role']==role and all(prior['row'][key]==v for key,v in q.items())
                q=dict(q,base_tokens=prior['row']['base_tokens'])
            group.append((role,q,event['pred']['C21']))
        groups[i]=group
    freeze(root/'evaluation.lock.json',dict(train=digest(root/'train.lock.json'),
           panel=digest(source/'evaluation.lock.json'),reference=digest(source/'anonymous.json'),
           counts=counts,overlap=0))
    return cfg,data,near,groups


def test(panel,role,q,prior,parity):
    output={'role':role}
    first=None
    if role in POS or role in STRESS:
        first,output['target']=panel.measure(q,panel.y,'target',parity)
    if role in NEG:
        seq=q['base_tokens']
        assert seq and len(seq)<=1024 and (len(seq)==1024 or seq[-1]==panel.rt.eos)
        if 1<len(seq)<1024:
            current,output['base_path']=panel.measure(q,seq,'base',parity)
            if first is None:
                first=current
        else:
            output['missing']='cap' if len(seq)==1024 else 'empty'
    output['pred'],output['parity']=exact_first(panel,q,first,prior)
    return output


@torch.no_grad()
def run(root):
    start=time.time()
    cfg,data,near,groups=evaluation(root)
    seal=digest(root/'evaluation.lock.json')
    total=0
    for rows in groups.values():
        for role,q,_ in rows:
            if role in NEG and 1<len(q['base_tokens'])<1024:
                total+=1
    print('PANEL',sum(map(len,groups.values())),total,flush=True)
    training=read(root/'train.lock.json')
    retrieval=read(root/'near.lock.json')
    rt=runtime_for(root,cfg,12000-training['forwards'],0)
    cases=[]
    for i,rec,selected in zip(IDS,training['records'],retrieval['stats'],strict=True):
        k=str(i)
        before=rt.forwards
        case=load(root/f'w{i}.pt')
        panel=Panel(rt,case,data[k],near[k])
        guards=[]
        for j,q in enumerate(data[k]['prompts'][6:]):
            assert 1<len(q['base_tokens'])<1024
            _,metrics=panel.measure(q,q['base_tokens'],'base',j==0)
            guards.append(metrics)
        events=[]
        for j,(role,q,prior) in enumerate(groups[i]):
            events.append(test(panel,role,q,prior,j==0))
            if (j+1)%10==0:
                print('CHECK',i+1,j+1,rt.forwards,round(time.time()-start,1),flush=True)
        assert panel.checks==[0.,0.] and panel.reuse==panel.fills*5
        case_result=dict(source=i+1,selection=selected,fit=rec['trace'],train_gap=rec['gap'],
                         guards=guards,events=events,cache_error=max(panel.checks),
                         forwards=rt.forwards-before,background=panel.extra,shared=panel.repeated,
                         prefix_fills=panel.fills,prefix_hits=panel.reuse)
        freeze(root/f'r{i}.json',case_result)
        cases.append(case_result)
        del panel
        print('CLOSED',i+1,len(events),rt.forwards,round(time.time()-start,1),flush=True)
    assert not rt.generations and rt.forwards+training['forwards']<=12000
    assert seal==digest(root/'evaluation.lock.json')
    output=dict(prereg=REG,cases=cases,train_forwards=training['forwards'],test_forwards=rt.forwards,
                generations=rt.generations,elapsed=[retrieval['elapsed'],training['elapsed'],time.time()-start],
                peak=max(training['peak'],retrieval['peak'],torch.cuda.max_memory_reserved()),
                selection={k:retrieval[k] for k in ('pool','strict','probes','distinct')},
                overlap=0,counts=read(root/'evaluation.lock.json')['counts'])
    freeze(root/'anonymous.json',output)
    freeze(root/'results.lock.json',dict(evaluation=seal,release=digest(root/'anonymous.json')))
    print('FINISHED',len(cases),rt.forwards,flush=True)
