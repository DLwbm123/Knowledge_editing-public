"""Replay the 50 negative events for the registered decision-cost audit."""
from collections import Counter
from pathlib import Path
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import project, roster
from .analytic_decision_prefix import states_for
from .analytic_hard_budget import make_batch
from .analytic_single_core import teacher
from .decision_cost import constrained_costs, first_branch_bound, kl_from
from .g0_t1g import digest, read, save
from .train_value import mounted


def negatives(parent, rows):
    framed = read(parent/'4/verified.json')['events']
    locks = read(parent/'4/lock.json')
    for phase,i,item,groups,paths,_ in rows:
        for role,entries in groups.items():
            if role in {'native','fit','official','held'}:
                continue
            for j,entry in enumerate(entries):
                key = f'{phase}-{i}-{role}-{j}'
                row = entry
                old = read(parent/(key+'.json'))
                if role.startswith('n5a'):
                    path = parent/'4'/(key+'.private.json')
                    assert digest(path)==locks[key]
                    old, = [r for r in framed if r['phase']==phase and r['index']==i+1]
                    assert old['role']==role
                    row = dict(entry,base_tokens=read(path)['raw']['tokens'] if old['valid'] else [])
                assert (old['phase'],old['index'],old['role'],old['ordinal'])==(phase,i+1,role,j+1)
                ledger = read(parent/(key+'.private.json'))
                assert ledger['id']==row['id'] and row['owner']==ledger['owner']==item['bundle']['owner']
                yield key, item, paths, row, old, ledger


def per_arm(logb, anchor, logits, tokens, raw, old, a, eos):
    linear, switch, _, _ = project(anchor,logits)
    costs = constrained_costs(logb,anchor,logits,linear)
    costs['absolute_switch'] = float(kl_from(logb,switch.double().log_softmax(1)).mean())
    ref = {'med':'med','raw':a,'line':a+'/project','switch':a+'/switch'}
    err = max(abs(costs['absolute_'+k]-old['arms'][v]['base_kl']) for k,v in ref.items())
    assert err<=1e-6, (a,err)
    assert costs['changed']==old['arms'][a]['changes']
    assert costs['absolute_pooled']<=costs['absolute_line']+1e-5
    assert costs['absolute_pooled']<=costs['absolute_switch']+1e-9
    assert costs['absolute_all_weak']<=costs['absolute_pooled']+1e-9
    if raw['tokens']:
        shared = first_branch_bound(logb,tokens,raw['tokens'])
        n = shared['positions']
        desired = torch.tensor(raw['tokens'][:n],device=tokens.device)
        mismatch = int((logits[:n].argmax(1)!=desired).sum())
        certifiable = not (shared['shared_top_mismatch'] or mismatch or old['arms'][a]['cap']
                            or raw['tokens'][-1]!=eos)
        shared.update(candidate_mismatch=mismatch,certifiable=certifiable)
        if certifiable:
            assert shared['floor']<=costs['absolute_all_weak']+1e-9
    else:
        shared = dict(certifiable=False)
    return dict(**costs,replay_error=err,branch=shared,trigger=old['arms'][a]['trigger'],
                same_med=old['arms'][a]['same_med'],agrees_base=old['arms'][a]['agrees_base'])


@torch.no_grad()
def run(out):
    job = read(out/'job.json')
    parent = Path(job['parent'])
    assert all(read(parent/name)['code']==0 for name in ['exit.json','4/exit.json'])
    items = list(negatives(parent,roster(read(parent/'job.json'))))
    assert len(items)==len({k for k,*_ in items})==50
    print('BOUND',len(items),flush=True)
    rt = runtime_for(out,job,400,0)
    results=[]
    previous=None
    for key,item,paths,row,old,ledger in items:
        owner = row['owner']
        if owner!=previous:
            states=states_for(rt,item,paths)
            experts={a:rt.expert(owner,w) for a,w in states.items()}
            previous=owner
        assert ledger['weights']=={a:rt.state_digest(w) for a,w in states.items()}
        metadata={k:old[k] for k in ('phase','role','index','ordinal')}
        dst=out/(key+'.json')
        if dst.is_file():
            result=read(dst)
            assert all(result[k]==v for k,v in metadata.items())
        else:
            arms={}
            available = bool(row.get('base_tokens')) and any(t!=rt.eos for t in row['base_tokens'])
            if available:
                batch=make_batch(rt,row,'base')
                base,t=teacher(rt,batch)
                assert t.tolist()==[v for v in row['base_tokens'] if v!=rt.eos]
                logb=base.double().log_softmax(-1)
                with mounted(rt,experts['med']) as hook:
                    m,_=teacher(rt,batch,hook)
                for a,expert in experts.items():
                    if a=='med':
                        continue
                    with mounted(rt,expert) as hook:
                        logits,_=teacher(rt,batch,hook)
                    arms[a]=per_arm(logb,m,logits,t,ledger['answers'][a],old,a,rt.eos)
                    valid_base = len(row['base_tokens'])<1024 and row['base_tokens'][-1]==rt.eos
                    branch = arms[a]['branch']
                    branch['base_complete'] = valid_base
                    branch['certifiable'] = branch['certifiable'] and valid_base
            result=dict(**metadata,valid=available,arms=arms)
            save(dst,result)
        results.append(result)
        print('VERIFIED',len(results),key,flush=True)
    assert rt.generations==0
    assert Counter(r['role'] for r in results if not r['role'].startswith('n5a'))==dict(
            hold_ind=10,cross_nogold=22,cross_aligned=1,cross_conflict=7)
    save(out/'result.json',dict(events=results,seconds=time.time()-job['started'],
         forwards=rt.forwards,generations=rt.generations,peak_reserved=torch.cuda.max_memory_reserved()))
