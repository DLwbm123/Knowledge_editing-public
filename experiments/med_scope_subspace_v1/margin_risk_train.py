"""Matched windows with a common proposal code path and separate sealed evaluation."""
from pathlib import Path
import time
import numpy as np
import torch

from .analytic_adam_rejection import runtime_for
from .analytic_mdu_integrated import CORES
from .analytic_mdu_qcqp5 import Solvers, SLACK, prepare, snapshot, restore
from .analytic_qcqp_short import fixed_task
from .directional_views_prefix import frozen_prefix, parity
from .directional_views_run import metric_digest
from .g0_t1g import digest, read, save
from .margin_risk import checks
from .margin_risk_data import ARMS, CAPS, inputs
from .margin_risk_local import correct
from .null_multiview import Inspected
from .prefix_direction_train import change
from .qcqp_protocol import chosen_views
from .runtime import load
from .scope_transfer import once
from .task_cone import algebra_check
from .task_cone_train import Filter
from .task_cone20_train import shared_metric
from .train_value import mounted


class Captured(Filter):
    """Accumulate only actually selected U increments before window acceptance."""
    def candidates(self,z,d,slack,arms):
        options=super().candidates(z,d,slack,arms)
        self.last_extra=options['N'][0]-options['B'][0]
        return options

    def step(self,*args):
        stat,_=super().step(*args)
        if stat['trigger'] and stat['status']=='U' and stat['added']>0:
            self.added+=self.last_extra
        return stat,None


def setups(rt,item):
    bundle=item['bundle']
    active=dict(bundle,train_ind=bundle['train_ind']+item['extra'])
    regular=prepare(rt,dict(item,bundle=active))
    twin=prepare(rt,dict(item,bundle=dict(bundle,train_ind=[]),hard=item['twin']))
    assert regular[1][:5]==twin[1][:5]
    assert regular[2]['views'][:5]==twin[2]['views'][:5]
    alt=([*regular[0][:5],twin[0][-1]],twin[1],twin[2],*regular[3:])
    assert len(regular[3])==len(CAPS)
    assert all(q['role']=='train_ind' for q in regular[5][5:])
    return regular,alt


def fit_windows(rt,expert,opt,g,objective,arm,pools):
    limit=torch.tensor(CAPS,dtype=torch.float64)
    exact=g.exact()
    assert float(exact.abs().max())<1.e-9
    records=[]
    writer='B' if arm=='BV' else 'N'
    for number,start in enumerate(range(1,161,10)):
        g.setup=pools[number%2]
        if arm!='BV':
            g.basis(start)
        assert float(g.point().norm())<1.e-10
        init=snapshot(expert,opt)
        weights=[init[0][k] for k in CORES]
        for j,frac in enumerate(SLACK):
            assert float(g.point().norm())<1.e-10
            ceiling=exact+frac*(limit-exact).clamp_min(0.)
            g.added=np.zeros(7168,dtype=np.float64)
            logs=[]
            for step in range(start,start+10):
                if float((g.prediction(g.point())+exact-ceiling).max())>1.e-9:
                    break
                note=objective(step)
                st,_=g.step(opt,exact,ceiling,writer,False)
                assert not st.get('proxy_start_outside')
                ok=st.get('paired',{})
                logs.append(dict(step=step,view=note['view'],trigger=st['trigger'],
                   norm=st['norm'],status=st.get('status','raw'),applied=st['applied'],
                   proxy=ok.get('proxy_gap',0.),added=st.get('added',0.)))
            complete=len(logs)==10
            record=None
            measured=None
            passed=False
            if complete:
                if arm in ('S','R'):
                    record=correct(g,weights,(ceiling-exact).numpy(),arm)
                else:
                    rad=float(np.linalg.norm(g.added))
                    record=dict(active=rad>0.,raw_extra=rad,extra=rad,written=float(g.point().norm()))
                observed=g.exact()
                measured=observed.tolist()
                if 'corrected' in record:
                    assert all(abs(v['delta']-y)<1.e-9 for v,y in
                               zip(record['corrected'],measured[5:],strict=True))
                passed=bool((observed<=limit+1.e-9).all())
            records.append(dict(first=start,fraction=frac,notes=logs,passed=passed,
                                proposal=record,measured=measured))
            print('WINDOW',arm,start+9,j+1,int(passed),flush=True)
            if passed:
                exact=observed
                if start<151 and any(not torch.equal(v,p) for v,p in zip(weights,g.params,strict=True)):
                    Solvers.refresh(g,g.setup[-1],exact,start+10)
                break
            restore(init,expert,opt)
    final=g.exact()
    assert torch.equal(exact,final) and bool((final<=limit+1.e-9).all())
    return records,final.tolist()


def fit_one(root,rt,i,item,pools,link,arm):
    from experiments.med_mdu150_v1.matched_train import train_step
    from structures import optimizer_for
    t=time.monotonic()
    n=rt.forwards
    owner=item['bundle']['owner']
    task=item['task']
    assert (task['edit_id'],task['seed'])==(rt.by_order[owner]['edit_id'],rt.by_order[owner]['seed'])
    med=rt.checkpoint('MED',owner)
    assert rt.state_digest(med)==item['initial']
    rt.seed(task['seed'])
    expert=rt.expert(owner,med).requires_grad_(True)
    assert sum(p.numel() for p in expert.parameters())==7168
    opt=optimizer_for(expert,rt.model)
    counts=dict(backwards=0,budget_backwards=0)
    setup=pools[0]
    with mounted(rt,expert) as hook:
        def objective(step):
            rt.budget()
            pair=chosen_views('B' if arm=='BV' else 'N',step)
            note=train_step(rt.runtime,hook,expert,*g.setup[:3],'MDU',step,counts,chosen=pair)
            rt.forwards+=4
            return dict(note,view=pair[1])
        before=fixed_task(rt,hook,setup)
        g=(Inspected if arm=='BV' else Captured)(rt,expert,hook,*setup[3:],counts,7)
        g.setup,g.audit,g.calls,g.keep_zero=setup,None,0,True
        g.history,g.label=[],'U'
        metric=metric_digest(g.initial_metric)
        assert metric==link['metric']
        records,terminal=fit_windows(rt,expert,opt,g,objective,arm,pools)
        assert metric==metric_digest(g.geo)
        after=fixed_task(rt,hook,setup)
        assert g.calls*2==counts['backwards'] and g.calls==sum(len(r['notes']) for r in records)
        state={k:v.detach().cpu().clone() for k,v in expert.state_dict().items()}
        trial=dict(arm=arm,index=i,windows=records,terminal=terminal,baseline=before,
                   terminal_task=after,first_step=g.first_step,first_trigger=g.audit,metric=metric,
                   cones=g.history,initial=item['initial'],fingerprint=rt.state_digest(state),
                   relative_med=change(state,med),forwards=rt.forwards-n,**counts)
    path=root/f's{i}.{arm}.pt'
    temp=path.with_suffix('.pending')
    assert not path.exists()
    with temp.open('xb') as stream:
        torch.save(state,stream)
    assert rt.state_digest(load(temp))==trial['fingerprint']
    temp.rename(path)
    trial.update(state=digest(path),seconds=time.monotonic()-t)
    save(root/f'fit{i}.{arm}.json',trial)
    print('SAVED',i+1,arm,len(records),round(trial['seconds'],1),flush=True)


def audit(root,i,item,arm):
    path=root/f'fit{i}.{arm}.json'
    trial=read(path)
    assert (trial['arm'],trial['index'],trial['initial'])==(arm,i,item['initial'])
    assert trial['metric']==read(root/f'metric{i}.json')['metric']
    assert trial['state']==digest(root/f's{i}.{arm}.pt')
    wins=trial['windows']
    j=0
    last=None
    for first in range(1,161,10):
        for fraction in SLACK:
            w=wins[j]
            j+=1
            assert (w['first'],w['fraction'])==(first,fraction)
            assert len(w['notes'])<=10
            for k,note in enumerate(w['notes'],first):
                assert note['step']==k and note['view']==chosen_views('B',k)[1]
                assert note['proxy']<=1.e-10
            assert (len(w['notes'])==10)==(w['measured'] is not None)
            assert w['passed']==(w['measured'] is not None and
                all(y<=cap+1.e-9 for y,cap in zip(w['measured'],CAPS,strict=True)))
            if w['passed']:
                last=w['measured']
                break
    assert len(wins)==j
    if last is not None:
        assert last==trial['terminal']
    else:
        assert trial['fingerprint']==trial['initial']
    assert all(y<=cap+1.e-9 for y,cap in zip(trial['terminal'],CAPS,strict=True))
    return trial


def audit_group(root,i,item):
    trials=[audit(root,i,item,a) for a in ARMS]
    b,u,s,r=trials
    for t in trials:
        for k in ('initial','baseline','metric'):
            assert t[k]==b[k]
        x,y=b['first_trigger'],t['first_trigger']
        assert (x is None)==(y is None)
        if x is not None:
            for key in ('call','rank','alpha','start','B'):
                assert x[key]==y[key],key
        if x is None or x['call']>1:
            assert b['first_step']==t['first_step']
    assert u['first_step']==s['first_step']==r['first_step']
    assert u['windows'][0]['notes']==s['windows'][0]['notes']==r['windows'][0]['notes']
    return [dict(index=i,arm=a,fingerprint=t['fingerprint'],state=t['state'],
                 trace=digest(root/f'fit{i}.{a}.json')) for a,t in zip(ARMS,trials,strict=True)]


def fit(root):
    start=time.time()
    job,items=inputs(root)
    cpu=dict(cone=algebra_check(),local=checks())
    print('CPU_OK',cpu,flush=True)
    rt=runtime_for(root,job,700000,0)
    locks=[]
    for i,item in enumerate(items):
        missing=[a for a in ARMS if not (root/f'fit{i}.{a}.json').is_file()]
        if missing:
            pools=setups(rt,item)
            regular,alt=pools
            cache=([*regular[0],alt[0][-1]],*regular[1:])
            with frozen_prefix(rt,cache) as stats:
                link=dict(initial=item['initial'],**shared_metric(rt,item,regular))
                assert link['metric']==read(Path(job['previous'])/f'metric{i}.json')['metric']
                once(root/f'metric{i}.json',link)
                print('CACHE_METRIC',i+1,flush=True)
                for arm in missing:
                    print('FIT',i+1,arm,flush=True)
                    fit_one(root,rt,i,item,pools,link,arm)
                    audit(root,i,item,arm)
            del regular,alt,cache,pools
            if not (root/f'cache{i}.json').exists():
                once(root/f'cache{i}.json',stats)
        locks.extend(audit_group(root,i,item))
        print('MATCHED',i+1,flush=True)
    assert len(locks)==20 and not rt.generations
    once(root/'fits.lock.json',dict(train=digest(root/'train.lock.json'),records=locks,cpu=cpu,
         generations=rt.generations,forwards=rt.forwards,peak=torch.cuda.max_memory_reserved(),
         elapsed=time.time()-start))
    print('LOCKED',len(locks),flush=True)


def locked(root):
    job,items=inputs(root)
    lock=read(root/'fits.lock.json')
    assert lock['train']==digest(root/'train.lock.json') and lock['generations']==0
    assert lock['records']==[r for i,item in enumerate(items) for r in audit_group(root,i,item)]
    return job,items
