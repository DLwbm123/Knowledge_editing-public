"""Matched 3 x 2 comparison. Lock all train-only fits before opening the evaluation rows."""
from collections import Counter
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .analytic_mdu_qcqp5 import prepare, train_one
from .analytic_qcqp_scale import file_for
from .decision_action_run import (POS, branch_decode, deploy_inputs, events, outcome,
                                  train_items, train_response, verify_choice)
from .decision_response_support import limits
from .g0_t1g import digest, read, save
from .qcqp_protocol import chosen_views
from .response_support_replay import adapt, support_selector
from .scope_transfer import (checkpoint, event_file, inputs, verified_panel, model_arrays, once,
                             reference, transfer_gate)

GATE = 'support_cost'
WRITERS = ('A','N','D')


def training_audit(p,fitfile,writer,phase):
    trace = read(fitfile)
    assert digest(p)==trace['state']
    nominal = trace['trace']
    assert [x['step'] for x in nominal]==list(range(1,161))
    algo = 'A1' if writer=='A' else writer
    schedule = [chosen_views(algo,i)[1] for i in range(1,161)]
    assert Counter(schedule)=={j:32 for j in range(1,6)}
    attempts = trace.get('attempts',[])
    trials = [x for a in attempts for x in a['notes']]
    for x in nominal+trials:
        if not x.get('skipped'):
            assert x['view']==schedule[x['step']-1]
    result = dict(seconds=trace['seconds'],forwards=trace['forwards'],nominal=len(nominal),
                  skipped=sum(x.get('skipped',False) for x in nominal),
                  retained_hard=sum(x.get('view')==5 for x in nominal),
                  written=sum(x.get('applied',True) for x in nominal),
                  attempts=len(attempts),proposals=len(trials) if attempts else len(nominal))
    if writer=='A':
        assert not attempts and result['written']==160 and result['retained_hard']==32
        return result
    caps = [.001]*7 if phase=='0' else [.001]*5+[.0005]*4
    assert trace.get('train_caps',caps)==caps
    assert len(trace['terminal_kl'])==len(caps)
    assert all(x<=y+1e-9 for x,y in zip(trace['terminal_kl'],caps))
    assert {a['start'] for a in attempts}==set(range(1,161,10))
    for start in range(1,161,10):
        block = [a for a in attempts if a['start']==start]
        assert [a['fraction'] for a in block]==[.9,.5,.25][:len(block)]
        assert all(a['stop']==start+9 for a in block)
        assert not any(a['passed'] for a in block[:-1])
        if block[-1]['passed']:
            assert all(x<=y+1e-9 for x,y in zip(block[-1]['measured'],caps,strict=True))
        else:
            assert len(block)==3 and all(x['skipped'] for x in nominal[start-1:start+9])
    triggers = Counter(x.get('status','feasible_adam') for x in trials if x['trigger'])
    total = sum(triggers.values())
    fallback = total-triggers['qcqp_certified'] if writer=='D' else None
    result.update(triggers=total,fallback=fallback,
                  eligible=writer!='D' or 20*fallback<=total,
                  max_independent=max(trace['terminal_kl'][5:]),
                  max_positive=max(trace['terminal_kl'][:5]),
                  refreshes=len(trace['refreshes']))
    return result


def training_plan(job):
    cfg = read(Path(job['parent'])/'job.json')
    hist = Path(read(Path(cfg['old'])/'job.json')['previous'])
    originals = read(file_for(hist,'train'))
    assert len(originals)==5
    for tag,owner,positive,negative,check in train_items(cfg):
        phase,i = tag[0],int(tag[2:])
        source = Path(cfg['old' if phase=='0' else 'new'])/phase
        item = read(file_for(source,'train'))[i]
        assert item['bundle']['owner']==owner
        assert positive==[item['bundle']['native'],*item['bundle']['fit'],item['hard']]
        assert negative==item['bundle']['train_ind']+item.get('extra',[])
        info = {}
        for name in WRITERS:
            if name=='A' and phase=='1':
                continue
            base = hist if name=='A' else source
            arm = 'A1' if name=='A' else name+('2' if phase=='1' else '')
            p = base/f's{i}.{arm}.pt'
            if name=='A':
                assert originals[i]==item
            if name=='D':
                assert p==check
            assert digest(p)==read(base/'weights.lock.json')['states'][i][arm]
            fp = base/f'fit{i}.{arm}.json'
            info[name] = dict(path=str(p),state=digest(p),stats=training_audit(p,fp,name,phase))
        if phase=='1':
            assert read(source/f'fit{i}.N2.json')['fixed_metric']==read(source/f'fit{i}.D2.json')['fixed_metric']
        yield tag,item,positive,negative,info


def train(rt,out,job,action,frozen,cuts):
    plan = list(training_plan(job))
    assert len(plan)==10
    for tag,item,_,_,info in plan:
        i = int(tag[2:])
        assert rt.state_digest(rt.checkpoint('MED',item['bundle']['owner']))==item['initial']
        if 'A' not in info:
            assert tag[0]=='1'
            path,fp = out/f's{i}.A1.pt',out/f'fit{i}.A1.json'
            if not fp.exists():
                assert not path.exists()
                print('DIRECT_TRAIN',i+1,flush=True)
                setup = prepare(rt,item)
                train_one(rt,item,setup,out,i,'A1')
                del setup
            info['A'] = dict(path=str(path),state=digest(path),stats=training_audit(path,fp,'A','1'))
    once(out/'weights.lock.json',{tag:info for tag,_,_,_,info in plan})
    print('WEIGHTS_LOCKED',len(plan)*3,flush=True)
    fitted = {}
    before = rt.forwards
    for tag,item,pos,neg,info in plan:
        owner = item['bundle']['owner']
        old = frozen['owners'][tag]
        original = action/(tag+'.private.npz')
        data = model_arrays(original,old['model'])
        assert old['owner']==owner and old['state']==info['D']['state']
        gates = {}
        for name in ('A','N'):
            expert,_ = checkpoint(rt,{'owner':owner},info[name]['path'])
            response = np.stack([train_response(rt,r,expert) for r in pos+neg])
            model,bounds = limits(response[:len(pos)],response[len(pos):])
            params = dict(model,**{k:data[k] for k in ('reference','vc','offset')})
            dest = out/(tag+'.'+name+'.private.npz')
            if not dest.exists():
                with dest.open('xb') as stream:
                    np.savez(stream,**params)
            stored = model_arrays(dest,digest(dest))
            assert all(np.array_equal(stored[k],v) for k,v in params.items())
            gates[name] = dict(path=str(dest),model=digest(dest),coordinate=float(bounds[0]),
                               amplitude=float(bounds[1]),gap=model['gap'])
        gates['D'] = dict(path=str(original),model=old['model'],coordinate=cuts[tag]['coordinate'],
                          amplitude=cuts[tag]['amplitude'],gap=old['gap'])
        fitted[tag] = gates
        print('FITTED',tag,flush=True)
    assert rt.forwards-before==180 and not rt.generations
    once(out/'gates.lock.json',dict(weights=digest(out/'weights.lock.json'),gates=fitted,
                                   visual=digest(action/'frozen.json'),prereg=job['prereg']))
    if not (out/'train.json').exists():
        save(out/'train.json',dict(forwards=rt.forwards,peak_reserved=torch.cuda.max_memory_reserved(),
                                   generations=rt.generations,seconds=time.time()-job['started']))
    print('GATES_LOCKED',len(plan)*3,flush=True)


def main_panel(rt,action,frozen):
    panel = events(read(action/'job.json'),frozen)
    rt.runtime.generation_config['max_new_tokens'] = 1024
    try:
        seals = read(action/'base.lock.json')
        for v in panel:
            binding = rt.base_binding(v['row'])
            if v['base'] is None:
                r = read(action/(v['key']+'.base.private.json'))
                assert r['binding']==binding
                v['base'] = r['raw']
            assert seals[v['key']]==rt.digest(dict(binding=binding,raw=v['base']))
            v['kind'] = 'primary'
            if v['role']=='held':
                v['family'] = v['row']['family']
    finally:
        rt.runtime.generation_config['max_new_tokens'] = 128
    return panel


def candidates(rt,out,v,action,parent,experts,states):
    """Reuse all verified individual paths. Decode only missing candidate pairs."""
    key = v['key']
    samples = {'base':v['base']}
    if v['role']=='other':
        samples['D'] = v['end']
    elif v['previous'] is None:
        obj = read(action/(key+'.private.json'))
        assert obj['id']==v['row']['id']
        samples.update(D=obj['end'],mdu=obj['mdu'])
    else:
        obj = read(parent/(key+'.private.json'))
        assert obj['id']==v['row']['id'] and obj['owner']==v['owner']
        names = dict(med='med',mdu='mdu',N=v['arm'].replace('D','N'),D=v['arm'])
        if v['phase']=='0':
            names['A'] = 'A1'
        for name,source in names.items():
            assert obj['weights'][source]==states[name]
            samples[name] = obj['answers'][source]
    for name in ('A','N','mdu'):
        if name in samples:
            continue
        path = out/(key+'.'+name+'.raw.private.json')
        bound = rt.digest([rt.base_binding(v['row']),states[name]])
        if not path.exists():
            raw = decode(rt,deploy_inputs(v['row']),experts[name])
            save(path,dict(binding=bound,raw=raw))
        entry = read(path)
        assert entry['binding']==bound
        samples[name] = entry['raw']
    return samples


def check_d(rt,out,v,action,expert,params,frozen,cut,end):
    name = v['key']
    if v['role']=='other':
        rec = read(event_file(out.parent,v))
        assert rec['hard']==v['hard']
        return rec
    rec = read(action/(name+'.json'))
    assert all(v[k]==rec[k] for k in ('phase','index','role','ordinal'))
    adapt(rec,cut)
    answer,trace,info = branch_decode(rt,deploy_inputs(v['row']),expert,params,frozen,
                                     selector=support_selector(cut['coordinate']))
    verify_choice(answer,trace,info,v['base'],end)
    assert info['fork']==rec['decision']['fork']
    assert info['choices']['full']==rec['decision']['choices'][GATE]
    assert rec['outcomes'][GATE]==outcome(v,answer)
    once(out/(name+'.D.gate.private.json'),
         dict(id=v['row']['id'],trace=[list(pair) for pair in trace],full=answer))
    return rec


def paired_record(rt,out,v,action,parent,experts,states,params,frozen,gates):
    paths = candidates(rt,out,v,action,parent,experts,states)
    records = {'D':check_d(rt,out,v,action,experts['D'],params['D'],frozen,gates['D'],paths['D'])}
    for arm in ('A','N'):
        path = out/(v['key']+'.'+arm+'.gate.private.json')
        records[arm] = transfer_gate(rt,v,dict(experts,end=experts[arm]),params[arm],
                                     frozen,gates[arm],paths[arm],path)
    outcomes = {a:outcome(v,r) for a,r in paths.items()}
    actions = {}
    for a,rec in records.items():
        assert outcomes[a]==rec['outcomes']['end'] and outcomes['base']==rec['outcomes']['base']
        d = rec['decision']
        assert d['choices']['support_cost']==support_selector(gates[a]['coordinate'])(d,d['costs'])['full']
        outcomes[a+'g'] = rec['outcomes'][GATE]
        actions[a] = dict(fork=d['fork'],switch=d['choices'][GATE],costs=d['costs'],
                          score=d['score'],amplitude=d['amplitude'],aligned=d['aligned'],sufficient=d['sufficient'])
    if v['role']!='other':
        assert outcomes['mdu']==records['D']['outcomes']['mdu']
        if 'med' in outcomes:
            assert outcomes['med']==records['D']['outcomes']['med']
    negative = v['role'] not in POS
    kls = None
    if negative:
        assert len({r['forced']['valid'] for r in records.values()})==1
        if records['D']['forced']['valid']:
            absolute = {a:records['D']['forced']['absolute'][a] for a in ('med','mdu','base')}
            sensitivity = {}
            for a,rec in records.items():
                f = rec['forced']
                assert all(abs(f['absolute'][k]-absolute[k])<1e-6 for k in ('med','mdu','base'))
                absolute[a] = f['absolute']['end']
                absolute[a+'g'] = f['absolute'][GATE]
                sensitivity[a+'g'] = f['actual'][GATE]
                actions[a].update(teacher_fork=f['fork'],same_fork=f['same_fork'],
                                  teacher_switch=f['choices'][GATE])
            kls = dict(valid=True,absolute=absolute,actual=sensitivity)
    fields = {k:v[k] for k in ('phase','index','ordinal','role','family','kind')}
    hard = not outcomes['D']['same_tokens']
    if v['role']=='other':
        assert hard==v['hard']
    return dict(**fields,hard=hard,initial_hard=v.get('initial_hard',hard),
                outcomes=outcomes,actions=actions,forced=kls)


def score(rt,root,out,action,parent,frozen,job):
    locked = read(out/'gates.lock.json')
    assert locked['weights']==digest(out/'weights.lock.json') and locked['visual']==digest(action/'frozen.json')
    weights = read(out/'weights.lock.json')
    start = time.time()
    first = read(root/'first.lock.json')
    assert first['results']==digest(root/'first.json') and first['paired']==digest(root/'paired.lock.json')
    prior = read(root/'first.json')['events']
    assert first['current']==digest(root/'live.lock.json')
    complete = verified_panel(rt,root)
    for v,expected in zip(complete,prior,strict=True):
        assert expected==dict(read(event_file(root,v)),initial_hard=v['initial_hard'])
    main = main_panel(rt,action,frozen)
    panel = main+[v for v in complete if not v['legacy']]
    assert len({v['key'] for v in panel})==len(panel)==217+len(prior)-20
    once(out/'eval.lock.json',dict(first=digest(root/'first.lock.json'),writers=digest(out/'gates.lock.json'),
          n=len(panel),bindings=rt.digest([(v['key'],rt.base_binding(v['row'])) for v in panel])))
    results,training = [],[]
    for tag,info in sorted(weights.items()):
        rows = [r for r in panel if r['tag']==tag]
        v = rows[0]
        gates = locked['gates'][tag]
        experts,states = reference(rt,v)
        params = {}
        for a in WRITERS:
            assert digest(info[a]['path'])==info[a]['state']
            experts[a],states[a] = checkpoint(rt,v,info[a]['path'])
            params[a] = model_arrays(gates[a]['path'],gates[a]['model'])
        assert info['D']['state']==frozen['owners'][tag]['state']
        training.append(dict(phase=v['phase'],index=v['index'],arms={a:dict(info[a]['stats'],
            **{k:gates[a][k] for k in ('coordinate','amplitude','gap')}) for a in WRITERS}))
        for v in rows:
            dest = out/(v['key']+'.metrics.json')
            if not dest.exists():
                result = paired_record(rt,out,v,action,parent,experts,states,params,frozen,gates)
                save(dest,result)
            result = read(dest)
            assert all(result[k]==v[k] for k in ('phase','index','role','kind','ordinal','family'))
            results.append(result)
            if len(results)%10==0:
                print('PAIRED',len(results),len(panel),flush=True)
    assert len(results)==len(panel)
    report = dict(prereg=job['prereg'],amendment=read(root/'live.lock.json')['amendment'],
                  events=results,training=training,
                  runtime=dict(seconds=time.time()-job['started'],scoring=time.time()-start,
                               training=read(out/'train.json'),forwards=rt.forwards,generations=rt.generations,
                               peak_reserved=torch.cuda.max_memory_reserved()))
    save(root/'second.json',report)
    save(root/'second.lock.json',dict(metrics=digest(root/'second.json'),panel=digest(out/'eval.lock.json')))
    print('ALL_PAIRED',len(results),flush=True)


def run(root):
    job,action,parent,frozen,cuts = inputs(root)
    assert (root/'first.lock.json').is_file()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    out = root/'comparison'
    out.mkdir(exist_ok=True)
    rt = runtime_for(out,job,6600,1890)
    if not (out/'train.json').exists():
        train(rt,out,job,action,frozen,cuts)
    score(rt,root,out,action,parent,frozen,job)
