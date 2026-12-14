"""Whole-answer replay for precommitted, prompt-only routes.

Decoded text, image/answer bindings and token sequences never leave the private
run. Each non-Base branch is a whole, unmodified endpoint, so a selected
response and its fixed-prefix KL are exactly the corresponding arm's values.
"""
from collections import Counter
from pathlib import Path
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .c21_hard_data import IDS
from .c21_scope_fit import REG
from .c21_scope_route import routed
from .counterfactual_read_eval import T1
from .counterfactual_read_summary import POS, NEG
from .directional_views_data import norm
from .runtime import load
from .sequence_mass_data import digest, freeze, read, edit_sequence
from .sequence_mass_eval import measure
from .task_cone20_release import verify_raw
from .task_cone20_summary import METHODS


def branches(root, rt, i, item, ref):
    owner = item['bundle']['owner']
    states = dict(med=rt.checkpoint('MED',owner),mdu=rt.checkpoint('MDU',owner))
    for a in ('BV','U'):
        states[a] = load(root/f's{i}.{a}.pt')
        assert rt.state_digest(states[a])==ref[i,a]['fingerprint']
    hashes = {a:rt.state_digest(x) for a,x in states.items()}
    assert hashes['med']==item['initial']
    nets = {a:rt.expert(owner,x).requires_grad_(False) for a,x in states.items()}
    return nets,hashes


def evidence(old,extra,ref):
    # Only enter after the route lock. Resolve original event numbers by position.
    orig = read(old/'answers.lock.json')
    stress = read(extra/'answers.lock.json')
    assert orig['questions']==digest(old/'evaluation.lock.json')
    assert stress['evaluation']==digest(extra/'evaluation.lock.json')
    for root in (old,extra):
        assert read(root/'results.lock.json')['answers']==digest(root/'answers.lock.json')
    hold = read(extra/'evaluation.lock.json')
    assert hold['fits']==digest(extra/'fits.lock.json')
    assert hold['history']==digest(old/'answers.lock.json')
    for r in read(extra/'fits.lock.json')['records']:
        assert ref[r['index'],r['arm']]['fingerprint']==r['fingerprint']
    main = read(old/'evaluation.private.json')
    added = read(extra/'stress.private.json')
    assert sum(map(len,main))==len(orig['files'])==598
    assert sum(map(len,added.values()))==len(stress['extra'])==98

    def source(i, states):
        entries = []
        first = sum(map(len,main[:i]))
        for j,item in enumerate(main[i]):
            f = old/f'e{i}-{j}.private.json'
            assert orig['files'][first+j]==digest(f)
            saved = read(f)
            assert saved['states']==states and saved['seal']==orig['questions']
            event = saved['event']
            assert (event['index'],event['role'],event['number'])==(i,item['role'],item['number'])
            verify_raw(saved,item['row'])
            if j==0:
                target = edit_sequence(saved)
            costs = {a:t['kl'] for a,t in event['arms'].items()}
            entries.append((item,saved['raw'],costs))
        for n,item in enumerate(added[str(i)]):
            f = extra/f'x{i}-{n}.private.json'
            assert digest(f)==stress['extra'][f'{i}-{n}']
            saved = read(f)
            assert saved['seal']==stress['evaluation'] and (saved['index'],saved['number'])==(i,n)
            assert saved['info']['target']=={a:saved['raw'][a]['tokens']==target for a in METHODS}
            costs = saved['info'].get('costs',dict.fromkeys(METHODS))
            entries.append((item,saved['raw'],costs))
        return target,entries
    return source


def branch(route):
    return {'P':'U','I':'med','D':'base','B':'base'}[route]


class DecodeLog:
    """Bind each 128-token decoding to the complete gate lock, with restart accounting."""
    def __init__(self,root,rt,seal):
        self.root,self.rt,self.seal = root,rt,seal
        self.records = {}

    def get(self,i,j,tag,q,expert):
        key = f'{i}-{j}-{tag}'
        f = self.root/f'v{key}.private.json'
        assert key not in self.records
        if not f.exists():
            with (self.root/'calls').open('a') as log:
                log.write(key+'\n')
            raw = decode(self.rt, q, expert)
            freeze(f,dict(seal=self.seal,key=key,raw=raw))
        value = read(f)
        assert value['seal']==self.seal and value['key']==key
        self.records[key] = digest(f)
        return value['raw']


def summarize_choices(raw, costs, role, reference, y, path, eos):
    assert set(raw)==set(METHODS)|{'base'}
    assert (path is not None)==(role in NEG)
    valid = path is not None and 1<len(path)<1024
    if valid:
        assert path[-1]==eos and all(isinstance(costs[a],float) for a in METHODS)
    else:
        assert all(costs[a] is None for a in METHODS)
    assert (reference is not None)==(role in POS or role=='hold')
    levels,rows = {},{}
    for name in (*METHODS,'base'):
        record = raw[name]
        seq = record['tokens']
        assert 1<=len(seq)<=128 and (seq[-1]==eos)==record['eos'] and eos not in seq[:-1]
        cap = len(seq)==128
        assert cap or record['eos']
        text = norm(record['answer'])
        hit = None if reference is None else (not cap and bool(text) and text==norm(reference))
        value = (0. if name=='base' else costs[name]) if valid else None
        rows[name] = dict(hit=hit,target=not cap and seq==y,cap=cap,
                          group=levels.setdefault(tuple(seq),len(levels)), kl=value,
                          same=(not cap and seq==path) if path is not None else None)
    return rows


def review(rt,i,j,role,q,obs,nets,decodes,material,native,y,seen):
    native_check,selected_check = False,False
    gap = None
    if role in T1:
        assert material is None and q['question']==native['question']
        report = {a:decodes.get(i,j,a,q,nets[a]) for a in METHODS}
        reference = native['answer']
        costs = dict.fromkeys(METHODS)
        path = None
    else:
        item,prior,costs = material
        assert item['role']==role and all(item['row'][k]==v for k,v in q.items())
        report = dict(prior)
        original = item['row']
        reference = original['answer'] if (role in POS or role=='hold') else None
        if role in POS:
            assert norm(reference)==norm(native['answer'])
        path = original['base_tokens'] if role in NEG else None
        if role=='native':
            for a in METHODS:
                other = decodes.get(i,j,'audit'+a,q,nets[a])
                assert other['tokens']==report[a]['tokens'],('native',i,a)
            native_check = True
        if role=='hold':
            fresh = measure(rt,original,nets)
            assert fresh is not None
            gap = max(abs(fresh[3][a]-costs[a]) for a in METHODS)
            assert gap<=1.e-8,('KL',i,gap)
            del fresh
    report['base'] = decodes.get(i,j,'base',q,None)
    if role in ('probe','hold') and not seen[role]:
        a = branch(obs['routes']['centered'])
        other = decodes.get(i,j,'actual',q,nets.get(a))
        assert other['tokens']==report[a]['tokens'],('selected',i,j,a)
        selected_check = True
    seen[role] += 1
    arms = summarize_choices(report,costs,role,reference,y,path,rt.eos)
    result = dict(role=role,arms=arms,**obs)
    if path is not None:
        result.update(valid=1<len(path)<1024,base_agreed=report['base']['tokens']==path[:128])
        if not result['valid']:
            result['missing'] = 'cap' if len(path)==1024 else 'empty'
    return result,native_check,selected_check,gap


@torch.no_grad()
def evaluate(root):
    start = time.time()
    (cfg,panel,ref,_,extra,old,roster),gate = routed(root)
    seal = digest(root/'routes.lock.json')
    source = evidence(old,extra,ref)
    previous = (len((root/'calls').read_text().splitlines()) if (root/'calls').exists() else 0)
    assert previous<=599
    rt = runtime_for(root,cfg,500,599-previous)
    assert rt.runtime.generation_config['max_new_tokens']==128
    decodes = DecodeLog(root,rt,seal)
    cases,checks = [],[]
    for i in IDS:
        nets,states = branches(root,rt,i,panel[i],ref)
        y,prior = source(i,states)
        native = panel[i]['bundle']['native']
        assert y[-1]==rt.eos and y.count(rt.eos)==1
        assert len(roster[i])==len(prior)+4
        source_record = gate[i]
        events,seen = [],Counter()
        for j,((role,q),obs) in enumerate(zip(roster[i],source_record['decisions'],strict=True)):
            material = prior[j] if j<len(prior) else None
            row,n,c,gap = review(rt,i,j,role,q,obs,nets,decodes,material,native,y,seen)
            checks.append((n,c,gap))
            events.append(row)
            if (j+1)%10==0:
                print('EVAL',i+1,j+1,len(decodes.records),round(time.time()-start,1),flush=True)
        assert len(events)==sum(seen.values())
        case = dict(source=i+1,events=events,background=source_record['extra'],
                    parity=source_record['parity'])
        freeze(root/f'd{i}.json',case)
        cases.append(case)
        del nets
        print('FINISHED',i+1,len(decodes.records),round(time.time()-start,1),flush=True)
    assert digest(root/'routes.lock.json')==seal
    assert len(decodes.records)==335+28*4+7*4+7*2==489
    assert previous+rt.generations==len((root/'calls').read_text().splitlines())
    tested = [x for _,_,x in checks if x is not None]
    assert len(tested)==sum(n for n,_,_ in checks)==7 and sum(c for _,c,_ in checks)==14
    freeze(root/'answers.lock.json',dict(routes=seal,files=decodes.records,
           old=digest(old/'answers.lock.json'),extra=digest(extra/'answers.lock.json'),
           reports=[digest(root/f'd{i}.json') for i in IDS]))
    stats = [read(root/(stage+'.lock.json')) for stage in ('fits','supports','routes')]
    stats.append(dict(elapsed=time.time()-start,peak=torch.cuda.max_memory_reserved(),
                      forwards=rt.forwards,generations=previous+rt.generations))
    runtime = {k:[r[k] for r in stats] for k in ('forwards','generations','elapsed','peak')}
    assert sum(runtime['forwards'])<=100000 and sum(runtime['generations'])<=600
    freeze(root/'anonymous.json',dict(prereg=REG,cases=cases,runtime=runtime,
           checked=dict(native=28,selected=14,locality=28,max_gap=max(tested),decodings=len(decodes.records))))
    freeze(root/'results.lock.json',dict(answers=digest(root/'answers.lock.json'),
           release=digest(root/'anonymous.json')))
    print('COMPLETE',len(cases),len(decodes.records),rt.forwards,flush=True)
