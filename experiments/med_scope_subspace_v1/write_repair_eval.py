"""One evaluation after locking every training decision. No adaptive selection."""
from collections import Counter
from pathlib import Path
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .counterfactual_read_eval import T1
from .directional_views_data import norm
from .runtime import load
from .sequence_mass_data import digest, freeze, read, edit_sequence
from .sequence_mass_eval import measure
from .task_cone20_release import verify_raw
from .task_cone20_summary import METHODS, NEG, PANEL
from .write_repair_fit import bank_for, IDS
from .write_repair_correct import ARMS, chosen


def clean_hit(raw,reference):
    cap=len(raw['tokens'])>=128
    assert cap or raw['eos']
    answer=norm(raw['answer'])
    return bool(not cap and answer and answer==norm(reference))


def main_metrics(raw,q,role,prior,groups,value):
    seq=tuple(raw['tokens'])
    cap=len(seq)>=128
    assert seq and (cap or raw['eos'])
    hit=clean_hit(raw,q['answer']) if role not in NEG or role=='hold' else None
    out=dict(hit=hit,cap=cap,group=groups.setdefault(seq,len(groups)))
    if role in NEG:
        same=not cap and list(seq)==q['base_tokens']
        lost=prior['med']['same'] and not same
        damaged=role=='hold' and (prior['med']['hit'] or prior['mdu']['hit']) and not hit
        assert (value is None)==(prior['med']['kl'] is None)
        delta=None if value is None else value-prior['med']['kl']
        passed=delta is not None and delta<=.001 and not (lost or damaged or cap)
        out.update(kl=value,delta=delta,same=same,new_change=lost,damaged=damaged,passes=passed)
    return out


def bind(root):
    (cfg,old,panel,_,),gate,choices=chosen(root)
    assert gate['advance']
    answers=read(old/'answers.lock.json')
    assert digest(old/'answers.lock.json')==read(old/'results.lock.json')['answers']
    assert answers['questions']==digest(old/'evaluation.lock.json')
    assert read(old/'evaluation.lock.json')['questions']==digest(old/'evaluation.private.json')
    records=read(old/'evaluation.private.json')
    assert Counter(t['role'] for g in records for t in g)==PANEL
    assert len(answers['files'])==598 and len(records)==20
    bank=bank_for(old)
    events=bank/'events.private.json'
    assert digest(events)==read(bank/'lock.json')['digest']==read(bank/'complete.json')['lock']
    extra=read(events)
    groups={}
    for i in IDS:
        native=panel[i]['bundle']['native']
        rows=[]
        for q in extra:
            if q['owner']!=native['owner'] or q['role'] not in ('T1G','owner_n3_eval'):
                continue
            assert q['image_sha256']!=native['image_sha256']
            assert q['question']==native['question']
            if q['role']=='T1G':
                label,=[k for k in T1 if k in Path(q['original_image_path']).stem]
            else:
                label=q['cross_label']
            # No reference text, historical score, alternate routing or answer
            # selection is passed to the auxiliary decoder.
            fields=('id','question','image_path','image_sha256','dataset','owner')
            rows.append(dict(role=label,row={f:q[f] for f in fields}))
        assert len(rows)==7 and all(sum(r['role']==l for r in rows)==1 for l in T1)
        groups[str(i)]=rows
    assert Counter(x['role'] for g in groups.values() for x in g)==dict(
        cross_conflict=5,cross_aligned=8,cross_nogold=5,**dict.fromkeys(T1,6))
    freeze(root/'aux.private.json',groups)
    freeze(root/'evaluation.lock.json',dict(choices=digest(root/'choices.lock.json'),
          previous=digest(old/'answers.lock.json'),bank=digest(events),aux=digest(root/'aux.private.json')))
    return cfg,old,panel,choices,answers,records,groups


def states(root,rt,i,owner,choice):
    nets={}
    fingerprints={}
    def add(arm,fpath,fp):
        state=load(fpath)
        assert rt.state_digest(state)==fp
        fingerprints[arm]=fp
        if fp not in nets:
            nets[fp]=rt.expert(owner,state).requires_grad_(False)
    for arm in ('BV','U'):
        add(arm,root/f's{i}.{arm}.pt',read(root/f'check{i}.{arm}.json')['fingerprint'])
    fingerprints['A']=fingerprints['U']
    for arm in ARMS:
        if choice[arm]['accepted']:
            add(arm,root/f'choice{i}.{arm}.pt',choice[arm]['fingerprint'])
        else:
            fingerprints[arm]=fingerprints['U']
    return nets,fingerprints


def run_once(root,rt,i,j,seal,row,keys,nets,negative):
    """Merge identical weights only. Never use the generated answer to select a writer."""
    path=root/f'decode{i}-{j}.private.json'
    if not path.exists():
        raw={fp:decode(rt,row,nets[fp]) for fp in keys}
        costs=dict.fromkeys(keys)
        if negative and keys:
            result=measure(rt,row,{fp:nets[fp] for fp in keys})
            if result is not None:
                costs=result[3]
        freeze(path,dict(seal=seal,index=i,position=j,raw=raw,costs=costs))
    r=read(path)
    assert (r['seal'],r['index'],r['position'])==(seal,i,j)
    assert set(r['raw'])==set(r['costs'])==set(keys)
    return r['raw'],r['costs'],digest(path)


@torch.no_grad()
def run(root):
    start=time.time()
    cfg,old,panel,choices,answers,records,groups=bind(root)
    rt=runtime_for(root,cfg,10000,1000)
    seal=digest(root/'evaluation.lock.json')
    files=[]
    main,aux=[],[]
    for i in IDS:
        b=panel[i]['bundle']
        native=b['native']
        nets,fp=states(root,rt,i,b['owner'],choices[i])
        offset=sum(map(len,records[:i]))
        for j,row in enumerate(records[i]):
            q=row['row']
            f=old/f'e{i}-{j}.private.json'
            assert digest(f)==answers['files'][offset+j]
            saved=read(f)
            assert saved['seal']==answers['questions']
            assert q['owner']==b['owner'] and q['image_sha256']==native['image_sha256']
            ev=saved['event']
            assert (ev['index'],ev['role'],ev['number'])==(i,row['role'],row['number'])
            hist=saved['states']
            assert hist['med']==panel[i]['initial']
            assert all(hist[a]==fp[a] for a in ('BV','U'))
            verify_raw(saved,q)
            if j==0:
                assert ev['role']=='native'
                y=edit_sequence(saved)
            keys=sorted({fp[a] for a in ARMS}-set(hist.values()))
            if all(fp[a]==fp['U'] for a in ARMS):
                continue
            raw,costs,receipt=run_once(root,rt,i,j,seal,q,keys,nets,ev['role'] in NEG)
            files.append(receipt)
            known={hist[a]:saved['raw'][a] for a in METHODS}
            past=ev['arms']
            old_kl={hist[a]:past[a]['kl'] for a in METHODS}
            clusters={tuple(saved['raw'][a]['tokens']):past[a]['group'] for a in METHODS}
            now={}
            for arm in ARMS:
                name=fp[arm]
                response=known[name] if name in known else raw[name]
                value=old_kl[name] if name in old_kl else costs[name]
                now[arm]=main_metrics(response,q,ev['role'],past,clusters,value)
                if ev['role']=='probe':
                    now[arm]['matches']=response['tokens']==y
                if ev['role'] in ('native','fit','practice'):
                    assert now[arm]['hit']
            main.append(dict(index=i,role=ev['role'],number=ev['number'],arms=now))
        for j,row in enumerate(groups[str(i)]):
            raw,_,receipt=run_once(root,rt,i,100+j,seal,row['row'],sorted(nets),nets,False)
            files.append(receipt)
            out={}
            for arm in ('BV','A',*ARMS):
                answer=raw[fp[arm]]
                out[arm]=dict(hit=clean_hit(answer,native['answer']) if row['role'] in T1 else None,
                              target=answer['tokens']==y,cap=len(answer['tokens'])>=128)
            aux.append(dict(index=i,number=j,role=row['role'],arms=out))
        print('EVALUATED',i+1,len(main),len(aux),rt.generations,flush=True)
        del nets
    rt.budget()
    assert len(aux)==42
    freeze(root/'answers.lock.json',dict(files=files,seal=seal))
    freeze(root/'paired.json',dict(main=main,aux=aux))
    freeze(root/'results.lock.json',dict(answers=digest(root/'answers.lock.json'),
            paired=digest(root/'paired.json'),forwards=rt.forwards,generations=rt.generations,
            peak=torch.cuda.max_memory_reserved(),elapsed=time.time()-start))
    print('SEALED',len(main),len(aux),flush=True)
