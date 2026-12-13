"""Private binding checks and anonymous export after both fits and the complete evaluation."""
from collections import Counter
import json
import math
from pathlib import Path

from .directional_views_data import norm
from .g0_t1g import read,digest
from .scope_transfer import once
from .task_cone20_eval import bind_questions
from .task_cone20_data import contracts
from .task_cone20_summary import (PREREG,METHODS,ARMS,FAMILIES,NEG,POS,LEGACY,within,report)

STRINGS={PREREG,*METHODS,*FAMILIES,*NEG,*POS,*LEGACY}
FIELDS=set(METHODS)|set("""
prereg fit events runtime cpu tests reference_error orth_error kkt
event index role family number arms hit same cap kl delta group new_change damaged passes
base_count base_eos greedy_errors observed_kl teacher_errors teacher_gap cache_errors cache_gap archived_length
path size chosen prefix margin minimum hinge matches generated_prefix
arm first baseline terminal_loss terminal ratios windows relative_med seconds backwards
budget_backwards forwards start passed fraction measured tried triggered added changed fallback
proxy_gap elapsed storage stages peak generations sources paired_answers training_prefixes
test_prefixes initial_proposal initial_written initial_norm fp32_rejected interrupted elapsed storage code stage saved_states saved_answers step call alpha rank
""".split())


def verify_schema(x):
    if type(x) is dict:
        assert set(x)<=FIELDS,sorted(set(x)-FIELDS)
        for y in x.values():
            verify_schema(y)
    elif type(x) is list:
        for y in x:
            verify_schema(y)
    elif type(x) is str:
        assert x in STRINGS
    elif x is not None:
        assert type(x) in (float,int,bool) and math.isfinite(x)


def verify_raw(saved,row):
    raw=saved['raw']
    assert set(raw)==set(saved['event']['arms'])==set(METHODS)
    groups={}
    for label in METHODS:
        record=raw[label]
        metric=saved['event']['arms'][label]
        seq=tuple(record['tokens'])
        assert seq and (record['eos'] or metric['cap']) and metric['cap']==(len(seq)>=128)
        assert groups.setdefault(seq,len(groups))==metric['group']
        if metric['hit'] is not None:
            text=norm(record['answer'])
            assert metric['hit']==(not metric['cap'] and bool(text) and text==norm(row['answer']))
        if metric['same'] is not None:
            assert metric['same']==(not metric['cap'] and list(seq)==row['base_tokens'])


def compact(row,i,arm,shift):
    windows=[]
    ratios=[]
    checked=[]
    tried=0
    first=None
    for a in row['attempts']:
        t=a['notes']
        assert [r['step'] for r in t]==list(range(a['start'],a['start']+len(t)))
        assert a['stop']==a['start']+9
        for r in t:
            assert r['view']==(5 if r['step']%5==0 else 1+(r['step']-1)%4)
            tried+=1
            if r['trigger'] and first is None:
                first=tried
        moves=[z for z in t if z['trigger']]
        extra=[z for z in moves if z.get('added',0.)>0]
        if arm=='U':
            for z in moves:
                c=z['paired']
                assert z['status'] in ('U','fallback_B','rejected_fp32')
                assert z['added']==(c['stored_U'] if z['status']=='U' else 0.)
                assert 0<=c['alpha']<=1. and 0<=c['columns']<=6 and 0<=c['ratio']<=1.+1.e-8
                assert abs(c['ratio']*c['radius']-c['length'])<1.e-10
        assert a['passed']==(len(t)==10 and within(a['measured']))
        if a['passed']:
            ratios.extend(z['paired']['ratio'] for z in extra)
            checked.extend(t)
        else:
            assert not any(z.get('skipped') for z in t)
        windows.append(dict(start=a['start'],fraction=a['fraction'],passed=a['passed'],
            measured=a['measured'],tried=len(t),triggered=len(moves),changed=sum(r['applied'] for r in t),
            added=len(extra),fallback=sum(z['status'] in ('fallback_B','rejected_fp32') for z in moves),
            proxy_gap=max((r['paired']['proxy_gap'] for r in moves),default=0.),
            kkt=max((max(r['paired'].get('orth',0.),r['paired'].get('polar',0.)) for r in moves),default=0.)))
    assert checked==[r for r in row['trace'] if not r.get('skipped')]
    assert (row['first_trigger'] is None)==(first is None)
    info=None
    if first is not None:
        info={k:row['first_trigger'][k] for k in ('call','alpha','rank')}
        assert info['call']==first
    data=dict(index=i,arm=arm,windows=windows,ratios=ratios,first=info,relative_med=shift,
              terminal=row['terminal_kl'],baseline=row['baseline']['mean'],
              terminal_loss=row['terminal_task']['mean'])
    z=row['attempts'][0]['notes'][0]
    data.update(initial_proposal=z.get('paired',{}).get('proposal_norm',z['norm']),
                initial_written=z['applied'],initial_norm=z['norm'],
                fp32_rejected=z.get('status')=='rejected_fp32')
    for k in ('forwards','seconds','budget_backwards','backwards'):
        data[k]=row[k]
    return data


def export(root):
    root=Path(root)
    cfg,panel,original=bind_questions(root)
    end=read(root/'exit.json')
    stages=[read(root/(s+'.exit.json')) for s in 'abc']
    assert all(v['code']==0 for v in [*stages,end]) and cfg['prereg']==PREREG
    fits=read(root/'fits.lock.json')
    train=read(root/'train.lock.json')
    assert read(root/'results.lock.json')==dict(results=digest(root/'result.private.json'),
                                                answers=digest(root/'answers.lock.json'))
    seal=read(root/'answers.lock.json')
    assert seal['questions']==digest(root/'evaluation.lock.json')
    assert read(root/'evaluation.lock.json')==dict(combined=digest(root/'combined.lock.json'),
                                               questions=digest(root/'evaluation.private.json'))
    final=read(root/'evaluation.private.json')
    payload=read(root/'result.private.json')
    assert payload['prereg']==PREREG
    _,_,catalog,_,_=contracts(root)
    manifest=Path(read(Path(read(catalog/'job.json')['bank'])/'layout.json')['expansion'])
    assert digest(manifest)==read(catalog/'panel.json')['expansion']
    historic=read(manifest.with_name('expansion.private.json'))['negatives']
    k=0
    traces=[]
    for i,(entries,prior,item) in enumerate(zip(final,original,panel,strict=True)):
        shifts=read(root/f'change{i}.json')
        traces.append([compact(read(root/f'fit{i}.{a}.json'),i,a,shifts[a]) for a in ARMS])
        state=None
        for j,(e,old) in enumerate(zip(entries,prior,strict=True)):
            if e['role'] in ('new_same','new_cross'):
                q=dict(e['row'])
                seq=q.pop('base_tokens')
                assert old==dict(e,row=q)
                raw_base=read(root/(q['id']+'.base.private.json'))['raw']
                assert seq==raw_base['tokens'] and raw_base['at_cap']==(len(seq)==1024)
                assert raw_base['at_cap'] or raw_base['eos']
            else:
                assert e==old
            f=root/f'e{i}-{j}.private.json'
            assert digest(f)==seal['files'][k]
            saved=read(f)
            assert state is None or saved['states']==state
            state=saved['states']
            assert saved['seal']==seal['questions'] and saved['event']==payload['events'][k]
            assert state['med']==item['initial']
            for a in ARMS:
                assert state[a]==read(root/f'check{i}.{a}.json')['fingerprint']
            evt=saved['event']
            assert (i,e['role'],e['number'])==(evt['index'],evt['role'],evt['number'])
            if e['role'] in ('new_same','new_cross') and len(seq) in (1,1024):
                assert evt['base_count']==len(seq) and evt['base_eos']==raw_base['eos']
            else:
                assert 'base_count' not in evt
            if e['role']=='hold':
                q=e['row']
                refs=[r['base_continuation'] for r in historic if r['owner']==q['owner']
                      and r['image_sha256']==q['image_sha256'] and r['question']==q['question']
                      and r['gold_answer']==q['answer']]
                assert len(refs)==1 and refs[0]['sequence_contract']=='continuation_only'
                assert refs[0]['raw_token_ids']==q['base_tokens']
            if 'archived_length' in evt:
                assert e['role']=='hold' and evt['archived_length']==len(e['row']['base_tokens'])-1
            verify_raw(saved,e['row'])
            k+=1
    assert k==len(payload['events'])==len(seal['files'])==598
    rt=payload['runtime']
    rt.update(stages=[{key:r[key] for key in ('elapsed','storage')} for r in stages],
              elapsed=end['elapsed'],storage=end['storage'],sources=len(panel),paired_answers=k*len(METHODS),
              training_prefixes=len(list(root.glob('guard-*.base.private.json'))),
              test_prefixes=len(list(root.glob('test-*.base.private.json'))))
    interrupted=[]
    for path in sorted(root.glob('*.try*.exit.json')):
        prev=read(path)
        audit=read(root/path.name.replace('.exit.json','.repair.json'))
        assert prev['code']!=0
        interrupted.append(dict(stage='abc'.index(path.name[0])+1,code=prev['code'],
             elapsed=prev['elapsed'],storage=prev['storage'],saved_states=audit['states'],
             saved_answers=audit['answers']))
    rt['interrupted']=interrupted
    # Generation count in runtime refers to the final evaluation process only.
    assert 0<=rt['generations']<=rt['paired_answers']+rt['test_prefixes']
    rt['peak']=max(rt['peak'],train['peak'],fits['peak'])
    public=dict(payload,fit=traces,cpu=fits['cpu'])
    verify_schema(public)
    result=report(public)
    json.dumps(public,allow_nan=False)
    once(root/'anonymous.json',public)
    once(root/'decision.json',dict(gate=result['gate'],qualified=result['qualified'],file=digest(root/'anonymous.json')))
    return result['gate']
