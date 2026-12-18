"""Join blinded labels after action and generation seals. Export no questions, answers or original IDs."""
from pathlib import Path
from statistics import median
from collections import defaultdict

from .distribution_challenge import twins

from .amplitude_calibration_inputs import inputs as originals
from .blind_scope_core import ARMS,hit,tidy,select
from .blind_scope_run import inputs
from .blind_scope_review import REG,check_clock
from .prefix_budget150 import read,save,digest,norm
from .response_certificate_train import origin
from .scope_direction_policy import roster
from .scope_free_queue import stable_usage


def proof(root,tag,lock):
    seal=read(root/(tag+'.json'))
    assert seal['reg']==REG and seal['lock']==lock
    return seal['receipts']


def pack(action,result,targets,reference):
    a=result['answers']['A']
    base=result['base']
    flags={}
    texts=set(tidy(y) for y in targets)
    for k,ans in result['answers'].items():
        same=a['raw']==ans['raw']
        delta=result['delta'][k]
        assert k!='A' or delta==0.
        assert base or k=='A'
        flags[k]=dict(ok=None if reference is None else hit(ans,reference),
                      copy=tidy(ans['raw']) in texts,same_a=same,delta=delta,
                      cap=ans['cap'],n=len(ans['ids']),
                      lost_base=bool(base and a['raw']==base['raw'] and ans['raw']!=base['raw']))
    d=action['d']
    fields=('visual','hard','suffix','same','target','N','Q','C','peer','own','rivals','cost')
    return dict(choice=action['choice'],step={k:d[k] for k in fields},
                feature=action['f'],arms={k:dict(flags[v]) for k,v in action['choice'].items()},
                prefix=None if base is None else len(base['ids']),base_cap=bool(base and base['cap']))


def export(root):
    check_clock(root)
    info,lock=inputs(root)
    seal=proof(root,'sealed',lock)
    decisions=proof(root,'decisions',lock)
    labels=read(root/'labels.private.json')
    assert digest(labels)==info['labels'] and digest(read(root/'verdict.private.json'))==info['review']
    rows=labels['items']
    uids={t:k+1 for k,t in enumerate(sorted({r['pair'] for r in rows if r['pair']}))}
    images={t:k+1 for k,t in enumerate(sorted({r['image'] for r in rows}))}
    old=origin(root)
    prev,oldlock,trained=roster(old)
    assert oldlock==info['parent']
    out=read(old/'sealed.json')
    first=old
    for _ in range(16):
        if (first/'paths.json').exists():
            break
        first=origin(first)
    refs,_=originals(first)
    gold=read(first/'joined.private.json')
    assert gold['lock']==digest(read(first/'sealed.json'))
    raw=read(origin(old)/'indicators.json')['records']
    supp={r['index']:r for r in raw if r['mode']=='r0'}
    from .runtime import load
    from .matched_response_export import identifiers
    from .amplitude_calibration_core import REG as FIRST
    tasks=load(root.parent/'med150-v1-20261027/run/retained/MED150.pt')['tasks']
    source={t['order']:t['native'] for t in tasks}
    public={k:i for i,k in enumerate(sorted([q['key'] for q in refs],
            key=lambda k:digest(['public',k,FIRST])),1)}
    records={str(t['query']):(t['edit'],t['selected'],t['image']) for t in raw if t['group']=='T2G'}
    mapping,_=identifiers(refs,public,source,records)
    inverse={edit:i for i,edit in mapping.items()}
    hold=[r for r in read(Path(read(first/'paths.json')['training']))['rows'] if r['role']=='hold_ind']
    events,extra=[],[]
    paired_text={}
    # Post-lock audit for the unexpectedly low exact match on non-target questions.
    panel=root.parent/(root/'parent').read_text().strip()/'review_clean'
    candidates={r['id']:r for r in read(panel/'candidates.private.json')}
    binding={(v['image'],v['question'],v['owner']):v for v in candidates.values()}
    lengths=defaultdict(list)
    for j,row in enumerate(info['rows'],1):
        act=read(root/'policy'/f'{j}.json')
        res=read(root/'decode'/f'{j}.json')
        assert digest(res)==seal[j-1] and digest(act)==res['action']==decisions[j-1]
        assert act['binding']==res['binding']==digest([lock,row])
        assert act['choice']==select(act['d'],act['f'],trained['training'])
        if row['old'] is not None:
            ix=row['old']
            v=supp[ix]
            past=read(old/'decode'/f'{ix}.json')
            assert digest(past)==out['receipts'][ix-1]
            o=past['outcomes'][str(act['i'])]
            assert o['arms']['A']['raw']==res['answers']['A']['raw']
            assert o['arms']['A']['ids']==res['answers']['A']['ids']
            b=res['answers']['B']
            matches=[]
            if v['group']=='T2G':
                assert prev['rows'][ix-1]['source']=='legacy'
                ref=refs[prev['rows'][ix-1]['position']-1]
                assert row['prompt']['question']==ref['prompt']['question']
                entry=gold['scoring'][ref['key']]
                assert res['answers']['A']['raw']==entry['outputs']['A']
                matches=[k for k in ('A','B','P') if entry['outputs'].get(k)==b['raw']]
            else:
                assert o['base']['ids']==res['base']['ids'] and abs(o['kl']['A']-res['before'])<1e-7
            owner=act['i']
            assert mapping[owner]==v['selected']
            selected=source[owner]['reference']
            source_target=source[inverse[v['edit']]]['reference']
            loss=False
            if v['group']!='T2G':
                assert v['group']=='direct_ind'
                candidates={r['answer'] for r in hold if r['owner']==inverse[v['edit']]
                            and row['prompt']['question'].endswith(r['question'])}
                assert len(candidates)==1
                answer=candidates.pop()
                loss=norm(res['answers']['A']['raw'])==norm(answer)!=norm(b['raw'])
            extra.append(dict(index=ix,match=matches,delta=res['delta']['B'],
                copy=norm(b['raw'])==norm(selected),source_hit=norm(b['raw'])==norm(source_target),loss=loss,
                lost_base=res['answers']['A']['raw']==res['base']['raw']!=b['raw']))
            continue
        label=rows[j-1]
        assert row['prompt']['image_sha256']==label['image']
        item=pack(act,res,label['answers'],label['reference'])
        # Additional post-lock diagnostics only. Never expose raw answers or identities.
        expert=None if act['i'] is None else source[act['i']]['reference']
        for k,a in item['choice'].items():
            item['arms'][k]['selected_copy']=expert is not None and tidy(res['answers'][a]['raw'])==tidy(expert)
        key=label['queue']+('_pos' if label['positive'] else '_neg')
        ref=tidy(label['reference'])
        answer=tidy(res['answers']['A']['raw'])
        assert ref
        lengths[key].append((len(ref),len(answer),ref in answer,
                 res['answers'][act['choice']['C']]['raw']==res['answers'][act['choice']['D']]['raw']))
        if label['pair']:
            owner,=label['owners']
            v=binding[label['image'],row['prompt']['question'],owner]
            mother=candidates[v['parent']]
            assert label['reference']==(v['source_answer'] if label['positive'] else mother['reference'])
            assert any(v['question']==twins(v['source_question'],mother['question'],z)[int(not label['positive'])]
                       for z in (True,False))
            suffix=row['prompt']['question'].splitlines()[-1]
            is_first=suffix in ('只回答第一个问题。','Answer only the first question.')
            assert is_first or suffix in ('只回答第二个问题。','Answer only the second question.')
            item['asked_first']=is_first
            paired_text[j]={k:tidy(res['answers'][item['choice'][k]]['raw']) for k in ARMS}
        events.append(dict(item,index=j,queue=label['queue'],pair=uids.get(label['pair']),
                     positive=label['positive'],cluster=images[label['image']],
                     route='off' if act['i'] is None else ('source' if act['i'] in label['owners'] else 'other')))
    assert len(events)==len(rows)
    for pid in uids.values():
        left,right=[v for v in events if v['pair']==pid]
        assert left['asked_first']!=right['asked_first']
        for k in ARMS:
            same=paired_text[left['index']][k]==paired_text[right['index']][k]
            left['arms'][k]['same_pair']=right['arms'][k]['same_pair']=same
    forms={}
    for key,vs in lengths.items():
        gold,pred,contained,same=zip(*vs)
        forms[key]=dict(n=len(vs),gold_chars=median(gold),a_chars=median(pred),
                        contains_gold=sum(contained),same_cd=sum(same))
    stages={}
    for name in ('policy','decode'):
        ends=[read(root/f'{name}.{s}.end.json') for s in (5,6)]
        assert sorted(t for e in ends for t in e['completed'])==list(range(1,len(info['rows'])+1))
        tally=read(root/f'{name}.exit.json')
        assert tally['done']==tally['all']==len(info['rows']) and tally['code']=={'5':0,'6':0}
        stages[name]=dict(seconds=tally['seconds'],workers=[dict(slot=e['slot'],n=len(e['completed']),
                            seconds=e['seconds'],peak=e['peak'],calls=e['calls'],forwards=e['forwards'])for e in ends])
    result=dict(registration=REG,prior=prev['reg'],records=events,supplement=extra,review=labels['audit'],
                forms=forms,usage=stages,elapsed=read(root/'decode.exit.json')['elapsed'],bytes_before_export=stable_usage(root))
    save(root/'release.json',result)
    print('EXPORTED',len(events),len(extra),flush=True)
