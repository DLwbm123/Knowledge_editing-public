"""Join archived references and answers only after all greedy generations are sealed."""
from collections import defaultdict
from pathlib import Path

from .amplitude_calibration_core import REG as FIRST
from .amplitude_calibration_inputs import inputs as old_inputs
from .amplitude_calibration_queue import size
from .matched_response_export import identifiers,references
from .matched_response_inputs import check_inputs,material
from .matched_response_score import score
from .prefix_budget150 import digest,norm,read,save
from .scope_free_core import REG
from .scope_free_decode import LOCAL
from .scope_free_fit import check_fit,folders
from .scope_free_policy import roster


def resources(root):
    usage={}
    for stage,n in [('train',150),('policy',2459),('decode',2459)]:
        done=read(root/f'{stage}.exit.json')
        assert done['code']=={'5':0,'6':0} and done['done']==done['all']==n
        workers={}
        work=[]
        for slot in (5,6):
            row=read(root/f'{stage}.{slot}.end.json')
            assert row['reg']==REG
            work.extend(row['completed'])
            workers[str(slot)]=dict(n=len(row['completed']),peak=row['peak'],requests=row['gen'],
                                    seconds=row['elapsed'])
        resume={}
        recovered=root/'recovered.json'
        if stage=='decode' and recovered.exists():
            note=read(recovered)
            assert note['reg']==REG
            receipts=read(root/'sealed.json')['receipts']
            for j,key in note['previous'].items():
                assert receipts[int(j)-1]==key
            work.extend(map(int,note['previous']))
            resume=dict(recovered=len(note['previous']),prior_last_progress_seconds=note['prior_seconds'],
                        first_attempt_worker_stats_available=False)
        assert sorted(work)==list(range(1,n+1))
        usage[stage]=dict(workers=workers,seconds=done['seconds'],**resume)
    return dict(stages=usage,bytes_before_export=size(root),elapsed=done['elapsed'])


def metrics(outcome,route,owner,targets,reference,other,tag,lookup):
    a=outcome['arms']['A']
    metrics={}
    texts={}
    for k,answer in outcome['arms'].items():
        text=norm(answer['raw'])
        m=dict(cap=answer['cap'],same_a=answer['ids']==a['ids'],same_a_text=answer['raw']==a['raw'],
               source_hit=text==targets[owner],copied=route is not None and text==targets[route],
               payload=texts.setdefault(answer['raw'],len(texts)+1))
        if reference is not None:
            m.update(score(tag,answer['raw'],reference,other))
        if lookup is not None:
            m['match']=[arm for arm,old in lookup.items() if old==answer['raw']]
        if outcome['kl'] is not None:
            base=outcome['base']
            m.update(kl=outcome['kl'][k],same_base=answer['ids']==base['ids'],
                     same_base_text=answer['raw']==base['raw'])
        metrics[k]=m
    return {k:x for k,x in metrics.items() if k=='A' or x!=metrics['A']}


def collect(root):
    data,lock=roster(root)
    actions=read(root/'decisions.json')
    outputs=read(root/'sealed.json')
    for proof in (actions,outputs):
        assert proof['reg']==REG and proof['lock']==lock and len(proof['receipts'])==2459
    _,train=check_fit(root)
    assert data['training']==digest(train)
    first,_,matched=folders(root)
    older,old_lock=old_inputs(first)
    recent,recent_lock=check_inputs(matched)
    assert (old_lock,recent_lock)==(data['legacy'],data['matched'])
    source,hold,cross=material(root,first)
    targets={i:norm(t['reference']) for i,t in source.items()}
    evidence=read(root/'evidence.json')
    assert digest(evidence)==train['evidence']
    evidence_match=sum(norm(x)==targets[int(k)] for k,x in evidence.items())
    archived=read(first/'joined.private.json')
    assert archived['lock']==digest(read(first/'sealed.json'))
    scores=archived['scoring']
    public={k:i for i,k in enumerate(sorted([r['key'] for r in older],
            key=lambda k:digest(['public',k,FIRST])),1)}
    topology=read(root/'topology.json')
    owners=defaultdict(list)
    original={}
    for tag,num,route,edit,selected,image in topology:
        owners[(num,route)].append((tag,edit,selected,image))
        if tag=='T2G':
            original[str(num)]=(edit,selected,image)
    assert len(original)==571
    ids,images=identifiers(older,public,source,original)
    inverse={v:k for k,v in ids.items()}
    seen={}
    pair_text=defaultdict(dict)
    records=[]
    for j,row in enumerate(data['rows'],1):
        n=row['position']
        q=row['prompt']
        tag=row['kind']
        step=read(root/'policy'/f'{j}.json')
        decoded=read(root/'decode'/f'{j}.json')
        assert digest(decoded)==outputs['receipts'][j-1]
        assert digest(step)==actions['receipts'][j-1]==decoded['step']
        assert step['binding']==decoded['binding']==digest([lock,row])
        assert set(decoded['outcomes'])==set(step['decisions'])
        uid=seen.setdefault((q['image_sha256'],norm(q['question'])),len(seen)+1)
        legacy=row['source']=='legacy'
        parent=older[n-1] if legacy else recent['rows'][n-1]
        assert dict(parent['prompt'],id=q['id'])==q
        for mode,route in step['routes'].items():
            sid=str(route)
            decision=step['decisions'][sid]
            result=decoded['outcomes'][sid]
            assert (result['kl'] is not None)==(tag in LOCAL)
            metadata=dict(input=uid,mode=mode,selected=ids.get(route),reason=decision['reason'],
                          admit=decision['admit'],op=decision['op'],scale=decision['scale'])
            match=decision.get('match')
            if match is not None:
                metadata.update(literal=match['literal'],support=match['score'],
                                cutoff=decision['threshold'],lex=match['lex'],context=match['context'])
            ref=other=lookup=None
            if legacy:
                num=public[parent['key']]
                metadata['query']=num
                assigned=owners[num,mode]
                assert assigned
                if tag in ('T2G','T2L'):
                    item=scores[parent['key']]
                    assert item['question']==q['question']
                    ref=item['reference']
                    lookup=item['outputs']
                    assert result['arms']['A']['raw']==lookup['A']
                else:
                    assert tag=='N3'
            else:
                assert mode=='r0'
                metadata['prior_index']=n
                edit=ids[parent['owner']]
                old=None
                if tag=='format_t2g':
                    old=older[parent['prior']-1]
                    edit,_,_=original[str(parent['query'])]
                    metadata.update(query=parent['query'],original_open=parent['original_open'])
                owner=inverse[edit]
                img=images[source[owner]['image_sha256']]
                assigned=[(tag,edit,ids.get(route),img)]
                if tag not in LOCAL:
                    ref,other,positive=references(parent,source[owner],hold,old,scores)
                    if tag=='cond':
                        pairs=pair_text[parent['item']]
                        same={k:pairs.setdefault(x['raw'],len(pairs)+1) for k,x in result['arms'].items()}
                        metadata.update(pair=parent['item']+1,positive=positive,pair_text=same)
                elif tag in ('n5a','hold_ind'):
                    question=(hold if tag=='hold_ind' else cross)[parent['item']]
                    assert question['owner']==owner and question['question']==q['question']
                    if tag=='n5a':
                        question,=[x for x in hold if x['id']==question['parent']]
                    ref=question['answer']
            for group,code,chosen,img in assigned:
                owner=inverse[code]
                assert chosen==metadata['selected'] and img==images[source[owner]['image_sha256']]
                if tag not in ('n5b','N3'):
                    assert source[owner]['image_sha256']==q['image_sha256']
                if legacy:
                    assert group==archived['rows'][parent['key']]['group']
                records.append(dict(**metadata,edit=code,image=img,group=group,
                    arms=metrics(result,route,owner,targets,ref,other,tag,lookup)))
    assert len(records)==2824 and len(seen)==data['unique']
    keep={k:train[k] for k in ('hits','samples','distinct','thresholds','floor')}
    summary=dict(registration=REG,calibration=keep,evidence_match=evidence_match,
                 unique_inputs=data['unique'],exposures=data['exposures'],usage=resources(root),
                 work=outputs['report'],records=records)
    from .scope_free_verify import check
    summary['verification']=check(root)
    save(root/'indicators.json',summary)
    print('EXPORTED',len(records),len(seen),outputs['report'])
