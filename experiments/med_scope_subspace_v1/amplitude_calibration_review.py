"""Private, post-seal adjudication. Export anonymous indicators, never text or keys."""
from collections import Counter
from pathlib import Path

from .first_response_review import contract, write_once
from .prefix_budget150_score import bank, digest, read
from .question_span150_score import legacy

REG = 'bfe4411b319be89f2dd1d6416e6ce078b0d53761'


def blind(ledger, be, first, work):
    frozen=read(work/'joined.private.json')
    assert frozen['reg']==REG and len(frozen['lock'])==64
    previous=read(first/'blind.json')
    labels=read(first/'decisions.private.json')
    assert labels['packet']==digest(previous)
    old_review={contract(v['question'],v['reference'],v['candidate']): labels['labels'][str(v['id'])]
                for v in previous}
    assert len(old_review)==18
    co,scores,_,_=bank(ledger)
    extra=legacy(ledger,be,co,scores)
    earlier=read(first/'frozen.private.json')['rows']
    members=read(work/'members.json')
    assignments,pool={},{}
    assert set(frozen['scoring'])==set(members) and len(members)==623
    for k,r in frozen['scoring'].items():
        q,ref=r['question'],r['reference']
        if k in earlier:
            old=earlier[k]
            assert (old['question'],old['reference'])==(q,ref)
            assert all(old['responses'][a]['raw']==r['outputs'][a] for a in 'AB')
        for tag,text in r['outputs'].items():
            h=contract(q,ref,text)
            v=scores.get(h,{}).get('core_correct')
            if tag=='A':
                assert h==members[k]['old'] and type(v) is bool
            if type(v) is bool:
                assignments[h]=('ledger',v)
            elif type(extra.get(h)) is bool:
                assignments[h]=('legacy',extra[h])
            elif type(old_review.get(h)) is bool:
                assignments[h]=('earlier_blind',old_review[h])
            else:
                x=dict(question=q,reference=ref,candidate=text)
                assert pool.setdefault(h,x)==x
    order=sorted(pool,key=lambda h:digest([REG,'review',h]))
    packet=[dict(id=i,**pool[h]) for i,h in enumerate(order,1)]
    write_once(work/'blind.json',packet)
    write_once(work/'review.lock.json',dict(packet=digest(packet),old=digest(assignments),join=digest(frozen)))
    return frozen,members,scores,assignments,order,digest(packet)


def render(ledger, be, first, work):
    frozen,members,scores,assignments,order,packet=blind(ledger,be,first,work)
    final=read(work/'decisions.private.json')
    assert final['packet']==packet and set(final['labels'])=={str(i) for i in range(1,len(order)+1)}
    for i,h in enumerate(order,1):
        v=final['labels'][str(i)]
        assert type(v) in (bool,type(None)) and h not in assignments
        assignments[h]=('blind' if v is not None else 'unknown',v)
    images,edit_ids,payloads={},{},{}
    def code(table,key):
        return table.setdefault(key,len(table)+1)
    from hashlib import sha256
    co,_,_,_=bank(ledger)
    be_scores={sha256(r['consumer_id'].encode()).hexdigest():scores[co['BE',q]['key']]['core_correct']
               for (arm,q),r in co.items() if arm=='MDU150'}
    clean=[]
    for i,k in enumerate(sorted(frozen['rows'],key=lambda t:digest(['public',t,REG])),1):
        row=frozen['rows'][k]
        is_core=k in members
        owners=members[k]['owners'] if is_core else [row['source']]
        for owner in owners:
            for mode,r in row['results'].items():
                action=r['action']
                result=dict(query=i,group=row['group'],route=mode,edit=code(edit_ids,owner),
                            image=code(images,frozen['edits'][str(owner)]),view=code(images,row['image']),
                            owner_selected=r['index']==owner,reason=action['reason'],scale=action['scale'],
                            direct_scale=(action['b']/action['a'] if 'a' in action else 1.),
                            projected_scale=action.get('proposed',1.),arms={})
                result['selected_edit']=None if r['index'] is None else code(edit_ids,r['index'])
                if 'score' in action:
                    result['support_score']=round(action['score'],10)
                    result['below_boundary']=action['score']<action['limit']
                if 'distance' in action:
                    result['within_image']=action['distance']<action['radius']
                if is_core:
                    item=frozen['scoring'][k]
                    result['med']=scores[members[k]['med']]['core_correct']
                    result['be']=be_scores[k]
                for tag,ans in r['arms'].items():
                    metrics={field:val for field,val in ans.items() if field not in ('hits','length','positions')}
                    metrics['source_hit']=owner in ans['hits']
                    if is_core and tag!='Base':
                        h=contract(item['question'],item['reference'],item['outputs'][tag])
                        origin,correct=assignments[h]
                        metrics.update(payload=code(payloads,h),origin=origin,core=correct)
                    result['arms'][tag]=metrics
                clean.append(result)
    assert len(payloads)==len(assignments)
    return dict(registration=REG,stats=frozen['stats'],reused=frozen['reused'],
                unique_by_origin=dict(Counter(x[0] for x in assignments.values())),events=clean)
