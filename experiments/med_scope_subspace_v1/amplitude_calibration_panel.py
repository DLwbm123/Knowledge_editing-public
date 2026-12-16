from collections import Counter,defaultdict
from hashlib import sha256
from .prefix_budget150_score import bank,read,digest
from .first_response_review import write_once


def historical(ledger,prior,work):
    consumers,scores,qids,roles = bank(ledger)
    owner={v['T0'][0]:int(k) for k,v in roles.items()}
    assert len(owner)==150
    members=defaultdict(list)
    for k in range(1,151):
        for role in ('T2G','T2L'):
            for q in roles[str(k)][role]:
                if q in qids:
                    members[q].append([k,role])
    planned, metadata={},{}
    checks=read(prior)['rows']
    for q,assigned in members.items():
        r=consumers['MDU150',q]
        m=consumers['MED',q]
        assert r['route']==m['route'] and r['route']['activated']
        selected=r['route']['logical_edit_id']
        key=sha256(r['consumer_id'].encode()).hexdigest()
        assert key not in planned
        tag=assigned[0][1]
        assert all(t==tag for _,t in assigned)
        assert checks[key]['query']==digest(q) and checks[key]['mdu']==r['key']
        planned[key]=dict(key=key,kind=tag,query=digest(q),index=owner[selected])
        metadata[key]=dict(owners=[o for o,_ in assigned],old=r['key'],med=m['key'])
    assert Counter(v['kind'] for v in planned.values())==dict(T2G=571,T2L=52)
    assert sum(map(len,members.values()))==625
    work.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_once(work/'roster.json',list(planned.values()))
    write_once(work/'members.json',metadata)
    return len(planned)
