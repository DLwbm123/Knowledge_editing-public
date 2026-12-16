"""Private-to-anonymous binding for the post-lock report. No GPU or text export."""
from hashlib import sha256

from .prefix_budget150_score import bank, digest, read

REG='911d678b890b2dc308fad7fb454d7bb16286db47'
PARENT='bfe4411b319be89f2dd1d6416e6ce078b0d53761'


def export(ledger,previous,delta):
    prior=read(previous/'joined.private.json')
    src=read(delta/'delta.private.json')
    assert src['reg']==REG and prior['reg']==PARENT and src['previous']==prior['lock']
    assert len(src['lock'])==64 and set(src['rows'])==set(prior['rows'])
    co,scores,_,roles=bank(ledger)
    t0=[]
    for owner,c in src['t0'].items():
        q,=roles[owner]['T0']
        assert c['query']==digest(q)
        h=co['MDU150',q]
        assert sha256(h['consumer_id'].encode()).hexdigest()==c['consumer']
        assert c['key']==h['key']
        t0.append((scores[c['key']]['core_correct'],c['cap']))
    assert len(t0)==150
    rows=[]
    unrepresented=[]
    for i,k in enumerate(sorted(prior['rows'],key=lambda t:digest(['public',t,PARENT])),1):
        item=prior['rows'][k]
        modes=src['rows'][k]
        assert set(modes)==set(item['results'])
        for mode,w in modes.items():
            p=item['results'][mode]
            assert w['index']==p['index'] and w['parent']==p['action']['scale']
            if w['no_independent']:
                unrepresented.append([i,mode])
            if w['parent']==1.:
                assert set(w['scales'].values())=={1.}
                continue
            assert 'different' not in w,'Review distinct responses under hidden arm IDs before export'
            numeric={k:v for k,v in w.items() if k not in ('index',)}
            rows.append(dict(query=i,route=mode,**numeric))
    status=dict(events=len(t0),original_core=sum(a is True for a,c in t0),unknown=sum(a is None for a,c in t0),
                original_cap=sum(c for a,c in t0),identical=len(t0))
    return dict(registration=REG,parent=PARENT,t0=status,stats=src['stats'],actions=rows,
                no_independent=unrepresented)


def stratification(ledger,previous,metrics,audit):
    """Descriptive only. Bind the old A1 lineage and A3 behavior after sealing."""
    import json
    co,scores,qids,roles=bank(ledger)
    eligible={q for r in roles.values() for q in r['T2G'] if q in qids}
    spectrum={v['query']:v['variant'] for v in map(json.loads,metrics.open()) if v['role']=='T2G'}
    assert set(spectrum)==eligible and len(spectrum)==571
    semantic={v['q']:v for v in read(audit/'labels.private.json')['labels']}
    responses={v['q']:v['class'] for v in read(audit/'response_behavior.private.json')['labels']
               if v['arm']=='MDU150'}
    assert len(semantic)==272 and len(responses)==72
    assert all(spectrum[q]==v['type'] for q,v in semantic.items())
    assert all(not scores[co['MDU150',q]['key']]['core_correct'] for q in responses)
    prior=read(previous/'joined.private.json')
    ids={k:i for i,k in enumerate(sorted(prior['rows'],key=lambda t:digest(['public',t,PARENT])),1)}
    rows=[]
    for q in eligible:
        m=co['MDU150',q]
        key=sha256(m['consumer_id'].encode()).hexdigest()
        assert prior['rows'][key]['group']=='T2G'
        rows.append([ids[key],spectrum[q],semantic.get(q,{}).get('judge'),responses.get(q)])
    return sorted(rows)
