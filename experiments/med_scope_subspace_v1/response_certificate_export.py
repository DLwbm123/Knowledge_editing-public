"""Private-to-anonymous binding for the post-lock report. No GPU or text export."""
from hashlib import sha256

from .prefix_budget150_score import bank, digest, read

REG='f64c826f09623e0c1b4ddefa7be19bd817534395'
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
    for i,k in enumerate(sorted(prior['rows'],key=lambda t:digest(['public',t,PARENT])),1):
        item=prior['rows'][k]
        modes=src['rows'][k]
        assert set(modes)==set(item['results'])
        for mode,w in modes.items():
            p=item['results'][mode]
            assert w['index']==p['index'] and w['parent']==p['action']['scale']
            if w['parent']==1.:
                assert set(w['scales'].values())=={1.}
                continue
            assert 'different' not in w,'Review distinct responses under hidden arm IDs before export'
            numeric={k:v for k,v in w.items() if k not in ('index',)}
            rows.append(dict(query=i,route=mode,**numeric))
    status=dict(events=len(t0),original_core=sum(a is True for a,c in t0),unknown=sum(a is None for a,c in t0),
                original_cap=sum(c for a,c in t0),identical=len(t0))
    return dict(registration=REG,parent=PARENT,t0=status,stats=src['stats'],actions=rows)
