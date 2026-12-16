"""Construct the two fixed panels from historic CORE, then strip answers and roles."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys

from .prefix_budget150_score import bank, digest, read


REG = '78c2ff7b78fe4abfcdbceb4d7c80f3158da94e06'


def panel(folder, locked):
    consumers, scores, _, roles = bank(folder)
    archived = read(locked)
    owner = {g['T0'][0]:int(n) for n,g in roles.items()}
    assert len(owner) == 150
    src = archived['source']
    selected, pairs = {}, Counter()
    for j in range(1,151):
        for qid in roles[str(j)]['T2G']:
            if ('MED',qid) not in consumers:
                continue
            m,u = (consumers[a,qid] for a in ('MED','MDU150'))
            assert m['route']==u['route'] and u['route']['activated']
            assert m['consumer_id']==u['consumer_id']
            key = sha256(u['consumer_id'].encode()).hexdigest()
            old = archived['rows'][key]
            assert old['query']==digest(qid) and (old['med'],old['mdu'])==(m['key'],u['key'])
            route = u['route']['logical_edit_id']
            ok = owner[route]==j
            me,mu = (scores[t['key']]['core_correct'] for t in (m,u))
            assert type(me)==type(mu)==bool
            pairs[me,mu,ok]+=1
            if not mu and (me or not ok):
                continue
            assert key not in selected
            selected[key] = dict(owner=j,source=src[str(j)],med=me,correct=mu,
                                 index=owner[route],anchor=digest(route),query=digest(qid),key=key)
    assert sum(pairs.values())==571 and pairs[False,False,True]==69
    assert pairs[False,False,False]==10 and len(selected)==557
    bad = [e for e in selected.values() if not e['correct']]
    assert len({a['source'] for a in bad})==58 and len({a['owner'] for a in bad})==60
    assert sum(e['correct'] and not e['med'] for e in selected.values())==46
    # Disjoint experts, balance both error and control loads without timing/outcome feedback.
    by = {}
    for e in selected.values():
        by.setdefault(e['index'],[]).append(e)
    shards = [[],[]]
    n = [0,0]
    for owner in sorted(by, key=lambda j:(-sum(not r['correct'] for r in by[j]),-len(by[j]),j)):
        group = by[owner]
        errors = sum(not e['correct'] for e in group)
        side = min(range(2), key=lambda i:((n[i] if errors else 0),len(shards[i]),i))
        shards[side].extend(group)
        n[side] += errors
    for it in shards:
        it.sort(key=lambda e:(e['correct'], e['index'],e['key']))
    job = dict(reg=REG, batches=[[{k:v[k] for k in ('key','query','anchor','index')} for v in it] for it in shards])
    return selected,job


def main():
    out = Path(sys.argv[3])
    out.mkdir(mode=0o700,exist_ok=True,parents=True)
    selected,j = panel(Path(sys.argv[1]),Path(sys.argv[2]))
    (out/'roles.json').write_text(json.dumps(selected))
    (out/'panel.json').write_text(json.dumps(dict(job=j,lock=digest(j))))
    for i,rows in enumerate(j['batches'],5):
        print(i,len(rows),len({t['index'] for t in rows}),sum(not selected[t['key']]['correct'] for t in rows))


if __name__=='__main__':
    main()
