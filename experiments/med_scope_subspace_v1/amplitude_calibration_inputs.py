"""Build label-free records only after sealing all training-side statistics."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .amplitude_calibration_core import REG, local_path
from .prefix_budget150 import read,save,digest,norm
from .runtime import load


def validated(root):
    locked=read(root/'trained.json')
    rows=load(root/'locked.pt')
    state={i:{k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in row.items()} for i,row in rows.items()}
    assert locked['reg']==REG and digest(state)==locked['digest']
    return rows,locked['digest']


def prompt(q,k):
    path=local_path(q['image_path'])
    return dict(id=k,image_sha256=q['image_sha256'],image_path=str(path),question=q['question'],
                dataset=q.get('dataset','query'))


def assemble(root):
    training,binding=validated(root)
    paths=read(root/'paths.json')
    seen={k for t in training.values() for k in t['seen']}
    sources={t['source'] for t in training.values()}
    records=read(root.parent/'med-mdu150-v1-20261105/run/MDU/BANK_INPUTS_PRIVATE.json')['records']
    bank={sha256(t['consumer_id'].encode()).hexdigest():t for t in records}
    rows=[]
    for record in read(root/'roster.json'):
        k=record['key']
        original=bank[k]
        q=original['query']
        assert digest(q['query_id'])==record['query']
        assert original['route']['activated'] and original['effective_expert']==original['route']['logical_edit_id']
        assert digest([q['image_sha256'],norm(q['question'])]) not in seen
        rows.append(dict(**record,prompt=prompt(q,k),route=original['effective_expert']))
    counts=Counter()
    for q in read(Path(paths['cross'])):
        if q['role']!='n3_eval':
            continue
        assert q['image_sha256'] not in sources
        assert q['group']==training[q['owner']]['source']
        k=digest(['cross',q['id']])
        rows.append(dict(key=k,kind='N3',prompt=prompt(q,k),index=q['owner']))
        counts['N3']+=1
    assert len({v['key'] for v in rows})==len(rows)==986 and counts['N3']==363
    assert Counter(x['kind'] for x in rows)==dict(T2G=571,T2L=52,N3=363)
    record=dict(rows=rows,training=binding,reg=REG)
    save(root/'inputs.json',dict(**record,lock=digest(record)))
    print('BOUND',len(rows),len(sources),len(seen))


def inputs(root):
    frozen=read(root/'inputs.json')
    check=frozen.pop('lock')
    assert digest(frozen)==check and frozen['reg']==REG
    return frozen['rows'],check
