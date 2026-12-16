"""Late join of a locked selector with frozen historical score identities."""
from .prefix_budget150 import read, digest, records, save, REG
from .runtime import load


def export(root):
    job = read(root / 'job.json')
    seal = read(root / 'results.lock.json')
    o = job['outputs']
    from pathlib import Path
    o = Path(o)
    selected = read(root / 'choices.json')
    assert seal['prereg'] == REG and digest(selected) == seal['choices']
    tasks = load(o / 'med150-v1-20261027/run/retained/MED150.pt')['tasks']
    ids = {}
    source = {x['order']:ids.setdefault(x['native']['image_sha256'], len(ids)) for x in tasks}
    assert len(source) == 150 and len(ids) == 129
    for i, q, eid, a, u in records(o):
        row = selected[i]
        def key(answer):
            return digest(dict(protocol='MEDPROP_SMALL4_CORE_FULL_SOURCE_V1',
                               model='gpt-6-astra', reasoning='medium', question=q['question'],
                               gold_answer=a['binding']['input']['reference'],
                               raw_base_answer=answer['raw_answer']))
        row.update(query=digest(q['query_id']), med=key(a['R0']), mdu=key(u),
                   change=a['R0']['raw_token_ids'] != u['raw_token_ids'],
                   cap_med=a['at_cap'], cap_mdu=u['at_cap'])
    save(root/'join.private.json', dict(rows=selected, source=source,
         run={k:seal[k] for k in ('seconds','forwards','generations','peak_allocated')}))
    print('LINKS', len(selected), len(source))
