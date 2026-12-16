"""Roles and masks for the eight-image, training-only correction study.

No historic endpoint effects, official questions or evaluation files are used.
Indices are positions in the earlier private training registry, starting at 0.
"""
from pathlib import Path
from hashlib import sha256
import json

from experiments.med_mdu_v2_admission_v1.freeze_data import norm
from .fisher_risk_run import training_keys, norm as registry_norm
from .sequence_mass_data import read, freeze, digest

REGISTRY = 'ddae6ca650b78f759bf6e90996fe5542a529ccce45b6b947257080be9388c1ad'
PROBES = '1432aebd5f2ff3b7921ccbc211d61be3413b0fa346a2f9960bcefa4127f44a3a'
EXTRAS = '3a9c0926ac4cbbf839ee1cb1516739b9e6e5f44ce50cf4e90c420115ecdb7a17'
GROUPS = {
    '0-1': ((2,), (3,), (4, 5)),
    '0-3': ((2,), (3,), (4,)),
    '0-4': ((2, 3), (6,)),
    '1-0': ((2,), (3, 4), (5,), (7,)),
    '1-1': ((2, 4), (3,), (5,), (7,)),
    '1-2': ((2,), (3,)),
    '1-3': ((2,), (3,), (4,), (5,)),
    '1-4': ((2,), (3, 4), (5,)),
}
GRID = (.0005, .00025, .000125, 0.)
BUDGET = .001


def canonical(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def fold(sets, h):
    """An entire semantic group and the contextual family stay out of each fit."""
    held = sets[h]
    rows = [z for j, members in enumerate(sets) if j != h for z in members]
    single = sets[(h+1) % len(sets)][0]
    return dict(sparse=[(single, 0)],
                cross=[(z, k) for z in rows for k in (0, 1, 2)],
                style=[(z, 3) for z in rows],
                topic=[(z, k) for z in held for k in (0, 1, 2)],
                both=[(z, 3) for z in held])


def audit(out, prior, extra_dir, separate):
    legacy = out/'medical-proposition146-v133-20261027/run'
    qual = out/'medtrace-source-answer-audit-v1-20261009/run/private'
    med = read(legacy/'INPUTS_FROZEN.json')
    basis = [q['row'] for q in read(qual/'SEMANTIC_QUALIFICATION.json')['rows']
             if q['row']['audit_role'] == 'BASIS' and q['correct']]
    assert len(basis) == 61
    assert all(basis[m['index']]['query_id'] == m['row']['query_id'] for m in med['mapping'])
    assert {q['query_id'] for q in basis} == (
        {m['row']['query_id'] for m in med['mapping']} | {q['query_id'] for q in med['unmapped']})
    assert digest(prior/'registry.private.json') == read(prior/'registry.lock.json')['registry'] == REGISTRY
    records = read(prior/'registry.private.json')
    assert list(records) == list(GROUPS)
    view = Path(read(prior/'job.json')['previous'])
    source = Path(read(view/'job.json')['previous'])
    cfg = read(Path(read(source/'job.json')['parent'])/'job.json')
    old = [Path(cfg[k])/str(i) for i, k in enumerate(('old', 'new'))]
    assert read(view/'items.lock.json')['items'] == digest(view/'items.private.json')
    cases = read(view/'items.private.json')
    allowed = training_keys(cfg, source, {r['image']['owner'] for r in cases.values()})
    action = Path(read(source/'job.json')['action'])
    bank = Path(read(action/'job.json')['bank'])
    manifest = Path(read(bank/'layout.json')['expansion'])
    pool = read(manifest.parent/'expansion.private.json')['negatives']
    labels = read(manifest.parent/'llm_review/results.private.json')['negative']['decisions']
    assert digest(extra_dir/'train.private.json') == read(extra_dir/'train.lock.json')['training'] == EXTRAS
    supplements = read(extra_dir/'train.private.json')
    assert digest(separate/'train.private.json') == read(separate/'train.lock.json')['training']
    avoid = {q['bundle']['native']['image_sha256'] for q in read(separate/'train.private.json')}
    assert len(avoid) == 20
    avoid.update(b['image_sha256'] for b in basis)
    seen = set()
    rows, ledger, panel = [], [], []
    for i, (tag, groups) in enumerate(GROUPS.items()):
        p, j = map(int, tag.split('-'))
        folder = old[p]
        assert read(folder/'weights.lock.json')['panel'] == digest(folder/'panel.json')
        assert read(folder/'panel.json')['train'] == digest(folder/'train.private.json')
        item = read(folder/'train.private.json')[j]
        r = records[tag]
        case = cases[tag]
        b = item['bundle']
        own, img = b['owner'], b['native']['image_sha256']
        assert own == r['owner'] == case['image']['owner'] and img == case['image']['image_sha256']
        assert img not in seen | avoid and item['initial'] == r['initial']
        seen.add(img)
        assert item['rows'] == med['source_rows'][str(own)]
        assert [q['audit_role'] for q in item['rows']] == ['NATIVE'] + ['FIT']*4
        assert sorted(q['question'] for q in item['rows']) == sorted(q['question'] for q in [b['native'], *b['fit']])
        assert set(b) == {'owner', 'native', 'fit', 'train_ind'}
        assert item['hard']['role'] == 'train_eq' and item['hard']['family'] == 'modal_train'
        assert norm(item['hard']['answer']) == norm(b['native']['answer'])
        earlier = item.pop('extra', [])
        assert len(earlier) == p*2 and len(b['train_ind']) == 2
        assert r['contents'][:2] and [q['original'] for q in r['contents'][:2]] == b['train_ind']
        assert [q['original'] for q in r['contents'][2:2+2*p]] == earlier
        extra = []
        for n, row in enumerate(b['train_ind']):
            forms = case['train'][n+1]
            assert row['question'].strip() == forms[0]
            for v, text in enumerate((forms[1], forms[3])):
                q = dict(row, question=text, answer='', id=f'guard-{i}-{n}-{v}')
                q.pop('base_tokens')
                if p:
                    ref = supplements[j]['extra'][2*n+v]
                    assert (ref['question'], ref['owner'], ref['image_sha256']) == (text, own, img)
                    q['base_tokens'] = ref['base_tokens']
                    q['id'] = ref['id']
                extra.append(q)
        item['extra'] = extra
        train = [b['native'], *b['fit'], item['hard'], *b['train_ind'], *extra]
        assert all(q['owner'] == own and q['image_sha256'] == img for q in train)
        prompts = {norm(q['question']) for q in train}
        assert len(prompts) == 12
        pos = [dict(b['native'], question=q[3], id=f'p-{i}-{q[2]}')
               for q in case['queries'] if q[0:2] == ['pos', 0]]
        assert len(pos) == 3 and [q[2] for q in case['queries'][:3]] == [0, 1, 2]
        prompts.update(norm(q['question']) for q in pos)
        assert len(prompts) == 15
        eligible = {z for g in groups for z in g}
        info, candidates = [], {}
        for z, ent in enumerate(r['contents']):
            v = ent['original']
            q = norm(v['question'])
            assert v['owner'] == own and v['image_sha256'] == img
            assert (own, img, registry_norm(v['question'])) in allowed
            assert v['role'] == 'train_ind' and v['relation'] == 'independent'
            if z < 2 or ent['related']:
                assert z not in eligible
                continue
            rec, = [a for a in pool if a['owner'] == own and a['image_sha256'] == img
                    and norm(a['question']) == q]
            assert labels[rec['review_id']] == 'independent'
            assert rec['role'] in ('train', 'excluded_unresolved')
            assert (ent['slot'] == 'neg') == (v in earlier)
            info.append(dict(position=z, draft_train=rec['role'] == 'train',
                             prior_other_guard=v in earlier, used=z in eligible))
            forms = [v, *ent['views']]
            assert len(forms) == 4
            for y in forms:
                assert y['image_sha256'] == img and y['owner'] == own and y['base_tokens']
                assert norm(y['question']) not in prompts
                prompts.add(norm(y['question']))
            if z in eligible:
                candidates[str(z)] = forms
            else:
                assert (tag, z) == ('1-1', 6)
        assert set(map(int, candidates)) == eligible
        for h in range(len(groups)):
            mask = fold(groups, h)
            assert set(mask['sparse']) <= set(mask['cross'])
            a = [k for role in ('cross', 'style', 'topic', 'both') for k in mask[role]]
            assert len(set(a)) == len(a) == len(eligible)*4
        ledger.append(dict(image=i+1, groups=groups, earlier_support_topics=1 if i == 0 else 2,
                           audit=info))
        forbidden = sorted(prompts | {norm(q[3]) for q in case['queries']} |
                           {norm(text) for forms in case['train'] for text in forms})
        panel.append(item)
        rows.append(dict(candidates=candidates, pos=pos, forbidden=forbidden))
    all_rows = [v for l in ledger for v in l['audit']]
    assert len(all_rows) == 31 and sum(v['used'] for v in all_rows) == 30
    assert sum(v['prior_other_guard'] for v in all_rows) == 10
    assert sum(v['draft_train'] for v in all_rows) == 5
    assert sum(len(q) for q in GROUPS.values()) == 25
    return panel, rows, ledger


def bind(root):
    job = read(root/'job.json')
    panel, rows, ledger = audit(*[Path(job[k]) for k in ('outputs', 'previous', 'extra', 'separate')])
    proposals = read(root/'probe.private.json')
    assert len(proposals) == 8 and canonical(proposals) == PROBES
    for p, r in zip(proposals, rows, strict=True):
        assert len(set(map(norm, p))) == len(p) == 8
        assert not set(map(norm, p)).intersection(r.pop('forbidden'))
    freeze(root/'input.private.json', panel)
    freeze(root/'groups.private.json', rows)
    freeze(root/'ledger.json', ledger)
    freeze(root/'input.lock.json', dict(prereg=job['prereg'], job=digest(root/'job.json'),
           **{k:digest(root/(k+'.json')) for k in ('input.private', 'groups.private', 'ledger', 'probe.private')}))
