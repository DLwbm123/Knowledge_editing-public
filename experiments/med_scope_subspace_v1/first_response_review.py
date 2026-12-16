"""Private locked-output join, blinded deduplication and content-free score export.

The only new decisions are supplied by the reviewer after the two generation
receipts are complete. No model, medical labels or answer strings are public.
"""
from collections import Counter
import json
from pathlib import Path
import sys
import unicodedata

from .first_response_data import REG, panel
from .prefix_budget150_score import bank, read, digest
from .question_span150_score import legacy


ARMS = 'ABCD'


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def contract(question, reference, raw):
    return digest(dict(protocol='MEDPROP_SMALL4_CORE_FULL_SOURCE_V1',
                       model='gpt-6-astra', reasoning='medium', question=question,
                       gold_answer=reference, raw_base_answer=raw))


def write_once(path, obj):
    if path.exists():
        assert read(path) == obj, 'different data already frozen'
    else:
        with path.open('x') as f:
            json.dump(obj, f, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
            f.write('\n')


def join(ledger, be, prior, work):
    roles, plan = panel(ledger, prior)
    assert roles == read(work/'roles.json')
    assert read(work/'panel.json') == dict(job=plan, lock=digest(plan))
    frozen = read(work/'frozen.private.json')
    assert frozen['reg'] == REG and len(frozen['lock']) == 64
    assert set(frozen['rows']) == set(roles)
    cards = frozen['stats']['cards']
    assert [cards[k]['generated'] for k in '56'] == [1116, 1112]
    consumers, scores, _, _ = bank(ledger)
    left = read(ledger/'BASELINE.private.json')['decisions']
    right = read(ledger/'DECISIONS.json')['decisions']
    assert all(left[k]['core_correct'] == right[k]['core_correct'] for k in left.keys() & right.keys())
    extra = legacy(ledger, be, consumers, scores)
    archive = read(prior)['rows']
    pending, decisions = {}, {}
    for k, row in frozen['rows'].items():
        assert row['query'] == archive[k]['query'] == roles[k]['query']
        assert set(row['responses']) == set(ARMS)
        q, ref = row['question'], row['reference']
        for arm in ARMS:
            output = row['responses'][arm]
            h = contract(q, ref, output['raw'])
            assert output['cap'] == (output['n'] == 1024)
            if arm == 'A':
                assert h == archive[k]['mdu'] and scores[h]['core_correct'] == roles[k]['correct']
            if h in scores and type(scores[h]['core_correct']) is bool:
                decisions[h] = ['ledger', scores[h]['core_correct']]
            elif type(extra.get(h)) is bool:
                decisions[h] = ['legacy', extra[h]]
            else:
                entry = dict(question=q, reference=ref, candidate=output['raw'])
                assert pending.setdefault(h, entry) == entry
    # An opaque, deterministic shuffle independent of the arm, cohort and label.
    order = sorted(pending, key=lambda k: digest(['blind', REG, k]))
    packet = [dict(id=i, **pending[h]) for i, h in enumerate(order, 1)]
    write_once(work/'blind.json', packet)
    write_once(work/'review.lock.json', dict(frozen=digest(frozen), packet=digest(packet),
                                             history=digest(decisions)))
    return roles, frozen, decisions, order, digest(packet)


def export(ledger, be, prior, work):
    roles, frozen, history, order, lock = join(ledger, be, prior, work)
    review = read(work/'decisions.private.json')
    assert review['packet'] == lock
    assert set(review['labels']) == {str(i) for i in range(1, len(order) + 1)}
    decisions = dict(history)
    for i, h in enumerate(order, 1):
        value = review['labels'][str(i)]
        assert type(value) in (bool, type(None)) and h not in decisions
        decisions[h] = ['blind' if value is not None else 'unknown', value]
    # Group numbers only support paired resampling. Never emit original identifiers.
    sources, edits, payloads, events = {}, {}, {}, []
    joint_error = []
    for k in sorted(roles, key=lambda j: digest([REG, 'event', j])):
        meta = roles[k]
        row = frozen['rows'][k]
        geom = row['geometry']
        answers = row['responses']
        a = answers['A']
        entry = dict(image=sources.setdefault(meta['source'], len(sources)+1),
                     edit=edits.setdefault(meta['owner'], len(edits)+1),
                     routed_owner=meta['index']==meta['owner'],
                     old_med=meta['med'], old_mdu=meta['correct'], arms={})
        for arm in ARMS:
            output = answers[arm]
            h = contract(row['question'], row['reference'], output['raw'])
            source, core = decisions[h]
            entry['arms'][arm] = dict(
                payload=payloads.setdefault(h, len(payloads)+1), origin=source,
                core=core, cap=output['cap'],
                exact=normalize(output['raw']) == normalize(row['reference']),
                first=output['first'] != a['first'], suffix=not output['suffix_same'],
                changed=output['tokens'] != a['tokens'])
        joint_error.append(geom['max_error'])
        entry['native_over_query'] = round(geom['anchor']/geom['actual'], 8)
        entry['cosine'] = round(geom['cosine'], 8)
        events.append(entry)
    assert len(payloads) == len(decisions)
    return dict(registration=REG, stats=frozen['stats'], max_geometry_error=max(joint_error),
                unique_by_origin=dict(Counter(d[0] for d in decisions.values())), events=events)


if __name__ == '__main__':
    action = sys.argv[1]
    args = list(map(Path, sys.argv[2:6]))
    if action == 'blind':
        print('Unmatched unique texts:', len(join(*args)[3]))
    elif action == 'export':
        write_once(Path(sys.argv[6]), export(*args))
    else:
        raise ValueError(action)
