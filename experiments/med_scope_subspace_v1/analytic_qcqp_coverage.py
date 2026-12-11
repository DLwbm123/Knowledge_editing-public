"""Matched protection-coverage intervention on a separate development panel."""
from collections import defaultdict
from pathlib import Path

from .analytic_mdu_pilot import TRAIN_FAMILIES
from .analytic_qcqp_scale import (ARCHIVES, contrast, file_for, fixed_task, image, prepare,
                                  runtime_for, score, train_one)
from .finalize_expansion import split_independent
from .g0_t1g import digest, norm, read, save

ARMS = ('N0', 'D0', 'N2', 'D2')
METRIC_COUNT = 7
COMPARISONS = (('N0','N2'), ('D0','D2'), ('N0','D0'), ('N2','D2'),
               ('mdu','N0'), ('mdu','D0'), ('mdu','N2'), ('mdu','D2'))


def caps(arm):
    return [.001]*5 + [.0005]*(2 + int(arm[-1]))


def bind(root):
    job = read(root/'job.json')
    out = root/'1'
    out.mkdir(exist_ok=True)
    catalog = Path(job['catalog'])
    panel = read(catalog/'panel.json')
    roster = read(file_for(catalog,'train'))
    excluded = set().union(*(image(item) for location in job['prior_development']
                             for item in read(file_for(Path(location),'train'))))
    closed = read(Path(job['closed_panel']))
    assert closed['n'] == 20 and closed['eval'] == panel['eval']
    excluded.update(sha for idx in closed['selected'] for sha in image(roster[idx]))
    for lane in range(2):
        for event in read(catalog/str(lane)/'screen.private.json'):
            if any(m.get('exact') is False and not m.get('cap') for m in event['measurements']):
                excluded.update(image(roster[event['index']]))

    bank = Path(read(catalog/'job.json')['bank'])
    manifest = Path(read(bank/'layout.json')['expansion'])
    assert digest(manifest) == panel['expansion']
    plan = read(manifest)
    draft = read(manifest.parent/'expansion.private.json')
    reviewed = read(manifest.parent/'llm_review'/'results.private.json')['negative']['decisions']
    selected = [idx for idx,_ in job['coverage_roster']]
    assert len(selected) == len(set(selected)) == 5
    images = {roster[idx]['bundle']['native']['image_sha256'] for idx in selected}
    assert len(images) == len(selected)
    assert not (excluded | set(plan['protected_image_sha256'])) & images
    originals = [r for r in plan['rows'] if r['source_sha256'] in images
                 and r['owner'] in plan['stage1_owners']
                 and r['role'] in {'train_ind','hold_ind','cal_ind'}]
    candidates = [r for r in draft['negatives'] if r['image_sha256'] in images
                  and reviewed.get(r['review_id']) == 'independent']
    pools = defaultdict(list)
    for row, role in split_independent(candidates,originals):
        if role == 'train':
            pools[row['owner']].append(row)

    archives = []
    for name in ARCHIVES:
        archive = Path(job['outputs'])/name/'run/MDU'
        rows = {r['task']['order']:r for r in read(archive/'TRAIN_SOURCE_BOUND_PRIVATE.json')}
        locks = {r['order']:r for r in read(archive/'TOKEN_LOCK.private.json')['records']}
        states = read(archive/'STATE_BINDING.private.json')
        assert states['status'] == 'STATE_BINDING_PASS'
        archives.append((archive,rows,locks,states['initial_digests']))

    items = []
    for idx, positions in job['coverage_roster']:
        entry = roster[idx]
        bundle = entry['bundle']
        owner = bundle['owner']
        native = bundle['native']
        counts = panel['counts'][idx]
        assert counts['fit_ind'] == 2 and counts['hold_ind'] and counts['held'] == 2
        assert counts['official'] and not image(entry) & excluded
        positives = [native,*bundle['fit']]
        original = bundle['train_ind']
        assert len(positives) == 5 and len(original) == 2
        hard = next(r for r in entry['train'] if r['family'] == TRAIN_FAMILIES[1])
        assert hard['answer'].strip() == native['answer'].strip()
        pool = sorted(pools[owner],key=lambda r:r['query_id'])
        assert [r['id'] for r in original] == [f"{owner}-{r['query_id']}" for r in pool[:2]]
        assert len(positions) == len(set(positions)) == 2 and min(positions) >= 2
        extra = []
        for pos in positions:
            row = pool[pos]
            tokens = row['base_continuation']['raw_token_ids']
            assert row['image_sha256'] == native['image_sha256'] and 0 < len(tokens) < 1024
            extra.append(dict(original[0], id=f"{owner}-{row['query_id']}",
                              question=row['question'], answer=row['gold_answer'],base_tokens=tokens))
        role_questions = {norm(r['question']) for r in [*positives,*original,*entry['train']]}
        assert len({norm(r['question']) for r in extra} - role_questions) == 2
        assert all(r['image_sha256'] == native['image_sha256'] for r in [*positives,*original,*extra,hard])
        assert all(r['role'] == 'train_ind' and r['relation'] == 'independent' and r['base_tokens']
                   for r in [*original,*extra])
        _, rows, locks, initial = next(a for a in archives
                                     if (a[0]/'weights'/f'{owner}_MDU.pt').is_file())
        linked, lock = rows[owner], locks[owner]
        assert lock['status'] == 'TOKEN_BOUND' and len(lock['views']) == 5
        assert {(r['question'],r['reference'].strip(),r['image_sha256']) for r in linked['source_rows']} == {
                (r['question'],r['answer'].strip(),r['image_sha256']) for r in positives}
        items.append(dict(bundle=bundle,hard=hard,extra=extra,task=linked['task'],rows=linked['source_rows'],
                          token_lock=lock,initial=initial[str(owner)]))
    save(out/'train.private.json',items)
    save(out/'panel.json',dict(prereg=job['prereg'],train=digest(out/'train.private.json'),
                               eval=panel['eval'],selected=selected,n=len(items)))
    print('COVERAGE_BOUND', len(items), flush=True)


def fit(root,lane):
    out = root/'1'
    job = read(root/'job.json')
    items = read(file_for(out,'train'))
    runtime = runtime_for(out,job,350000,0)
    for idx in range(lane,len(items),2):
        item = items[idx]
        print('SOURCE_START',idx+1,flush=True)
        for extra_count in (0,2):
            protected = item['bundle']['train_ind'] + item['extra'][:extra_count]
            run_item = dict(item,bundle=dict(item['bundle'],train_ind=protected))
            setup = prepare(runtime,run_item)
            assert [r['role'] for r in setup[-1]] == ['native']+['fit']*4+['train_ind']*(2+extra_count)
            for method in ('N','D'):
                arm = f'{method}{extra_count}'
                info = out/f'fit{idx}.{arm}.json'
                if info.is_file():
                    assert read(info)['state'] == digest(out/f's{idx}.{arm}.pt')
                    continue
                train_one(runtime,run_item,setup,out,idx,method,block=10,refresh=True,assess=fixed_task,
                          train_caps=caps(arm),metric_count=METRIC_COUNT,state_arm=arm)
    assert runtime.generations == 0


def lock(root):
    out = root/'1'
    states = []
    for idx in range(read(out/'panel.json')['n']):
        group, metric = {}, set()
        for arm in ARMS:
            trace = read(out/f'fit{idx}.{arm}.json')
            state = digest(out/f's{idx}.{arm}.pt')
            assert trace['train_caps'] == caps(arm)
            assert trace['state'] == state and len(trace['trace']) == 160
            assert all(v <= cap+1e-9 for v,cap in zip(trace['terminal_kl'],caps(arm),strict=True))
            metric.add(trace['fixed_metric'])
            group[arm] = state
        assert len(metric) == 1, 'The original Fisher metric changed between arms'
        states.append(group)
    save(out/'weights.lock.json',dict(panel=digest(out/'panel.json'),states=states))


def collect(root):
    out = root/'1'
    cases = [read(out/f'case{i}.json') for i in range(read(out/'panel.json')['n'])]
    contrasts = {f'{b}_vs_{a}':contrast(cases,a,b) for a,b in COMPARISONS}
    save(out/'result.json',dict(status='COMPLETE',n=len(cases),arms=ARMS,cases=cases,comparisons=contrasts))
    print('COVERAGE_COMPLETE', len(cases), flush=True)


def run(mode,root,lane):
    if mode in ('bind','lock','collect'):
        {'bind':bind,'lock':lock,'collect':collect}[mode](root)
    elif mode == 'fit':
        fit(root,lane)
    elif mode == 'score':
        score(root,'1',lane)
    else:
        raise ValueError(mode)
