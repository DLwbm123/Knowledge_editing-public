"""Fit budget-projection controls before reading the sealed transfer panel."""

from collections import Counter
from pathlib import Path
import sys
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_answer_path import select_data
from .analytic_budget_projection import ARMS, MAX_STEPS, SCALES, check_projection
from .analytic_hard_budget import evaluate, generate, nonanswer
from .analytic_protection_coverage import Coverage, hold_metrics
from .g0_prepare import norm
from .g0_t1g import digest, read, save


def prior_inputs(job):
    previous = Path(job['coverage'])
    panel = previous/'panel.private.json'
    receipt = read(previous/'panel.json')
    if digest(panel) != receipt['lock']:
        raise ValueError('Protection coverage lock mismatch')
    index = read(Path(job['screen_run'])/'sealed.json')
    family = index['primary']
    if family != 'open_epistemic' or [c['wrong'] for c in index['counts'][family]] != [6, 5]:
        raise ValueError('Unexpected transfer family or denominators')
    entries = []
    for lane, entry in enumerate(read(panel)[:2]):
        bundle, screen, rows = select_data(job, lane)
        if (entry['kind'] != 'phrasing' or entry['bundle'] != bundle
                or entry['screen'] != screen or len(entry['fit']) != 2 or len(entry['hold']) != 2
                or len(rows) != lane+1):
            raise ValueError('Incompatible fitted case or protection panel')
        forbidden = [bundle['held'], bundle['native'], *bundle['fit'],
                     *bundle['train_ind'], *bundle['hold_ind'], *entry['fit'], *entry['hold']]
        train_questions = {norm(r['question']) for r in rows}
        if len(train_questions) != len(rows) or train_questions.intersection(
                norm(r['question']) for r in forbidden):
            raise ValueError('Training roles overlap')
        if any(r['image_sha256'] != bundle['native']['image_sha256']
               or norm(r['answer']) != norm(bundle['native']['answer']) for r in rows):
            raise ValueError('Unbound training view')
        entries.append(dict(entry, training=rows))
    if len(entries) != 2:
        raise ValueError('Expected two editing cases')
    return entries, index, receipt['lock']


def artifact(out, lane, arm):
    return out/f's{lane}.{arm}.pt'


def fit(out, job, entries, index, panel_digest):
    check_projection()
    runtime = runtime_for(out, job, 30000, 120)
    ledger = []
    for lane, entry in enumerate(entries):
        bundle = entry['bundle']
        med = runtime.checkpoint('MED', bundle['owner'])
        learner = Coverage(runtime, bundle, med)
        fisher, ridge = learner.fisher, learner.damping
        learner.append_constraints(entry['fit'])
        states = {}
        for arm in ARMS:
            learner.use_projection = arm == 'projected'
            learner.project_log = []
            state, trace = learner.walk_rows(entry['training'], SCALES, fine=True, max_steps=MAX_STEPS)
            assert learner.fisher is fisher and learner.damping == ridge
            if arm == 'projected':
                assert len(learner.project_log) == len(trace['iterations'])
                trace['projection'] = learner.project_log
            save(out/f'fit{lane}.{arm}.json', trace)
            path = artifact(out, lane, arm)
            with path.open('xb') as f:
                torch.save(state, f)
            restored = torch.load(path, map_location='cpu', weights_only=True)
            assert set(restored) == set(state) and all(torch.equal(v, restored[k]) for k,v in state.items())
            states[arm] = dict(digest=digest(path), accepted=sum(
                step['accepted_alpha'] is not None for step in trace['iterations']),
                iterations=len(trace['iterations']), budget=trace['budget'],
                changed=any(not torch.equal(v, med[k]) for k,v in state.items()))
            print('ARM_LOCKED', lane+1, arm, states[arm]['accepted'], flush=True)
        ledger.append(dict(lane=lane, arms=states, training_views=len(entry['training']),
                           fit_protection=len(learner.constraints)))
    save(out/'weights.lock.json', dict(prereg=job['prereg'], sealed_digest=index['digest'],
         panel=panel_digest, entries=ledger, forwards=runtime.forwards,
         generations=runtime.generations, peak_bytes=torch.cuda.max_memory_reserved(),
         locked_at=time.time()))
    print('WEIGHTS_LOCKED', flush=True)


def paired(events, old, new):
    values = [(row['arms'][old]['exact'], row['arms'][new]['exact']) for row in events]
    return dict(repairs=sum(b and not a for a,b in values), losses=sum(a and not b for a,b in values))


def evaluate_once(out, job, entries, index, panel_digest):
    lock = read(out/'weights.lock.json')
    if (lock['prereg'], lock['sealed_digest'], lock['panel']) != (job['prereg'], index['digest'], panel_digest):
        raise ValueError('Locked artifacts do not match the registered inputs')
    states = []
    for lane, weights in enumerate(lock['entries']):
        assert lane == weights['lane'] and set(weights['arms']) == set(ARMS)
        loaded = {}
        for arm in ARMS:
            path = artifact(out, lane, arm)
            assert digest(path) == weights['arms'][arm]['digest']
            loaded[arm] = torch.load(path, map_location='cpu', weights_only=True)
        states.append(loaded)
    assert len(states) == len(entries)
    if (out/'evaluation.started').exists():
        raise FileExistsError('The sealed panel has already been opened in this run')
    runtime = runtime_for(out, job, 1500, 120)

    with (out/'evaluation.started').open('x') as f:
        f.write(str(time.time()))
    manifest = Path(job['screen_run'])/'sealed.private.json'
    assert digest(manifest) == index['digest']
    sealed = read(manifest)
    assert sealed['primary'] == index['primary']
    events = [e for e in sealed['events'] if e['family'] == sealed['primary']]
    assert Counter(e['lane'] for e in events) == {0:6, 1:5}
    assert len({e['screen_id'] for e in events}) == 11
    cases = []
    for lane, (entry, loaded) in enumerate(zip(entries, states, strict=True)):
        bundle = entry['bundle']
        owner = bundle['owner']
        panel = [e for e in events if e['lane'] == lane]
        test_keys = {norm(e['row']['question']) for e in panel}
        fit_roles = [bundle['held'],bundle['native'],*bundle['fit'],*bundle['train_ind'],
                     *bundle['hold_ind'],*entry['fit'],*entry['hold'],*entry['training']]
        assert len(test_keys) == len(panel)
        assert test_keys.isdisjoint(norm(r['question']) for r in fit_roles)
        for event in panel:
            row = event['row']
            assert row['role'] == 'sealed' and row['owner'] == owner and not event['exact']
            assert row['image_sha256'] == bundle['native']['image_sha256']
            assert norm(row['answer']) == norm(bundle['native']['answer'])

        all_states = dict(med=runtime.checkpoint('MED', owner), **loaded)
        experts = {name:runtime.expert(owner,state) for name,state in all_states.items()}
        routes = runtime.frozen_routes([event['row'] for event in panel])
        rows, private = [], []
        for event in panel:
            row = event['row']
            outcomes, texts = {}, {}
            for name, expert in experts.items():
                generated = generate(runtime, row, expert)
                texts[name] = generated['text']
                outcomes[name] = dict(exact=not generated['cap'] and
                    norm(generated['text']) == norm(row['answer']), cap=generated['cap'],
                    refusal=nonanswer(generated['text'], row['answer']))
            replay = norm(texts['med']) == norm(event['result']['text'])
            rows.append(dict(arms=outcomes, r0=routes[row['id']] == owner, med_replay=replay))
            private.append(dict(row=row, answers=texts))
        save(out/f'answers{lane}.private.json', private)

        expanded = dict(bundle, hold_ind=bundle['hold_ind']+entry['hold'])
        observed = evaluate(runtime, expanded, entry['screen'], all_states, include_held=False)
        held = [r for r in observed if r['role'] == 'hold_ind']
        count = len(bundle['hold_ind'])
        per_arm = {}
        for name in experts:
            native = sum(r['arms'][name]['hit'] for r in observed if r['role'] == 'native')
            fit_hits = sum(r['arms'][name]['hit'] for r in observed if r['role'] == 'fit')
            standard = hold_metrics(held[:count],name)
            phrasing = hold_metrics(held[count:],name)
            locality = native == 1 and fit_hits == 4 and standard['passes']
            change = paired(rows, 'med', name)
            joint = locality and change['repairs'] > 0 and change['losses'] == 0
            per_arm[name] = dict(t0=native, fit=fit_hits, held=standard, phrase_held=phrasing,
                locality=locality, exact=sum(r['arms'][name]['exact'] for r in rows),
                refusal=sum(r['arms'][name]['refusal'] for r in rows),
                cap=sum(r['arms'][name]['cap'] for r in rows), delta_med=change,
                joint=joint, joint_all=joint and phrasing['passes'],
                repairs_with_locality=change['repairs'] if locality else 0)
        result = dict(case=lane+1, n=len(rows), events=rows, arms=per_arm,
                      delta_projected=paired(rows,'scalar','projected'))
        save(out/f'case{lane}.json',result)
        cases.append(result)
        print('TRANSFER_COMPLETE',lane+1,{name:a['exact'] for name,a in per_arm.items()},flush=True)
    fitting = [dict(training_views=e['training_views'], fit_protection=e['fit_protection'],
                    arms={k:{name:v for name,v in a.items() if name!='digest'} for k,a in e['arms'].items()})
               for e in lock['entries']]
    save(out/'result.json',dict(prereg=job['prereg'],gpu=7,cases=cases,fitting=fitting,
        weight_lock_verified=True, fit_forwards=lock['forwards'], fit_generations=lock['generations'],
        eval_forwards=runtime.forwards, eval_generations=runtime.generations,
        peak_bytes=max(lock['peak_bytes'],torch.cuda.max_memory_reserved())))


def main(mode, out):
    job = read(out/'job.json')
    entries,index,panel_digest = prior_inputs(job)
    if mode == 'fit':
        fit(out,job,entries,index,panel_digest)
    elif mode == 'evaluate':
        evaluate_once(out,job,entries,index,panel_digest)
    else:
        raise ValueError(mode)


if __name__ == '__main__':
    main(sys.argv[1],Path(sys.argv[2]))
