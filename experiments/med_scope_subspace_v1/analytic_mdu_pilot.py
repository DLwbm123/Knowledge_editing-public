"""Matched MDU-terminal budget projection trial on a frozen image roster."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_budget_projection import ARMS, MAX_STEPS, SCALES, check_projection
from .analytic_hard_budget import evaluate, generate, nonanswer
from .analytic_protection_coverage import Coverage, hold_metrics
from .analytic_sealed_transfer import paired
from .g0_prepare import norm
from .g0_t1g import digest, read, save


ALL_ARMS = ('mdu', *ARMS)
TRAIN_FAMILIES = ('statement_train', 'modal_train', 'context_train')
HOLD_FAMILIES = ('modal_record_holdout', 'context_record_holdout')
LIMIT = 12


def absent_state(outputs, owner):
    ledgers = ('med-mdu-boundary-v1-20261105','med-medinit-101-v1-20261104',
               'med-mdu150-v1-20261105')
    return not any((outputs/name/'run/MDU/weights'/f'{owner}_MDU.pt').is_file() for name in ledgers)


def prepare(out, job, *, scan_all=False):
    bank = Path(job['bank'])
    events_file = bank/'events.private.json'
    bank_digest = read(bank/'lock.json')['digest']
    assert digest(events_file) == bank_digest == read(bank/'complete.json')['lock']
    manifest = Path(read(bank/'layout.json')['expansion'])
    plan = read(manifest)
    assert set(TRAIN_FAMILIES) <= set(plan['train_families'])
    assert set(HOLD_FAMILIES) == set(plan['holdout_families'])
    old = Path(job['previous'])
    prior_panel = old/'panel.private.json'
    assert digest(prior_panel) == read(old/'panel.json')['lock']
    excluded = set(plan['protected_image_sha256'])
    excluded.update(e['bundle']['native']['image_sha256'] for e in read(prior_panel))
    exclude_owners = set(plan['calibration_owners']) | set(plan['stage1_owners'])
    by_owner = defaultdict(list)
    official = defaultdict(list)
    for row in plan['rows']:
        by_owner[row['owner']].append(row)
    for row in read(events_file):
        if not row.get('eligible'):
            continue
        for owner, task in row.get('memberships', ()):
            if task == 'T2G':
                official[int(owner)].append(row)
    skips, chosen = Counter(), []
    seen = set()
    for native in (r for r in plan['rows'] if r['role'] == 'native'):
        owner = native['owner']
        image = native['image_sha256']
        if owner in exclude_owners or image in excluded or native['source_sha256'] in excluded:
            skips['excluded_role_or_prior_pilot'] += 1
            continue
        if image in seen:
            skips['duplicate_image'] += 1
            continue
        roles = defaultdict(list)
        for row in by_owner[owner]:
            if row['image_sha256'] == image:
                roles[row['role']].append(row)
        fit = sorted(roles['fit'], key=lambda r:r['id'])
        def family_rows(role, families):
            return [r for family in families for r in roles[role] if r.get('family') == family]
        train = family_rows('train_eq', TRAIN_FAMILIES)
        held = family_rows('hold_pos', HOLD_FAMILIES)
        gold = norm(native['answer'])
        if (len(fit),len(train),len(held)) != (4,3,2) or not gold or any(
                norm(row['answer']) != gold for row in train+held):
            skips['incomplete_views'] += 1
            continue
        def independent(role):
            return sorted((r for r in roles[role] if r.get('base_tokens')
                           and r.get('relation')=='independent'), key=lambda r:r['id'])
        train_ind = independent('train_ind')[:2]
        hold_ind = independent('hold_ind')
        if not train_ind or not hold_ind:
            skips['insufficient_locality_support'] += 1
            continue
        if absent_state(Path(job['outputs']), owner):
            skips['missing_mdu_state'] += 1
            continue
        if scan_all:
            occupied = {norm(r['question']) for r in [native,*fit,*train,*held,*train_ind,*hold_ind]}
            for row in sorted(roles['train_eq'],key=lambda r:r['id']):
                key = norm(row['question'])
                if (row.get('family') in plan['train_families'] and norm(row['answer']) == gold
                        and key not in occupied):
                    train.append(row)
                    occupied.add(key)
        fitted = [native,*fit,*train,*train_ind]
        held_role_keys = {norm(r['question']) for r in held+hold_ind}
        if held_role_keys.intersection(norm(r['question']) for r in fitted):
            skips['role_collision'] += 1
            continue
        official_rows = []
        # Official questions can duplicate an official role in the existing bank.
        reserved = {norm(r['question']) for r in by_owner[owner]
                    if not r['role'].startswith('official_')}
        reserved.update(held_role_keys)
        for row in sorted(official[owner],key=lambda r:r['id']):
            key = norm(row['question'])
            if (row['image_sha256'] != image or row.get('source_sha256') != native['source_sha256']
                    or norm(row['answer']) != gold or key in reserved):
                continue
            official_rows.append(dict(row, owner=owner, role='official_t2g'))
            reserved.add(key)
        seen.add(image)
        bundle = dict(owner=owner,native=native,fit=fit,train_ind=train_ind,hold_ind=hold_ind)
        chosen.append(dict(bundle=bundle,train=train,held=held,official=official_rows))
        if not scan_all and len(chosen) == LIMIT:
            break
    if not chosen:
        raise ValueError('No compliant MDU editing case')
    save(out/'train.private.json',[dict(bundle={k:v for k,v in c['bundle'].items() if k!='hold_ind'},
                                       train=c['train']) for c in chosen])
    save(out/'eval.private.json',[dict(hold=c['bundle']['hold_ind'],held=c['held'],official=c['official'])
                                  for c in chosen])
    counts = [dict(train=len(c['train']),fit_ind=len(c['bundle']['train_ind']),
                   hold_ind=len(c['bundle']['hold_ind']),held=len(c['held']),
                   official=len(c['official'])) for c in chosen]
    save(out/'panel.json',dict(prereg=job['prereg'],bank=bank_digest,expansion=digest(manifest),
         train=digest(out/'train.private.json'), eval=digest(out/'eval.private.json'),
         skips=dict(skips),counts=counts))
    print('PANEL_LOCKED',len(chosen),counts,flush=True)


def state_path(out, i, arm):
    return out/f's{i}.{arm}.pt'


def fit(out, job, panel, roster):
    check_projection()
    runtime = runtime_for(out,job,150000,1)
    fits = []
    for i, entry in enumerate(roster):
        bundle = entry['bundle']
        mdu = runtime.checkpoint('MDU',bundle['owner'])
        learner = Coverage(runtime,bundle,mdu)
        details = {}
        for arm in ARMS:
            learner.use_projection = arm == 'projected'
            learner.project_log = []
            state, trace = learner.walk_rows(entry['train'],SCALES,fine=True,max_steps=MAX_STEPS)
            if arm == 'projected':
                assert len(learner.project_log) == len(trace['iterations'])
                trace['projection'] = learner.project_log
            save(out/f'fit{i}.{arm}.json',trace)
            path = state_path(out,i,arm)
            with path.open('xb') as stream:
                torch.save(state,stream)
            verified = torch.load(path,map_location='cpu',weights_only=True)
            assert set(state) == set(verified) and all(torch.equal(x,verified[k]) for k,x in state.items())
            details[arm] = dict(state=digest(path), iterations=len(trace['iterations']),
                 accepted=sum(u['accepted_alpha'] is not None for u in trace['iterations']),
                 initial_path_pass=all(min(v['gaps'])>=.1 for v in trace['initial']['path']),
                 end_path_pass=all(min(v['gaps'])>=.1 for v in trace['best']['path']),
                 changed=any(not torch.equal(x,mdu[k]) for k,x in state.items()),budget=trace['budget'])
            print('ARM_LOCKED',i+1,arm,details[arm]['accepted'],flush=True)
        fits.append(dict(arms=details,mdu=runtime.state_digest(mdu)))
    save(out/'weights.lock.json',dict(prereg=job['prereg'],train=panel['train'],eval=panel['eval'],
         fits=fits,forwards=runtime.forwards,generations=runtime.generations,
         peak_bytes=torch.cuda.max_memory_reserved(),locked_at=time.time()))
    print('WEIGHTS_LOCKED',len(fits),flush=True)


def accuracy_rows(runtime, owner, experts, queries):
    routes = runtime.frozen_routes(queries)
    rows, private = [], []
    for row in queries:
        target = norm(row['answer'])
        outcomes, answers = {}, {}
        for arm, expert in experts.items():
            result = generate(runtime,row,expert)
            text = result['text']
            outcomes[arm] = dict(exact=not result['cap'] and norm(text) == target,
                                 cap=result['cap'],refusal=nonanswer(text,row['answer']))
            answers[arm] = text
        rows.append(dict(family=row.get('family',row['role']),variant=row.get('variant'),
                         r0=routes[row['id']] == owner,arms=outcomes))
        private.append(dict(row=row,answers=answers))
    return rows, private


def assess(observed, rows):
    # hold_metrics expects the reference arm to be named med.
    local = [dict(row,arms=dict(row['arms'],med=row['arms']['mdu'])) for row in observed]
    held = [row for row in local if row['role']=='hold_ind']
    metrics = {}
    for arm in ALL_ARMS:
        family = {}
        for group, batch in (('held_family',[r for r in rows if r['family'] in HOLD_FAMILIES]),
                             ('official',[r for r in rows if r['family']=='official_t2g']),
                             ('all',rows)):
            family[group] = dict(n=len(batch),hits=sum(r['arms'][arm]['exact'] for r in batch),
                                 delta_mdu=paired(batch,'mdu',arm))
        protected = hold_metrics(held,arm)
        native, fit = ([r for r in local if r['role']==key] for key in ('native','fit'))
        native_hits = sum(r['arms'][arm]['hit'] for r in native)
        fit_hits = sum(r['arms'][arm]['hit'] for r in fit)
        keep = all(r['arms'][arm]['hit'] or not r['arms']['mdu']['hit'] for r in native+fit)
        target_kept = all(r['arms'][arm]['hit'] or not r['arms']['mdu']['hit'] for r in held)
        locality = keep and protected['passes'] and target_kept
        change = family['all']['delta_mdu']
        metrics[arm] = dict(positive=family,held=protected,t0=native_hits,fit=fit_hits,
             original_behavior_kept=keep,held_reference_kept=target_kept,locality=locality,
             joint=bool(locality and change['repairs'] and not change['losses']))
    return metrics


def test(out, job, panel, roster):
    lock = read(out/'weights.lock.json')
    assert (lock['prereg'],lock['train'],lock['eval']) == (job['prereg'],panel['train'],panel['eval'])
    assert digest(out/'eval.private.json') == panel['eval']
    evaluation = read(out/'eval.private.json')
    loaded = []
    for i, info in enumerate(lock['fits']):
        assert set(info['arms'])==set(ARMS)
        for arm in ARMS:
            assert digest(state_path(out,i,arm))==info['arms'][arm]['state']
        loaded.append({arm:torch.load(state_path(out,i,arm),map_location='cpu',weights_only=True)
                       for arm in ARMS})
    assert len(roster)==len(evaluation)==len(loaded)
    runtime = runtime_for(out,job,10000,1200)
    with (out/'evaluation.started').open('x') as stream:
        stream.write(str(time.time()))
    results = []
    for i,(entry, data, states) in enumerate(zip(roster,evaluation,loaded,strict=True)):
        bundle = dict(entry['bundle'],hold_ind=data['hold'])
        owner = bundle['owner']
        mdu = runtime.checkpoint('MDU',owner)
        assert runtime.state_digest(mdu) == lock['fits'][i]['mdu']
        all_states = dict(mdu=mdu,**states)
        rows, private = accuracy_rows(runtime,owner,
                   {arm:runtime.expert(owner,s) for arm,s in all_states.items()},
                   data['held']+data['official'])
        observed = evaluate(runtime,bundle,None,all_states,include_held=False)
        result = dict(case=i+1,dataset=bundle['native']['dataset'],events=rows,
                      metrics=assess(observed,rows),projected_vs_scalar=paired(rows,'scalar','projected'))
        save(out/f'answers{i}.private.json',private)
        save(out/f'case{i}.json',result)
        results.append(result)
        print('CASE_COMPLETE',i+1,len(rows),flush=True)
    counts = [dict(arms={a:{k:v for k,v in f['arms'][a].items() if k!='state'} for a in ARMS})
              for f in lock['fits']]
    save(out/'result.json',dict(prereg=job['prereg'],gpu=7,counts=panel['counts'],skips=panel['skips'],
         fits=counts,cases=results,lock_verified=True,fit_forwards=lock['forwards'],
         fit_generations=lock['generations'],evaluation_forwards=runtime.forwards,
         evaluation_generations=runtime.generations,
         peak_bytes=max(lock['peak_bytes'],torch.cuda.max_memory_reserved())))


def main(mode, out):
    job = read(out/'job.json')
    if mode=='prepare':
        prepare(out,job)
        return
    panel = read(out/'panel.json')
    assert panel['prereg']==job['prereg'] and digest(out/'train.private.json')==panel['train']
    roster = read(out/'train.private.json')
    if mode=='fit':
        fit(out,job,panel,roster)
    elif mode=='test':
        test(out,job,panel,roster)
    else:
        raise ValueError(mode)


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
