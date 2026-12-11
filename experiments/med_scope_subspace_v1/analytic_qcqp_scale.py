"""Lock, train and evaluate the matched refreshed writing experiment."""
from collections import Counter
import random
from pathlib import Path

import torch

from .analytic_mdu_qcqp5 import ARCHIVES, prepare, runtime_for, train_one
from .analytic_qcqp_short import fixed_task
from .analytic_mdu_pilot import accuracy_rows, TRAIN_FAMILIES
from .analytic_hard_budget import evaluate
from .analytic_protection_coverage import hold_metrics
from .g0_t1g import digest, read, save, norm
from .qcqp_protocol import paired

DEVELOPMENT = ('B', 'N', 'D')
COUNT = 20


def file_for(out, name):
    path = out / (name + '.private.json')
    assert read(out/'panel.json')[name] == digest(path)
    return path


def image(entry):
    row = entry['bundle']['native']
    return {row['image_sha256'], row['source_sha256']}


def bind(root, phase):
    job = read(root/'job.json')
    parent = Path(job['previous'])
    assert read(parent/'panel.json')['prereg'] == job['parent_prereg']
    assert read(parent/'exit.json')['code'] == 0
    prior = read(file_for(parent,'train'))
    if phase == '0':
        out = root/'0'
        save(out/'train.private.json',prior)
        # Carry forward the original eval commitment without reading eval content here.
        save(out/'panel.json',dict(prereg=job['prereg'], train=digest(out/'train.private.json'),
             eval=read(parent/'panel.json')['eval'], arms=list(DEVELOPMENT), n=len(prior)))
        return

    out = root/'1'
    catalog = Path(job['catalog'])
    panel = read(catalog/'panel.json')
    assert read(catalog/'exit.json')['code'] == 0
    roster = read(file_for(catalog,'train'))
    excluded = set().union(*(image(t) for old in (parent,Path(job['pilot']),Path(job['pressure']))
                             for t in read(file_for(old,'train'))))
    for lane in range(2):
        # Exclude all seven review candidates, including the two that did not enter development.
        for entry in read(catalog/str(lane)/'screen.private.json'):
            if any(m.get('exact') is False and not m.get('cap') for m in entry['measurements']):
                excluded.update(image(roster[entry['index']]))
    archives = []
    for name in ARCHIVES:
        archive = Path(job['outputs'])/name/'run/MDU'
        rows = {r['task']['order']:r for r in read(archive/'TRAIN_SOURCE_BOUND_PRIVATE.json')}
        locks = {r['order']:r for r in read(archive/'TOKEN_LOCK.private.json')['records']}
        state = read(archive/'STATE_BINDING.private.json')
        assert state['status']=='STATE_BINDING_PASS'
        archives.append((archive,rows,locks,state['initial_digests']))
    candidates, selected = [], []
    for idx,(item,counts) in enumerate(zip(roster,panel['counts'],strict=True)):
        bundle = item['bundle']
        owner = bundle['owner']
        original = [bundle['native'], *bundle['fit']]
        # Only the first canonical modal template is used, even if its training loss is small.
        modal = [r for r in item['train'] if r['family']==TRAIN_FAMILIES[1]]
        if (image(item) & excluded or len(modal)<1 or len(original)!=5
                or counts['fit_ind']!=2 or counts['hold_ind']<1 or counts['held']!=2
                or counts['official']<1):
            continue
        hard = modal[0]
        protected = bundle['train_ind']
        native = original[0]
        if (any(r['image_sha256']!=native['image_sha256'] for r in [*original,*protected,hard])
                or hard['answer'].strip()!=native['answer'].strip()
                or len({norm(r['question']) for r in [*original,*protected,hard]})!=8
                or any(r.get('relation')!='independent' or not r.get('base_tokens') for r in protected)):
            continue
        matched = next((v for v in archives if (v[0]/'weights'/f'{owner}_MDU.pt').is_file()),None)
        if matched is None:
            continue
        _,rows,locks,initial = matched
        linked,lock = rows[owner],locks[owner]
        if lock['status']!='TOKEN_BOUND' or len(lock['views'])!=5:
            continue
        if {(r['question'],r['reference'].strip(),r['image_sha256']) for r in linked['source_rows']} != {
                (r['question'],r['answer'].strip(),r['image_sha256']) for r in original}:
            continue
        candidates.append(dict(bundle=bundle,hard=hard,task=linked['task'],rows=linked['source_rows'],
                               token_lock=lock,initial=initial[str(owner)]))
        selected.append(idx)
        excluded.update(image(item))
        if len(selected)==COUNT:
            break
    save(out/'train.private.json',candidates)
    save(out/'panel.json',dict(prereg=job['prereg'], train=digest(out/'train.private.json'),
         eval=panel['eval'],selected=selected,n=len(selected)))
    print('COHORT_BOUND', len(selected), flush=True)


def schedule(root, phase):
    if phase == '0':
        return DEVELOPMENT
    selected = read(root/'decision.json')['winner']
    assert selected in DEVELOPMENT
    return {'D':('N','D'),'N':('B','N'),'B':('B',)}[selected]


def fit(root,phase,lane):
    out = root/phase
    job = read(root/'job.json')
    panel = read(out/'panel.json')
    items = read(file_for(out,'train'))
    arms = schedule(root,phase)
    runtime = runtime_for(out,job,250000,0)
    for idx in range(lane,panel['n'],2):
        item = items[idx]
        setup = None
        for arm in arms:
            info = out/f'fit{idx}.{arm}.json'
            if info.exists():
                assert read(info)['state']==digest(out/f's{idx}.{arm}.pt')
                continue
            if setup is None:
                setup = prepare(runtime,item)
            if job.get('train_caps') is not None:
                assert [r['role'] for r in setup[-1]]==['native']+['fit']*4+['train_ind']*2
            train_one(runtime,item,setup,out,idx,arm,block=10,refresh=True,assess=fixed_task,
                      train_caps=job.get('train_caps'))
    assert runtime.generations==0


def lock(root,phase):
    out = root/phase
    panel = read(out/'panel.json')
    train_caps = read(root/'job.json').get('train_caps')
    all_states = []
    for idx in range(panel['n']):
        states = {}
        for arm in schedule(root,phase):
            trace = read(out/f'fit{idx}.{arm}.json')
            state = digest(out/f's{idx}.{arm}.pt')
            caps = train_caps if train_caps is not None else [.001]*7
            assert train_caps is None or trace['train_caps']==caps
            assert trace['state']==state and len(trace['trace'])==160
            assert all(v<=cap+1e-9 for v,cap in zip(trace['terminal_kl'],caps,strict=True))
            states[arm] = state
        all_states.append(states)
    save(out/'weights.lock.json',dict(panel=digest(out/'panel.json'),states=all_states))


def evaluation(root,phase,panel,items):
    job = read(root/'job.json')
    path = Path(job['previous'] if phase=='0' else job['catalog'])/'eval.private.json'
    assert digest(path)==panel['eval']
    rows = read(path)
    if phase=='1':
        rows = [rows[i] for i in panel['selected']]
    for item,rec in zip(items,rows,strict=True):
        b = item['bundle']
        trained = {norm(r['question']) for r in [b['native'],*b['fit'],*b['train_ind'],*item.get('extra',()),item['hard']]}
        tested = [*rec['hold'],*rec['held'],*rec['official']]
        assert not trained.intersection(norm(r['question']) for r in tested)
        assert all(r['image_sha256']==b['native']['image_sha256'] for r in tested)
    return rows


def score(root,phase,lane):
    out = root/phase
    panel = read(out/'panel.json')
    weights = read(out/'weights.lock.json')
    assert weights['panel']==digest(out/'panel.json')
    items = read(file_for(out,'train'))
    held = evaluation(root,phase,panel,items)
    job = read(root/'job.json')
    runtime = runtime_for(out,job,30000,1300)
    for idx in range(lane,panel['n'],2):
        target = out/f'case{idx}.json'
        if target.is_file():
            continue
        item = items[idx]
        rec = held[idx]
        bundle = dict(item['bundle'],hold_ind=rec['hold'])
        owner = bundle['owner']
        states = {arm:runtime.checkpoint(key,owner) for arm,key in [('med','MED'),('mdu','MDU')]}
        costs = {}
        for arm,state in weights['states'][idx].items():
            path = out/f's{idx}.{arm}.pt'
            assert digest(path)==state
            states[arm] = torch.load(path,map_location='cpu',weights_only=True)
            trace = read(out/f'fit{idx}.{arm}.json')
            notes = [s for a in trace['attempts'] for s in a['notes']]
            counts = Counter(s.get('status','feasible_adam') for s in notes if s['trigger'])
            falls = sum(v for k,v in counts.items() if k!='qcqp_certified') if arm.startswith('D') else 0
            costs[arm] = dict(seconds=trace['seconds'],forwards=trace['forwards'],
                 protection_backwards=trace['budget_backwards'],proposal_count=len(notes),
                 written=sum(s['applied'] for s in trace['trace']),
                 retained_hard=sum(s.get('view')==5 for s in trace['trace']),
                 attempts=len(trace['attempts']),failed=sum(not a['passed'] for a in trace['attempts']),
                 refreshes=len(trace['refreshes']),terminal_training_kl=trace['terminal_kl'],
                 reduction=trace['baseline']['mean']-trace['terminal_task']['mean'],
                 statuses=dict(counts),d_fallback_rate=falls/max(1,sum(counts.values())))
            if job.get('train_caps') is not None:
                maximum_error = max(0.,*(max(a['proxy_error']) for a in trace['attempts']
                                         if a['proxy_error'] is not None))
                costs[arm].update(train_caps=trace['train_caps'],terminal_slack=trace['terminal_training_slack'],
                                  max_positive_proxy_error=maximum_error,
                                  skipped=sum(s.get('skipped',False) for s in trace['trace']))
        experts = {arm:runtime.expert(owner,state) for arm,state in states.items()}
        groups = {}
        for name in ('official','held'):
            groups[name],_ = accuracy_rows(runtime,owner,experts,rec[name])
        raw_independent = [] if job.get('train_caps') is not None else None
        observed = evaluate(runtime,bundle,None,states,include_held=False,independent_outputs=raw_independent)
        locality = {}
        for arm in states:
            keep = all(e['arms'][arm]['hit'] or not e['arms']['mdu']['hit'] for e in observed)
            metric = hold_metrics([e for e in observed if e['role']=='hold_ind'],arm)
            locality[arm] = dict(metric,keep=keep,passes=bool(metric['passes'] and keep))
        if raw_independent is not None:
            private = out/f'independent{idx}.private.json'
            if private.is_file():
                assert read(private)==raw_independent
            else:
                save(private,raw_independent)
        save(target,dict(index=idx+1,events=groups,protected=observed,locality=locality,costs=costs))
        print('CASE_COMPLETE',idx+1,flush=True)


def contrast(cases,left,right):
    results = []
    for case in cases:
        roles = {k:paired({i:e['arms'][left]['exact'] for i,e in enumerate(v)},
                          {i:e['arms'][right]['exact'] for i,e in enumerate(v)})
                 for k,v in case['events'].items()}
        old,new = [case['locality'][a]['passes'] for a in (left,right)]
        more_damage = any(e['arms'][left]['hit'] and not e['arms'][right]['hit']
                          for e in case['protected'])
        valid_d = not right.startswith('D') or case['costs'][right]['d_fallback_rate']<=.05
        results.append(dict(roles,locality_before=old,locality_after=new,additional_damage=more_damage,
                            positive_evidence_eligible=valid_d))
    clean = all(not (r['official']['losses'] or r['held']['losses'] or r['additional_damage']
                     or (r['locality_before'] and not r['locality_after'])) for r in results)
    repairs = sum(r['positive_evidence_eligible'] and r['official']['net']>0
                  and r['locality_after'] for r in results)
    fewer = sum(r['positive_evidence_eligible'] and r['locality_after'] and not r['locality_before']
                for r in results)
    exact_equal = not any(r[k]['repairs'] or r[k]['losses'] for r in results for k in ('official','held'))
    def ci(role):
        values = [r[role]['net']/r[role]['n'] for r in results if r[role]['n']]
        if not values:
            return None
        rng = random.Random(1729)
        draws = sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(10000))
        return [draws[250],draws[9749]]
    return dict(per_source=results,gate=clean and (repairs>=2 or (exact_equal and fewer>=2)),
                net_and_locality=repairs,locality_gain=fewer,
                official_cluster_ci=ci('official'),held_cluster_ci=ci('held'))


def collect(root,phase):
    out = root/phase
    n = read(out/'panel.json')['n']
    cases = [read(out/f'case{i}.json') for i in range(n)]
    spec = [('mdu','B'),('B','N'),('B','D'),('N','D'),('mdu','N'),('mdu','D')]
    arms = schedule(root,phase)
    matched = {f'{right}_vs_{left}':contrast(cases,left,right) for left,right in spec
               if left in ('mdu',*arms) and right in arms}
    save(out/'result.json',dict(status='COMPLETE',n=n,arms=list(arms),cases=cases,comparisons=matched))
    if phase=='0':
        winner = None
        for arm,keys in [('D',('D_vs_N','D_vs_B')),('N',('N_vs_B',)),('B',('B_vs_mdu',))]:
            if all(matched[k]['gate'] for k in keys):
                winner = arm
                break
        margin_only = read(root/'job.json').get('train_caps') is not None
        bound = None if margin_only else read(root/'1'/'panel.json')['n']
        save(root/'decision.json',dict(winner=winner,independent_roster_n=bound,
                                     admit=bool(winner and bound==COUNT)))
        print('DEVELOPMENT_LOCKED',winner,bound,flush=True)


def run(mode, root, phase, lane):
    if mode in ('bind','lock','collect'):
        {'bind':bind,'lock':lock,'collect':collect}[mode](root,phase)
    else:
        {'fit':fit,'score':score}[mode](root,phase,lane)
