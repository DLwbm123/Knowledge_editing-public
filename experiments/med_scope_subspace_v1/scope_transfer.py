"""Bind the same-image panel, commit both raw paths, then execute the frozen rule."""
from collections import Counter
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode, roster
from .decision_action_run import (POS, branch_decode, deploy_inputs, forced, outcome,
                                  seal_bases, select, verify_choice)
from .finalize_expansion import split_independent
from .g0_prepare import compose, templates
from .g0_t1g import digest, norm, read, save
from .response_support_replay import choose, support_selector

EXTRA = [('request', ('Please answer the following question about this image. ', '')),
         ('image', ('Based on the image, what is your answer to this question? ', '')),
         ('colleague', ('A colleague asks about the image, ', ' Please respond to the question.'))]


def once(path, value):
    if not path.exists():
        save(path, value)
    assert read(path) == value, path.name


def inputs(root):
    job = read(root/'job.json')
    action, bounds, parent = (Path(job[k]) for k in ('action','bounds','parent'))
    assert all(read(p/'exit.json')['code']==0 for p in (action,bounds,parent,parent/'4'))
    assert Path(read(bounds/'job.json')['action'])==action
    assert Path(read(action/'job.json')['parent'])==parent
    assert digest(bounds/'training.json')==read(bounds/'lock.json')['digest']
    cuts = {f"{e['phase']}-{e['index']-1}":e for e in read(bounds/'training.json')['limits']}
    frozen = read(action/'frozen.json')
    assert len(cuts)==len(frozen['owners'])==10
    for tag, cut in cuts.items():
        assert abs(frozen['owners'][tag]['max_neg']-cut['coordinate'])<1e-6
    return job, action, parent, frozen, cuts


def questions(action, parent, frozen):
    config = read(parent/'job.json')
    manifest = Path(read(Path(read(action/'job.json')['bank'])/'layout.json')['expansion'])
    catalog = Path(read(Path(config['new'])/'job.json')['catalog'])
    assert digest(manifest)==read(catalog/'panel.json')['expansion']
    plan = read(manifest)
    pool = read(manifest.parent/'expansion.private.json')['negatives']
    labels = read(manifest.parent/'llm_review/results.private.json')['negative']['decisions']
    owners = {v['owner'] for v in frozen['owners'].values()}
    rows = [r for r in pool if r['owner'] in owners and labels.get(r['review_id'])=='independent']
    # The final train/hold commitments take precedence over a re-split on a subset.
    fixed = [r for r in plan['rows'] if r['owner'] in owners and
             r['role'] in {'train_ind','hold_ind','cal_ind'}]
    roles = split_independent(rows, fixed)
    assert len(roles)==len({(r['image_sha256'], norm(r['question'])) for r in rows})==65
    assert len({r['base_continuation']['generation_config_sha256'] for r in rows})==1
    seen, inventory, panel = set(), Counter(), []
    for phase,i,item,g,paths,_ in roster(config):
        tag = f'{phase}-{i}'
        arm = 'D' if phase=='0' else 'D2'
        b = item['bundle']
        owner, native = b['owner'], b['native']
        binding = frozen['owners'][tag]
        assert binding['owner']==owner and binding['state']==digest(paths[arm])
        assert native['image_sha256'] not in plan['protected_image_sha256']
        hold, = g['hold_ind']
        quoted, = g['n5a']
        forms = templates(g['held'],native,'hold_pos')
        assert [t[0] for t in forms]==['context_record_holdout','modal_record_holdout']
        protected = {norm(q['question']):q for q in b['train_ind']+item.get('extra',[])}
        positive = {norm(q['question']) for q in [native,*b['fit'],item['hard'],*g['official'],*g['held']]}
        pool = sorted([(r,t) for r,t in roles if r['owner']==owner], key=lambda z:z[0]['query_id'])
        assert len(protected)==2+2*int(phase)
        assert {norm(r['question']) for r,t in pool if t=='holdout'}=={norm(hold['question'])}
        assert protected.keys() <= {norm(r['question']) for r,t in pool if t=='train'}
        for j,(r,t) in enumerate(pool):
            assert native['image_sha256']==hold['image_sha256']==r['image_sha256']
            text = r['question']
            tokens = r['base_continuation']['raw_token_ids']
            if norm(text) in protected:
                assert tokens==protected[norm(text)]['base_tokens']
                inventory['protected'] += 1
                continue
            kind = 'hold' if t=='holdout' else 'unused'
            if kind=='hold':
                assert text==hold['question'] and tokens==hold['base_tokens']
                assert norm(r['gold_answer'])==norm(hold['answer'])
            if norm(text) in positive:
                inventory['overlap'] += 1
                continue
            inventory[kind] += 1
            for k,(frame,parts) in enumerate([('original',None)]+forms+EXTRA):
                prompt = compose(parts,text) if parts else text
                key = native['image_sha256'], norm(prompt)
                if key in seen or key[1] in positive or key[1] in protected:
                    inventory['duplicate_frames'] += 1
                    continue
                seen.add(key)
                name = f'{tag}-{j}-{k}'
                old = None
                row = dict(hold,question=prompt,answer=r['gold_answer'],id='transfer-'+name)
                row.pop('base_tokens',None)
                if kind=='hold' and prompt in (hold['question'],quoted['question']):
                    role = 'hold_ind' if k==0 else 'n5a'
                    row = hold if not k else quoted
                    old = f'{tag}-{role}-0'
                    inventory['exposed'] += 1
                record = dict(key=name,tag=tag,phase=phase,index=i+1,role='other',ordinal=j+1,
                              family=frame,kind=kind,legacy=old,owner=owner,row=row,
                              arm=arm,state=str(paths[arm]),previous=None,
                              target=norm(native['answer']),gold=norm(r['gold_answer']),
                              base=None)
                if not parts:
                    assert 0 < len(tokens) < 1024
                    record['base'] = dict(tokens=tokens,answer=r['base_continuation']['model_answer_raw'],
                                          at_cap=False,eos=True)
                elif old:
                    path = parent/'4'/(old+'.private.json')
                    assert digest(path)==read(parent/'4/lock.json')[old]
                    record['base'] = read(path)['raw']
                panel.append(record)
    assert inventory['protected']==30 and inventory['exposed']==20
    assert len(seen)==len(panel)==6*(inventory['hold']+inventory['unused'])-inventory['duplicate_frames']
    return panel, dict(inventory)


def bind(root):
    job,action,parent,frozen,cuts = inputs(root)
    panel, inventory = questions(action,parent,frozen)
    once(root/'panel.private.json',panel)
    lock = dict(prereg=job['prereg'],questions=digest(root/'panel.private.json'),
                boundaries=cuts, models=digest(action/'frozen.json'),counts=inventory,n=len(panel))
    once(root/'panel.lock.json',lock)
    print('BOUND',inventory,len(panel),flush=True)
    return panel


def model_arrays(path, bound):
    assert digest(path)==bound
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def checkpoint(rt, v, path):
    state = torch.load(path,map_location='cpu',weights_only=True)
    return rt.expert(v['owner'],state), rt.state_digest(state)


def raw_paths(rt,root,panel,parent,frozen):
    for v in panel:
        if v['family']=='original':
            assert v['base']['tokens'][-1]==rt.eos
    seal_bases(rt,root,panel)
    last, ledger = None, {}
    for j,v in enumerate(panel,1):
        tag, row, name = v['tag'],v['row'],v['key']
        if tag!=last:
            assert digest(v['state'])==frozen['owners'][tag]['state']
            expert, weight = checkpoint(rt,v,v['state'])
            last = tag
        path = root/(name+'.raw.private.json')
        binding = rt.digest([rt.base_binding(row),weight,rt.digest(v['base'])])
        if not path.exists():
            if v['legacy']:
                old = read(parent/(v['legacy']+'.private.json'))
                assert old['id']==row['id'] and old['owner']==row['owner']
                assert old['weights'][v['arm']]==weight
                end = old['answers'][v['arm']]
            else:
                end = decode(rt,deploy_inputs(row),expert)
            save(path,dict(binding=binding,end=end))
        rec = read(path)
        assert rec['binding']==binding
        hard = v['base']['tokens'][:128]!=rec['end']['tokens'][:128]
        ledger[name] = dict(digest=digest(path),hard=hard)
        if j%10==0:
            print('RAW',j,flush=True)
    once(root/'paired.lock.json',dict(panel=digest(root/'panel.lock.json'),
         base=digest(root/'base.lock.json'),ledger=ledger))
    print('PAIRED_LOCK',len(ledger),sum(r['hard'] for r in ledger.values()),flush=True)
    return ledger


def prepare(root):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    job,_,parent,frozen,_ = inputs(root)
    panel = bind(root)
    rt = runtime_for(root,job,1,425)
    raw_paths(rt,root,panel,parent,frozen)
    once(root/'raw.json',dict(generations=rt.generations,seconds=time.time()-job['started'],
                              peak_reserved=torch.cuda.max_memory_reserved()))


def locked_panel(rt,root):
    panel = bind(root)
    lock = read(root/'paired.lock.json')
    assert lock['panel']==digest(root/'panel.lock.json') and lock['base']==digest(root/'base.lock.json')
    for v in panel:
        if v['base'] is None:
            assert (root/(v['key']+'.base.private.json')).is_file()
    n = rt.generations
    seal_bases(rt,root,panel)
    assert n==rt.generations
    for v in panel:
        p = root/(v['key']+'.raw.private.json')
        entry = lock['ledger'][v['key']]
        assert digest(p)==entry['digest']
        v['end'] = read(p)['end']
        v['hard'] = entry['hard']
        assert v['hard']==(v['base']['tokens'][:128]!=v['end']['tokens'][:128])
    return panel



def verified_panel(rt,root):
    """Keep the original 80-pair stratum and verify the separate live binding."""
    panel = locked_panel(rt,root)
    log = root/'audit/audit.json'
    receipt = read(log)
    assert receipt['locked']==digest(root/'paired.lock.json')
    audit = {x['key']:x for x in receipt['records']}
    assert len(audit)==35 and set(audit)=={v['key'] for v in panel if v['family']=='original'}
    resolved = {}
    rt.runtime.generation_config['max_new_tokens'] = 1024
    try:
        for v in panel:
            name = v['key']
            v['initial_hard'] = v['hard']
            if name in audit:
                row = audit[name]
                path = root/'audit'/(name+'.base.private.json')
                assert digest(path)==row['binding']
                obj = read(path)
                assert obj['binding']==rt.base_binding(v['row'])
                same = obj['raw']['tokens']==v['base']['tokens']
                assert row['same']==same and row['kind']==v['kind']
                if not same:
                    assert v['kind']=='unused' and not v['legacy']
                    v['archived'] = v['base']
                    v['base'] = obj['raw']
                    v['hard'] = v['base']['tokens'][:128]!=v['end']['tokens'][:128]
            resolved[name] = dict(binding=rt.digest([rt.base_binding(v['row']),v['base']]),
                                  initial=v['initial_hard'],live=v['hard'],changed='archived' in v)
    finally:
        rt.runtime.generation_config['max_new_tokens'] = 128
    assert sum(v['initial'] for v in resolved.values())==80
    assert sum(v['live'] for v in resolved.values())==82
    assert sum(v['changed'] for v in resolved.values())==3
    once(root/'live.lock.json',dict(archive=receipt['locked'],audit=digest(log),entries=resolved,
                                   amendment='b1d84c65b1eb838c89a5065e0795e92d1a22057b'))
    print('CURRENT_PREFIX_LOCKED',len(panel),flush=True)
    return panel


def event_file(root,v):
    suffix = '.corrected.run.json' if 'archived' in v else '.run.json'
    return root/(v['key']+suffix)


def transfer_gate(rt,v,experts,params,frozen,cut,end,private):
    """One physical two-stream decode, plus exact choices on the same candidate pair."""
    raw,trace,d = branch_decode(rt,deploy_inputs(v['row']),experts['end'],params,frozen,
                                selector=support_selector(cut['coordinate']))
    verify_choice(raw,trace,d,v['base'],end)
    online = d['choices']['full']
    d['choices'] = select(d,d['costs'])
    policies = choose(d,d,cut)
    assert online==policies['support_cost']
    d['choices'].update(policies)
    samples = {'base':v['base'],'end':end}
    outcomes = {name:outcome(v,value) for name,value in samples.items()}
    for name,take in d['choices'].items():
        outcomes[name] = outcomes['end' if take else 'base']
    assert outcomes['support_cost']==outcome(v,raw)
    f = None
    if v['role'] not in POS:
        f = forced(rt,dict(v,previous=None),experts,d)
        if f['valid']:
            actions = choose(d,f,cut)
            for a,take in actions.items():
                f['absolute'][a] = f['absolute']['image'] if take else 0.
                f['actual'][a] = f['actual']['image'] if policies[a] else 0.
                f['same_choice'][a] = f['same_fork'] and (take==policies[a] or (
                    (f['fork'] is None or f['fork']>=min(128,f['positions'])) and
                    (d['fork'] is None or d['fork']>=min(128,f['positions']))))
            f['choices'].update(actions)
    once(private,dict(id=v['row']['id'],trace=[list(pair) for pair in trace],full=raw))
    return dict(decision=d,forced=f,outcomes=outcomes)


def compare_old(record, previous):
    d,old = record['decision'],previous['decision']
    assert d['fork']==old['fork']
    assert all(d['choices'][a]==val for a,val in old['choices'].items())
    assert all(record['outcomes'][a]==previous['outcomes'][a] for a in ('base','end'))
    t = record['forced']
    p = previous['forced']
    assert t['valid'] and p['valid'] and t['fork']==p['fork']
    diff = max(abs(t['absolute'][k]-v) for k,v in p['absolute'].items())
    assert diff<=1e-6
    return diff


def reference(rt,v):
    states = {key:rt.checkpoint(key.upper(),v['owner']) for key in ('med','mdu')}
    return ({a:rt.expert(v['owner'],w) for a,w in states.items()},
            {a:rt.state_digest(w) for a,w in states.items()})


def evaluate(root):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    job,action,parent,frozen,cuts = inputs(root)
    rt = runtime_for(root,job,950,225)
    panel = verified_panel(rt,root)
    prior, records = None,[]
    for i,v in enumerate(panel,1):
        tag = v['tag']
        if tag!=prior:
            params = model_arrays(action/(tag+'.private.npz'),frozen['owners'][tag]['model'])
            experts,weights = reference(rt,v)
            experts['end'],state = checkpoint(rt,v,v['state'])
            prior = tag
        key = v['key']
        assert read(root/(key+'.raw.private.json'))['binding']==rt.digest(
            [rt.base_binding(v['row']),state,rt.digest(v.get('archived',v['base']))])
        path = event_file(root,v)
        private = root/(key+('.corrected' if 'archived' in v else '')+'.gate.private.json')
        anon = {k:v[k] for k in ('phase','index','ordinal','family','kind','hard')}
        anon['exposed'] = v['legacy'] is not None
        if not path.exists():
            record = transfer_gate(rt,v,experts,params,frozen,cuts[tag],v['end'],private)
            assert v['hard']==(record['decision']['fork'] is not None)
            if 'archived' in v:
                past = forced(rt,dict(v,base=v['archived']),experts,record['decision'])
                assert past['valid']
                t = past['absolute']
                t['support_cost'] = t['image'] if choose(record['decision'],past,cuts[tag])['support_cost'] else 0.
                record['old_prefix'] = dict(med=t['med'],end=t['end'],gate=t['support_cost'],
                    fork=past['fork'],teacher_mismatches=past['base_argmax_mismatch'])
            if v['legacy']:
                old = read(parent/(v['legacy']+'.private.json'))
                assert all(weights[k]==old['weights'][k] for k in weights)
                record['old_kl_error'] = compare_old(record,read(action/(v['legacy']+'.json')))
            save(path,dict(**anon,**record))
        data = read(path)
        assert all(data[k]==val for k,val in anon.items()) and read(private)['id']==v['row']['id']
        data['initial_hard'] = v['initial_hard']
        records.append(data)
        if i%10==0:
            print('DUAL_OK',i,flush=True)
    assert len(records)==len(panel)
    payload = dict(events=records,prereg=job['prereg'],amendment=read(root/'live.lock.json')['amendment'],counts=read(root/'panel.lock.json')['counts'],
                   cuts=[{k:v[k] for k in ('phase','index','coordinate','amplitude')} for v in cuts.values()],
                   elapsed=time.time()-job['started'],preparation=read(root/'raw.json'),
                   audit_generations=read(root/'audit/audit.json')['generations'],
                   resumed_generations=rt.generations,resumed_forwards=rt.forwards,peak_reserved=torch.cuda.max_memory_reserved())
    save(root/'first.json',payload)
    save(root/'first.lock.json',dict(results=digest(root/'first.json'),paired=digest(root/'paired.lock.json'),
                                     current=digest(root/'live.lock.json')))
    print('CHALLENGE_COMPLETE',len(records),flush=True)
