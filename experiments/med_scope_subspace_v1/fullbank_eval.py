"""Bind the historical R0 evaluation and collect full-bank P4/Base artifacts."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from .expand_panel import load, write


def historical(baseline, inventory, variants, output):
    from experiments.med_mdu_v2_admission_v1.freeze_data import norm

    frozen = load(inventory)
    refs = load(baseline)
    sources = frozen['sources']
    official = {r['query']:r for r in frozen['frozen']}
    by_edit = {r['edit_id']:r['owner'] for r in sources.values()}
    memberships = defaultdict(list)
    for owner, split in refs['roles']['roles'].items():
        for role, queries in split.items():
            for rid in queries:
                memberships[rid].append((int(owner),role))
    role_priority = dict(T0=0,T2G=1,T2L=2,T1G=4,T1L=4,FIT=5)
    previous = defaultdict(dict)
    for event in refs['consumers']:
        if event['arm'] in {'MDU150','BE'}:
            previous[event['query_id']][event['arm']] = refs['decisions'].get(event['key'],{}).get('core_correct')
    kinds = {r['query']:r['variant'] for r in (json.loads(line) for line in variants.open()) if r['role']=='T2G'}
    rows = []
    for event in refs['routing']['records']:
        rid = event['query_id']
        edit = event['route']['logical_edit_id']
        use = sorted(set(memberships[rid]),key=lambda x:(role_priority[x[1]],x[0]))
        owner,role = use[0] if use else (by_edit[edit],official[rid]['role'])
        rows.append(dict(id=rid,owner=owner,role=role,priority=role_priority[role] if use else 7,
            dataset=sources[str(owner)]['dataset'],memberships=use,eligible=bool(use),
            route_edit=edit,image_sha256=official[rid]['sha'],question_key=norm(official[rid]['question']),
            variant=kinds.get(rid),historical_core=previous[rid]))
    assert len(rows)==2148
    write(output,rows)


def prepare():
    from experiments.med_mdu_v2_admission_v1.freeze_data import norm

    setup = load(Path('layout.json'))
    expansion = load(Path(setup['expansion']))
    additions = load(Path(setup['challenge']))
    historical = {r['id']:r for r in load(Path('historical.private.json'))}
    working = set(map(int,expansion['independent_only_schedules']))
    available = working | set(expansion['stage1_owners'])
    protected = set(expansion['protected_image_sha256'])
    rows, added = [], set()
    seen_images = {}
    def restore(path, expected):
        candidates = []
        if '/DataP/' in path:
            candidates.append(Path(setup['data_root'])/path.split('/DataP/',1)[1])
        if '/t1g_images/' in path:
            suffix = path.split('/t1g_images/',1)[1]
            candidates.extend(Path(p)/suffix for p in setup['transform_roots'])
        candidates.append(Path(path))
        for candidate in candidates:
            try:
                if candidate not in seen_images:
                    seen_images[candidate] = sha256(candidate.read_bytes()).hexdigest()
                if seen_images[candidate]==expected:
                    return str(candidate)
            except OSError:
                continue
        raise FileNotFoundError('Registered R0 image no longer resolves')

    for path in Path(setup['archive']).glob('*.json'):
        record = load(path)
        if (record['mode'],record['prefix'])!=('bank',150):
            continue
        query = record['binding']['input']
        r = historical[query['query_id']]
        if (r['route_edit'] != record['effective_expert'] or r['image_sha256']!=query['image_sha256']
                or r['question_key']!=norm(query['question'])):
            raise ValueError('Historical R0 route or input identity changed')
        if r['image_sha256'] in protected:
            raise ValueError('Protected image in historical R0 roster')
        path = restore(query['image_path'],query['image_sha256'])
        if r['id'] in added:
            raise ValueError('Repeated frozen R0 question')
        added.add(r['id'])
        rows.append(dict(r,question=query['question'],answer=query['reference'],image_path=path,
                         original_image_path=query['image_path'],source_sha256=r['image_sha256']))
    if added!=set(historical) or len(added)!=2148:
        raise ValueError('Historical R0 query set differs')
    roles = {'native','fit','hold_pos','hold_ind','hold_vis','cal_ind','cal_vis'}
    supplement = [r for r in expansion['rows'] if r.get('owner') in available and r['role'] in roles]
    supplement += [r for r in additions if r['owner'] in available and r['role'] in {'n3_cal','n3_eval','n5a','n5b'}]
    supplement += [dict(r,id=r['id']+'-report',role='visual_all')
                   for r in supplement if r['role']=='cal_vis' and r['owner'] in working]
    for r in supplement:
        if {r['image_sha256'],r['source_sha256']} & protected:
            raise ValueError('Stage 5 reached full-bank evaluation')
        r['priority'] = 3 if r['role'] in {'hold_vis','visual_all','hold_ind','n3_eval'} else 6
        r['role'] = 'owner_'+r['role']
    panel=sorted([*rows,*supplement],key=lambda r: (r.get('priority',6),r['id']))
    assert len(panel)==len({r['id'] for r in panel})
    p=Path('events.private.json')
    write(p,panel)
    write(Path('lock.json'),dict(digest=sha256(p.read_bytes()).hexdigest(),
                                 counts=dict(Counter(r['role'] for r in panel)),eligible=len(available),
                                 new=len(working)))


def evaluate():
    import torch
    from experiments.med_mdu_v2_admission_v1.reference_scores import PROTOCOL, digest as score_digest
    from experiments.med_mdu_v2_admission_v1.summarize_reference import norm
    from .experiment import write_state
    from .g0_run import prompt_keys, usable
    from .runtime import FrozenRuntime, load as load_state
    from .train_value import validate_kl

    settings=load(Path('layout.json'))
    panel_file=Path('events.private.json')
    lock=load(Path('lock.json'))
    if sha256(panel_file.read_bytes()).hexdigest()!=lock['digest']:
        raise ValueError('Full-bank roster changed')
    weights=Path(settings['training'])/'weights'
    if load(weights.parent/'complete.json')['owners']!=112:
        raise ValueError('P4 expansion is incomplete')
    runtime=FrozenRuntime(Path.cwd(),load(Path('config.json')))
    rows=load(panel_file)
    origins={r['owner']:r['answer'] for r in rows if r['role']=='owner_native'}
    revised={int(p.name.split('_')[0]):p for p in weights.glob('*_P4.pt')}
    assert len(revised)==112 and len(origins)==142
    runtime.allow_base_generation=True
    cache, visual, features, ids = {}, {}, {}, set()
    base_cache, edited_cache, kl_cache = {}, {}, {}
    with Path('outputs.private.jsonl').open('x',buffering=1) as output:
        for n,row in enumerate(rows,1):
            rid,owner,kind,img=(row[k] for k in ('id','owner','role','image_sha256'))
            runtime.budget()
            query_key=(img,row['question'])
            if query_key not in cache:
                x,k=prompt_keys(runtime,row,img not in visual)
                cache[query_key]=x
                if k is not None:
                    visual[img]=k.half()
            features[rid]=dict(t0=cache[query_key],image=img)
            if kind in {'owner_cal_ind','owner_cal_vis','owner_n3_cal','owner_n5a','owner_n5b'}:
                continue
            if not kind.startswith('owner_'):
                selected=runtime.by_edit[row['route_edit']] if row['route_edit'] else None
            else:
                selected=owner
            seed=runtime.by_order[owner]['seed']
            runtime.seed(seed)
            if query_key not in base_cache:
                base_cache[query_key]=runtime.base_answer(row)
            base=base_cache[query_key]
            runtime.base_outputs[rid] = dict(binding=runtime.base_binding(row),answer=base)
            reader=None
            p4_key = query_key,selected
            locality = kind in {'T1L','T2L','owner_n3_eval','owner_hold_ind','owner_hold_vis','owner_visual_all'} or any(
                role in {'T1L','T2L'} for _,role in row.get('memberships',[]))
            if selected in origins and (p4_key not in edited_cache or locality and p4_key not in kl_cache):
                if selected in revised:
                    ck=load_state(revised[selected])
                    task=runtime.by_order[selected]
                    if (ck['seed'],ck['edit'],ck['steps'])!=(task['seed'],task['edit_id'],160):
                        raise ValueError('Full P4 state binding differs')
                    state=ck['state']
                else:
                    state=runtime.checkpoint('P4',selected)
                reader=runtime.expert(selected,state)
            runtime.seed(seed)
            if p4_key not in edited_cache:
                edited_cache[p4_key]=runtime.generate(row,reader) if reader is not None else None
            p4=edited_cache[p4_key]
            if locality and p4_key not in kl_cache:
                kl_cache[p4_key]=validate_kl(runtime,row,reader) if reader is not None and usable(base,runtime.eos) else None
            kl=kl_cache.get(p4_key) if locality else None
            gold=None if kind in {'owner_hold_vis','owner_visual_all'} else row.get('answer')
            values={}
            for name,value in (('Base',base),('P4',p4)):
                if value is None:
                    continue
                normal=usable(value)
                exact_target=origins.get(selected) if selected in origins else origins.get(owner)
                answer=value['answer']
                key=score_digest([PROTOCOL,row['question'],gold,answer]) if gold and normal else None
                values[name]=dict(raw=value,exact=norm(answer)==norm(exact_target) if exact_target and normal else None,
                                  score_id=key,valid=normal,kl=(0. if name=='Base' else kl) if locality else None)
            event={k:row[k] for k in ('id','role','owner','source_sha256')}
            for extra in ('eligible','variant','cross_label','historical_core','memberships'):
                if extra in row:
                    event[extra]=row[extra]
            print(json.dumps(dict(event,selected=selected,question=row['question'],gold=gold,arms=values),
                             allow_nan=False,ensure_ascii=False),file=output)
            ids.add(rid)
            if n==1 or n%50==0:
                print('EVENTS',n,len(rows),flush=True)
    write_state('keys.pt',dict(prompt=features,visual=visual))
    write(Path('complete.json'),dict(events=len(rows),generated_events=len(ids),
                                    generations=runtime.generations,forwards=runtime.forwards,
                                    peak=torch.cuda.max_memory_reserved(),lock=lock['digest']))


if __name__=='__main__':
    if sys.argv[1]=='historical':
        historical(*(Path(x) for x in sys.argv[2:]))
    else:
        {'prepare':prepare,'eval':evaluate}[sys.argv[1]]()
