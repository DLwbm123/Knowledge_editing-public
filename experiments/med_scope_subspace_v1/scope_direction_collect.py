"""Reattach references and archive verdicts after sealing. Publish only sufficient statistics."""
from collections import Counter, defaultdict
import os
from pathlib import Path

from .amplitude_calibration_core import REG as FIRST
from .amplitude_calibration_inputs import inputs as old_inputs
from .matched_response_export import identifiers, references
from .matched_response_inputs import check_inputs, material
from .prefix_budget150 import digest, norm, read, save
from .response_certificate_train import origin
from .scope_direction_core import actions
from .scope_direction_policy import complete, roster
from .scope_direction_run import REG, PARENT, SIZES, guard
from .scope_factorial_fit import roster as prior_roster
from .scope_free_collect import metrics
from .scope_free_fit import folders
from .scope_free_policy import roster as earlier_roster
from .scope_free_queue import stable_usage


def usage(root):
    stages = {}
    for name,n in SIZES.items():
        complete(root,name)
        end = read(root/(name+'.exit.json'))
        cards,all_indices = {},[]
        for slot in (5,6):
            t = read(root/f'{name}.{slot}.end.json')
            assert t['slot']==slot and t['reg']==REG
            all_indices.extend(t['completed'])
            cards[str(slot)] = dict(n=len(t['completed']),elapsed=t['elapsed'],peak=t['peak'],
                                    forwards=t['forwards'],calls=t['gen'])
        restored = root/f'{name}.restored.json'
        keys = read(restored)['indices'] if restored.exists() else []
        assert sorted(all_indices+keys)==list(range(1,n+1))
        stages[name] = dict(cards=cards,restored=len(keys),seconds=end['seconds'])
    return dict(stages=stages,elapsed=end['elapsed'],before_export=stable_usage(root))


def collect(root):
    from transformers import AutoTokenizer
    guard(root)
    data,lock,train = roster(root)
    choices = read(root/'decisions.json')
    outputs = read(root/'sealed.json')
    for proof in (choices,outputs):
        assert proof['reg']==REG and proof['lock']==lock and len(proof['receipts'])==SIZES['policy']
    previous = origin(root)
    past,signature = prior_roster(previous)
    assert signature==data['previous'] and data['rows']==past['rows']
    prior_actions = read(previous/'decisions.json')
    prior = read(previous/'indicators.json')
    assert prior['registration']==PARENT and data['parent_policy']==digest(prior_actions)
    old = origin(origin(origin(previous)))
    first,_,panel = folders(old)
    earlier,_ = earlier_roster(old)
    older,old_lock = old_inputs(first)
    recent,recent_lock = check_inputs(panel)
    assert (old_lock,recent_lock)==(earlier['legacy'],earlier['matched'])
    source,hold,cross = material(root,first)
    targets = {i:norm(t['reference']) for i,t in source.items()}
    archived = read(first/'joined.private.json')
    assert archived['lock']==digest(read(first/'sealed.json'))
    scores = archived['scoring']
    public = {k:i for i,k in enumerate(sorted([r['key'] for r in older],
              key=lambda k:digest(['public',k,FIRST])),1)}
    original = {str(r['query']):(r['edit'],r['selected'],r['image']) for r in prior['records']
                if r['group']=='T2G'}
    ids,images = identifiers(older,public,source,original)
    inverse = {v:k for k,v in ids.items()}
    fit = sorted([dict(edit=ids[t['order']],image=images[t['image']],fold=t['fold'],
                       pos=t['pos'],neg=t['neg']) for t in train['rows']],key=lambda t:t['edit'])
    events = defaultdict(list)
    for item in prior['records']:
        events[item['index']].append(item)
    tokenizer = AutoTokenizer.from_pretrained(Path(os.environ['M3BENCH_MODEL_PATH']),use_fast=False,
                                              local_files_only=True)
    records,checked = [],Counter()
    for j,r in enumerate(data['rows'],1):
        frozen = read(previous/'policy'/f'{j}.json')
        step = read(root/'policy'/f'{j}.json')
        decoded = read(root/'decode'/f'{j}.json')
        assert digest(frozen)==prior_actions['receipts'][j-1]==step['prior']
        assert digest(decoded)==outputs['receipts'][j-1]
        assert digest(step)==choices['receipts'][j-1]==decoded['action']
        assert step['binding']==decoded['binding']==digest([lock,r])
        assert step['routes']==frozen['routes'] and events[j]
        tag = r['kind']
        n = r['position']
        if r['source'] in ('fresh','direct','extra'):
            src = earlier['rows'][n-1]
            assert r['prompt']['image_sha256']==src['prompt']['image_sha256']
            assert r['prompt']['question'].endswith(src['prompt']['question'])
            n = src['position']
        legacy = r['source']=='legacy'
        parent = older[n-1] if legacy else recent['rows'][n-1]
        for hist in events[j]:
            mode = hist['mode']
            route = step['routes'][mode]
            sid = str(route)
            assert ids.get(route)==hist['selected']
            owner = inverse[hist['edit']]
            assert hist['image']==images[source[owner]['image_sha256']]
            d = frozen['decisions'][sid]
            decision = step['decisions'][sid]
            assert decision['choice']==actions(d,decision['feature'],train['training'])
            result = decoded['outcomes'][sid]
            for k,a in result['arms'].items():
                assert tokenizer.decode(a['ids'],skip_special_tokens=True).strip()==a['raw']
                assert a['eos']==(a['ids'][-1]==tokenizer.eos_token_id)
                checked[k] += 1
            ref = other = lookup = None
            if legacy:
                assert public[parent['key']]==hist['query']
                if tag in ('T2G','T2L'):
                    item = scores[parent['key']]
                    assert item['question']==r['prompt']['question']
                    ref,lookup = item['reference'],item['outputs']
                    assert result['arms']['A']['raw']==lookup['A']
                else:
                    assert tag=='N3'
            elif result['kl'] is None:
                variant = older[parent['prior']-1] if tag=='format_t2g' else None
                ref,other,positive = references(parent,source[owner],hold,variant,scores)
                if tag=='cond':
                    assert positive==hist['positive']
            elif tag in ('n5a','hold_ind','new_ind','direct_ind','extra_ind'):
                question = (cross if tag=='n5a' else hold)[parent['item']]
                assert question['owner']==owner and question['question']==parent['prompt']['question']
                if tag=='n5a':
                    question, = [x for x in hold if x['id']==question['parent']]
                ref = question['answer']
            values = metrics(result,route,owner,targets,ref,other,tag,lookup)
            assert values['A']==hist['arms']['A']
            records.append(dict(index=j,mode=mode,edit=hist['edit'],input=hist['input'],
                                arms=values,audit=result['audit'],**decision))
    assert len(records)==3643 and len({r['input'] for r in records})==3113
    report = dict(registration=REG,previous=PARENT,fit=fit,training=train['training'],solves=train['stats'],
                  features=choices['report'],work=outputs['report'],checked=dict(checked),
                  usage=usage(root),records=records)
    save(root/'indicators.json',report)
    print('EXPORTED',len(records),work_summary(report),stable_usage(root),flush=True)


def work_summary(report):
    return {k:report[k] for k in ('features','work','checked')}
