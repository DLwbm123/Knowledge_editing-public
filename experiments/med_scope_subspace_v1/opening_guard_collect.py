"""Private post-seal join. Export only anonymous coordinates and sufficient statistics."""
from collections import Counter,defaultdict
import os
from pathlib import Path

from .amplitude_calibration_core import REG as FIRST
from .amplitude_calibration_inputs import inputs as old_inputs
from .matched_response_export import identifiers,references
from .matched_response_inputs import check_inputs,material
from .prefix_budget150 import digest,norm,read,save
from .response_certificate_train import origin
from .scope_free_collect import metrics
from .scope_free_decode import LOCAL
from .scope_free_fit import folders
from .scope_free_policy import roster as previous
from .scope_free_queue import stable_usage
from .scope_pivot_fit import WRAP as EARLIER,roster as history,rebind
from .opening_guard_core import REG,MOVES,WRAP,SIZES,calibrate
from .opening_guard_fit import roster,training
from .opening_guard_rules import choose
from .runtime import load


def usage(root):
    stages={}
    for phase,n in SIZES.items():
        done=read(root/f'{phase}.exit.json')
        assert done['code']=={'5':0,'6':0} and done['all']==done['done']==n
        cards={}
        all_done=[]
        for slot in (5,6):
            item=read(root/f'{phase}.{slot}.end.json')
            assert item['reg']==REG and item['slot']==slot
            cards[str(slot)]=dict(records=len(item['completed']),seconds=item['elapsed'],
                                  peak=item['peak'],calls=item['gen'],forwards=item['forwards'])
            all_done.extend(item['completed'])
        restored=[]
        if (root/f'{phase}.recovery.json').exists():
            info=read(root/f'{phase}.recovery.json')
            if phase!='train':
                seal=read(root/('sealed.json' if phase=='decode' else 'decisions.json'))
            for idx,token in info['units'].items():
                if phase=='train':
                    assert digest(load(root/'train'/f'{idx}.pt'))==token
                else:
                    assert token==seal['receipts'][int(idx)-1]
                restored.append(int(idx))
        assert sorted(all_done+restored)==list(range(1,n+1))
        stages[phase]=dict(cards=cards,seconds=done['seconds'],restored=len(restored))
    return dict(stages=stages,elapsed=done['elapsed'],bytes_before_export=stable_usage(root))


def collect(root):
    from transformers import AutoTokenizer
    data,lock=roster(root)
    actions=read(root/'decisions.json')
    outputs=read(root/'sealed.json')
    for proof in (actions,outputs):
        assert proof['reg']==REG and proof['lock']==lock and len(proof['receipts'])==3005
    tokenizer=AutoTokenizer.from_pretrained(Path(os.environ['M3BENCH_MODEL_PATH']),use_fast=False,
                                            local_files_only=True)
    trained,train=training(root)
    assert data['training']==digest(train)
    prior_run=origin(root)
    fit,proof=rebind(prior_run)
    old=origin(prior_run)
    past,past_binding=history(prior_run)
    assert data['previous']==past_binding and past['training']==proof['lock']
    assert data['rows'][:2732]==past['rows']
    earlier,binding=previous(old)
    assert binding==past['prior'] and data['rows'][:2459]==earlier['rows']
    first,_,panel=folders(old)
    older,old_lock=old_inputs(first)
    recent,recent_lock=check_inputs(panel)
    assert (old_lock,recent_lock)==(earlier['legacy'],earlier['matched'])
    source,hold,cross=material(root,first)
    targets={i:norm(t['reference']) for i,t in source.items()}
    archived=read(first/'joined.private.json')
    assert archived['lock']==digest(read(first/'sealed.json'))
    scores=archived['scoring']
    public={k:i for i,k in enumerate(sorted([r['key'] for r in older],
            key=lambda k:digest(['public',k,FIRST])),1)}
    owners=defaultdict(list)
    original={}
    for tag,num,route,edit,selected,image in read(old/'topology.json'):
        owners[(num,route)].append((tag,edit,selected,image))
        if tag=='T2G':
            original[str(num)]=(edit,selected,image)
    ids,images=identifiers(older,public,source,original)
    inverse={v:k for k,v in ids.items()}
    public_fit=sorted([dict(edit=ids[v['order']],image=images[v['image']],pos=v['pos'],neg=v['neg'])
                       for v in trained],key=lambda t:t['edit'])
    assert calibrate(public_fit)==train['summary']
    records=[]
    seen={}
    checked=Counter()
    for j,r in enumerate(data['rows'],1):
        tag=r['kind']
        q=r['prompt']
        step=read(root/'policy'/f'{j}.json')
        decoded=read(root/'decode'/f'{j}.json')
        assert digest(decoded)==outputs['receipts'][j-1]
        assert digest(step)==actions['receipts'][j-1]==decoded['action']
        assert step['binding']==decoded['binding']==digest([lock,r])
        assert set(decoded['outcomes'])==set(step['decisions'])
        uid=seen.setdefault((q['image_sha256'],norm(q['question'])),len(seen)+1)
        legacy=r['source']=='legacy'
        fresh=r['source'] in ('fresh','direct')
        n=r['position']
        if fresh:
            src=earlier['rows'][n-1]
            assert src['kind']==('native' if tag.endswith('_pos') else 'hold_ind')
            frame=WRAP if r['source']=='direct' else EARLIER
            assert dict(src['prompt'],id=q['id'],question=frame+src['prompt']['question'])==q
            n=src['position']
        parent=older[n-1] if legacy else recent['rows'][n-1]
        if not fresh:
            assert dict(parent['prompt'],id=q['id'])==q
        for mode,route in step['routes'].items():
            sid=str(route)
            d=step['decisions'][sid]
            outcome=decoded['outcomes'][sid]
            local=tag in LOCAL or tag in ('new_ind','direct_ind')
            assert local==(outcome['kl'] is not None)
            assert choose(d,train['summary']['theta'])==d['choice']
            if d['hard']:
                assert outcome['arms']['A']['ids'][0]==d['a0']!=d['b0']
            used=set(d['choice'].values()).intersection(MOVES)
            assert bool(used)==('P' in outcome['arms'])
            if used:
                assert outcome['arms']['P']['ids'][0]==d['b0']
                outcome['audit']['same_M']=(outcome['arms']['P']['ids']==outcome['arms']['M']['ids'])
            if local:
                assert outcome['audit']['length']==len(outcome['base']['ids'])
                assert set(outcome['audit']['deltas'])==used
            if 'base_length' in d:
                assert len(d['base']['ids'])==d['base_length']
            cached={}
            for k,a in outcome['arms'].items():
                seq=tuple(a['ids'])
                if seq not in cached:
                    cached[seq]=tokenizer.decode(list(seq),skip_special_tokens=True).strip()
                assert cached[seq]==a['raw'] and a['eos']==(seq[-1]==tokenizer.eos_token_id)
                checked[k]+=1
            public_step={k:v for k,v in d.items() if k not in ('base','a0','b0','a','b','scale_m')}
            meta=dict(index=j,input=uid,mode=mode,selected=ids.get(route),
                      step=public_step,audit=outcome['audit'])
            ref=other=lookup=None
            if legacy:
                num=public[parent['key']]
                meta['query']=num
                assigned=owners[num,mode]
                assert assigned
                if tag in ('T2G','T2L'):
                    item=scores[parent['key']]
                    assert item['question']==q['question']
                    ref=item['reference']
                    lookup=item['outputs']
                    assert outcome['arms']['A']['raw']==lookup['A']
                else:
                    assert tag=='N3'
            else:
                assert mode=='r0'
                meta['prior_index']=n
                edit=ids[parent['owner']]
                prior=None
                if tag=='format_t2g':
                    prior=older[parent['prior']-1]
                    edit,_,_=original[str(parent['query'])]
                    meta['query']=parent['query']
                owner=inverse[edit]
                img=images[source[owner]['image_sha256']]
                assigned=[(tag,edit,ids.get(route),img)]
                if fresh:
                    meta['seen_text']=digest(norm(parent['prompt']['question'])) in fit['seen']
                if not local:
                    ref,other,pos=references(parent,source[owner],hold,prior,scores)
                    if tag=='cond':
                        meta.update(pair=parent['item']+1,positive=pos)
                elif tag in ('n5a','hold_ind','new_ind','direct_ind'):
                    question=(cross if tag=='n5a' else hold)[parent['item']]
                    assert question['owner']==owner and question['question']==parent['prompt']['question']
                    if tag=='n5a':
                        question,=[t for t in hold if t['id']==question['parent']]
                    ref=question['answer']
                    meta['parent_seen']=digest(norm(question['question'])) in fit['seen']
            for group,code,chosen,img in assigned:
                owner=inverse[code]
                assert chosen==meta['selected'] and img==images[source[owner]['image_sha256']]
                if tag not in ('n5b','N3'):
                    assert source[owner]['image_sha256']==q['image_sha256']
                if legacy:
                    assert group==archived['rows'][parent['key']]['group']
                values=metrics(outcome,route,owner,targets,ref,other,tag,lookup)
                records.append(dict(**meta,edit=code,image=img,group=group,arms=values))
    assert len(records)==3370 and len(seen)==data['unique']
    summary=dict(registration=REG,training=train['summary'],fit=public_fit,panels=data['panels'],
                 unique_inputs=len(seen),decisions=actions['report'],work=outputs['report'],
                 usage=usage(root),checked=dict(checked),records=records)
    save(root/'indicators.json',summary)
    print('EXPORTED',len(records),len(seen),checked,outputs['report'])
