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
from .scope_pivot_fit import REG,WRAP,roster,rebind


def usage(root):
    stages={}
    for phase in ('policy','decode'):
        done=read(root/f'{phase}.exit.json')
        assert done['code']=={'5':0,'6':0} and done['all']==done['done']==2732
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
            seal=read(root/('sealed.json' if phase=='decode' else 'decisions.json'))
            for idx,token in info['units'].items():
                assert token==seal['receipts'][int(idx)-1]
                restored.append(int(idx))
        assert sorted(all_done+restored)==list(range(1,2733))
        stages[phase]=dict(cards=cards,seconds=done['seconds'],restored=len(restored))
    return dict(stages=stages,elapsed=done['elapsed'],bytes_before_export=stable_usage(root))


def exposure_audit(old,data):
    """Search all training views including FIT on every training image, without test labels."""
    exposure=set(read(old/'exposure.json'))
    images={r['prompt']['image_sha256'] for r in data['rows'] if r['kind']=='native'}
    assert len(images)==129
    report={}
    for tag in ('native','hold_ind','n5a','new_ind','new_pos'):
        total=same=any_image=0
        for r in data['rows']:
            if r['kind']!=tag:
                continue
            p=r['prompt']
            key=norm(p['question'])
            total+=1
            same+=int(digest([p['image_sha256'],key]) in exposure)
            any_image+=int(any(digest([img,key]) in exposure for img in images))
        report[tag]=dict(n=total,same_image=same,any_image=any_image)
    assert report['hold_ind']['any_image']==data['stats']['new_ind']['parent_text_seen']
    return dict(images=len(images),unique_training_inputs=len(exposure),panels=report)


def collect(root):
    from transformers import AutoTokenizer
    data,lock=roster(root)
    actions=read(root/'decisions.json')
    outputs=read(root/'sealed.json')
    for proof in (actions,outputs):
        assert proof['reg']==REG and proof['lock']==lock and len(proof['receipts'])==2732
    tokenizer=AutoTokenizer.from_pretrained(Path(os.environ['M3BENCH_MODEL_PATH']),use_fast=False,
                                            local_files_only=True)
    fit,train=rebind(root)
    assert data['training']==train['lock']
    old=origin(root)
    earlier,binding=previous(old)
    assert binding==data['prior'] and data['rows'][:2459]==earlier['rows']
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
    records=[]
    seen={}
    checked=Counter()
    for j,r in enumerate(data['rows'],1):
        tag=r['kind']
        q=r['prompt']
        step=read(root/'policy'/f'{j}.json')
        decoded=read(root/'decode'/f'{j}.json')
        assert digest(decoded)==outputs['receipts'][j-1]
        assert digest(step)==actions['receipts'][j-1]==decoded['decision']
        assert step['binding']==decoded['binding']==digest([lock,r])
        assert set(decoded['outcomes'])==set(step['decisions'])
        uid=seen.setdefault((q['image_sha256'],norm(q['question'])),len(seen)+1)
        legacy=r['source']=='legacy'
        fresh=r['source']=='fresh'
        n=r['position']
        if fresh:
            src=earlier['rows'][n-1]
            assert src['kind']=={'new_pos':'native','new_ind':'hold_ind'}[tag]
            assert dict(src['prompt'],id=q['id'],question=WRAP+src['prompt']['question'])==q
            n=src['position']
        parent=older[n-1] if legacy else recent['rows'][n-1]
        if not fresh:
            assert dict(parent['prompt'],id=q['id'])==q
        for mode,route in step['routes'].items():
            sid=str(route)
            d=step['decisions'][sid]
            outcome=decoded['outcomes'][sid]
            z=outcome['pivot']
            local=tag in LOCAL or tag=='new_ind'
            assert (outcome['kl'] is not None)==local
            if z is not None:
                a,b=[outcome['arms'][k]['ids'] for k in 'AB']
                i=z['index']
                assert a[:i]==b[:i] and a[i]!=b[i]
                assert z['ok']['P']==('P' in outcome['arms'])
                if 'P' in outcome['arms']:
                    acted=outcome['arms']['P']['ids']
                    assert acted[:i+1]==b[:i+1]
                    common=next((k for k,(x,y) in enumerate(zip(acted,b)) if x!=y),
                                min(len(acted),len(b)))
                    z=dict(z,length_a=len(a),length_b=len(b),length_p=len(acted),
                           same_b=acted==b,common_b=common)
                    if local:
                        outcome['kl']['P']=outcome['kl']['A']+z['effect']['P']
                if local:
                    path=outcome['base']['ids']
                    assert z['length']==len(path) and z['on_base']==(i<len(path) and path[:i]==a[:i])
            cached={}
            for k,a in outcome['arms'].items():
                seq=tuple(a['ids'])
                if seq not in cached:
                    cached[seq]=tokenizer.decode(list(seq),skip_special_tokens=True).strip()
                assert cached[seq]==a['raw'] and a['eos']==(seq[-1]==tokenizer.eos_token_id)
                checked[k]+=1
            meta=dict(index=j,input=uid,mode=mode,selected=ids.get(route),gate=d['gate'],visual=d['visual'],
                      ratio=d['ratio'],competition=d.get('competition'),pivot=z)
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
                elif tag in ('n5a','hold_ind','new_ind'):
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
    assert len(records)==3097 and len(seen)==data['unique']
    keep={k:train[k] for k in ('training_groups','views','dimension','ridge','rival_range')}
    summary=dict(registration=REG,fit=keep,groups=data['stats'],unique_inputs=len(seen),
                 decisions=actions['report'],work=outputs['report'],usage=usage(root),
                 checked=dict(checked),exposure=exposure_audit(old,data),records=records)
    save(root/'indicators.json',summary)
    print('EXPORTED',len(records),len(seen),checked,outputs['report'])
