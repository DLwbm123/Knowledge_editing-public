"""Build the fixed roster after fitting. Decision functions see no outcomes or task tags."""
from collections import Counter
import math

import torch

from .amplitude_calibration_core import expert_for,image_center,prepare,read_response
from .amplitude_calibration_inputs import inputs as earlier_inputs
from .matched_response_inputs import check_inputs as matched_inputs
from .prefix_budget150 import digest,norm,read,save
from .response_certificate_train import quadrants
from .scope_free_core import REG,admissible,encode,operation,similarity
from .scope_free_fit import check_fit,folders,support


def assemble(root):
    assert not (root/'inputs.json').exists()
    _,summary=check_fit(root)
    first,_,matched=folders(root)
    raw,early=earlier_inputs(first)
    old,matched_lock=matched_inputs(matched)
    rows=[]
    seen=set(read(root/'exposure.json'))
    exposures=Counter()
    unique=set()
    for source,items in [('legacy',raw),('matched',old['rows'])]:
        for j,r in enumerate(items,1):
            kind=r.get('kind',r.get('group'))
            if kind=='replay':
                continue
            q=r['prompt']
            assert set(q)=={'image_path','image_sha256','question','dataset','id'}
            uid=digest([REG,source,j,q['id']])
            event=dict(source=source,position=j,kind=kind,prompt=dict(q,id=uid))
            if kind=='N3':
                event['forced']=r['index']
            rows.append(event)
            key=digest([q['image_sha256'],norm(q['question'])])
            if key in seen:
                exposures[kind]+=1
            unique.add(key)
    assert len(rows)==2459 and len({r['prompt']['id'] for r in rows})==len(rows)
    data=dict(reg=REG,rows=rows,training=digest(summary),legacy=early,matched=matched_lock,
              unique=len(unique),exposures=dict(exposures))
    save(root/'inputs.json',dict(data,lock=digest(data)))
    print('BOUND',len(rows),len(unique),exposures)


def roster(root):
    data=read(root/'inputs.json')
    lock=data.pop('lock')
    assert digest(data)==lock and data['reg']==REG and len(data['rows'])==2459
    return data,lock


def context(root,rt,stage):
    pack,summary=check_fit(root)
    body,lock=roster(root)
    assert digest(summary)==body['training']
    centers,regions,binding=support(root)
    assert binding==pack['binding']
    geometry={}
    for i,r in pack['records'].items():
        t=centers[i]
        g=regions[i]
        assert r['state']==rt.cal_bank.lookup[i][1]==t['state']==g['state']
        assert t['source']==g['image']==rt.by_order[i]['native']['image_sha256']
        geometry[i]=dict(vision=t['vision'],radius=t['radius'],grid=g['grid'],radii=g['radii'],
                         anchor=t['anchor'])
    ctx=dict(rows=body['rows'],lock=lock,visual=geometry,policy=pack)
    if stage=='decode':
        from .scope_free_decode import history
        ctx.update(history(root,body,lock,summary))
    return ctx


def visual_match(prep,v):
    distance=float((image_center(prep).cpu()-v['vision']).norm())
    differences=(quadrants(prep).cpu()-v['grid']).norm(dim=-1)
    assert torch.isfinite(differences).all() and math.isfinite(distance)
    return distance<v['radius'] and bool((differences<v['radii']).all())


@torch.no_grad()
def decide(rt,policy,visual,prompt,indices):
    chosen={}
    prep=view=None
    for index in dict.fromkeys(indices):
        if index is None:
            chosen['None']=dict(reason='off',admit=False,op=False,scale=1.)
            continue
        rt.seed(rt.by_order[index]['seed'])
        if prep is None:
            prep=prepare(rt,prompt)
        v=visual[index]
        spec=policy['records'][index]
        inside=visual_match(prep,v)
        if inside and view is None:
            view,=encode(rt,[prompt['question']])
        metrics=similarity(spec['anchor'],view,policy['statistics']) if inside else None
        reason=admissible(inside,metrics,spec['threshold'])
        accept=reason=='accept'
        result=dict(reason=reason,admit=accept,op=False,scale=1.,
                    match=metrics,threshold=spec['threshold'])
        if accept:
            op=operation(spec['native'],prompt['question'])
            # First-position amplitude is downstream of the scope decision.
            r=read_response(rt,expert_for(rt,index),prep)
            a=float(r.double().norm())
            b=float(v['anchor'].to(rt.device).double().norm())
            assert min(a,b)>0 and math.isfinite(a+b)
            result.update(op=op,scale=max(1.,b/a),a=a,b=b)
        chosen[str(index)]=result
    return chosen


def execute(rt,ctx,j,stage,routes):
    r=ctx['rows'][j-1]
    p=r['prompt']
    check=digest([ctx['lock'],r])
    if stage=='policy':
        selected=dict(r0=routes[p['id']])
        if 'forced' in r:
            selected['owner']=r['forced']
        decisions=decide(rt,ctx['policy'],ctx['visual'],p,selected.values())
        return dict(binding=check,routes=selected,decisions=decisions)
    from .scope_free_decode import decode
    step=read(rt.run/'policy'/f'{j}.json')
    assert digest(step)==ctx['actions'][j-1] and step['binding']==check
    return dict(binding=check,step=digest(step),outcomes=decode(rt,ctx,r,step))


def seal(root,stage):
    data,lock=roster(root)
    done=read(root/(stage+'.exit.json'))
    assert done['code']=={'5':0,'6':0} and done['done']==done['all']==2459
    if stage=='decode':
        expected=read(root/'decisions.json')
        assert expected['lock']==lock and expected['reg']==REG
    receipts=[]
    repeats={}
    report=Counter()
    for j,r in enumerate(data['rows'],1):
        v=read(root/stage/f'{j}.json')
        assert v['binding']==digest([lock,r])
        key=(r['prompt']['image_sha256'],r['prompt']['question'])
        if stage=='policy':
            assert set(v['decisions'])==set(map(str,v['routes'].values()))
            curr=v['routes']['r0']
            a=v['decisions'][str(curr)]
            assert repeats.setdefault(key,(curr,a))==(curr,a)
            for choice in v['decisions'].values():
                assert choice['admit']==(choice['reason']=='accept')
                assert choice['admit'] or (not choice['op'] and choice['scale']==1.)
            report[a['reason']]+=1
            report['extra_request']+=a['op']
        else:
            assert expected['receipts'][j-1]==v['step']
            for decision in v['outcomes'].values():
                assert set(decision['arms'])==set('ASCF')
                report.update(decision['work'])
        receipts.append(digest(v))
    dest='decisions.json' if stage=='policy' else 'sealed.json'
    save(root/dest,dict(reg=REG,lock=lock,receipts=receipts,report=dict(report)))
    print('LOCKED',stage,len(receipts),report,flush=True)
