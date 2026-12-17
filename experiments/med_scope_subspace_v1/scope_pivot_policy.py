"""Freeze the competing question judgments before inspecting any answer trajectories."""
from collections import Counter
import torch

from .matched_response_inputs import frozen
from .matched_response_queue import decide as historical
from .prefix_budget150 import digest,read,save
from .response_certificate_train import origin
from .scope_free_core import encode,representation,similarity
from .scope_free_fit import check_fit
from .scope_free_policy import visual_match
from .scope_pivot_fit import REG,competition,rebind,roster


def context(root,rt,phase):
    old=origin(root)
    body,lock=roster(root)
    fit,proof=rebind(root)
    pack,record=check_fit(old)
    assert proof['old']==digest(record) and proof['lock']==body['training']
    panel=origin(old)
    (first,_,margin),weights,_=frozen(panel)
    dirs=dict(first=first,margin=margin,panel=panel,old=old)
    receipts={k:read(p/'decisions.json') for k,p in dirs.items()}
    assert digest(receipts['old'])==body['actions']
    visuals={}
    for i,v in weights[0].items():
        t=weights[1][i]
        assert v['state']==rt.cal_bank.lookup[i][1]==pack['records'][i]['state']
        visuals[i]=dict(vision=v['vision'],radius=v['radius'],grid=t['grid'],radii=t['radii'])
    ctx=dict(rows=body['rows'],lock=lock,prior=body['prior'],fit=fit,pack=pack,
             dirs=dirs,weights=weights,receipts=receipts,visual=visuals)
    if phase=='decode':
        choices=read(root/'decisions.json')
        assert choices['reg']==REG and choices['lock']==lock
        ctx.update(choices=choices['receipts'],outputs={k:read(p/'sealed.json') for k,p in dirs.items()})
        for k,v in ctx['outputs'].items():
            assert v['lock']==receipts[k]['lock']
    return ctx


def retrieve(ctx,name,idx,part='policy'):
    slot='receipts' if part=='policy' else 'outputs'
    r=read(ctx['dirs'][name]/part/f'{idx}.json')
    assert digest(r)==ctx[slot][name]['receipts'][idx-1]
    return r


def previous(ctx,r,j):
    action=retrieve(ctx,'old',j)
    assert action['binding']==digest([ctx['prior'],r])
    n=r['position']
    if r['source']=='legacy':
        base=retrieve(ctx,'first',n)
        decision=retrieve(ctx,'margin',n)
        assert decision['binding']==digest(base) and base['routes']==action['routes']
        result={}
        for sid,t in action['decisions'].items():
            scale=1. if sid=='None' else decision['actions'][sid]['scales']['M']
            result[sid]=(t,base['actions'].get(sid),scale)
    else:
        assert r['source']=='matched'
        v=retrieve(ctx,'panel',n)
        assert v['route']==action['routes']['r0']
        k=str(v['route'])
        result={k:(action['decisions'][k],v.get('geometry'),v['scales']['M'])}
    return action['routes'],result


def gates(m,u,n,q,eligible):
    # Explicitly separate hard veto, common candidates, and fallback.
    return dict(M=m,U=u,N=n,Q=q,UM=u and m,NM=n and m,QM=q and m,
                Ntry=eligible and (n or m),Qtry=eligible and (q or m))


@torch.no_grad()
def policy(rt,ctx,r,j,routes):
    from .amplitude_calibration_core import prepare
    p=r['prompt']
    current=r['source']=='fresh'
    if current:
        idx=routes[p['id']]
        if idx is not None:
            rt.seed(rt.by_order[idx]['seed'])
        result=historical(rt,ctx['weights'],p,idx)
        route=dict(r0=idx)
        entries={str(idx):(None,result.get('geometry'),result['scales']['M'])}
    else:
        route,entries=previous(ctx,r,j)
    decisions={}
    view=None
    for sid,(past,g,scale) in entries.items():
        idx=None if sid=='None' else int(sid)
        if current:
            inside=idx is not None and visual_match(prepare(rt,p),ctx['visual'][idx])
            admitted=False
        else:
            inside=past['reason'] not in ('off','image')
            admitted=past['admit']
        item=dict(visual=inside,scale_m=scale)
        n=q=False
        if inside:
            assert idx and g is not None
            if view is None:
                view,=encode(rt,[p['question']])
            proto=ctx['pack']['records'][idx]
            stats=ctx['pack']['statistics']
            z=similarity(proto['anchor'],view,stats)
            u=z['valid'] and z['score']>proto['threshold']
            if not current:
                assert u==admitted
            admitted=u
            if z['valid']:
                features=representation(view,stats).mean(0)
                item['competition']=competition(ctx['fit'],features,idx)
                n,q=[item['competition'][k]['admit'] for k in 'NQ']
            item.update(a=g['a'],b=g['b'],ratio=max(1.,g['b']/g['a']))
        else:
            assert not admitted
            item.update(ratio=1.)
        assert not scale>1. or (inside and item['ratio']>1.)
        item['gate']=gates(scale>1.,admitted,n,q,inside and item['ratio']>1.)
        decisions[sid]=item
    return dict(routes=route,decisions=decisions)


def seal(root,stage):
    data,lock=roster(root)
    end=read(root/(stage+'.exit.json'))
    assert end['all']==end['done']==2732 and end['code']=={'5':0,'6':0}
    if stage=='decode':
        frozen=read(root/'decisions.json')
        assert frozen['reg']==REG and frozen['lock']==lock
    report=Counter()
    receipts=[]
    repeated={}
    for j,r in enumerate(data['rows'],1):
        v=read(root/stage/f'{j}.json')
        assert v['binding']==digest([lock,r])
        query=r['prompt']
        key=(query['image_sha256'],query['question'])
        if stage=='policy':
            assert set(v['decisions'])==set(map(str,v['routes'].values()))
            a=v['decisions'][str(v['routes']['r0'])]
            assert repeated.setdefault(key,(a,v['routes']['r0']))==(a,v['routes']['r0'])
            report.update({k:int(y) for k,y in a['gate'].items()})
        else:
            assert v['decision']==frozen['receipts'][j-1]
            for x in v['outcomes'].values():
                report.update(x['work'])
        receipts.append(digest(v))
    save(root/('decisions.json' if stage=='policy' else 'sealed.json'),
         dict(reg=REG,lock=lock,receipts=receipts,report=dict(report)))
    print('LOCKED',stage,len(receipts),report,flush=True)
