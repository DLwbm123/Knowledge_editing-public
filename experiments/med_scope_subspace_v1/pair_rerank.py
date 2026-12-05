"""Fit the preregistered pairwise ridge reranker and evaluate disjoint images."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .g0_t1g import digest, read, save
from .r0_c2 import CORE_POS, inputs, zero_output_checks
from .r0_topk import paired, ranker
from .v0_eval import scores
from .v0dprime import checked_state, index
from .v0dprime_data import image_path, save_torch, vision_pooler
from .v0prime_inputs import original


NEG=('hold_vis','n5b','n3_eval/cross_conflict')
POLICIES=('top1','top5','pair')
SEED=20261205


def prior_sources(c):
    base=Path(c['base'])
    dprime=Path(c['dprime'])
    r0=Path(c['r0_run'])
    top=Path(c['top'])
    prior=read(top/'result.json')
    assert prior['prereg'].startswith('45109c00') and (top/'complete.json').is_file()
    pack=checked_state(dprime/'solve.pt',read(dprime/'solve_receipt.json')['solution'])
    evidence=checked_state(r0/'evidence_solved.pt',read(r0/'evidence_solved.json')['digest'])
    assert pack['owners']==evidence['owners'] and len(pack['owners'])==142
    vc=read(r0/'result.json')['decomposition']['evidence_threshold']
    return base,pack,evidence,vc


def choose_groups(c,owners,pilot):
    base=Path(c['base'])
    cfg=read(base/'layout.json')
    panel=read(cfg['manifest'])
    bank=Path(cfg['bank'])
    assert digest(bank/'events.private.json')==read(bank/'lock.json')['digest']==read(bank/'complete.json')['lock']
    rows=read(bank/'events.private.json')
    anchors={r['owner']:r for r in rows if r['role']=='owner_native'}
    assert set(anchors)==set(owners)
    old=read(base/'eval.private.json')
    protected=set(panel['protected_image_sha256'])
    metadata=Path(cfg['data'])
    vqa=read(metadata/'VQA-RAD/VQA_RAD Dataset Public.json')
    known={Path(r['image_name']).name:str(r['image_case_url']) for r in vqa if r.get('image_case_url')}

    def case_identity(row):
        if row['dataset']=='VQA-RAD':
            key=Path(row.get('original_image_path',row['image_path'])).name
            if key in known:
                return 'case:'+known[key]
        return 'source:'+row['image_sha256']

    anchor_group={o:case_identity(row) for o,row in anchors.items()}
    old_group={anchor_group[o] for o in pilot}
    old_images={r[key] for r in old for key in ('image_sha256','source_sha256')}
    for r in old:
        # Only actual cross-image queries can introduce a new identifiable source.
        if r['role'].startswith('n3_'):
            old_group.add(case_identity(r))
    choices={anchor_group[o] for o in owners if o not in pilot and anchor_group[o] not in old_group
             and anchors[o]['image_sha256'] not in old_images|protected}
    ordered=sorted(choices,key=lambda x:sha256(f'{SEED}:{x}'.encode()).hexdigest())
    cal_group=set(ordered[:(len(ordered)+2)//3])
    eval_group=set(ordered)-cal_group
    cal,test=[],[]
    drop=Counter()
    roles={'owner_hold_vis':'hold_vis','owner_n5b':'n5b','owner_n3_eval':'n3_eval/cross_conflict'}

    for r in rows:
        jobs=[]
        if r['role'] in roles and (r['role']!='owner_n3_eval' or r.get('cross_label')=='cross_conflict'):
            jobs.append((r['owner'],roles[r['role']],None))
        for o,kind in r.get('memberships',[]):
            if kind=='T1G' and o in anchors and anchor_group[o] in eval_group:
                field,=[k for k in panel['t1g_transforms'] if k in Path(r['original_image_path']).stem]
                jobs.append((o,'T1G',field))
        for owner,role,field in jobs:
            if owner not in anchors or owner in pilot:
                continue
            ag=anchor_group[owner]
            if ag not in choices:
                drop['old_anchor/'+role]+=1
                continue
            qg=case_identity(r) if role=='n3_eval/cross_conflict' else ag
            image=r['image_sha256']
            h=r['source_sha256']
            anchor=anchors[owner]['image_sha256']
            if {image,h,anchor}&(old_images|protected) or qg in old_group:
                drop['old_query/'+role]+=1
                continue
            clean=dict(r,id=f"{r['id']}:{role}:{owner}",owner=owner,group=ag,query_group=qg,
                       anchor_sha256=anchor,role=role,transform=field,bank_id=r['id'],
                       cluster=qg if role in NEG else ag)
            (cal if ag in cal_group else test).append(clean)

    def identities(items):
        return {value for r in items for value in (r['group'],r['query_group'],r['image_sha256'],
                                                   r['source_sha256'],r['anchor_sha256'])}

    cal_id=identities(cal)
    kept=[]
    for r in test:
        if identities([r])&cal_id:
            drop['cal_overlap/'+r['role']]+=1
        else:
            kept.append(r)
    test=kept
    assert not identities(cal)&identities(test)
    assert not (identities(cal)|identities(test))&(old_images|old_group|protected)
    assert {r['role'] for r in cal}==set(NEG) and {r['role'] for r in test}==set(NEG)|{'T1G'}
    assert {r['transform'] for r in test if r['role']=='T1G'}=={'blur','contrast','crop','noise'}
    for tag,items in (('cal',cal),('test',test)):
        seen={}
        for r in items:
            key=r['owner'],r['image_sha256'],r['question'],r['role']
            if key in seen:
                drop['duplicated/'+r['role']]+=1
            else:
                seen[key]=r
        items=list(seen.values())
        assert len({r['id'] for r in items})==len(items)
        save(f'{tag}.private.json',items)
    result={'dropped':dict(drop),'admitted_owners':len(owners),'old_pilot_owners':len(pilot)}
    for tag in ('cal','test'):
        f=f'{tag}.private.json'
        x=read(f)
        by=defaultdict(list)
        for r in x:
            by[r['role'] if r['role'] in NEG else 'T1G/'+r['transform']].append(r)
        result[tag]=dict(digest=digest(f),events=len(x),image_groups=len({r['cluster'] for r in x}),
                    owner_groups=len({r['group'] for r in x}),roles=
                    {k:dict(events=len(v),images=len({r['image_sha256'] for r in v}),
                            groups=len({r['cluster'] for r in v})) for k,v in sorted(by.items())})
    result['source_overlap']=0
    return result


def candidate_arrays(rank_state,case,vc,owners,vc_min):
    order=rank_state['ranked'].numpy()[:,:5]
    ds=rank_state['distance'].numpy()[:,:5]
    radius=np.array([[rank_state['radius'][int(e)] for e in row] for row in order])
    assert np.all(np.isfinite(radius))
    # No admitted zero-radius candidate except a possible exact match at zero.
    closeness=1-np.divide(ds,radius,out=np.zeros_like(radius),where=radius>0)
    assert np.array_equal(ds[:,0]<=radius[:,0],rank_state['on'].numpy())
    cols={e:i for i,e in enumerate(owners)}
    cols=np.array([[cols.get(e,0) for e in row] for row in order])
    valid=rank_state['on'].numpy()[:,None]&np.isin(order,owners)&(ds<=radius)
    rr=np.arange(len(order))[:,None]
    f=np.stack((case[rr,cols],vc[rr,cols],closeness),axis=-1)
    eligible=valid&(f[:,:,1]>vc_min)
    return order,f,eligible


def ridge_pairs(order, f, eligible, rows):
    pairs,weights=[],[]
    groups=set()
    roles=Counter()
    for row, ids, feature, allowed in zip(rows,order,f,eligible,strict=True):
        belongs=np.flatnonzero(ids==row['owner'])
        if len(belongs)!=1 or not allowed[belongs[0]]:
            continue
        who=belongs[0]
        earlier=np.arange(len(ids))<who
        higher=feature[:,0]>feature[who,0]
        negative=np.flatnonzero(allowed&(earlier|higher))
        if len(negative):
            pairs.extend(feature[who]-feature[negative])
            weights.extend([1/len(negative)]*len(negative))
            groups.add(row['cluster'])
            roles[row['role']]+=1
    samples=np.array(pairs,dtype='float64')
    assert samples.ndim==2 and samples.shape[1]==3 and len(groups)>=2
    weights=np.array(weights)
    weights/=weights.sum()
    scale=np.maximum(np.sqrt(weights@(samples**2)),1e-6)
    x=samples/scale
    cov=x.T@(weights[:,None]*x)
    w=np.linalg.solve(cov+.1*np.eye(3),x.T@weights)
    pack=dict(w=w.tolist(),scale=scale.tolist(),pairs=len(pairs),events=sum(roles.values()),
              images=len(groups),by_role=dict(roles),weighted_pair_margin=float(weights@(x@w)),
              ridge_normal_equation_error=float(np.max(np.abs((cov+.1*np.eye(3))@w-x.T@weights))))
    return pack


def rank_policies(order, f, eligible, coef):
    score=f[:,:,0]
    learned=(f/np.array(coef['scale']))@np.array(coef['w'])
    platform={'top1':(1,score),'top5':(5,score),'pair':(5,learned)}
    picked={}
    for name,(k,value) in platform.items():
        rated=np.where(eligible[:,:k],value[:,:k],float('-inf'))
        # Argmax keeps the closest R0 candidate when fitted scores tie.
        column=rated.argmax(axis=1)
        i=np.arange(len(order))
        valid=np.isfinite(rated[i,column])
        chosen=np.where(valid,order[i,column],-1)
        picked[name]=(chosen,np.where(valid,f[i,column,0],float('-inf')))
    return picked


def prepare(c):
    base,pack,evidence,tau=prior_sources(c)
    meta=choose_groups(c,pack['owners'],pack['pilot'])
    top=Path(c['top'])
    rows,owners,_,vc,case,_=inputs(c)
    ranks=checked_state(top/'ranks.pt',read(top/'capture.json')['digest'])
    assert ranks['ids']==[r['id'] for r in rows]
    state=scores(vc.numpy().astype('float64'),evidence)[:,:,0]
    order, f, eligible=candidate_arrays(ranks,case,state,owners,tau)
    ii=np.array([i for i,row in enumerate(rows) if row['role'] in CORE_POS])
    assert len(ii)==219 and all(rows[i]['owner'] in pack['pilot'] for i in ii)
    weights=ridge_pairs(order[ii],f[ii],eligible[ii],[rows[i] for i in ii])
    methods=rank_policies(order[ii],f[ii],eligible[ii],weights)
    gold=np.array([rows[i]['owner'] for i in ii])
    weights['fit_correct_winner']={k:int((m[0]==gold).sum()) for k,m in methods.items()}
    save('model.json',weights)
    save('fit_receipt.json',dict(prereg=c['prereg'],data=meta,fit=weights,model=digest('model.json'),
                               pilot_rank_digest=read(top/'capture.json')['digest'],
                               prior_c2=read(Path(c['dprime'])/'solve_receipt.json')['solution'],
                               prior_vc=read(Path(c['r0_run'])/'evidence_solved.json')['digest']))


def locked(c,split):
    receipt=read('fit_receipt.json')
    release=read('fit_release.json')
    assert release['commit'] and release['digest']==digest('fit_receipt.json')
    assert receipt['model']==digest('model.json')
    path=f'{split}.private.json'
    assert receipt['data'][split]['digest']==digest(path)
    return read(path)


def capture_routes(c,split):
    from .runtime import FrozenRuntime

    rows=locked(c,split)
    by_input={}
    for r in rows:
        by_input.setdefault((r['image_sha256'],r['question']),r)
    model=FrozenRuntime(Path.cwd(),dict(outputs=str(Path.cwd().parent),deadline=c['deadline']-60,
                       memory_bytes=c['full_memory'],max_forwards=len(by_input),max_generations=0))
    radius,rank=ranker(model)
    print('MODEL_READY R0',split,flush=True)
    computed={}
    for i,(key,r) in enumerate(by_input.items(),1):
        computed[key]=rank(r)
        if i==1 or i%50==0:
            print('PROGRESS',i,len(by_input),split,flush=True)
    aligned=[computed[r['image_sha256'],r['question']] for r in rows]
    ranked,dist,on=zip(*aligned,strict=True)
    path=f'{split}_rank.pt'
    save_torch(path,dict(ids=[r['id'] for r in rows],ranked=torch.tensor(ranked),
                        distance=torch.tensor(dist,dtype=torch.float32),on=torch.tensor(on),radius=radius))
    save(f'{split}_rank.json',dict(forwards=len(computed),generations=model.generations,
                                 digest=digest(path),events=len(rows)))


def capture_vision(c,split):
    from PIL import Image, ImageFilter
    rows=locked(c,split)
    by_image={r['image_sha256']:r for r in rows}
    embed=vision_pooler(c,'VP')
    vp,vc=[],[]
    print('MODEL_READY',split,flush=True)
    for i,(key,r) in enumerate(by_image.items(),1):
        if time.time()>=c['deadline']-60:
            raise TimeoutError('Vision capture deadline')
        assert digest(image_path(r))==key
        with Image.open(image_path(r)) as frame:
            im=frame.convert('RGB')
        vp.append(embed(im.filter(ImageFilter.GaussianBlur(3.0))))
        vc.append(embed(im,'VC'))
        if i==1 or i%50==0:
            print('PROGRESS',i,len(by_image),split,flush=True)
    path=f'{split}_vision.pt'
    save_torch(path,dict(keys=list(by_image),vp=torch.stack(vp),vc=torch.stack(vc)))
    save(f'{split}_vision.json',dict(forwards=2*len(by_image),images=len(by_image),generations=0,
                                   digest=digest(path),peak_bytes=torch.cuda.max_memory_reserved()))


def predictions(c,split):
    rows=locked(c,split)
    _,pack,evidence,tau=prior_sources(c)
    rank=checked_state(f'{split}_rank.pt',read(f'{split}_rank.json')['digest'])
    assert rank['ids']==[r['id'] for r in rows]
    vs=checked_state(f'{split}_vision.pt',read(f'{split}_vision.json')['digest'])
    assert set(vs['keys'])=={r['image_sha256'] for r in rows}

    def matrix(key,spec):
        features=index(vs['keys'],vs[key])
        aligned=torch.stack([features[r['image_sha256']] for r in rows]).numpy().astype('float64')
        return scores(aligned,spec)[:,:,0]

    case=matrix('vp',pack['models']['C2'])
    vc=matrix('vc',evidence)
    order,f,eligible=candidate_arrays(rank,case,vc,pack['owners'],tau)
    choices=rank_policies(order,f,eligible,read('model.json'))
    return rows,rank,choices,order,eligible


def calibrate(c):
    rows,_,methods,_,_=predictions(c,'cal')
    before={}
    for key,(chosen,value) in methods.items():
        per={}
        for family in NEG:
            ix=[i for i,row in enumerate(rows) if row['role']==family]
            scored=[i for i in ix if np.isfinite(value[i])]
            per[family]=dict(events=len(ix),images=len({rows[i]['image_sha256'] for i in ix}),
                  eligible_images=len({rows[i]['image_sha256'] for i in scored}),
                  peak=float(value[scored].max()) if scored else None)
        threshold=float(value.max())
        assert not np.any(value>threshold)
        before[key]=dict(families=per,limit=threshold if np.isfinite(threshold) else None)
    save('calibration.json',dict(methods=before,fit=digest('fit_receipt.json'),
                                 split=read('fit_receipt.json')['data']['cal']['digest']))


def analyze(c):
    bind=read('cal_release.json')
    assert bind['commit'] and bind['digest']==digest('calibration.json')
    calibrated=read('calibration.json')
    assert calibrated['fit']==digest('fit_receipt.json')
    rows,rank,methods,order,eligible=predictions(c,'test')
    targets=np.array([r['owner'] for r in rows])
    correct=(order==targets[:,None])
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r['role']].append(i)
        if r['role']=='T1G':
            groups[f"T1G/{r['transform']}"].append(i)
    group={k:np.array(v) for k,v in groups.items()}
    from .r0_c2 import history_r0
    no_graph=history_r0(c,rows)
    equal=total=0
    top=rank['ranked'].numpy()[:,0]
    on=rank['on'].numpy()
    for i,r in enumerate(rows):
        key=(r['image_sha256'],r['question'])
        if r['role']=='T1G' and key in no_graph:
            total+=1
            equal+=int(no_graph[key]==(int(top[i]) if on[i] else None))
    stats={}
    rights={}
    for key,(choice,value) in methods.items():
        cut=calibrated['methods'][key]['limit']
        if cut is None:
            cut=float('-inf')
        on=(choice>=0)&(value>cut)
        before=(choice==targets)&(choice>=0)
        rights[key]=on&before
        k=1 if key=='top1' else 5
        available=(eligible[:,:k]&correct[:,:k]).any(axis=1)
        table={}
        for f,ii in group.items():
            table[f]=dict(n=len(ii),opened=int(on[ii].sum()),
                       covered=int(available[ii].sum()),winner=int(before[ii].sum()),
                       correct=int(rights[key][ii].sum()),other=int((on[ii]&~before[ii]).sum()))
        audited=zero_output_checks(c,rows,choice,{f:group[f] for f in NEG},{key:on})[key]
        stats[key]=dict(families=table,negative_audit=audited)
    for key in ('top1','pair'):
        stats[key]['paired_vs_top5']={f:paired(rights[key],rights['top5'],ii,rows) for f,ii in group.items()
                                      if f.startswith('T1G')}
    target=stats['pair']['families']
    checks=dict(blur=target['T1G/blur']['correct']>=.90*target['T1G/blur']['n'],
                t1g=target['T1G']['correct']>=.95*target['T1G']['n'],
                wrong=target['T1G']['other']<=1,negatives=all(target[k]['opened']==0 for k in NEG))
    evidence={split:{kind:read(f'{split}_{kind}.json') for kind in ('rank','vision')} for split in ('cal','test')}
    save('result.json',dict(prereg=c['prereg'],fit_release=read('fit_release.json'),cal_release=bind,
        fit=read('fit_receipt.json'),calibration=calibrated,metrics=stats,checks=checks,passed=all(checks.values()),
        prior_r0_parity={'n':total,'agree':equal},capture=evidence))


if __name__=='__main__':
    step,*args=sys.argv[1:]
    config=read('config.json')
    {'prepare':prepare,'rank':capture_routes,'vision':capture_vision,
     'calibrate':calibrate,'evaluate':analyze}[step](config,*args)
