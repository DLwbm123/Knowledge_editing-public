"""Train and lock the response selector, then evaluate on the exposed ten-source panel."""
from collections import Counter
from copy import deepcopy
from functools import wraps
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode, flags, project, roster
from .analytic_hard_budget import make_batch
from .analytic_qcqp_scale import file_for
from .analytic_single_core import seed_for, teacher
from .decision_action import (METHODS, calibrate_background, decide, disagreement, evidence,
                              fingerprint, fit_response, registered_similarity)
from .decision_cost import kl_from
from .features import capture
from .g0_run import usable
from .g0_t1g import digest, norm, read, save
from .train_value import mounted


POS = ('native','fit','held','official','t1g')
FAMILIES = ('blur','noise','contrast','crop')
PANELS = [('old','0','D'),('new','1','D2')]


def train_items(config):
    # Do not call evaluation() or roster() in this phase.
    for path,phase,arm in PANELS:
        root = Path(config[path])/phase
        lock = read(root/'weights.lock.json')
        assert lock['panel']==digest(root/'panel.json')
        panel = read(file_for(root,'train'))
        assert len(panel)==len(lock['states'])==5
        for i,item in enumerate(panel):
            b = item['bundle']
            pos = [b['native'],*b['fit'],item['hard']]
            neg = [*b['train_ind'],*item.get('extra',[])]
            assert len(pos)==6 and len(neg)==2+2*int(phase)
            assert all(r['image_sha256']==b['native']['image_sha256'] and
                       r['owner']==b['owner'] for r in pos+neg)
            path = root/f's{i}.{arm}.pt'
            assert digest(path)==lock['states'][i][arm]
            yield f'{phase}-{i}',b['owner'],pos,neg,path


def pixels(rt,row):
    with Image.open(rt.record(row).image_path) as image:
        return fingerprint(image)


@torch.no_grad()
def train_response(rt,row,expert):
    rt.seed(seed_for(row))
    with rt.tokenize_images():
        batch = rt.runtime.build_question_batch(rt.record(dict(row,answer='')))
    assert batch.image_sha256==row['image_sha256']
    inputs=batch.forward_kwargs()
    inputs['inputs_embeds']=inputs['inputs_embeds'].float()
    with capture(rt.layer) as prompt:
        rt.forward(inputs)
    x,=prompt
    assert batch.key_token_index==x.size(1)-1
    return expert.residual(x)[0,-1].float().cpu().numpy()


def background_data(job):
    root=Path(job['background'])
    path=root/'training.private.json'
    assert digest(path)==read(root/'training_roster.json')['digest']
    data=read(path)
    keys=data['background']
    assert len(keys)==len(set(keys))==259
    assert all(data['images'][k]['image_sha256']==k for k in keys)
    return [data['images'][k] for k in keys]


@torch.no_grad()
def fit(rt,out,job):
    lockfile=out/'frozen.json'
    if lockfile.exists():
        return read(lockfile)
    start=time.monotonic()
    data=background_data(job)
    cal=calibrate_background([pixels(rt,r) for r in data],[r['dataset'] for r in data])
    assert cal['rank']==258
    root=Path(job['visual'])
    path=root/'evidence_solved.pt'
    assert digest(path)==read(root/'evidence_solved.json')['digest']
    vc=torch.load(path,map_location='cpu',weights_only=True)
    threshold=read(root/'result.json')['decomposition']['evidence_threshold']
    assert abs(threshold-.5658805630055516)<1e-14
    owners={}
    cfg=read(Path(job['parent'])/'job.json')
    for tag,owner,pos,neg,weights in train_items(cfg):
        assert owner not in {v['owner'] for v in owners.values()}
        expert=rt.expert(owner,torch.load(weights,map_location='cpu',weights_only=True))
        x=np.stack([train_response(rt,r,expert) for r in pos+neg])
        m=fit_response(x[:6],x[6:])
        pred=np.array([evidence(m,u)[0] for u in x])
        j=vc['owners'].index(owner)
        saved=out/(tag+'.private.npz')
        arrays=dict(**m,vc=vc['w'][j,0].double().numpy(),offset=float(vc['b'][j,0]),
                    reference=pixels(rt,pos[0])[0],scores=pred)
        if not saved.exists():
            np.savez(saved,**arrays)
        else:
            with np.load(saved,allow_pickle=False) as loaded:
                assert all(np.array_equal(arrays[k],loaded[k]) for k in arrays)
        owners[tag]=dict(owner=owner,state=digest(weights),model=digest(saved),gap=m['gap'],
                         support=m['support'],min_pos=float(pred[:6].min()),max_neg=float(pred[6:].max()),
                         positives=len(pos),negatives=len(neg))
        print('FIT',tag,flush=True)
    assert len(owners)==10
    save(lockfile,dict(owners=owners,threshold=threshold,calibration=cal,
                       seconds=time.monotonic()-start,forwards=rt.forwards))
    return read(lockfile)


def match(row):
    return row['owner'],row['image_sha256'],row['question']


def events(job,locked):
    parent=Path(job['parent'])
    bank=Path(job['bank'])
    rows=roster(read(parent/'job.json'))
    assert digest(bank/'events.private.json')==read(bank/'complete.json')['lock']
    owners={v['owner'] for v in locked['owners'].values()}
    bank_rows={r['id']:r for r in read(bank/'events.private.json') if r['owner'] in owners}
    assert owners=={item['bundle']['owner'] for _,_,item,_,_,_ in rows}
    bases={}
    with (bank/'outputs.private.jsonl').open() as f:
        for v in map(json.loads,f):
            if v['id'] in bank_rows and 'Base' in v['arms']:
                key=match(bank_rows[v['id']])
                raw=v['arms']['Base']['raw']
                assert bases.setdefault(key,raw)==raw
    blocked={r['image_sha256'] for r in background_data(job)}
    updated=read(parent/'4/verified.json')['events']
    manifest=[]
    for phase,i,item,groups,paths,_ in rows:
        tag=f'{phase}-{i}'
        arm=PANELS[int(phase)][2]
        owner=item['bundle']['owner']
        assert locked['owners'][tag]['owner']==owner and locked['owners'][tag]['state']==digest(paths[arm])
        for role,k in [('T1G','t1g'),('owner_hold_vis','hold_vis'),('owner_n5b','n5b')]:
            groups[k]=[r for r in bank_rows.values() if r['owner']==owner and r['role']==role]
            assert len(groups[k])==(4 if role=='T1G' else 1)
        assert groups['n5b'][0]['parent']==groups['hold_vis'][0]['id']
        target = norm(item['bundle']['native']['answer'])
        for role,records in groups.items():
            for j,row in enumerate(records):
                name=f'{tag}-{role}-{j}'
                assert row['owner']==owner and row['image_sha256'] not in blocked
                aux=role in ('t1g','hold_vis','n5b')
                family=None
                if role=='t1g':
                    family,=[f for f in FAMILIES if f in Path(row['original_image_path']).stem]
                    assert row['eligible'] and norm(row['answer'])==target
                base=bases.get(match(row))
                previous=None if aux else read(parent/(name+'.json'))
                if role.startswith('n5a'):
                    path=parent/'4'/(name+'.private.json')
                    assert digest(path)==read(parent/'4/lock.json')[name]
                    base=read(path)['raw']
                    previous,=[r for r in updated if r['phase']==phase and r['index']==i+1]
                elif role=='hold_ind' or role.startswith('cross_'):
                    assert base is not None and row['base_tokens']==base['tokens']
                assert base is not None or role=='n5b'
                reference=row.get('answer')
                if role.startswith('n5a'):
                    reference=groups['hold_ind'][0]['answer']
                if role in ('hold_vis','n5b','cross_nogold'):
                    reference=None
                manifest.append(dict(tag=tag,phase=phase,index=i+1,key=name,arm=arm,
                   state=paths[arm],owner=owner,target=target,gold=norm(reference or ''),
                   role=role,ordinal=j+1,row=row,base=base,family=family,previous=previous))
    assert len({v['key'] for v in manifest})==len(manifest)==217
    assert Counter(v['family'] for v in manifest if v['family'])=={k:10 for k in FAMILIES}
    return manifest


def seal_bases(rt,out,manifest):
    seals={}
    rt.runtime.generation_config['max_new_tokens']=1024
    try:
        for v in manifest:
            row=v['row']
            if v['base'] is None:
                path=out/(v['key']+'.base.private.json')
                if not path.exists():
                    answer=decode(rt,dict(row,answer='',base_tokens=None),None)
                    save(path,dict(binding=rt.base_binding(row),raw=answer))
                assert read(path)['binding']==rt.base_binding(row)
                v['base']=read(path)['raw']
            seals[v['key']]=rt.digest(dict(binding=rt.base_binding(row),raw=v['base']))
    finally:
        rt.runtime.generation_config['max_new_tokens']=128
    lock=out/'base.lock.json'
    if not lock.exists():
        save(lock,seals)
    assert read(lock)==seals
    print('BASE_LOCKED',len(seals),flush=True)

class CandidatePair:
    """Apply the frozen expert in the edited stream only."""
    def __init__(self,expert,width):
        self.expert=expert
        self.width=width
        self.end=True
        self.response=None

    def residual(self,x):
        if not self.end:
            return x.new_zeros((*x.shape[:-1],self.width))
        y=self.expert.residual(x)
        if self.response is None:
            self.response=y[0,-1].detach().float().cpu().numpy()
        return y


def first_difference(b,e):
    different=(b.argmax(-1)!=e.argmax(-1)).nonzero(as_tuple=True)[0]
    if not different.numel():
        return None,None
    i=int(different[0])
    return i,disagreement(b[i],e[i])


def select(info,cost):
    return decide(info['score'],info['amplitude'],info['centroid'],info['aligned'],
                  info['identity'],info['sufficient'],cost)


def support(response,clip,sim,model,frozen):
    score,amplitude,centroid=evidence(model,response)
    vc=float(clip@model['vc']-model['offset'])
    cut=frozen['calibration']['cut']
    return dict(score=score,amplitude=amplitude,centroid=centroid,
                similarity=sim[0],centered=sim[1],vc=vc,aligned=bool(sim[0]>cut[0]),
                identity=bool(sim[1]>cut[1]),sufficient=bool(vc>frozen['threshold']))


@torch.no_grad()
def branch_decode(rt,row,expert,params,frozen,*,selector=select):
    """Use the original selector unless an explicit pre-fitted rule is supplied."""
    model=rt.runtime.llava_model()
    pair=CandidatePair(expert,rt.layer.out_features)
    forward=model.forward
    original=vars(model).get('forward')
    sim=registered_similarity(params['reference'],pixels(rt,row)[0])
    clips=[]
    def get_clip(_module,_args,value):
        clip=value[0] if isinstance(value,tuple) else value
        clips.append(clip[0,0].detach().half().cpu().double().numpy())
    layer=rt.prefill[2].vision_tower.vision_model.encoder.layers[-2]
    handle=layer.register_forward_hook(get_clip)
    cache=None
    info=None
    trace=[]
    fork=None
    choices=None
    costs=None

    @wraps(forward)
    def step(*args,**kwargs):
        nonlocal cache,info,fork,choices,costs
        if choices is not None:
            pair.end=choices['full']
            return forward(*args,**kwargs)
        if not trace:
            cache=deepcopy(kwargs.get('past_key_values'))
        pair.end=True
        end=forward(*args,**kwargs)
        if info is None:
            clip,=clips
            info=support(pair.response,clip,sim,params,frozen)
        pair.end=False
        base=forward(*args,**dict(kwargs,past_key_values=cache))
        cache=base.past_key_values
        b,e=base.logits[0,-1],end.logits[0,-1]
        tokens=(int(b.argmax()),int(e.argmax()))
        trace.append(tokens)
        if tokens[0]!=tokens[1]:
            fork=len(trace)-1
            costs=disagreement(b,e)
            choices=selector(info,costs)
            # Whichever output we return supplies its own cache to the next step.
            return end if choices['full'] else base
        # Expose the Base distribution while keeping the candidate cache alive.
        end.logits[0,-1]=b
        return end

    model.forward=step
    try:
        answer=decode(rt,dict(row,answer='',base_tokens=None),pair)
    finally:
        handle.remove()
        if original is None:
            del model.forward
        else:
            model.forward=original
    assert info is not None and len(trace)>0
    if choices is None:
        choices=selector(info,None)
    return answer,trace,dict(**info,fork=fork,costs=costs,choices=choices)


def verify_choice(raw,trace,decision,base,end):
    b,e=base['tokens'][:128],end['tokens'][:128]
    n=len(trace)
    assert [v[0] for v in trace]==b[:n] and [v[1] for v in trace]==e[:n]
    chosen=end if decision['choices']['full'] else base
    assert raw['tokens']==chosen['tokens'][:128]
    if len(chosen['tokens'])<=128:
        assert raw['answer']==chosen['answer']
    if decision['fork'] is None:
        assert b==e==raw['tokens'] and n==len(b)
    else:
        assert decision['fork']==n-1 and b[n-1]!=e[n-1]


@torch.no_grad()
def forced(rt,v,experts,decision):
    base=v['base']
    if not usable(base,rt.eos):
        return dict(valid=False)
    row=dict(v['row'],base_tokens=base['tokens'])
    batch=make_batch(rt,row,'base')
    b,t=teacher(rt,batch)
    assert t.tolist()==[x for x in base['tokens'] if x!=rt.eos]
    logb=b.double().log_softmax(-1)
    def kl(z):
        return kl_from(logb,z.double().log_softmax(-1))
    def edited(a):
        with mounted(rt,experts[a]) as hook:
            z,_=teacher(rt,batch,hook)
        return z
    anchor=edited('med')
    x=edited('end')
    distance=kl(x)
    switch=project(anchor,x)[1]
    absolute=dict(med=float(kl(anchor).mean()),mdu=float(kl(edited('mdu')).mean()),
                  end=float(distance.mean()),switch=float(kl(switch).mean()),base=0.)
    error=None
    prev=v['previous']
    if prev is not None and prev.get('valid',True):
        ref={'med':'med','mdu':'mdu','end':v['arm'],'switch':v['arm']+'/switch'}
        error=max(abs(absolute[a]-prev['arms'][key]['base_kl']) for a,key in ref.items())
        assert error<=1e-6,(v['key'],error)
    pos,costs=first_difference(b,x)
    choices=select(decision,costs)
    real=decision['fork']
    # The denominator includes the full frozen Base continuation except EOS.
    def amount(k):
        return 0. if k is None else float(distance[k:].sum()/len(t))
    replay,actual=amount(pos),amount(real)
    for a in METHODS:
        absolute[a]=replay if choices[a] else 0.
    alternative={a:actual if decision['choices'][a] else 0. for a in METHODS}
    # Only positions on both trajectories are comparable. A fork at the Base
    # EOS has no teacher-forced cost, because the mask excludes that token.
    limit=min(len(t),128)
    def shared(k):
        return k if k is not None and k<limit else None
    compare=shared(pos)==shared(real)
    return dict(valid=True,positions=len(t),absolute=absolute,actual=alternative,
        error=error,fork=pos,costs=costs,choices=choices,same_fork=compare,
        same_choice={a:compare and (shared(pos) is None or choices[a]==decision['choices'][a])
                     for a in METHODS},base_argmax_mismatch=int((b.argmax(1)!=t).sum()))


def raw_answers(rt,v,experts,parent):
    row=v['row']
    if v['previous'] is None:
        return {a:decode(rt,dict(row,answer=''),experts[a]) for a in ('end','mdu')}
    ledger=read(parent/(v['key']+'.private.json'))
    assert ledger['id']==row['id'] and ledger['owner']==row['owner']
    answers=ledger['answers']
    return dict(end=answers[v['arm']],mdu=answers['mdu'],med=answers['med'])


def outcome(v,raw):
    base=v['base']
    a=flags(raw,norm(base['answer']),'',v['target'],v['gold'])
    del a['same_med']
    a['same_tokens']=raw['tokens'][:128]==base['tokens'][:128]
    return a


def audit_answers(v,samples):
    status={k:outcome(v,raw) for k,raw in samples.items()}
    prev=v['previous']
    if prev:
        for a,name in [('med','med'),('mdu','mdu'),('end',v['arm'])]:
            ref=prev['arms'][name]
            keys=['trigger','cap']
            if v['gold']:
                keys.append('hit')
            if v['role']=='hold_ind':
                keys.append('agrees_base')
            assert all(status[a][k]==ref[k] for k in keys),(v['key'],a)
    return status


def deploy_inputs(row):
    return {k:row[k] for k in ('owner','id','image_path','image_sha256','dataset','question')}


def evaluate_one(rt,v,parent,params,frozen,experts,out):
    tic=time.monotonic()
    answer,trace,decision=branch_decode(rt,deploy_inputs(v['row']),experts['end'],params,frozen)
    samples=raw_answers(rt,v,experts,parent)
    samples['base']=v['base']
    verify_choice(answer,trace,decision,samples['base'],samples['end'])
    forced_info=forced(rt,v,experts,decision) if v['role'] not in POS else None
    outcomes=audit_answers(v,samples)
    outcomes['switch']=outcomes['end']
    for name,chosen in decision['choices'].items():
        outcomes[name]=outcomes['end' if chosen else 'base']
    assert outcomes['full']==outcome(v,answer)
    meta={k:v[k] for k in ('phase','index','role','family','ordinal')}
    private=out/(v['key']+'.private.json')
    record=dict(full=answer,trace=trace,id=v['row']['id'])
    if v['previous'] is None:
        record.update(end=samples['end'],mdu=samples['mdu'])
    if not private.exists():
        save(private,record)
    else:
        assert read(private)['full']==answer
    return dict(**meta,forced=forced_info,decision=decision,outcomes=outcomes,
                seconds=time.monotonic()-tic)


@torch.no_grad()
def run(out):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    job=read(out/'job.json')
    parent=Path(job['parent'])
    assert read(parent/'4/exit.json')['code']==read(parent/'exit.json')['code']==0
    cost=Path(job['cost'])
    assert read(cost/'exit.json')['code']==0 and len(read(cost/'result.json')['events'])==50
    rt=runtime_for(out,job,1000,500)
    model=fit(rt,out,job)
    frozen={k:model[k] for k in ('calibration','threshold')}
    print('FROZEN',len(model['owners']),flush=True)
    manifest=events(job,model)
    seal_bases(rt,out,manifest)
    completed=[]
    previous=None
    for v in manifest:
        tag=v['tag']
        if tag!=previous:
            binding=model['owners'][tag]
            path=out/(tag+'.private.npz')
            assert digest(path)==binding['model'] and digest(v['state'])==binding['state']
            with np.load(path,allow_pickle=False) as data:
                params={k:data[k] for k in data.files}
            owner=v['owner']
            states=dict(end=torch.load(v['state'],map_location='cpu',weights_only=True),
                        med=rt.checkpoint('MED',owner),mdu=rt.checkpoint('MDU',owner))
            experts={a:rt.expert(owner,w) for a,w in states.items()}
            weights={a:rt.state_digest(w) for a,w in states.items()}
            previous=tag
        if v['previous'] is not None:
            check=read(parent/(v['key']+'.private.json'))['weights']
            assert all(weights[a]==check[k] for a,k in [('end',v['arm']),('med','med'),('mdu','mdu')])
        target=out/(v['key']+'.json')
        if target.exists():
            verified=read(target)
            assert all(verified[k]==v[k] for k in ('phase','index','role','family','ordinal'))
            assert read(out/(v['key']+'.private.json'))['id']==v['row']['id']
        else:
            verified=evaluate_one(rt,v,parent,params,frozen,experts,out)
            save(target,verified)
        completed.append(verified)
        print('OK',len(completed),v['key'],flush=True)
    assert len(completed)==217
    anon=[dict(phase=t[0],index=int(t[2])+1,**{k:m[k] for k in
             ('gap','support','min_pos','max_neg','positives','negatives')})
             for t,m in model['owners'].items()]
    save(out/'result.json',dict(events=completed,calibration=model['calibration'],
         fit=anon,threshold=model['threshold'],fit_seconds=model['seconds'],fit_forwards=model['forwards'],
         elapsed=time.time()-job['started'],generations=rt.generations,forwards=rt.forwards,
         peak_reserved=torch.cuda.max_memory_reserved()))
    print('COMPLETE',flush=True)
