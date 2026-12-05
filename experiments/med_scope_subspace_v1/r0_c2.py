"""Frozen C2 threshold/competition ablation and an R0-selected analytic gate."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from scipy.linalg import cholesky
import torch

from .evaluate import boot_interval
from .g0_t1g import digest, read, save
from .v0_eval import families, scores
from .v0_fisher import covariance, fingerprint, signed_axes
from .v0dprime import REQUIRED_NEGATIVE, REQUIRED_POSITIVE, checked_state, event_maxima, index
from .v0dprime_data import image_path, save_torch, vision_pooler
from .v0prime import as_threshold
from .v0prime_inputs import original


PRIMARY_NEG = REQUIRED_NEGATIVE
CORE_POS = REQUIRED_POSITIVE


def inputs(config):
    base,dprime=Path(config['base']),Path(config['dprime'])
    original_receipt=original(base)
    release=read(dprime/'solve_release.json')
    solved=read(dprime/'solve_receipt.json')
    assert release['commit'].startswith('7d2c0945') and release['digest']==digest(dprime/'solve_receipt.json')
    fit=checked_state(dprime/'solve.pt',solved['solution'])
    assert len(fit['owners'])==142 and len(fit['pilot'])==30
    row_file=base/'eval.private.json'
    history=read(base/'eval_features.json')
    assert original_receipt['data']['evaluation']==history['roster']==digest(row_file)
    rows=read(row_file)
    raw=checked_state(base/'eval.pt',history['digest'])
    assert raw['ids']==[r['id'] for r in rows] and len(rows)==428
    low=checked_state(dprime/'low_eval.pt',read(dprime/'low_eval_receipt.json')['digest'])
    lookup=index(low['keys'],low['features']['3.0'])
    case_feature=torch.stack([lookup[r['image_sha256']] for r in rows]).numpy().astype('float64')
    case=scores(case_feature,fit['models']['C2'])[:,:,0]
    pilot=fit['pilot']
    prior=checked_state(base/'solve.pt',original_receipt['solution'])
    assert prior['owners']==pilot
    evidence=scores(raw['features']['VC'].numpy().astype('float64'),prior['features']['VC']['main'])[:,:,2]
    return rows,fit['owners'],pilot,raw['features']['VC'],case,evidence


def breakdown(rows, owners, pilot, case, evidence, previous):
    groups=families(rows)
    p=np.array([owners.index(o) for o in pilot])
    own=case[np.arange(len(rows)),[owners.index(r['owner']) for r in rows]]
    own_vc=evidence[np.arange(len(rows)),[pilot.index(r['owner']) for r in rows]]
    tau_v=previous['evidence']['threshold']
    scopes={'30':p,'142':np.arange(len(owners))}
    best={k:case[:,ix].max(axis=1) for k,ix in scopes.items()}
    tau={k:previous['gate'][k]['C2']['threshold'] for k in scopes}
    for k in scopes:
        value,_=as_threshold(event_maxima(rows,groups['n3_cal'],best[k]),.1)
        assert abs(value-tau[k])<1e-10
    positives=np.concatenate([groups[k] for k in CORE_POS])
    assert len(positives)==219
    panel={'positive':positives,**groups}
    report={}
    for limit in scopes:
        gate=(own>tau[limit])&(own_vc>tau_v)
        report[limit]={}
        for size in scopes:
            contest=(best[size]>tau[limit])&(best[size]>own)
            winner_new=(best[size]>tau[limit])&(best[size]>best['30'])
            report[limit][size]={k:dict(n=len(ix),own_open=int(gate[ix].sum()),
                 competing=int(contest[ix].sum()),contested_owner_open=int((gate[ix]&contest[ix]).sum()),
                 correct_open=int((gate[ix]&~contest[ix]).sum()),
                 outside_pilot_winner=int(winner_new[ix].sum())) for k,ix in panel.items()}
    old_gate=(own>tau['30'])&(own_vc>tau_v)
    old_contest=(best['30']>tau['30'])&(best['30']>own)
    reference=old_gate&~old_contest
    high_loss=reference&(own<=tau['142'])
    new_comp=reference&(best['142']>own)&(best['142']>tau['30'])
    loss={}
    for k,ix in panel.items():
        loss[k]=dict(threshold_only=int((high_loss[ix]&~new_comp[ix]).sum()),
           competition_only=int((new_comp[ix]&~high_loss[ix]).sum()),
           both=int((new_comp[ix]&high_loss[ix]).sum()),reference=int(reference[ix].sum()))
        assert loss[k]['reference']-sum(loss[k][f] for f in ('threshold_only','competition_only','both'))==report['142']['142'][k]['correct_open']
    assert report['142']['142']['T1G']['own_open']==90 and report['142']['142']['positive']['competing']==17
    assert report['30']['30']['T1G/blur']['own_open']==19
    return dict(thresholds=tau,evidence_threshold=tau_v,factorial=report,loss=loss),dict(pilot=reference,bank=(own>tau['142'])&(own_vc>tau_v)&~((best['142']>tau['142'])&(best['142']>own)))


def decomposed(config):
    rows,owners,pilot,_,case,evidence=inputs(config)
    prior=read(Path(config['dprime'])/'result.json')
    result,_=breakdown(rows,owners,pilot,case,evidence,prior)
    save('decomposition.json',result)


def pairs_for_vc(config):
    base,dprime=Path(config['base']),Path(config['dprime'])
    old=original(base)
    m=read(dprime/'training.private.json')
    assert read(dprime/'training_roster.json')['digest']==digest(dprime/'training.private.json')
    original_meta=read(base/'train.private.json')
    original_state=checked_state(base/'train.pt',old['training_features'])
    assert original_state['ids']==[r['id'] for r in original_meta['rows']]
    features=index([r['image_sha256'] for r in original_meta['rows']],original_state['features']['VC'])
    layout=read(base/'layout.json')
    p=read(Path(layout['bank'])/'layout.json')
    expansion=read(p['expansion'])
    protected=set(expansion['protected_image_sha256'])|set(read(layout['manifest'])['protected_image_sha256'])
    held={r['image_sha256'] for r in read(base/'eval.private.json')}
    null=defaultdict(list)
    all_images=dict(m['images'])
    for r in expansion['rows']:
        if r['role']=='train_vis' and r['owner'] not in m['pilot']:
            assert r['image_sha256'] not in held|protected
            null[r['owner']].append(r['image_sha256'])
            all_images[r['image_sha256']]=r
    assert len(null)==112 and all(len(v)==2 for v in null.values())
    required={h for o,v in m['means'].items() if int(o) not in m['pilot'] for h in v['positive']}
    required.update(h for values in null.values() for h in values)
    assert not required&protected
    return m,features,{h:all_images[h] for h in sorted(required-set(features))},null


def collect_evidence(config):
    from PIL import Image

    plan,old,missing,null=pairs_for_vc(config)
    embed=vision_pooler(config,'VC')
    parity=[]
    for h in plan['background'][::100]:
        row=plan['images'][h]
        with Image.open(image_path(row)) as image:
            x=embed(image.convert('RGB'))
        parity.append(float((x.float()-old[h].float()).abs().max()))
        assert torch.equal(x,old[h])
    values=[]
    print('MODEL_READY VC',flush=True)
    for i,(h,r) in enumerate(missing.items(),1):
        if time.time()>=config['deadline']-60:
            raise TimeoutError('VC capture deadline')
        assert digest(image_path(r))==h
        with Image.open(image_path(r)) as frame:
            values.append(embed(frame.convert('RGB')))
        if i==1 or i%100==0:
            print('PROGRESS',i,len(missing),flush=True)
    save_torch('evidence.pt',dict(keys=list(missing),features=torch.stack(values)))
    save('evidence_receipt.json',dict(forwards=len(values),parity=parity,generations=0,
                 peak_bytes=torch.cuda.max_memory_reserved(),digest=digest('evidence.pt')))


def solve_evidence(config):
    m,features,missing,null=pairs_for_vc(config)
    base=Path(config['base'])
    old=original(base)
    extra=checked_state('evidence.pt',read('evidence_receipt.json')['digest'])
    assert extra['keys']==list(missing)
    features.update(index(extra['keys'],extra['features']))

    def batch(keys):
        return torch.stack([features[h] for h in keys]).numpy().astype('float64')

    a,b=zip(*m['old'],strict=True)
    mat,_=covariance(batch(m['background']),batch(a)-batch(b))
    sig=fingerprint(mat)
    assert sig==old['features']['VC']['variants']['main']['covariance_digest']
    owners=sorted(null)
    pos=np.stack([batch(m['means'][str(o)]['positive']).mean(0) for o in owners])
    neg=np.stack([batch(null[o]).mean(0) for o in owners])
    w,b=signed_axes(cholesky(mat,lower=True),pos,neg[:,None,:])
    prior=checked_state(base/'solve.pt',old['solution'])
    vc=prior['features']['VC']['main']
    owners_all=sorted(m['pilot']+owners)
    w_all=dict(zip(owners,w,strict=True))
    w_all.update(zip(prior['owners'],vc['w'][:,2:3].numpy(),strict=True))
    b_all=dict(zip(owners,b,strict=True))
    b_all.update(zip(prior['owners'],vc['b'][:,2:3].numpy(),strict=True))
    w=np.stack([w_all[o] for o in owners_all])
    b=np.stack([b_all[o] for o in owners_all])
    save_torch('evidence_solved.pt',dict(owners=owners_all,w=torch.from_numpy(w),b=torch.from_numpy(b)))
    save('evidence_solved.json',dict(directions=fingerprint(w),offset=fingerprint(b),prior_covariance=sig,
                                    digest=digest('evidence_solved.pt'),new_owners=len(owners)))


def history_r0(config,rows):
    base=Path(config['base'])
    bank=Path(read(base/'layout.json')['bank'])
    assert digest(bank/'events.private.json')==read(bank/'lock.json')['digest']==read(bank/'complete.json')['lock']
    registry={r['id']:r for r in read(bank/'events.private.json') if 'route_edit' in r}
    assert len(registry)==2148
    desired={(r['image_sha256'],r['question']) for r in rows}
    out={}
    for line in (bank/'outputs.private.jsonl').open():
        answer=json.loads(line)
        r=registry.get(answer['id'])
        if r is not None:
            key=(r['image_sha256'],r['question'])
            if key in desired:
                assert answer['question']==r['question'] and answer['source_sha256']==r['source_sha256']
                owner=answer['selected']
                assert key not in out or out[key]==owner
                out[key]=owner
    return out


def collect_routes(config):
    from .runtime import FrozenRuntime
    base=Path(config['base'])
    assert Path('decomposition.json').is_file()
    rows=read(base/'eval.private.json')
    assert digest(base/'eval.private.json')==original(base)['data']['evaluation']
    history=history_r0(config,rows)
    distinct={}
    for r in rows:
        distinct.setdefault((r['image_sha256'],r['question']),r)
    wanted={k:r for k,r in distinct.items() if k not in history}
    controls=[]
    for role in ('native','T1G'):
        cohort=[r for r in rows if r['role']==role and (r['image_sha256'],r['question']) in history][:4]
        assert len(cohort)==4
        controls.extend(cohort)
    queue=[*controls,*wanted.values()]
    runtime=FrozenRuntime(Path.cwd(),dict(outputs=str(Path.cwd().parent),deadline=config['deadline']-60,
                memory_bytes=config['full_memory'],max_forwards=len(queue),max_generations=0))
    # Run parity and route completion in one pass while keeping the FP16 route contract.
    computed=runtime.frozen_routes(queue)
    more={k:computed[r['id']] for k,r in wanted.items()}
    parity={k:Counter() for k in ('native','T1G')}
    for r in controls:
        key=r['image_sha256'],r['question']
        parity[r['role']]['n']+=1
        parity[r['role']]['match']+=int(computed[r['id']]==history[key])
    assert any(parity[k]['match'] for k in parity), 'R0 contract failed all historical parity checks'
    data=[dict(id=r['id'],route=history[key] if key in history else more[key],
               history=key in history) for r in rows for key in [(r['image_sha256'],r['question'])]]
    save('routes.private.json',data)
    save('routes_receipt.json',dict(events=len(rows),history=sum(r['history'] for r in data),missing_unique=len(wanted),
                 forwards=len(queue),generations=runtime.generations,parity={k:dict(v) for k,v in parity.items()},
                 digest=digest('routes.private.json')))


def zero_output_checks(config,rows,route,planned,gates):
    root=Path(config['prime'])
    receipt=read(root/'audit_capture.json')
    assert digest(root/'audit.private.jsonl')==receipt['rows']
    lookup={}
    watched={i for ids in planned.values() for i in ids}
    expected={(r['image_sha256'],r['question'],route[i]) for i,r in enumerate(rows)
              if i in watched and any(v[i] for v in gates.values())}
    for line in (root/'audit.private.jsonl').open():
        x=json.loads(line)
        key=x['image'],x['question'],x['owner']
        if key in expected:
            v=x['arms']['MDU150']['exact']
            assert key not in lookup or v==lookup[key]
            lookup[key]=v
    result={}
    for method,a in gates.items():
        result[method]={}
        for family,indices in planned.items():
            valid,exact,unknown=0,0,0
            for i in indices:
                if not a[i]:
                    continue
                r=rows[i]
                v=lookup.get((r['image_sha256'],r['question'],route[i]))
                valid+=v is not None
                exact+=v is True
                unknown+=v is None
            result[method][family]=dict(open_with_frozen_output=valid,literal_target=exact,open_output_unknown=unknown)
    return result


def evaluate(config):
    rows,owners,pilot,vc,case,prior_evidence=inputs(config)
    previous=read(Path(config['dprime'])/'result.json')
    checks,baseline=breakdown(rows,owners,pilot,case,prior_evidence,previous)
    assert checks==read('decomposition.json')
    state=checked_state('evidence_solved.pt',read('evidence_solved.json')['digest'])
    assert state['owners']==owners
    evidence=scores(vc.numpy().astype('float64'),state)[:,:,0]
    ix30=[owners.index(o) for o in pilot]
    np.testing.assert_allclose(evidence[:,ix30],prior_evidence,rtol=0,atol=1e-10)
    receipt=read('routes_receipt.json')
    assert receipt['digest']==digest('routes.private.json')
    archive=read('routes.private.json')
    assert [r['id'] for r in archive]==[r['id'] for r in rows]
    route=[r['route'] for r in archive]
    cols={owner:i for i,owner in enumerate(owners)}
    selected=np.array([cols.get(o,-1) for o in route])
    inside=selected>=0
    own=np.array([r['owner']==o for r,o in zip(rows,route,strict=True)])
    ii=np.arange(len(rows))
    gate_c=np.where(inside,case[ii,selected],float('-inf'))
    gate_v=np.where(inside,evidence[ii,selected],float('-inf'))
    group=families(rows)
    cal={}
    for i in group['n3_cal']:
        img=rows[i]['image_sha256']
        cal[img]=max(cal.get(img,float('-inf')),gate_c[i])
    assert len(cal)==30
    r0tau,cal_stats=as_threshold(cal,.1)
    assert r0tau is not None and np.isfinite(r0tau)
    thresholds={'shared':checks['thresholds']['142'],'assigned':r0tau}
    masks={k:inside&(gate_c>v)&(gate_v>checks['evidence_threshold']) for k,v in thresholds.items()}
    positives=np.concatenate([group[k] for k in CORE_POS])
    family={'positive':positives,**group}
    r0_only={k:dict(n=len(v),opened=int(inside[v].sum()),correct=int((inside[v]&own[v]).sum()),
                     wrong=int((inside[v]&~own[v]).sum()),
                     outside_bank=sum(route[i] is not None and not inside[i] for i in v),
                     already_base=sum(route[i] is None for i in v)) for k,v in family.items()}
    data={}
    mapped={'R0':inside,**masks}
    for k,mask in mapped.items():
        result={}
        for label,indices in family.items():
            correct=mask&own
            item=dict(n=len(indices),open=int(mask[indices].sum()),correct=int(correct[indices].sum()),
                      wrong=int((mask[indices]&~own[indices]).sum()))
            if label=='T1G' or label.startswith('T1G/'):
                item['paired']={}
                for base_name,base_gate in baseline.items():
                    impacts=defaultdict(list)
                    for i in indices:
                        impacts[rows[i]['cluster']].append(int(correct[i])-int(base_gate[i]))
                    deltas=[v for seq in impacts.values() for v in seq]
                    item['paired'][base_name]=dict(effect=statistics.mean(deltas),ci95=boot_interval(impacts,statistics.mean),
                                                    recovered=deltas.count(1),lost=deltas.count(-1))
            result[label]=item
        data[k]=result
    outputs=zero_output_checks(config,rows,route,{k:group[k] for k in PRIMARY_NEG},masks)
    main=data['assigned']
    criteria=dict(blur=main['T1G/blur']['correct']>=18,T1G=main['T1G']['correct']>=95,
                  wrong=main['positive']['wrong']<=1,negative=all(main[k]['open']==0 for k in PRIMARY_NEG))
    save('result.json',dict(prereg=config['prereg'],decomposition=checks,r0_only=r0_only,thresholds=thresholds,
          calibration=dict(cal_stats,available_images=int(np.isfinite(list(cal.values())).sum())),
          evaluation=data,negative_frozen_outputs=outputs,criteria=criteria,passed=all(criteria.values()),
          capture=dict(r0=receipt,vc=read('evidence_receipt.json'),solve=read('evidence_solved.json'))))


if __name__=='__main__':
    phase,=sys.argv[1:]
    config=read('config.json')
    {'decompose':decomposed,'vision':collect_evidence,'solve':solve_evidence,
     'routes':collect_routes,'evaluate':evaluate}[phase](config)
