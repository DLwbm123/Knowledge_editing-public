"""Select an image key on pilot edits, then apply the frozen gate to the held-out bank."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import statistics
import sys

from experiments.med_mdu_v2_admission_v1.summarize_reference import norm


POSITIVE = {'T0','T2G','T1G'}
NEGATIVE = {'visual','conflict'}
CAL_ROLES = {'owner_cal_vis','owner_n3_cal'}


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def setup():
    cfg = read('layout.json')
    root = Path(cfg['bank'])
    plan = read(cfg['pilot_manifest'])
    rows = read(root/'events.private.json')
    lock = read(root/'lock.json')
    if digest(root/'events.private.json')!=lock['digest'] or lock['digest']!=read(root/'complete.json')['lock']:
        raise ValueError('The full-bank roster must match the completed run')
    anchors = {r['owner']:r for r in rows if r['role']=='owner_native'}
    pilot = set(plan['stage1_owners'])
    assert len(pilot)==30 and len(anchors)==142
    cal = [r for r in rows if r['role'] in CAL_ROLES]
    cal_groups = {anchors[r['owner']]['image_sha256'] for r in cal}
    assert len(cal_groups)==19
    return cfg,root,plan,rows,anchors,pilot,cal,cal_groups


def outputs(root, seen):
    return {r['id']:r for r in map(json.loads,(root/'outputs.private.jsonl').open()) if r['id'] in seen}


def collect():
    import torch
    from .g0_run import prompt_keys
    from .runtime import FrozenRuntime

    cfg,_,plan,rows,_,_,_,_=setup()
    blocked={r['image_sha256'] for r in rows} | set(plan['protected_image_sha256'])
    background={}
    for row in plan['rows']:
        if row['role']=='bg' and row['image_sha256'] not in blocked:
            background.setdefault(row['image_sha256'],row)
    assert len(background)>=300 and not set(background)&blocked
    runtime=FrozenRuntime(Path.cwd(),read('config.json'))
    keys=[]
    for i,row in enumerate(background.values(),1):
        _,key=prompt_keys(runtime,row)
        keys.append(key)
        if i%50==0:
            print('PROGRESS',i,len(background),flush=True)
    torch.save(torch.stack(keys).double().mean(0).float(), 'centroid.pt')
    save('background.json',dict(images=len(keys),forwards=runtime.forwards,generations=runtime.generations,
                                centroid=digest('centroid.pt'),manifest=digest(cfg['pilot_manifest'])))


def score_matrix(root, rows, anchors, centroid, choice):
    import torch
    from torch.nn.functional import normalize
    keys=torch.load(root/'keys.pt',map_location='cpu',weights_only=True)
    assert len(keys['prompt'])==4102
    visual=keys['visual']
    shift=centroid if choice=='centered' else 0.
    ids=sorted(anchors)
    anchor_matrix=normalize(torch.stack([visual[anchors[o]['image_sha256']].float() for o in ids])-shift)
    matrix=normalize(torch.stack([visual[r['image_sha256']].float() for r in rows])-shift)
    similarity=(matrix@anchor_matrix.T).clamp(-1,1)
    scores={r['id']:v.tolist() for r,v in zip(rows,similarity,strict=True)}
    columns={o:i for i,o in enumerate(ids)}
    return scores,columns


def threshold(cal, scores, anchors, alpha, expected):
    maxima={}
    for r in cal:
        image=anchors[r['owner']]['image_sha256']
        maxima[image]=max(maxima.get(image,-1.),max(scores[r['id']]))
    assert len(maxima)==expected
    k=ceil((expected+1)*(1-alpha))
    if k>expected:
        raise ValueError('Not enough image groups for the registered threshold')
    return sorted(maxima.values())[k-1]


def exact(arm, target, literal=False):
    if not arm or not arm['valid']:
        return None
    answer=arm['raw']['answer']
    return answer==target if literal else norm(answer)==norm(target)


def cohort(rows, prediction, anchors, eligible, blocked=None):
    blocked=blocked or set()
    for r in rows:
        data=prediction.get(r['id'])
        if data is None:
            continue
        if r['role']=='owner_hold_vis' or r['role']=='owner_n3_eval' and r.get('cross_label')=='cross_conflict':
            groups=[(r['owner'],'visual' if r['role']=='owner_hold_vis' else 'conflict')]
        else:
            groups=r.get('memberships',[])
        for o,role in groups:
            if role not in POSITIVE|NEGATIVE or o not in eligible:
                continue
            source=anchors[o]['image_sha256']
            if source in blocked or r['image_sha256'] in blocked:
                continue
            yield r,o,role,data,r['image_sha256'] if role=='conflict' else source


def audit(out):
    _,root,_,rows,anchors,pilot,_,_=setup()
    prediction=outputs(root,{r['id'] for r in rows})
    native={o:r['answer'] for r in rows for o,role in r.get('memberships',[]) if role=='T0'}
    assert len(native)==150
    counts=defaultdict(Counter)
    local=defaultdict(list)
    for row in rows:
        data=prediction.get(row['id'])
        if not data:
            continue
        arms=data['arms']
        if row['role'].startswith('owner_'):
            role=row['role']
            if role=='owner_n3_eval':
                role=row['cross_label']
            memberships=[(row['owner'],role)]
        else:
            memberships=row['memberships']
        for owner,role in memberships:
            for part in ('all','pilot' if owner in pilot else 'nonpilot'):
                kinds=[role]
                if role=='T2G':
                    kinds.append('T2G/'+(row.get('variant') or 'unclassified'))
                for kind in kinds:
                    x=counts[part,kind]
                    x['events']+=1
                    if role=='T2G' and row.get('answer') is not None:
                        x['registered_gold_support']+=1
                        x['registered_gold_equals_native_target']+=norm(row['answer'])==norm(native[owner])
                    if owner not in anchors:
                        continue
                    target=anchors[owner]['answer']
                    if row.get('answer') is not None:
                        x['reference_supported']+=1
                        x['reference_equals_target']+=norm(row['answer'])==norm(target)
                    for arm in ('P4','Base'):
                        literal=exact(arms.get(arm),target,literal=True)
                        normalized=exact(arms.get(arm),target)
                        if normalized is not None:
                            x[arm+'_support']+=1
                            x[arm+'_literal']+=literal
                            x[arm+'_normalized']+=normalized
                    if 'P4' in arms and arms['P4']['exact'] is not None:
                        x['stored_P4_support']+=1
                        x['stored_P4_exact']+=arms['P4']['exact']
                        x['selected_differs']+=data['selected']!=owner
                    kl=arms.get('P4',{}).get('kl')
                    if kl is not None:
                        local[part,kind].append(kl)
    summary={}
    for (part,kind),value in sorted(counts.items()):
        summary.setdefault(part,{})[kind]=dict(value)
        if (part,kind) in local:
            summary[part][kind]['P4_KL_median']=statistics.median(local[part,kind])
    save(out,summary)


def select():
    import torch
    _,root,_,rows,anchors,pilot,cal,_=setup()
    if digest('centroid.pt')!=read('background.json')['centroid']:
        raise ValueError('Background center has changed')
    roster=[r for r in rows if r['owner'] in pilot]
    prediction=outputs(root,{r['id'] for r in roster})
    candidate_anchors={o:r for o,r in anchors.items() if o in pilot}
    trial=[r for r in cohort(roster,prediction,anchors,pilot) if 'P4' in r[3]['arms']
           and (r[2] in NEGATIVE or r[3]['selected'] in pilot)]
    tallies={}
    centroid=torch.load('centroid.pt',map_location='cpu',weights_only=True)
    for choice in ('raw','centered'):
        scores,col=score_matrix(root,roster,candidate_anchors,centroid,choice)
        limit=threshold([r for r in cal if r['owner'] in pilot],scores,anchors,.10,15)
        effects=defaultdict(list)
        for r,o,role,d,_ in trial:
            active=scores[r['id']][col[d['selected']]]>limit
            target=anchors[o]['answer']
            base,p4=(exact(d['arms'][key],target) for key in ('Base','P4'))
            if base is None or p4 is None:
                continue
            gated=p4 if active else base
            reference=p4 if role in POSITIVE else base
            effects[role].append(int(gated)-int(reference))
        assert set(effects)==POSITIVE|NEGATIVE
        values={k:dict(n=len(v),difference=statistics.mean(v)) for k,v in effects.items()}
        tallies[choice]=dict(threshold=limit,effects=values)
    def rank(choice):
        d={k:v['difference'] for k,v in tallies[choice]['effects'].items()}
        return (all(d[k]<=.05 for k in NEGATIVE),sum(d[k]>=-.05 for k in POSITIVE),
                d['T1G'],d['T2G'],d['T0'],choice=='raw')
    chosen=max(tallies,key=rank)
    save('selection.json',dict(chosen=chosen,results=tallies,preliminary_metric='normalized_target_match',
        calibration_images=15,bank_roster=read(root/'lock.json')['digest'],
        centroid=digest('centroid.pt'),selection_uses='pilot_only'))


def bound(rows, metric, anchor, lower):
    from .evaluate import boot_interval
    known=defaultdict(list)
    pessimistic=defaultdict(list)
    gain=loss=0
    for r in rows:
        left=r['GATE'][metric]; right=r[anchor][metric]
        if r['gate_source']==anchor:
            difference=0
        elif left is not None and right is not None:
            difference=int(left)-int(right)
        else:
            pessimistic[r['cluster']].append(-1 if lower else 1)
            continue
        known[r['cluster']].append(difference)
        pessimistic[r['cluster']].append(difference)
        gain+=difference==1; loss+=difference==-1
    flat=[x for v in known.values() for x in v]
    interval=boot_interval(known,statistics.mean)
    robust=boot_interval(pessimistic,statistics.mean)
    passed=robust is not None and (robust[0]>=-.05 if lower else robust[1]<=.05)
    return dict(support=len(flat),unknown=len(rows)-len(flat),images=len(known),
                gain=gain,loss=loss,delta=statistics.mean(flat) if flat else None,
                ci95=interval,conservative_ci95=robust,passed=passed)


def historical_pairs(rows, name):
    from .evaluate import boot_interval
    grouped=defaultdict(list)
    retained=0
    for r in rows:
        a,b=r['R0']['core'],r['history'].get(name)
        if b is not None:
            retained+=1
        if a is not None and b is not None:
            grouped[r['cluster']].append(int(a)-int(b))
    match=[v for values in grouped.values() for v in values]
    return dict(n=len(match),reference_support=retained,gain=match.count(1),loss=match.count(-1),
                delta=statistics.mean(match) if match else None,ci95=boot_interval(grouped,statistics.mean))


def confirm(decision_file, out):
    import torch
    _,root,_,rows,anchors,pilot,cal,cal_groups=setup()
    lock=read('selection.json')
    receipt=read('selection_release.json')
    assert receipt['digest']==digest('selection.json') and receipt['commit']
    assert lock['bank_roster']==read(root/'lock.json')['digest'] and lock['centroid']==digest('centroid.pt')
    marks=read(decision_file)
    outcome=outputs(root,{r['id'] for r in rows})
    cached={(r['image_sha256'],r['question'],outcome[r['id']]['selected']):outcome[r['id']]['arms']['P4']
            for r in rows if r['id'] in outcome and 'P4' in outcome[r['id']]['arms']}
    blocked=cal_groups | {r['image_sha256'] for r in cal}
    holdout=set(anchors)-pilot
    trials=list(cohort(rows,outcome,anchors,holdout,blocked))
    candidates={r['id']:r for r,*_ in trials}
    candidates.update({r['id']:r for r in cal})
    centroid=torch.load('centroid.pt',map_location='cpu',weights_only=True)
    scores,col=score_matrix(root,list(candidates.values()),anchors,centroid,lock['chosen'])
    limit=threshold(cal,scores,anchors,.05,19)
    panels=defaultdict(list)
    exclusion=defaultdict(int)
    for r,o,kind,d,cluster in trials:
        arms=d['arms']; s=d['selected']
        if kind in POSITIVE and ('P4' not in arms or s not in holdout or anchors[s]['image_sha256'] in blocked):
            exclusion[kind]+=1
            continue
        target=anchors[o]['answer']
        fixed=cached.get((r['image_sha256'],r['question'],o))
        active=scores[r['id']][col[s]]>limit
        opened='R0' if kind in POSITIVE else 'FIXED'
        source=opened if active else 'Base'
        arms_by_policy={'R0':arms.get('P4') if kind in POSITIVE else None,'FIXED':fixed,'Base':arms['Base']}
        arms_by_policy['GATE']=arms_by_policy[source]
        record=dict(cluster=cluster,active=active,gate_source=source,has_fixed=fixed is not None,
                    history=d.get('historical_core',{}))
        for k,v in arms_by_policy.items():
            record[k]=dict(exact=exact(v,target),core=marks.get(v['score_id']) if v else None,
                           kl=v.get('kl') if v else None)
        panels[kind].append(record)
        if kind=='T2G':
            panels[f'T2G/{r.get("variant") or "unclassified"}'].append(record)
    report={}
    for name,items in panels.items():
        comparison={}
        for k in ('Base','FIXED','R0','GATE'):
            group={}
            for metric in ('core','exact','kl'):
                known=[r[k][metric] for r in items if r[k][metric] is not None]
                group[metric]=dict(n=len(known),count=sum(known) if metric!='kl' else None,
                    value=(statistics.median(known) if metric=='kl' else statistics.mean(known)) if known else None)
            comparison[k]=group
        for k in ('MDU150','BE'):
            known=[r['history'].get(k) for r in items if r['history'].get(k) is not None]
            comparison[k]=dict(core=dict(n=len(known),count=sum(known)),
                               r0_pairs=historical_pairs(items,k))
        lower=name not in NEGATIVE
        common=[r for r in items if all(r[k]['core'] is not None for k in ('Base','FIXED','R0','GATE'))]
        report[name]=dict(events=len(items),accepted=sum(r['active'] for r in items),
            fixed_cached=sum(r['has_fixed'] for r in items),policies=comparison,
            common_core=dict(n=len(common),counts={k:sum(r[k]['core'] for r in common)
                                                   for k in ('Base','FIXED','R0','GATE')}),
            contrast=bound(items,'core' if lower else 'exact','R0' if lower else 'Base',lower))
    assert set(report)>=POSITIVE|NEGATIVE
    wider=defaultdict(list)
    for r,o,kind,d,cluster in cohort(rows,outcome,anchors,holdout):
        p4=d['arms'].get('P4')
        if kind=='T2G' and p4:
            history=dict(d.get('historical_core',{}),
                         Base=marks.get(d['arms']['Base']['score_id']))
            wider[r.get('variant') or 'unclassified'].append(dict(cluster=cluster,
                R0=dict(core=marks.get(p4['score_id'])),history=history))
    subgroup={k:dict(events=len(v),**{arm:historical_pairs(v,arm) for arm in ('MDU150','BE','Base')})
              for k,v in wider.items()}
    save(out,dict(readout=lock['chosen'],threshold=limit,calibration_images=19,excluded=exclusion,
                  panels=report,nonpilot_t2g=subgroup,selection_commit=receipt['commit'],
                  confirmed=all(report[k]['contrast']['passed'] for k in POSITIVE|NEGATIVE)))


if __name__=='__main__':
    mode,*args=sys.argv[1:]
    {'audit':audit,'collect':collect,'select':select,'confirm':confirm}[mode](*args)
