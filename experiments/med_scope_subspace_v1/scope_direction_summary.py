"""CPU-only rebuild of the five frozen arms from anonymous training and event statistics."""
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np

from .amplitude_calibration_overall import harmonic,weighted
from .matched_response_score import NEW as CHALLENGE
from .opening_guard_summary import dimension
from .response_margin_summary import reconstruct
from .scope_direction_core import ARMS,NEW,LIMIT,actions,decide,eligible,tier,calibrate,test_score
from .scope_factorial_core import REG as PARENT
from .scope_factorial_summary import (group_records as earlier,estimate,matched,LOCAL,SAME,
                                       WRAPPED,over)

REG = '1b62148cf81e54f68efda47703e42f0013769cd7'
NAMES = ('A',)+ARMS
PAIRS = (('PD','KD'),('PA','KA'),('PD','PA'),('KD','KA'),('PD','KA'),('PA','KD'))+tuple(
    (k,b) for k in ARMS for b in ('A','PP') if k!=b)
BOOT = 10000
SEED = 20261222


def same(a,b):
    if isinstance(b,dict):
        assert set(a)==set(b)
        for k,v in b.items():
            same(a[k],v)
    elif isinstance(b,float):
        assert abs(a-b)<1e-10
    else:
        assert a==b


def verify_fit(data,prev):
    assert data['registration']==REG and data['previous']==prev['registration']==PARENT
    assert len(data['fit'])==150
    folds = {}
    by_edit = {v['edit']:v for v in prev['fit']}
    assert set(by_edit)=={r['edit'] for r in data['fit']}
    for row in data['fit']:
        past = by_edit[row['edit']]
        assert row['image']==past['image']
        assert folds.setdefault(row['image'],row['fold'])==row['fold']
        for kind in ('pos','neg'):
            for new,original in zip(row[kind],past[kind],strict=True):
                assert new['mismatch']==original['mismatch']
                for k in 'KP':
                    assert abs(new['D'][k]-new['before']-original[k])<1.e-9
                assert new['D']['P']<=new['D']['K']+1.e-9
    assert len(folds)==129 and set(folds.values())==set(range(5))
    same(calibrate(data['fit']),data['training'])


def validate(d,entry,table):
    f = entry['feature']
    assert (f is not None)==eligible(d)
    if f:
        assert f['before']>=0 and 0<=f['D']['P']<=f['D']['K']+1.e-9
        for k in 'KP':
            assert abs(f['D'][k]-f['before']-d['cost'][k])<1.e-9
    assert actions(d,f,table)==entry['choice']
    for name in NEW:
        k = name[0]
        local = dict(d,choice={},cost=None if not f else {k:d['cost'][k]})
        fields = ('D','score') if name.endswith('D') else ('D',)
        one = None if not f else {key:{k:f[key][k]} for key in fields}
        assert decide(local,one,name,{k:table[k]})==entry['choice'][name]
    used = set(entry['choice'].values()) & set('KP')
    audit = entry['audit']
    if used:
        assert audit['first'] and all(d['cost'][k]<=LIMIT for k in used)
    if audit['length'] is not None:
        assert set(audit['deltas'])==used
        for k,value in audit['deltas'].items():
            assert abs(value*audit['length']-d['cost'][k])<.001


def group_records(data,prev,opening,pivot,first,cert,margin,free):
    verify_fit(data,prev)
    prior = earlier(prev,opening,pivot,first,cert,margin,free)
    labels = {(r['query'],r['route'],r['edit']):r['arms'] for r in reconstruct(first,cert,margin)}
    groups = defaultdict(list)
    assert len(data['records'])==len(prev['records'])==3643
    for v,r in zip(data['records'],prev['records'],strict=True):
        assert all(v[k]==r[k] for k in ('index','input','edit','mode'))
        g = r['group']
        ref = prior[g][len(groups[g])]
        assert ref['index']==r['index'] and ref['mode']==r['mode']
        d = r['step']
        validate(d,v,data['training'])
        assert v['arms']['A']==r['arms']['A']
        raw = {k:dict(val) for k,val in v['arms'].items()}
        if g in ('T2G','T2L'):
            scores = labels[r['query'],r['mode'],r['edit']]
            for val in raw.values():
                votes = {scores[k]['core'] for k in val['match']}-{None}
                assert len(votes)<=1 and all(scores[k]['exact']==val['ok'] for k in val['match'])
                val['core'] = next(iter(votes),None)
        arms = dict(A=raw['A'])
        for k,x in v['choice'].items():
            if x in 'KP':
                z = raw['Y']
                assert not z['same_a']
                if g in LOCAL:
                    z = dict(z,kl=raw['A']['kl']+v['audit']['deltas'][x])
            else:
                assert x in 'AB'
                z = raw[x]
            arms[k] = z
        for k in ('PP','A'):
            # Payload IDs are local to the set of actions actually executed.
            without = lambda t:{a:b for a,b in t.items() if a!='payload'}
            same(without(arms[k]),without(ref['arms'][k]))
        groups[g].append(dict(r,arms=arms,feature=v['feature'],choice=v['choice'],audit=v['audit'],
                              ph=ref['arms']['PH'].get('core') if g=='T2G' else None))
    all_rows = sum(groups.values(),[])
    assert len({r['input'] for r in all_rows})==3113 and len({r['index'] for r in all_rows})==3278
    return groups


def clusters(rows):
    idx = {im:i for i,im in enumerate(sorted({r['image'] for r in rows}))}
    n = len(idx)
    draw = np.random.default_rng(SEED).integers(0,n,(BOOT,n))
    w = np.zeros((BOOT,n),dtype=np.int64)
    np.add.at(w,(np.arange(BOOT)[:,None],draw),1)
    return idx,w


def summarize(values):
    def interval(pt,z):
        keep = np.isfinite(z).all(axis=0)
        assert keep.any()
        return dict(pct=[float(x) for x in pt],
                    ci=[float(np.quantile(z[i,keep],q)) for i,q in enumerate((.025,.975))],
                    valid=int(keep.sum()))
    arms = {k:interval(*v) for k,v in values.items()}
    paired = {a+'_'+b:interval(*(values[a][i]-values[b][i][::-1] for i in (0,1))) for a,b in PAIRS}
    return dict(arms=arms,paired=paired)


def counts(rows,field='core',resample=False):
    table = {}
    for k in NAMES:
        values = [r['arms'][k] for r in rows]
        table[k] = dict(correct=sum(v[field] is True for v in values),
                        unknown=sum(v[field] is None for v in values),cap=sum(v['cap'] for v in values),
                        changed=sum(not v['same_a'] for v in values),
                        unknown_right=sum(v[field] is None and r['arms']['A'][field] is True
                                          for v,r in zip(values,rows)),**matched(rows,k,'A',field))
    result = dict(**dimension(rows),arms=table,pairs={
        a+'_'+b:matched(rows,a,b,field) for a,b in PAIRS})
    if resample:
        result['bootstrap'] = summarize(estimate(rows,NAMES,*clusters(rows),lambda r,k:r['arms'][k][field]))
    return result


def overall(g,l):
    idx,w = clusters(g+l)
    assert len(idx)==129 and len(g)==571 and len(l)==54
    assert len({r['edit'] for r in g})==150 and len({r['edit'] for r in l})==31
    scores = {t:{} for t in 'GLH'}
    for name in NAMES:
        gv,gb = weighted(g,name,idx,w)
        lv,lb = weighted(l,name,idx,w)
        scores['G'][name] = gv,gb
        scores['L'][name] = lv,lb
        scores['H'][name] = harmonic(gv,lv),harmonic(gb,lb)
    return {k:summarize(v) for k,v in scores.items()}


def challenge(groups):
    pairs = defaultdict(list)
    for r in groups['cond']:
        pairs[r['pair']].append(r)
    assert len(pairs)==44
    results = {}
    for kind in CHALLENGE:
        rows = groups[kind]
        if kind=='cond':
            rows = []
            for rs in pairs.values():
                assert len(rs)==2 and {r['positive'] for r in rs}=={True,False}
                assert len({(r['image'],r['edit']) for r in rs})==1
                rows.append(dict(image=rs[0]['image'],arms={
                    k:dict(ok=all(r['arms'][k]['ok'] for r in rs)) for k in NAMES}))
        results[kind] = dict(n=len(rows),correct={k:sum(r['arms'][k]['ok'] for r in rows) for k in NAMES},
                             bootstrap=summarize(estimate(rows,NAMES,*clusters(rows),lambda r,k:r['arms'][k]['ok'])))
    results['sides'] = {str(value):{k:sum(r['arms'][k]['ok'] for r in groups['cond']
                                         if r['positive']==value) for k in NAMES} for value in (False,True)}
    return results


def safety(rows,resample=False):
    table = {}
    for k in NAMES:
        pairs = [(r['arms'][k],r['arms']['A']) for r in rows]
        changes = {f:dict(total=sum(v[f] for v,_ in pairs),added=sum(v[f] and not a[f] for v,a in pairs),
                          lost=sum(a[f] and not v[f] for v,a in pairs))
                   for f in ('source_hit','copied','same_base','same_base_text')}
        delta = [v['kl']-a['kl'] for v,a in pairs]
        assert np.isfinite(delta).all()
        bad = [r for r in rows if over(r,k)]
        target = sum((v['source_hit'] and not a['source_hit']) or (v['copied'] and not a['copied'])
                     for r,(v,a) in zip(rows,pairs) if r['group'] not in ('T2L','cross_aligned'))
        passed = not (bad or target or changes['same_base']['lost'] or changes['same_base_text']['lost'])
        table[k] = dict(over=dimension(bad),passed=passed,target_violations=target,**changes,
                        changed=sum(not v['same_a'] for v,_ in pairs),maximum=max(delta,default=None),
                        median=float(np.median(delta)) if delta else None)
    out = dict(**dimension(rows),arms=table)
    if resample and rows:
        out['bootstrap'] = summarize(estimate(rows,NAMES,*clusters(rows),over))
    return out


def report_case(r):
    return dict(index=r['index'],input=r['input'],image=r['image'],edit=r['edit'],group=r['group'],
                mode=r['mode'],query=r.get('query'),owner=r['edit']==r['selected'],
                tier=tier(r['step']),feature=r['feature'],choice=r['choice'])


def locality(groups):
    by_mode = defaultdict(list)
    for t in LOCAL:
        for r in groups[t]:
            by_mode[t+'_'+r['mode']].append(r)
    rows = sum(by_mode.values(),[])
    assert len(rows)==1514 and len(by_mode)==13
    panels = {k:safety(v,True) for k,v in by_mode.items()}
    independent = sum((groups[t] for t in SAME),[])
    assert len(independent)==613
    audits = dict(combined=safety(independent,True),old_490=safety(independent[:490],True),all=safety(rows))
    for name,items in [('combined',independent)]+[(t,groups[t]) for t in SAME]:
        for seen in (False,True):
            audits[name+('_seen' if seen else '_unseen')] = safety([r for r in items if r['parent_seen']==seen])
    risk = []
    for r in rows:
        if not any(v!='A' for v in r['choice'].values()):
            continue
        a = r['arms']['A']
        info = {k:dict(delta=v['kl']-a['kl'],over=over(r,k),changed=not v['same_a'],
                       lost=a['same_base'] and not v['same_base'],
                       text_lost=a['same_base_text'] and not v['same_base_text'],
                       source=v['source_hit'] and not a['source_hit'],selected=v['copied'] and not a['copied'])
                for k,v in r['arms'].items()}
        risk.append(dict(report_case(r),parent_seen=r.get('parent_seen'),arms=info))
    six = [r for r in rows if over(r,'PP')]
    other = [r for r in rows if not over(r,'PP') and not r['arms']['PP']['same_a']]
    assert len(six)==6 and len(other)==1
    audits.update(six=safety(six),seventh=safety(other))
    return dict(panels=panels,audits=audits,interventions=risk)


def mechanism(groups):
    pos = groups['T2G']
    negative = sum((groups[g] for g in LOCAL),[])
    def flow(rows):
        result = {}
        for level in ('blocked','dual','one','confidence','none'):
            items = [r for r in rows if tier(r['step'])==level]
            arms = {}
            for k in ARMS:
                active = [r for r in items if r['choice'][k]!='A']
                info = dict(actions=dict(Counter(r['choice'][k] for r in items)),active=len(active))
                if rows is pos:
                    info.update(against_a=matched(items,k,'A','core'),against_pp=matched(items,k,'PP','core'),
                                preserved=sum(r['arms'][k]['core'] is True and is_repair(r) for r in items))
                else:
                    info.update(over=sum(over(r,k) for r in items))
                arms[k] = info
            result[level] = dict(**dimension(items),arms=arms)
        return result
    steps = {}
    for a,b in [('PD','KD'),('PA','KA'),('PD','PA'),('KD','KA'),('PD','PP')]:
        parts = defaultdict(list)
        for r in pos:
            parts[r['choice'][a]+'_'+r['choice'][b]].append(r)
        steps[a+'_'+b] = {key:dict(**dimension(v),different=sum(
            r['arms'][a]['payload']!=r['arms'][b]['payload'] for r in v),
            core=matched(v,a,b,'core'),exact=matched(v,a,b,'ok')) for key,v in parts.items()}
    return dict(positive=flow(pos),negative=flow(negative),transitions=steps)


def describe(groups,bounds):
    """Post-lock audit of existing outcomes. No alternative decisions or re-scoring."""
    rows = groups['T2G']
    failures = defaultdict(list)
    by_action = defaultdict(Counter)
    equal = []
    for r in rows:
        a = r['arms']
        choice = r['choice']
        if a['KD']['core'] is False:
            level = tier(r['step'])
            if level=='blocked':
                reason = 'prerequisite'
            elif level!='dual' and all(not test_score(bounds[x]['absolute'],-r['feature']['D'][x])
                                        for x in 'KP'):
                reason = 'both_costs_'+level
            else:
                reason = 'other'
            failures[reason].append(r['query'])
        for k in ARMS:
            if a['A']['core'] is False and a[k]['core'] is True:
                by_action[k][choice[k]] += 1
        if choice['PD']=='P' and choice['KD']=='B':
            equal.append(dict(query=r['query'],increment=r['step']['cost'],
                              same_tokens=r['audit']['same_B'],
                              same_text=a['KD']['payload']==a['PD']['payload']))
    return dict(scalar_errors={k:sorted(v) for k,v in failures.items()},
                repairs_by_action={k:dict(v) for k,v in by_action.items()},
                projected_vs_fallback=equal,
                text_differences={t:sum(r['arms']['PD']['payload']!=r['arms']['KD']['payload']
                                        for r in rs) for t,rs in groups.items()})


def is_repair(r):
    return r['arms']['A']['core'] is False and r['arms']['PP']['core'] is True


def assess(core,exact,overall,local):
    protection = {}
    for k in ARMS:
        tests = dict(keeps47=core['kept']['arms'][k]['correct']==47,
                     T0=exact['native']['arms'][k]['correct']==150,
                     G=overall['G']['arms'][k]['pct'][0]>=94.50,
                     L=overall['L']['arms'][k]['pct'][0]>=96.77,
                     locality=local['audits']['all']['arms'][k]['passed'])
        for t in ('T2G','T2L'):
            v = core[t]['arms'][k]
            tests[t] = not (v['loss'] or v['unknown_right'])
        for t in WRAPPED:
            tests[t] = exact[t]['arms'][k]['correct']>=exact[t]['arms']['A']['correct']
        protection[k] = dict(passed=all(tests.values()),checks=tests)
    net = core['T2G']['pairs']['PD_KD']['net']
    lower = core['T2G']['bootstrap']['paired']['PD_KD']['ci'][0]
    gain = net[0]>=5 and lower>0.
    return dict(primary='PD_KD',core_net=net,exact_net=exact['T2G']['pairs']['PD_KD']['net'],
                positive_lower=lower>0.,independent=gain,checks=protection,
                passed=gain and protection['PD']['passed'])


def evaluate(data,prev,opening,pivot,first,cert,margin,free):
    groups = group_records(data,prev,opening,pivot,first,cert,margin,free)
    g,l = groups['T2G'],groups['T2L']
    kept = [r for r in g if is_repair(r)]
    earlier34 = [r for r in g if r['ph'] is True and r['arms']['A']['core'] is False]
    assert len(kept)==47 and len(earlier34)==34
    tags = {i:k for i,k,_,_ in margin['posthoc']}
    assert set(tags)=={v['query'] for v in g}
    core = dict(T2G=counts(g,resample=True),T2L=counts(l,resample=True),
                kept=counts(kept),previous34=counts(earlier34),
                variants={tag:counts([r for r in g if tags[r['query']]==tag]) for tag in sorted(set(tags.values()))})
    exact = {t:counts(groups[t],'ok',True) for t in ('native','T2G')+WRAPPED}
    scores = overall(g,l)
    local = locality(groups)
    audit = []
    for r in g:
        if not r['arms']['A']['core'] or any(x!='A' for x in r['choice'].values()):
            audit.append(dict(report_case(r),variant=tags[r['query']],ph=r['ph'],prior_repair=is_repair(r),
                              core={k:v['core'] for k,v in r['arms'].items()},
                              exact={k:v['ok'] for k,v in r['arms'].items()}))
    return dict(registration=REG,previous=PARENT,seed=SEED,replicates=BOOT,usage=data['usage'],
                training=data['training'],solves=data['solves'],features=data['features'],work=data['work'],
                checked=data['checked'],records=len(data['records']),unique=len({r['input'] for r in data['records']}),
                decision=assess(core,exact,scores,local),core=core,exact=exact,overall=scores,locality=local,
                challenge=challenge(groups),mechanism=mechanism(groups),audit=audit,
                posthoc_descriptive=describe(groups,data['training']))


SOURCES = ('SCOPE_DIRECTION','SCOPE_FACTORIAL','OPENING_GUARD','SCOPE_PIVOT',
           'AMPLITUDE_CALIBRATION','RESPONSE_CERTIFICATE','RESPONSE_MARGIN','SCOPE_FREE')


def rebuild(folder):
    return evaluate(*(json.loads((folder/('MDU_'+tag+'_EVENTS.json')).read_text()) for tag in SOURCES))


if __name__=='__main__':
    folder = Path(__file__).resolve().parents[2]/'reports/med_scope_subspace_v1_20261128'
    print(json.dumps(rebuild(folder),ensure_ascii=False,allow_nan=False,indent=2))
