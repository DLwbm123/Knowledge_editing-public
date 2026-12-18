"""Replay the preregistered comparisons from anonymous aggregates and event ledgers (CPU)."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .blind_scope_core import ARMS, LIMIT, damage, paired, select
from .blind_scope_review import REG
from .distribution_summary import check_event
from .response_margin_summary import reconstruct
from .scope_direction_core import eligible, tier, test_score
from .scope_direction_summary import group_records, SOURCES, REG as PRIOR
from .scope_factorial_summary import LOCAL

BOOT = 10000
SEED = 20261219
CONTRASTS = ('ED','DA','DB','DC','EA')
PAIRED = ('selector_review','selector_repeat')
EXTRA = ('near_review','cross_review')


def interval(images, values):
    """Event-weighted, paired cluster bootstrap. Empty support is not a measured zero."""
    if not images:
        assert not values
        return None
    groups = {v:i for i,v in enumerate(sorted(set(images)))}
    n = len(groups)
    idx = [groups[g] for g in images]
    v = np.asarray(values, dtype=np.float64)
    assert len(images)==len(v) and np.isfinite(v).all()
    draw = np.random.default_rng(SEED).integers(n, size=(BOOT,n))
    # Resample a group's whole numerator and denominator together.
    ratios = np.bincount(idx,weights=v)[draw].sum(1) / np.bincount(idx)[draw].sum(1)
    return dict(mean=float(v.mean()),ci=np.quantile(ratios,[.025,.975]).tolist(),
                plus=int((v>0).sum()),minus=int((v<0).sum()),equal=int((v==0).sum()))


def audit(review):
    groups = defaultdict(list)
    for entry in review:
        groups[entry['queue']].append(entry)
    out = {}
    for q,entries in sorted(groups.items()):
        counts = Counter()
        for entry in entries:
            counts.update(entry['reasons'])
        out[q]=dict(inputs=len(entries),retained_inputs=sum(r['kept'] for r in entries),
                    bindings=sum(counts.values()),retained_bindings=counts['independent']+counts['conflict'],
                    reasons=dict(counts))
    assert sum(r['inputs'] for r in out.values())==364
    assert sum(r['bindings'] for r in out.values())==600
    return out


def cause(r):
    d = r['step']
    if r['route']=='off':
        return 'off'
    if not d['visual']:
        return 'visual'
    if d['same'] is None:
        return 'amplitude'
    if not d['hard']:
        return 'first'
    if not d['suffix']:
        return 'suffix'
    if not eligible(d):
        return 'competitor'
    return tier(d)


def pass_k(r,bounds):
    f = r['feature']
    absolute = test_score(bounds['K']['absolute'],-f['D']['K'])
    direction = test_score(bounds['K']['direction'],f['score']['K'])
    return ('both' if direction else 'absolute') if absolute else ('direction' if direction else 'neither')


def stats(rows,bounds):
    dual = [r for r in rows if tier(r['step'])=='dual']
    def arm(k):
        cases = [(r,r['arms']['A'],r['arms'][k]) for r in rows]
        extra = [r['index'] for r,a,x in cases if x['copy'] and not a['copy']]
        lost = [r['index'] for r,a,x in cases if a['ok'] and not x['ok']]
        over = [r['index'] for r,a,x in cases if x['delta']>LIMIT]
        changes = [x['delta'] for r,a,x in cases]
        return dict(choices=dict(Counter(r['choice'][k] for r in rows)),
            on=sum(r['choice'][k]!='A' for r in rows),correct=sum(x['ok'] for r,a,x in cases),
            gain=sum(x['ok'] and not a['ok'] for r,a,x in cases),loss=len(lost),
            changed=sum(not x['same_a'] for r,a,x in cases),
            new_selected=sum(not a['selected_copy'] and x['selected_copy'] for r,a,x in cases),
            copies=sum(x['copy'] for r,a,x in cases),new_copy=len(extra),
            lost_base=sum(x['lost_base'] for r,a,x in cases),over=len(over),
            on_source=sum(r['route']=='source' and r['choice'][k]!='A' for r in rows),
            on_by_image=len({r['cluster'] for r in rows if r['choice'][k]!='A'}),
            max_delta=max(changes,default=None),cap=sum(x['cap'] for r,a,x in cases),
            harms=sorted(set(extra+lost+over)),over_rows=over,loss_rows=lost,copy_rows=extra)
    table = {k:arm(k) for k in ARMS}
    blocked = [r for r in dual if r['choice']['E']=='A']
    return dict(n=len(rows),images=len({r['cluster'] for r in rows}),base_caps=sum(r['base_cap'] for r in rows),
        routes=dict(Counter(r['route'] for r in rows)),funnel=dict(Counter(cause(r) for r in rows)),
        dual=len(dual),dual_pass=dict(Counter(pass_k(r,bounds) for r in dual)),
        dual_blocked=[r['index'] for r in blocked],
        avoided=sorted(set(table['D']['harms'])-set(table['E']['harms'])),arms=table)


def pairs(rows,bounds):
    items = defaultdict(dict)
    for r in rows:
        assert r['pair'] and r['positive'] not in items[r['pair']]
        items[r['pair']][r['positive']] = r
    units = [(q[True],q[False]) for q in items.values()]
    assert all(p['cluster']==n['cluster'] for p,n in units)
    # Shared actions on one question can have different actions on the other.
    assert all(p['arms'][k]['same_pair']==n['arms'][k]['same_pair'] for p,n in units for k in ARMS)
    def outcome(which):
        ids = [p['cluster'] for p,n in which]
        metrics = {}
        for key in ('success','strict','positive'):
            values = {}
            for k in ARMS:
                if key=='positive':
                    v = [p['arms'][k]['ok'] for p,n in which]
                elif key=='strict':
                    v = [p['arms'][k]['ok'] and n['arms'][k]['ok'] and n['arms'][k]['delta']<=LIMIT
                         for p,n in which]
                else:
                    v = [paired(p,n,k) for p,n in which]
                values[k] = list(map(int,v))
            contrasts = {ab:interval(ids,[x-y for x,y in zip(values[ab[0]],values[ab[1]],strict=True)])
                         for ab in CONTRASTS}
            metrics[key]=dict(counts={k:sum(v) for k,v in values.items()},contrasts=contrasts)
        return dict(n=len(which),images=len(set(ids)),**metrics)
    def by_order(u):
        return dict(n=len(u),arms={k:dict(
            positive=sum(p['arms'][k]['ok'] for p,n in u),
            negative=sum(n['arms'][k]['ok'] for p,n in u),
            same=sum(p['arms'][k]['same_pair'] for p,n in u),
            strict=sum(p['arms'][k]['ok'] and n['arms'][k]['ok'] and n['arms'][k]['delta']<=LIMIT for p,n in u)
        ) for k in ARMS})
    order={name:by_order([(p,n) for p,n in units if p['asked_first']==first])
           for name,first in [('target_first',True),('target_second',False)]}
    return dict(order=order,all=outcome(units),right=outcome([(p,n) for p,n in units if p['arms']['A']['ok']]),
                wrong=outcome([(p,n) for p,n in units if not p['arms']['A']['ok']]),
                pos=stats([p for p,n in units],bounds),neg=negative([n for p,n in units],bounds))


def legacy(data,old,archive):
    g = group_records(*old)
    bounds = old[0]['training']
    fresh = {r['index']:r for r in data['supplement']}
    past = {r['index']:r for r in archive['records']}
    labels = {(r['query'],r['route'],r['edit']):r['arms'] for r in reconstruct(*old[4:7])}
    g_rows = g['T2G']
    local = [r for tag in LOCAL for r in g[tag]]
    assert (len(g_rows),len(local),len(g['native']))==(571,1514,150)
    orig = {r['query'] for r in g_rows if r['arms']['A']['core'] is False
            and r['arms']['KD']['core'] is True}
    right = {r['query'] for r in g_rows if r['arms']['A']['core'] is True}
    assert (len(orig),len(right))==(52,488)
    plans = {}
    needed = set()
    for r in g_rows+local+g['native']:
        j = r['index']
        plan = select(r['step'],r['feature'],bounds)
        assert plan['C']==r['choice']['KD']
        plans[j] = plan
        if plan['C']!='A':
            assert r['group']=='T2G'
            x = past[j]
            check_event(x,r)
            assert x['actions']['P']==plan['D']
            assert all(x['answers'][tag]['same_text'] for tag in ('P','B'))
        elif plan['B']=='B':
            needed.add(j)
    assert needed==set(fresh) and len(needed)==5
    assert all(set(plans[r['index']].values())=={'A'} for r in g['native'])
    assert all(set(plans[r['index']].values())=={'A'} for r in g['T2L'])
    assert all(plans[r['index']]['C']=='A' for r in local)

    def value(r,k):
        j = r['index']
        if plans[j][k]=='A':
            return r['arms']['A']['core']
        if plans[j]['C']!='A':
            return r['arms']['KD']['core']
        assert k=='B'
        pool = labels[r['query'],r['mode'],r['edit']]
        votes = {pool[a]['core'] for a in fresh[j]['match']}-{None}
        assert len(votes)<=1
        return next(iter(votes),None)

    def macro(rows,values):
        edits = defaultdict(list)
        for r,v in zip(rows,values,strict=True):
            edits[r['edit']].append(v)
        lo = np.mean([vs.count(True)/len(vs) for vs in edits.values()])
        hi = np.mean([1-vs.count(False)/len(vs) for vs in edits.values()])
        return [float(lo*100),float(hi*100)]

    def arm(k):
        marks = [value(r,k) for r in g_rows]
        positive = {r['query'] for r,v in zip(g_rows,marks) if v is True}
        negative = {r['query'] for r,v in zip(g_rows,marks) if v is False}
        allowed = [r for r in local if plans[r['index']][k]!='A']
        changed = [(r['arms']['A'],fresh[r['index']]) for r in allowed]
        assert not allowed or k=='B'
        new_copy = sum((z['copy'] and not a['copied']) or (z['source_hit'] and not a['source_hit'])
                       for a,z in changed)
        return dict(t2g=marks.count(True),unknown=marks.count(None),macro=macro(g_rows,marks),
            actions=dict(Counter(plans[r['index']][k] for r in g_rows)),
            gain=len(positive-right),lost=len(right & negative),kept488=len(positive & right),
            kept52=len(positive & orig),missing52=sorted(orig-positive),extra=sorted(positive-right-orig),
            protection=dict(on=len(allowed),over=sum(z['delta']>LIMIT for a,z in changed),
                max_delta=max([0.]+[z['delta'] for a,z in changed]),new_copy=new_copy,
                loss=sum(z['loss'] for a,z in changed),lost_base=sum(z['lost_base'] for a,z in changed)))
    result = {k:arm(k) for k in ARMS}
    assert all(result[k]['kept52']==52 and result[k]['kept488']==488 for k in 'CD')
    t2l = [r['arms']['A']['core'] for r in g['T2L']]
    return dict(arms=result,protection_n=len(local),native=sum(r['arms']['A']['ok'] for r in g['native']),
        native_n=len(g['native']),t2l=t2l.count(True),t2l_n=len(t2l),t2l_macro=macro(g['T2L'],t2l),
        dual_orig=sum(tier(r['step'])=='dual' and r['query'] in orig for r in g_rows),
        excluded_pp_repairs=sum(r['query'] in orig and plans[r['index']]['E']=='A'
                                and r['arms']['PP']['core'] is True for r in g_rows),
        tightened=dict(Counter(pass_k(r,bounds) for r in g_rows if r['query'] in orig and
                               plans[r['index']]['E']=='A')))


def validate(r,bounds):
    d = r['step']
    c = r['choice']
    assert c==select(d,r['feature'],bounds) and (c['C']=='A')==(c['D']=='A')
    assert c['E']==c['D'] or (tier(d)=='dual' and c['E']=='A')
    assert (r['feature'] is not None)==eligible(d)
    if eligible(d):
        for key in 'KP':
            f = r['feature']
            assert abs(f['D'][key]-f['before']-d['cost'][key])<1.e-9
    assert (set(c.values())=={'A'})==(r['prefix'] is None)
    by_action = {}
    for k,a in c.items():
        x = r['arms'][k]
        own={field:v for field,v in x.items() if field!='same_pair'}
        assert by_action.setdefault(a,own)==own
        assert isinstance(x['ok'],bool) and 1<=x['n']<=1024 and np.isfinite(x['delta'])
        assert x['cap']==(x['n']==1024) and not (x['ok'] and x['cap'])
        if a=='A':
            assert x['same_a'] and x['delta']==0 and not x['lost_base']
        elif a in 'KP':
            assert d['cost'][a]<=LIMIT and abs(x['delta']*r['prefix']-d['cost'][a])<.001
    if not r['positive']:
        assert not r['arms']['A']['ok'] or not r['arms']['A']['copy']


def negative(rows,bounds):
    table = stats(rows,bounds)
    assert all(not r['positive'] for r in rows)
    ids = [r['cluster'] for r in rows]
    def indicators(r,k):
        a = r['arms']['A']
        x = r['arms'][k]
        return dict(on=r['choice'][k]!='A',over=x['delta']>LIMIT,
                    copy=x['copy'] and not a['copy'],loss=a['ok'] and not x['ok'],
                    any_harm=damage(a,x) or x['delta']>LIMIT)
    table['ED'] = {name:interval(ids,[int(indicators(r,'E')[name])-int(indicators(r,'D')[name])
                                      for r in rows])
                   for name in ('on','over','copy','loss','any_harm')}
    return table


def evaluate(data,old,archive):
    assert data['registration']==REG and data['prior']==PRIOR==old[0]['registration']
    bounds = old[0]['training']
    records = data['records']
    assert [r['index'] for r in records]==list(range(1,len(records)+1))
    review = audit(data['review'])
    for r in records:
        validate(r,bounds)
    panels = {}
    for q in PAIRED+EXTRA:
        rows = [r for r in records if r['queue']==q]
        assert len(rows)==review[q]['retained_inputs']
        if q in PAIRED:
            panels[q]=pairs(rows,bounds)
        else:
            panels[q]=dict(neg=negative(rows,bounds))
    assert len(records)==sum(v['retained_inputs'] for v in review.values())
    assert all(set(r['choice'])==set(ARMS) for r in records)
    historic = legacy(data,old,archive)
    main = panels['selector_review']['all']
    negs = [x['neg'] for x in panels.values()]
    exposed = sum(n['dual'] for n in negs)
    def assess(k):
        r = historic['arms'][k]
        local = r['protection']
        oldsafe = (r['kept52']==52 and r['kept488']==488 and historic['native']==150
                   and not (local['new_copy'] or local['loss'] or local['over']))
        new_harms = [i for n in negs for i in n['arms'][k]['harms']]
        safe = oldsafe and not new_harms
        gain = main['positive']['counts'][k]-main['positive']['counts']['A']
        ci = main['success']['contrasts'].get(k+'A')
        return dict(old_safe=oldsafe,new_harms=new_harms,safe=safe,positive_gain=gain,
            advance=bool(safe and exposed and gain>0 and ci and ci['ci'][0]>0))
    checks = dict(arms={k:assess(k) for k in ARMS},dual_negatives=exposed,
        prevented=[i for n in negs for i in n['avoided']],
        e_advantage=bool(exposed and main['n'] and main['success']['contrasts']['ED']['ci'][0]>0))
    return dict(registration=REG,prior=PRIOR,seed=SEED,resamples=BOOT,review=review,
                panels=panels,legacy=historic,checks=checks,forms=data['forms'],usage=data['usage'],
                elapsed=data['elapsed'],bytes_before_export=data['bytes_before_export'])


def rebuild(folder):
    def load(tag):
        return json.loads((folder/('MDU_'+tag+'_EVENTS.json')).read_text())
    return evaluate(load('BLIND_SCOPE'),[load(x) for x in SOURCES],load('DISTRIBUTION'))


if __name__=='__main__':
    folder = Path(__file__).resolve().parents[2]/'reports'/'med_scope_subspace_v1_20261128'
    print(json.dumps(rebuild(folder),indent=2,allow_nan=False))
