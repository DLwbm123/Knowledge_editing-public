"""Aggregate only anonymous counts and numerical effects. No private answer text."""
from collections import Counter
import json
from pathlib import Path
from statistics import median


def metrics(rows, name):
    vals = [r['arms'][name] for r in rows]
    observed = [v for v in vals if 'delta' in v]
    diff = [v['delta'] for v in observed]
    return dict(n=len(vals),scored=sum(v['hit'] is not None for v in vals),
                exact=sum(bool(v['hit']) for v in vals),caps=sum(v['cap'] for v in vals),
                trigger=sum(v['trigger'] for v in vals),same_med=sum(v['same_med'] for v in vals),
                same_base=sum(bool(v['agrees_base']) for v in vals),
                base_n=sum(v['agrees_base'] is not None for v in vals),
                prefix_n=len(observed),positions=sum(v['positions'] for v in observed),
                flips=sum(v['changes'] for v in observed),
                flipped_queries=sum(v['changes']>0 for v in observed),
                over=sum(d>.001 for d in diff),median_delta=median(diff) if diff else None,
                delta=diff,changed_sum=sum(v.get('changed_effect',0) for v in observed),
                fallback=sum(v.get('fallback',0) for v in observed))


def case(rows,name):
    held, = [r for r in rows if r['role']=='hold_ind']
    h = held['arms']
    local = h[name]['delta']<=.001 and h[name]['agrees_base']>=h['med']['agrees_base']
    keep = all(not r['arms']['mdu']['hit'] or r['arms'][name]['hit']
               for r in rows if r['role'] in ('hold_ind','fit','native'))
    official = [r['arms'] for r in rows if r['role']=='official']
    repairs = sum(a[name]['hit'] and not a['mdu']['hit'] for a in official)
    losses = sum(a['mdu']['hit'] and not a[name]['hit'] for a in official)
    return dict(index=held['index'],delta=h[name]['delta'],strict=bool(local and keep),
                fix=repairs,loss=losses,joint=bool(local and keep and repairs and not losses))


def summarize(root):
    def read(path):
        return json.loads(path.read_text())
    rows = [read(p) for p in sorted(root.glob('[01]-*.json')) if not p.name.endswith('.private.json')]
    assert len(rows)==157 and len({(r['phase'],r['index'],r['role'],r['ordinal']) for r in rows})==157
    counts = Counter(r['role'] for r in rows)
    assert counts.pop('n5a',0)+counts.pop('n5a_overlap',0)==10
    assert counts==dict(native=10,fit=40,held=20,official=37,hold_ind=10,
                        cross_conflict=7,cross_nogold=22,cross_aligned=1)
    results = {}
    for phase,main in [('0','D'),('1','D2')]:
        group = [r for r in rows if r['phase']==phase]
        roles = sorted({r['role'] for r in group})
        arms = {}
        for name in group[0]['arms']:
            c = [case([r for r in group if r['index']==i],name) for i in range(1,6)]
            m = {k:metrics([r for r in group if r['role']==k],name) for k in roles}
            arms[name]=dict(cases=c,roles=m,strict=sum(r['strict'] for r in c),joint=sum(r['joint'] for r in c),
                            seconds=sum(r['seconds'].get(name,0) for r in group) if not name.endswith('/switch') else None)
        for r in group:
            for a in r['trace']:
                for suffix in ('/project','/switch'):
                    for k in ('hit','cap','same_med','trigger','agrees_base','changes'):
                        assert r['arms'][a].get(k)==r['arms'][a+suffix].get(k)
        traces = [t for r in group for t in r['trace'].values()]
        original,projected = (arms[a] for a in (main,main+'/project'))
        passed = projected['strict']>original['strict'] and all(
            not x['strict'] or y['strict'] for x,y in zip(original['cases'],projected['cases'],strict=True))
        results[phase]=dict(arms=arms,passed=passed,queries=len(group),checked=len(traces),
                             checked_tokens=sum(t['steps'] for t in traces),
                             fallbacks=sum(t['fallback'] for t in traces))
    runtime=read(root/'done.json')
    assert runtime['generations']==sum(p['queries']+3*p['checked'] for p in results.values())
    return dict(panels=results,runtime=runtime,passed=all(r['passed'] for r in results.values()))


if __name__=='__main__':
    print(json.dumps(summarize(Path.cwd()),ensure_ascii=False,indent=2,allow_nan=False))
