"""Public replay of answerable-locality and paired scope estimates."""
from collections import defaultdict,Counter
import json
from pathlib import Path

import numpy as np

from .cf_decision import ARMS,BUDGET

REG='e90075a183156f75d9075e40e679ee863db68b4d'
SEED=20261221


def interval(rows,v):
    if not rows:
        return None
    labels,idx=np.unique([r['cluster'] for r in rows],return_inverse=True)
    n=len(labels)
    v=np.asarray(v,dtype=float)
    assert len(v)==len(idx) and np.isfinite(v).all()
    sample=np.random.default_rng(SEED).integers(n,size=(10000,n))
    ratio=np.bincount(idx,weights=v)[sample].sum(1)/np.bincount(idx)[sample].sum(1)
    return dict(mean=float(v.mean()),ci=np.quantile(ratio,[.025,.975]).tolist(),
                plus=int((v>0).sum()),minus=int((v<0).sum()))


def outcome(r,k):
    return r['outcomes'][r['choices'][k]]


def counts(rows,k):
    pairs=[(outcome(r,'A'),outcome(r,k)) for r in rows]
    return dict(on=sum(r['choices'][k]!='A' for r in rows),
       changed=sum(not b['same'] for a,b in pairs),
       ok=sum(b['ok'] for a,b in pairs),
       loss=sum(a['ok'] and not b['ok'] for a,b in pairs),
       gain=sum(b['ok'] and not a['ok'] for a,b in pairs),
       semantic=sum(b['semantic']==1 for a,b in pairs),
       unknown=sum(b['semantic']==2 for a,b in pairs),
       lost=sum(a['semantic']==1 and b['semantic']==0 for a,b in pairs),
       unsure=sum(a['semantic']==1 and b['semantic']==2 for a,b in pairs),
       copy=sum(b['copy'] for a,b in pairs),
       added=sum((not a['copy']) and b['copy'] for a,b in pairs),
       exceed=sum(b['delta']>BUDGET for a,b in pairs),
       cap=sum(b['cap'] for a,b in pairs),
       max_delta=max((b['delta'] for a,b in pairs),default=None))


def group(rows):
    def diff(value):
        return interval(rows,[int(value(r,'F'))-int(value(r,'D')) for r in rows])
    return dict(n=len(rows),images=len({r['cluster'] for r in rows}),
                source=sum(r['source'] for r in rows),
                arms={k:counts(rows,k) for k in ARMS},
                change_fa=interval(rows,[int(outcome(r,'F')['ok'])-int(outcome(r,'A')['ok']) for r in rows]),
                loss_fd=diff(lambda r,k:outcome(r,'A')['semantic']==1 and outcome(r,k)['semantic']==0),
                harm_fd=diff(lambda r,k:outcome(r,'A')['semantic']==1 and outcome(r,k)['semantic']!=1),
                over_fd=diff(lambda r,k:outcome(r,k)['delta']>BUDGET))


def panel(rows):
    pos=[r for r in rows if r['pos']]
    neg=[r for r in rows if not r['pos']]
    result=dict(positive=group(pos),negative=group(neg),
              semantic=group([r for r in neg if outcome(r,'A')['semantic']==1]),
              exact=group([r for r in neg if outcome(r,'A')['ok']]))
    if not pos:
        return result
    def stable(p,n,k,metric):
        ok=outcome(p,k)['ok']
        a,b=outcome(n,'A'),outcome(n,k)
        if not ok or b['delta']>BUDGET:
            return False
        if metric=='strict':
            return b['ok']
        if metric=='joint':
            return b['semantic']==1
        return not ((b['copy'] and not a['copy']) or (a['ok'] and not b['ok'])
                    or (a['semantic']==1 and b['semantic']!=1))
    ng={(r['phase'],r['unit']):r for r in neg}
    assert len(ng)==len(pos)==len(neg)
    for m in ('paired','strict','joint'):
        v={k:[int(stable(p,ng[p['phase'],p['unit']],k,m)) for p in pos] for k in ARMS}
        result[m]=dict(count={k:sum(z) for k,z in v.items()},
                       diff={ab:interval(pos,np.subtract(v[ab[0]],v[ab[1]])) for ab in ('FA','FD','FL')})
    return result


def rebuild(folder):
    ev=json.loads((folder/'MDU_ANSWERED_SCOPE_EVENTS.json').read_text())
    assert ev['registration']==REG
    groups=defaultdict(list)
    for r in ev['records']:
        groups[r['phase']].append(r)
        assert set(r['choices'])==set(ARMS) and set(r['choices'].values())==set(r['outcomes'])
        assert outcome(r,'A')['delta']==0 and r['choices']['A']=='A'
        if not r['pos']:
            assert all(a['semantic'] in (0,1,2) for a in r['outcomes'].values())
        if r['phase'] in ('context','plain'):
            assert r['choices']['X']==r['choices']['D']==r['choices']['L']
        if r['phase']!='supplement':
            groups['primary'].append(r)
            if r['phase']!='plain':
                groups['both'].append(r)
    assert len(groups['primary'])==sum(ev['counts']) and len(groups['supplement'])==48
    stats={name:panel(rows) if name!='primary' else panel([x for x in rows if not x['pos']])
           for name,rows in groups.items()}
    primary=stats['primary']
    gates=dict(support=primary['semantic']['images']>=20 and
               all(stats[g]['semantic']['images']>=5 for g in ('explicit','context')),
               safe=all(not primary['negative']['arms']['F'][key] for key in
                        ('lost','unsure','added','on','exceed','loss')),
               gain=stats['both']['positive']['change_fa']['mean']>0)
    return dict(registration=REG,gates=gates,passed=all(gates.values()),groups=stats,
          execution={k:v for k,v in ev.items() if k not in ('records','registration')})


if __name__=='__main__':
    folder=Path(__file__).resolve().parents[2]/'reports'/'med_scope_subspace_v1_20261128'
    print(json.dumps(rebuild(folder),allow_nan=False,indent=2))
