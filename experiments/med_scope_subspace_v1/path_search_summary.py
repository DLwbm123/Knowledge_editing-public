"""Rebuild the screen from the public receipts and the unchanged K-Dir event ledger."""
from collections import Counter
import json
from pathlib import Path

from .path_search_core import costs,gate,KINDS,opportunity,verdict,LIMIT
from .scope_direction_summary import group_records,SOURCES,REG as PREV

REG='84d5510193667ef631e89b7bc0921993fd38bc25'


def training(fit):
    assert len(fit)==150 and len({r['fold_image']for r in fit})==129
    out={}
    for j,name in enumerate(('rewrite','independent')):
        take=[(r['fold_image'],r['views'][j])for r in fit if len(r['views'])>j]
        at_most_two=Counter()
        for _,v in take:
            assert 1<=v['n']<=16 and 0<=v['mismatches']<=v['n']
            assert len(v['steps'])==min(2,v['mismatches'])
            if not v['steps']:
                continue
            for i in (1,2):
                if i>len(v['steps']):
                    break
                z=costs(v['steps'][:i])
                for k in ('P','K'):
                    if z[k]<=LIMIT:
                        at_most_two[str(i)+k]+=1
        out[name]=dict(n=len(take),images=len({im for im,v in take}),
                       mismatch=sum(bool(v['steps'])for im,v in take),
                       first=sum(bool(v['steps'])and v['steps'][0]['at']==0 for im,v in take),
                       two=sum(len(v['steps'])==2 for im,v in take),
                       feasible={str(i)+k:at_most_two[str(i)+k] for i in (1,2)for k in ('K','P')},
                       extra=sum(any(costs(v['steps'][:h])['P']<=LIMIT<costs(v['steps'][:h])['K']
                                   for h in range(1,len(v['steps'])+1))for _,v in take))
    return out


def previous_group(r):
    d=r['step']
    if not d['hard']:
        return 'same' if d['same'] else 'opening'
    if not d['suffix']:
        return 'suffix'
    if d['peer'] is not None and d['own']<=d['peer']:
        return 'rival'
    return 'cost'


def audit(row,old):
    assert all(row[k]==old[k] for k in ('query','image','edit','index'))
    assert row['correct']==old['arms']['KD']['core'] and row['kd']==old['choice']['KD']
    d=old['step']
    if row['kd']=='A':
        assert row['visual']==d['visual'] and row['above']==(d['ratio']>1.)
    if row['kd']=='A' and d['visual'] and d['ratio']>1.:
        if not old['arms']['A']['copied']:
            if d['hard']:
                assert all(row[k]==d[k] for k in ('N','Q'))
                assert row['won']==(d['peer'] is None or d['own']>d['peer'])
            assert all(type(row[k]) is bool for k in ('won','N','Q'))
    why=gate(row['kd'],d['visual'],d['ratio'],old['arms']['A']['copied'],
             row.get('won'),row.get('N'),row.get('Q'))
    assert why==row['reason']
    if why!='scan':
        assert row['paths']==[]
    for p in row['paths']:
        assert p['tag'] in KINDS
        steps=p['steps']
        costs(steps)
        if p['tag'] in ('native','amplitude') and d['hard']:
            assert steps[0]['at']==0
            assert all(abs(steps[0][k]-d['cost'][k])<1e-3 for k in ('P','K'))


def details(rows):
    def split(paths):
        vals=[costs(p['steps']) for p in paths]
        return dict(n=len(vals),P=sum(a['P']<=LIMIT for a in vals),
                    K=sum(a['K']<=LIMIT for a in vals),
                    extra=sum(a['P']<=LIMIT<a['K'] for a in vals))
    ps=[p for r in rows for p in r['paths']]
    return dict(n=len(rows),reasons=dict(Counter(r['reason']for r in rows)),
                stable=sum(r.get('stable',False)for r in rows),
                ties=sum(len(r.get('cache_differences',[]))for r in rows),
                totals=split(ps),
                by_steps={str(i):split([p for p in ps if len(p['steps'])==i]) for i in (1,2)},
                by_source={tag:split([p for p in ps if p['tag']==tag]) for tag in KINDS})


def posthoc(data):
    """Describe path content and ordering, without changing the pre-registered gate."""
    annotations={(r['query'],r['path']):r for r in data['posthoc']}
    assert len(annotations)==len(data['posthoc'])
    found=[]
    for r in data['screen']:
        cost=[costs(p['steps']) for p in r['paths']]
        first={a:next((i for i,c in enumerate(cost) if c[a]<=LIMIT),None) for a in ('K','P')}
        for ix in opportunity(r['paths'])['extra']:
            info=annotations.pop((r['query'],ix))
            p=r['paths'][ix]
            found.append(dict(**info,correct=r['correct'],image=r['image'],stable=r['stable'],
                 tag=p['tag'],positions=[s['at']+1 for s in p['steps']],peak=cost[ix],
                 first=first,different_first=first['K']!=first['P']))
    assert not annotations
    return sorted(found,key=lambda r:(r['query'],r['path']))


def evaluate(data,groups):
    assert data['registration']==REG and data['parent']==PREV
    rows=data['screen']
    old=groups['T2G']
    miss=[]
    for x,r in zip(rows,old,strict=True):
        audit(x,r)
        if not x['correct']:
            info=opportunity(x['paths'])
            miss.append(dict(query=x['query'],image=x['image'],prior=previous_group(r),reason=x['reason'],
                             owner=r['selected']==r['edit'],**info))
    decision=verdict(rows)
    assert decision==data['decision']
    assert sum(r['kd']!='A' for r in rows)==75
    assert sum(not r['arms']['A']['core'] and r['arms']['KD']['core']for r in old)==52
    assert not any(not r['arms']['KD']['core'] for r in old if r['choice']['KD']!='A')
    return dict(registration=REG,parent=PREV,training=training(data['fit']),
                decision=decision,all=details(rows),wrong=details([r for r in rows if not r['correct']]),
                right=details([r for r in rows if r['correct']]),errors=sorted(miss,key=lambda x:x['query']),
                posthoc=posthoc(data),usage=data['usage'])


def rebuild(folder):
    def read(tag):
        return json.loads((folder/('MDU_'+tag+'_EVENTS.json')).read_text())
    return evaluate(read('PATH_SEARCH'),group_records(*(read(x) for x in SOURCES)))


if __name__=='__main__':
    path=Path(__file__).resolve().parents[2]/'reports/med_scope_subspace_v1_20261128'
    print(json.dumps(rebuild(path),allow_nan=False,ensure_ascii=False,indent=2))
