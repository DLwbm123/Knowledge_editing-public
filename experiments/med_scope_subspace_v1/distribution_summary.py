"""Recompute the registered drift test from anonymous measurements and earlier CPU ledgers."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import math
import numpy as np

from .amplitude_calibration_overall import weighted,harmonic
from .distribution_challenge import REG
from .scope_direction_summary import group_records,SOURCES,REG as PRIOR
from .scope_factorial_summary import LOCAL

ARMS = 'ABKP'
SEED = 20261218
BOOT = 10000


def resample(images):
    labels = {t:j for j,t in enumerate(sorted(set(images)))}
    n = len(labels)
    draw = np.random.default_rng(SEED).integers(n,size=(BOOT,n))
    counts = np.zeros((BOOT,n),dtype=np.int32)
    np.add.at(counts,(np.arange(BOOT)[:,None],draw),1)
    return labels,counts


def paired(images,values):
    """Cluster resampling, event weighting even for images containing multiple questions."""
    ids,counts = resample(images)
    cols = [ids[i] for i in images]
    v = np.asarray(values,dtype=np.float64)
    assert len(images)==len(v) and np.isfinite(v).all()
    masses = np.einsum('ij,j->i',counts,np.bincount(cols))
    assert np.all(masses>0)
    samples = np.einsum('ij,j->i',counts,np.bincount(cols,weights=v))/masses
    assert np.isfinite(samples).all()
    return dict(mean=float(v.mean()),ci=np.quantile(samples,[.025,.975]).tolist(),
                less=int((v<0).sum()),more=int((v>0).sum()),same=int((v==0).sum()))


def check_event(x,r):
    assert r['mode']=='r0' and r['index']==x['index']
    assert x['slot'] in (5,6) and x['start'] in range(4)
    assert x['actions']['K']==r['choice']['KD']!='A'
    assert x['actions']=={a:(a if a in 'AB' or r['step']['cost'][a]<=.001 else 'B') for a in ARMS}
    assert x['n']==x['answers']['K']['n'] and 1<=x['base_n']<=1024
    assert x['base_cap']==(x['base_n']==1024) and (x['base_eos'] or x['base_cap'])
    assert x['answers']['K']['same_k'] and x['answers']['A']['same_a']
    assert all(0<t<1e6 for t in x['setup'].values())
    for k,action in x['actions'].items():
        a = x['answers'][k]
        assert 1<=a['n']<=1024 and a['cap']==(a['n']==1024) and (a['cap'] or a['eos'])
        assert not a['same_k'] or (a['same_text'] and a['n']==x['n'])
        assert math.isfinite(a['ms']) and a['ms']>0 and 0<a['peak']<=46*2**30
        for ref in ('drift','base'):
            v=x[ref][k]
            assert all(math.isfinite(t) and t>=-1e-7 for t in v.values())
            assert math.isclose(v['first']+v['rest'],v['total'],abs_tol=1e-8)
            if action=='B':
                assert v==x[ref]['B']
            if action in 'KP':
                assert math.isclose(v['rest'],x[ref]['A']['rest'],abs_tol=1e-8)
        if action in 'KP':
            realized = x['base'][k]['first']-x['base']['A']['first']
            assert abs(realized-r['step']['cost'][action])<.001
        if action=='A':
            assert x['drift'][k]['total']==0.


def j(x,k):
    return x['drift'][k]['total']/x['n']


def base_change(x,k):
    return (x['base'][k]['total']-x['base']['A']['total'])/x['base_n']


def brief(values):
    x=np.asarray(values,dtype=float)
    assert len(x) and np.isfinite(x).all()
    return dict(mean=float(x.mean()),median=float(np.median(x)),maximum=float(x.max()))


def summarize(rows, parent):
    images = [parent[x['index']]['image'] for x in rows]
    values = {}
    for a in ARMS:
        answer = [x['answers'][a] for x in rows]
        t = [v['ms'] for v in answer]
        base = [base_change(x,a) for x in rows]
        values[a]=dict(actions=dict(Counter(x['actions'][a] for x in rows)),
            J=brief([j(x,a) for x in rows]),total=brief([x['drift'][a]['total'] for x in rows]),
            first=brief([x['drift'][a]['first'] for x in rows]),
            suffix=brief([x['drift'][a]['rest']/max(1,x['n']-1) for x in rows]),
            base_change=brief(base),base_above=sum(z>.001 for z in base),
            same_k=sum(v['same_k'] for v in answer),same_text=sum(v['same_text'] for v in answer),
            caps=sum(v['cap'] for v in answer),tokens=sum(v['n'] for v in answer),
            decode_ms=brief(t),peak=max(v['peak'] for v in answer),
            decode_ms_per_token=sum(t)/sum(v['n'] for v in answer))
    differences = {}
    for name,fn in [('J',j),('base_change',base_change),
                    ('suffix_component',lambda x,a:x['drift'][a]['rest']/x['n']),
                    ('first_component',lambda x,a:x['drift'][a]['first']/x['n']),
                    ('total',lambda x,a:x['drift'][a]['total']),
                    ('decode_ms',lambda x,a:x['answers'][a]['ms'])]:
        differences[name]={f'P_{b}':paired(images,[fn(x,'P')-fn(x,b) for x in rows]) for b in 'KB'}
    return dict(n=len(rows),images=len(set(images)),base_caps=sum(r['base_cap'] for r in rows),
                no_suffix=sum(r['n']==1 for r in rows),arms=values,differences=differences,
                setup_ms={k:brief([x['setup'][k] for x in rows]) for k in ('common','K','P')})


def original_rows(groups,metrics):
    rows = defaultdict(list)
    for name,items in groups.items():
        for r in items:
            x = metrics.get(r['index'])
            assert (x is None)==(r['choice']['KD']=='A')
            if x is None:
                arms={k:r['arms']['A'] for k in ARMS}
            else:
                check_event(x,r)
                arms={}
                for k in ARMS:
                    v=x['answers'][k]
                    if v['same_text']:
                        arms[k]=r['arms']['KD']
                    elif v['same_a']:
                        arms[k]=r['arms']['A']
                    else:
                        # Do not infer CORE from token equality to a training label.
                        arms[k]=dict(core=None,ok=None)
            rows[name].append(dict(r,arms=arms))
    return rows


def macro(rows):
    g,l=rows['T2G'],rows['T2L']
    idx,w=resample([r['image'] for r in g+l])
    assert len(g)==571 and len(l)==54 and len(idx)==129
    assert len({r['edit'] for r in g})==150 and len({r['edit'] for r in l})==31
    out={}
    for arm in ARMS:
        a=[r['arms']['A']['core'] for r in g]
        b=[r['arms'][arm]['core'] for r in g]
        res=dict(correct=b.count(True),wrong=b.count(False),unknown=b.count(None),
                 gain=sum(s is False and t is True for s,t in zip(a,b)),
                 loss=sum(s is True and t is False for s,t in zip(a,b)),
                 saved=sum(r['arms']['A']['core'] is False and r['arms']['K']['core'] is True
                           and r['arms'][arm]['core'] is True for r in g),
                 t2l=sum(r['arms'][arm]['core'] is True for r in l),
                 native=sum(r['arms'][arm]['ok'] is True for r in rows['native']))
        mg,sg=weighted(g,arm,idx,w)
        ml,sl=weighted(l,arm,idx,w)
        for name,m,s in [('G',mg,sg),('L',ml,sl),('H',harmonic(mg,ml),harmonic(sg,sl))]:
            res[name]=dict(bounds=m.tolist(),ci=[float(np.quantile(s[0],.025)),float(np.quantile(s[1],.975))])
        out[arm]=res
    assert out['A']['correct']==488 and out['K']['gain']==52 and out['K']['loss']==0
    return out


def inherited(groups,receipt):
    panels=defaultdict(list)
    for tag in LOCAL:
        for r in groups[tag]:
            assert r['choice']['KD']=='A' and r['arms']['KD']==r['arms']['A']
            panels[tag+'_'+r['mode']].append(r)
    all_rows = sum(panels.values(),[])
    assert len(panels)==13 and len(all_rows)==receipt['check']['protected']==1514
    assert len({r['input'] for r in all_rows})==receipt['distinct']==984
    assert sum(map(len,groups.values()))==receipt['check']['all']==3643
    assert len(groups['native'])==150 and all(r['choice']['KD']=='A' for r in groups['native'])
    def counts(v):
        return dict(n=len(v),inputs=len({r['input'] for r in v}),
                    base_source_hits=sum(x['arms']['A']['source_hit'] for x in v),
                    over=0, new_source=0, lost_agreement=0, max_delta=0, inherited=len(v))
    return dict(all=counts(all_rows),panels={k:counts(v) for k,v in sorted(panels.items())})


def evaluate(receipt,groups):
    assert receipt['registration']==REG and receipt['parent']==PRIOR
    safety=inherited(groups,receipt)
    xs=receipt['records']
    metrics={x['index']:x for x in xs}
    admitted=[r for rs in groups.values() for r in rs if r['choice']['KD']!='A']
    old={r['index']:r for r in admitted}
    assert len(old)==len(xs)==len(metrics)==len(admitted)==186 and set(metrics)==set(old)
    rows=original_rows(groups,metrics)
    core=macro(rows)
    primary=[x for x in xs if old[x['index']]['group']=='T2G']
    other=[x for x in xs if old[x['index']]['group']!='T2G']
    main=summarize(primary,old)
    assert main['n']==75 and main['images']==64
    sides=defaultdict(list)
    for x in primary:
        sides[x['actions']['P']+'_'+x['actions']['K']].append(x)
    assert {k:len(v) for k,v in sides.items()}=={'B_B':61,'P_K':7,'P_B':7}
    diff=main['differences']['J']['P_K']
    passes = dict(repaired=core['P']['saved']==52,retained=core['P']['loss']==core['P']['unknown']==0,
                  native=core['P']['native']==core['A']['native']==150,
                  local=core['P']['t2l']==core['A']['t2l'] and not safety['all']['over'],
                  drift=diff['ci'][1]<0)
    gs=groups['T2G']
    def delta(r):
        x=metrics.get(r['index'])
        return 0. if x is None else j(x,'P')-j(x,'K')
    aux={k:summarize([x for x in other if old[x['index']]['group']==k],old)
         for k in sorted({old[x['index']]['group'] for x in other})}
    fine=[dict(query=old[x['index']]['query'],image=old[x['index']]['image'],
               role=x['actions']['P']+'_'+x['actions']['K'],
               J={k:j(x,k) for k in 'BKP'},n=x['n'],delta=base_change(x,'P')-base_change(x,'K'))
          for x in primary if x['actions']['P']!='B']
    return dict(registration=REG,seed=SEED,bootstrap=BOOT,criteria=passes,passed=all(passes.values()),
                main=main,all571=paired([r['image'] for r in gs],[delta(r) for r in gs]),
                strata={k:summarize(v,old) for k,v in sides.items()},details=fine,core=core,
                auxiliary=summarize(other,old),auxiliary_panels=aux,safety=safety,
                slots=dict(Counter(str(x['slot']) for x in xs)),elapsed=receipt['elapsed'],
                bytes_before_export=receipt['bytes_before_export'])


def rebuild(folder):
    def load(tag):
        return json.loads((folder/('MDU_'+tag+'_EVENTS.json')).read_text())
    return evaluate(load('DISTRIBUTION'),group_records(*(load(t) for t in SOURCES)))


if __name__=='__main__':
    folder=Path(__file__).resolve().parents[2]/'reports/med_scope_subspace_v1_20261128'
    print(json.dumps(rebuild(folder),ensure_ascii=False,allow_nan=False,indent=2))
