"""Strict answer tasks, source-clustered comparisons and counterfactual pairs."""
from collections import Counter,defaultdict

import numpy as np

from .matched_response_score import NEW
from .matched_response_summary import ratio

SEED=20261218
BOOT=10000
ARMS='AMSCF'


def clusters(rows):
    index={im:i for i,im in enumerate(sorted({r['image'] for r in rows}))}
    n=len(index)
    assert n==129
    draw=np.random.default_rng(SEED).integers(0,n,size=(BOOT,n))
    weights=np.zeros((BOOT,n),dtype=np.int64)
    np.add.at(weights,(np.arange(BOOT)[:,None],draw),1)
    return index,weights


def comparison(values,boot):
    valid=boot[np.isfinite(boot).all(1)]
    assert len(valid)
    def ci(x):
        return list(map(float,np.quantile(x,[.025,.975])))
    return dict(replicates=len(valid),pct={a:float(v) for a,v in zip(ARMS,values)},
                ci={a:ci(v) for a,v in zip(ARMS,valid.T)},
                F_minus={a:dict(pp=float(values[-1]-v),ci=ci(valid[:,-1]-b))
                         for a,v,b in zip(ARMS[:-1],values[:-1],valid.T[:-1])})


def question_pairs(rows):
    indexed=defaultdict(list)
    for r in rows:
        indexed[r['pair']].append(r)
    joint=[]
    for z in indexed.values():
        assert len(z)==2 and {r['positive'] for r in z}=={True,False}
        assert len({(r['edit'],r['image']) for r in z})==1
        joint.append(dict(image=z[0]['image'],edit=z[0]['edit'],
            admit=any(r['admit'] for r in z),op=any(r['op'] for r in z),
            arms={a:dict(ok=all(r['arms'][a]['ok'] for r in z),
                         same=(z[0]['pair_text'][a]==z[1]['pair_text'][a]) if a!='M' else True)
                  for a in ARMS}))
    return joint


def estimate(rows,ix,weights):
    v=np.zeros((len(ix),len(ARMS)+1),dtype=np.int64)
    for r in rows:
        v[ix[r['image']]]+=[1]+[int(r['arms'][a]['ok']) for a in ARMS]
    return ratio(v,weights)


def count(rows):
    def pairs(a,b):
        values=Counter((r['arms'][a]['ok'],r['arms'][b]['ok']) for r in rows)
        return dict(gain=values[True,False],loss=values[False,True])
    return dict(n=len(rows),accepted=sum(r['admit'] for r in rows),operator=sum(r['op'] for r in rows),
                correct={a:sum(r['arms'][a]['ok'] for r in rows) for a in ARMS},
                F_minus={a:pairs('F',a) for a in ARMS[:-1]})


def statistics(groups):
    raw={k:groups[k] for k in NEW}
    all_inputs=sum(raw.values(),[])
    ix,w=clusters(all_inputs)
    cond=raw['cond']
    joint=question_pairs(cond)
    assert len(all_inputs)==958 and len(cond)==88 and len(joint)==44
    raw['cond']=joint
    extras=dict(all_inputs=all_inputs,units=sum(raw.values(),[]),condition_true=[r for r in cond if r['positive']],
                condition_false=[r for r in cond if not r['positive']],
                former45=[r for r in raw['format_t2g'] if r['original_open']])
    tables={}
    estimates={}
    for k,q in {**raw,**extras}.items():
        v,b=estimates[k]=estimate(q,ix,w)
        exposed=[r for r in q if r['admit']]
        tables[k]=dict(all=count(q),admitted=count(exposed) if exposed else None,
                       paired=comparison(v,b))
    def avg(cols):
        return comparison(*(np.mean([estimates[c][i] for c in cols],axis=0) for i in (0,1)))
    diagnostics={}
    for tag,keys in [('format_native',['content','prefix']),('format_t2g',['content','prefix']),
                     ('count',['digit']),('pair',['first','second','structure']),('cond',['same'])]:
        diagnostics[tag]={k:{a:sum(r['arms'][a][k] for r in raw[tag]) for a in ARMS} for k in keys}
    return dict(tables=tables,diagnostic=diagnostics,composition=avg(('count','pair','cond')),
                all_five=avg(NEW),images=len(ix),seed=SEED,replicates=BOOT)
