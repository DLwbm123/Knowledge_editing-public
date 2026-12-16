"""Joint image-cluster bootstrap for two edit-weighted CORE endpoints."""
from collections import defaultdict
import numpy as np

SEED=20261216
BOOT=10000


def harmonic(g,l):
    total=g+l
    return np.divide(2*g*l,total,out=np.zeros_like(np.asarray(total,dtype=float)),where=total!=0)


def value(r,tag):
    return r[tag] if tag in ('med','be') else r['arms'][tag]['core']


def weighted(rows,tag,lookup,weights):
    by=defaultdict(list)
    for r in rows:
        by[(r['edit'],lookup[r['image']])].append(value(r,tag))
    assert len(by)==len({e for e,_ in by})
    mass=np.zeros(len(lookup),dtype=np.int64)
    correct=np.zeros((2,len(lookup)),dtype=np.float64)
    for (_,j),items in by.items():
        mass[j]+=1
        correct[0,j]+=items.count(True)/len(items)
        correct[1,j]+=1-items.count(False)/len(items)
    denominator=weights@mass
    assert (denominator>0).all()
    macro=100*correct.sum(axis=1)/mass.sum()
    samples=100*np.einsum('ij,kj->ki',weights,correct)/denominator[None,:]
    return macro,samples


def overall(g,l,arms=('A','B','P','med','be'),primary='P'):
    lookup={k:i for i,k in enumerate(sorted({r['image'] for r in g+l}))}
    n=len(lookup)
    assert n==129
    draw=np.random.default_rng(SEED).integers(0,n,size=(BOOT,n))
    w=np.zeros((BOOT,n),dtype=np.int64)
    np.add.at(w,(np.arange(BOOT)[:,None],draw),1)
    observed,replicates={},{}
    for arm in arms:
        mg,sg=weighted(g,arm,lookup,w)
        ml,sl=weighted(l,arm,lookup,w)
        observed[arm]=dict(G=mg,L=ml,H=harmonic(mg,ml),arithmetic=(mg+ml)/2)
        replicates[arm]=dict(G=sg,L=sl,H=harmonic(sg,sl),arithmetic=(sg+sl)/2)
    for k,g0,l0 in [('A',.8561111111111112,.967741935483871),('med',.7811111111111111,.9838709677419355),
                    ('be',.9483333333333334,.6344086021505376)]:
        assert abs(observed[k]['G'][0]/100-g0)<1.e-10 and abs(observed[k]['L'][0]/100-l0)<1.e-10
    def ci(x):
        return [float(np.quantile(x[0],.025)),float(np.quantile(x[1],.975))]
    results={}
    for k,row in observed.items():
        results[k]={name:dict(pct=arr.tolist(),ci=ci(replicates[k][name])) for name,arr in row.items()}
    differences={}
    for k in arms:
        if k==primary:
            continue
        gap={}
        for name in observed[k]:
            diff=observed[primary][name]-observed[k][name][::-1]
            delta=replicates[primary][name]-replicates[k][name][::-1]
            gap[name]=dict(pp=diff.tolist(),ci=ci(delta))
        differences[k]=gap
    return dict(primary=primary,arms=results,paired=differences,groups=n,replicates=BOOT,seed=SEED)
