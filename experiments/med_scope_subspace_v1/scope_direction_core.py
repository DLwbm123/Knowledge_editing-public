"""Training-only folds, regularized discriminant, and independent scalar/analytic actions."""
from collections import Counter
import numpy as np

from .scope_factorial_core import wins, LIMIT

NEW = ('KA','PA','KD','PD')
ARMS = ('PP',)+NEW


def weights(images,positive):
    """Equal prior, equal source mass within each class, then equal views per source."""
    counts = Counter(zip(images,positive))
    nimg = Counter(c for i,c in counts)
    assert nimg[True] and nimg[False]
    return np.array([.5/(nimg[c]*counts[i,c]) for i,c in zip(images,positive)],dtype=np.float64)


def boundary(score,images,positive):
    """Accept above or at the cut. Evaluate whole tie blocks including both end policies."""
    y = np.asarray(positive,dtype=bool)
    w = weights(images,y)
    s = np.asarray(score,dtype=np.float64)
    assert len(y)==len(w)==len(s) and np.isfinite(s).all()
    levels,index = np.unique(s,return_inverse=True)
    contribution = np.bincount(index,weights=np.where(y,w,-w))
    balanced = .5 + np.r_[contribution[::-1].cumsum()[::-1],0.]
    pick = np.flatnonzero(balanced>=balanced.max()-1e-12)[-1]
    if pick==len(levels):
        mode,cut = 'none',None
        passed = np.zeros_like(y)
    elif pick==0:
        mode,cut = 'all',None
        passed = np.ones_like(y)
    else:
        mode = 'cut'
        a,b = levels[pick-1:pick+1]
        cut = float((a+b)/2)
        if cut<=a:
            cut = float(b)
        passed = s>=cut
    ba = float(w[passed==y].sum())
    assert abs(ba-balanced[pick])<1e-10
    return dict(mode=mode,cut=cut,balanced=ba,positive=int((passed&y).sum()),
                negative=int((passed&~y).sum()),positive_rate=float(2*w[passed&y].sum()),
                negative_rate=float(2*w[passed&~y].sum()))


def fit_one(x,images,positive):
    """Return (normalized normal, intercept) by Woodbury. Columns are vocabulary coordinates."""
    x = np.asarray(x,dtype=np.float64)
    y = np.asarray(positive,dtype=bool)
    weight = weights(images,y)
    assert len(x)==len(weight)
    mu = 2*(weight*y)@x
    nu = 2*(weight*~y)@x
    delta = mu-nu
    z = x-np.where(y[:,None],mu,nu)
    z *= np.sqrt(weight[:,None])
    ridge = float(np.einsum('ij,ij->',z,z)/len(z))
    if ridge<=0 or not np.any(delta):
        return None,dict(n=len(x),ridge=ridge,den=0.,reason='degenerate')
    gram = z@z.T
    gram.flat[::len(z)+1] += ridge
    w = (delta-z.T@np.linalg.solve(gram,z@delta))/ridge
    den = float(w@delta)
    assert np.isfinite(den)
    if den<=0:
        return None,dict(n=len(x),ridge=ridge,den=den,reason='degenerate')
    residual = float(np.linalg.norm(z.T@(z@w)+ridge*w-delta)/np.linalg.norm(delta))
    assert residual<1.e-6
    w /= den
    return (w,-float(w@((mu+nu)/2))),dict(n=len(x),ridge=ridge,den=den,residual=residual)


def crossfit(x,images,positive,fold):
    x = np.asarray(x,dtype=np.float64)
    im,y,f = np.asarray(images),np.asarray(positive,dtype=bool),np.asarray(fold)
    assert set(f)==set(range(5)) and len(x)==len(f)==len(y)==len(im)
    score = np.empty(len(f))
    info = []
    for j in range(5):
        train = f!=j
        assert not set(im[train]).intersection(im[~train])
        model,detail = fit_one(x[train],im[train],y[train])
        info.append(detail)
        if model is None:
            return None,None,info
        score[~train] = x[~train]@model[0]+model[1]
    model,detail = fit_one(x,im,y)
    info.append(detail)
    return model,score if model is not None else None,info


def observations(fit):
    for r in fit:
        for field in ('pos','neg'):
            for x in r[field]:
                if field=='pos' or x['mismatch']:
                    yield r['image'],field=='pos',r['fold'],x


def calibrate(fit):
    images,y,fold,values = zip(*observations(fit))
    assert len(values)==1245 and sum(y)==750 and len(set(images))==129
    result = {}
    for key in 'KP':
        scores = [x['score'][key] for x in values]
        cut = boundary([-x['D'][key] for x in values],images,y)
        direction = boundary(scores,images,y) if all(x is not None for x in scores) else dict(mode='none',cut=None)
        result[key] = dict(absolute=cut,direction=direction)
    return result


def test_score(spec,score):
    if spec['mode']=='none' or score is None:
        return False
    return spec['mode']=='all' or score>=spec['cut']


def eligible(d):
    return d['hard'] and d['suffix'] and wins(d)


def tier(d):
    if not eligible(d):
        return 'blocked'
    if d['N'] and d['Q']:
        return 'dual'
    if d['N'] or d['Q']:
        return 'one'
    return 'confidence' if d['C'] else 'none'


def decide(d,f,arm,bounds):
    """No alternative solution, historical response, or panel label enters this function."""
    assert arm in NEW
    level = tier(d)
    if level in ('blocked','none'):
        return 'A'
    key,kind = arm
    if level!='dual':
        if not test_score(bounds[key]['absolute'],-f['D'][key]):
            return 'A'
        if level=='confidence' and kind=='D' and not test_score(bounds[key]['direction'],f['score'][key]):
            return 'A'
    if d['cost'][key]<=LIMIT:
        return key
    return 'B' if d['Q'] or d['C'] else 'A'


def actions(d,f,bounds):
    return dict(PP=d['choice']['PP'],**{arm:decide(d,f,arm,bounds) for arm in NEW})
