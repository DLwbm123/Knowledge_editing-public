"""Source and response evidence for committing to a whole candidate or Base answer."""
from itertools import product
from math import ceil

import numpy as np
import torch

from .decision_cost import order_projection


def fit_response(positive, negative, ridge=.01):
    """Closest pair of regularized hulls. Solve all support faces, at most 945.

    Inputs are readouts (B A x) in the same 4096-dimensional output space.
    Neither the choice of basis in rank 4 nor the common response scale matters.
    """
    pos, neg = np.asarray(positive,dtype=np.float64),np.asarray(negative,dtype=np.float64)
    m,n = len(pos),len(neg)
    if not (1<=m<=6 and 1<=n<=4 and ridge>0 and pos.ndim==neg.ndim==2):
        raise ValueError('Unexpected training support')
    scale = np.linalg.norm(pos,axis=1).mean()
    if not np.isfinite(scale) or scale<=0:
        raise ValueError('No positive support')
    x = np.vstack([pos,neg])/scale
    signed = x.copy()
    signed[m:]*=-1.
    matrix = signed@signed.T+ridge*np.eye(m+n)
    constraint = np.zeros((2,m+n))
    constraint[0,:m] = constraint[1,m:] = 1.
    # A strictly convex dual has one optimum. On each face solve the
    # two equality constraints, then verify dual feasibility off the face.
    def supports(count,offset):
        for mask in range(2**count-1,0,-1):
            yield [i+offset for i in range(count) if (mask>>i)&1]
    for p,h in product(supports(m,0),supports(n,m)):
        active = p+h
        c = constraint[:,active]
        a = np.linalg.solve(matrix[np.ix_(active,active)],c.T)
        lag = np.linalg.solve(c@a,np.ones(2))
        weights = np.zeros(m+n)
        weights[active] = a@lag
        residual = matrix@weights - constraint.T@lag
        if weights.min()>=-1e-10 and residual.min()>=-1e-10:
            if abs(constraint@weights-1.).max()>1e-9 or abs(weights*residual).max()>1e-9:
                raise ArithmeticError('KKT check failed')
            low = weights[m:]@x[m:]
            direction = weights[:m]@x[:m]-low
            length = float(direction@direction)
            if not np.isfinite(length) or length<1e-12:
                raise ValueError('Indistinguishable response centers')
            normpos,normneg = np.split(np.linalg.norm(x,axis=1),[m])
            centroid = x[:m].mean(0)-x[m:].mean(0)
            midpoint = (x[:m].mean(0)+x[m:].mean(0))*.5
            return dict(scale=float(scale),low=low,axis=direction/length,
                        centroid=centroid,midpoint=midpoint,
                        positive_norm=float(normpos.mean()),negative_norm=float(normneg.mean()),
                        support=(len(p),len(h)),gap=float(np.sqrt(length)),weights=weights)
    raise ArithmeticError('No active face satisfied KKT')


def evidence(model, response):
    x = np.asarray(response,dtype=np.float64)/model['scale']
    s = float((x-model['low'])@model['axis'])
    upper,lower = model['positive_norm'],model['negative_norm']
    n = (np.linalg.norm(x)-lower)/(upper-lower) if abs(upper-lower)>1e-12 else .5
    c = float((x-model['midpoint'])@model['centroid'])
    if not np.isfinite([s,n,c]).all():
        raise ValueError('Non-finite response')
    return float(np.clip(s,0.,1.)),float(np.clip(n,0.,1.)),c


def fingerprint(image):
    """In-memory normalized difference of Gaussians and a coarse thumbnail."""
    import cv2
    pixels = np.asarray(image.convert('L'),dtype=np.float32)
    grey = cv2.resize(pixels,(144,144),interpolation=cv2.INTER_AREA)
    band = cv2.GaussianBlur(grey,(0,0),1.2)-cv2.GaussianBlur(grey,(0,0),4.8)
    small = cv2.resize(grey,(20,20),interpolation=cv2.INTER_AREA).ravel().astype('float64')
    small -= small.mean()
    return band,small/max(1e-10,np.linalg.norm(small))


def registered_similarity(ref, query):
    """Maximize normalized template correlation over nuisance scales and translations."""
    import cv2
    if query.shape!=ref.shape or ref.shape!=(144,144):
        raise ValueError('Mismatched support')
    q = np.ascontiguousarray(query[30:-30,30:-30])
    if q.std()<1e-6 or ref.std()<1e-6:
        return -1.,-1.
    best,identity = -1.,-1.
    for i in range(-10,11):
        width = round(144*1.5**(i/10))
        f = ref if i==0 else cv2.resize(ref,(width,width),interpolation=cv2.INTER_LINEAR)
        sims = cv2.matchTemplate(f,q,cv2.TM_CCOEFF_NORMED)
        best = max(best,float(sims.max()))
        if i==0:
            identity = float(sims[30,30])
    if not -1.00001<=identity<=best<=1.00001:
        raise ArithmeticError('Invalid correlation')
    return best,identity


def calibrate_background(features,datasets):
    """Per reference use its nearest other same-dataset background thumbnail."""
    n = len(features)
    if n!=len(datasets):
        raise ValueError('Unpaired features')
    thin = np.stack([v[1] for v in features])
    similar = thin@thin.T
    labels = np.asarray(datasets)
    similar[labels[:,None]!=labels[None,:]]=-np.inf
    np.fill_diagonal(similar,-np.inf)
    if not np.isfinite(similar.max(1)).all():
        raise ValueError('No same-dataset distractor')
    pairs = np.argmax(similar,axis=1)
    values = np.array([registered_similarity(features[i][0],features[j][0]) for i,j in enumerate(pairs)])
    rank = ceil(.99*(n+1))
    if rank>n:
        raise ValueError('Insufficient calibration support')
    cuts = np.sort(values,axis=0)[rank-1]
    return dict(n=n,rank=rank,cut=cuts.tolist(),exceed=(values>cuts).sum(0).tolist())


def disagreement(base,end):
    """Cost of reversing either decision under its own predictive distribution."""
    heads = torch.stack([base,end]).double()
    winners = heads.argmax(1)
    if winners[0]==winners[1]:
        raise ValueError('No decision disagreement')
    cost = order_projection(heads.log_softmax(1),winners.flip(0),heads.new_zeros(2)).cost
    if cost.min() < -1e-9:
        raise ArithmeticError('Negative information cost')
    return tuple(float(v) for v in cost.clamp_min(0))


def decide(score, norm, centroid, aligned, identity, sufficient, costs):
    """Pure branch selection. Receives no event, target, role, id, or answer text."""
    if not 0.<=score<=1. or not 0.<=norm<=1.:
        raise ValueError('Invalid evidence')
    if costs is None:
        return {k:False for k in METHODS}
    cb,ce=costs
    supported = aligned and sufficient
    favor = score*ce > (1-score)*cb
    return dict(full=bool(supported and favor),binary=bool(supported and score>.5),
                amplitude=bool(supported and norm>.5),centroid=bool(supported and centroid>0),
                image=bool(supported),text=bool(favor),unaligned=bool(identity and sufficient and favor),
                no_vc=bool(aligned and favor))


METHODS=('full','binary','amplitude','centroid','image','text','unaligned','no_vc')
