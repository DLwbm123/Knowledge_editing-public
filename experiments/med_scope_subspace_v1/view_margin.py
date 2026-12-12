"""Maximum-margin scope rules. All arrays in the fit are float64."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import math
import re
import unicodedata

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .decision_action import fit_response

RIDGE = .001
TRACE = 32.
TOL = 1e-6
GATES = ('mean','margin','consistent','words')


def unit(x):
    x = np.asarray(x,dtype=np.float64)
    norm = np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.all(np.isfinite(norm)) or np.any(norm<=1e-12):
        raise ValueError('Invalid prompt feature')
    return x/norm


def words(text):
    pattern = r'[\u3400-\u9fff]|[a-z0-9]+'
    return Counter(re.findall(pattern,unicodedata.normalize('NFKC',text).casefold()))


def cosine(x,y):
    norm = lambda z: math.sqrt(sum(v*v for v in z.values()))
    return sum(v*y[k] for k,v in x.items())/max(1.,norm(x)*norm(y))


class Metric:
    """Compute X H^{-1} without building a dense hidden-width square matrix."""
    def __init__(self,other_images):
        if len(other_images)!=9:
            raise ValueError('Expected nine disjoint training images')
        blocks = []
        for z in other_images:
            z = unit(z)
            z = (z-z.mean(axis=1,keepdims=True)).reshape(-1,z.shape[-1])
            scale = np.linalg.norm(z)
            if not scale>1e-12:
                raise ValueError('No within-question variation')
            blocks.append(z*(math.sqrt(TRACE/9.)/scale))
        self.u = np.vstack(blocks)
        self.chol = cho_factor(np.eye(len(self.u))+self.u@self.u.T)
        assert abs((self.u**2).sum()-TRACE)<1e-8

    def inverse(self,x):
        return x-cho_solve(self.chol,self.u@x.T).T@self.u

    def apply(self,w):
        return w+(w@self.u.T)@self.u


def dual(q,y):
    """Active set for the strictly convex dual, with one balance equality."""
    n = len(y)
    if set(y)!={-1.,1.}:
        raise ValueError('Two classes required')
    weights = np.array([1./sum(y==v) for v in y])
    free = np.ones(n,bool)
    for it in range(20*n+1):
        side = y[free]
        assert np.any(side>0) and np.any(side<0)
        h = q[np.ix_(free,free)]
        system = np.block([[h,side[:,None]],[side[None,:],np.zeros((1,1))]])
        proposal = np.linalg.solve(system,np.r_[np.ones(len(h)),0.])
        next_alpha = np.zeros(n)
        next_alpha[free] = proposal[:-1]
        neg = np.flatnonzero(next_alpha < -1e-11)
        if len(neg):
            fraction = weights[neg]/(weights[neg]-next_alpha[neg])
            idx = int(fraction.argmin())
            weights += fraction[idx]*(next_alpha-weights)
            free[neg[idx]] = False
            weights[~free] = 0.
            continue
        weights = np.maximum(next_alpha,0.)
        bias = float(proposal[-1])
        slackness = q@weights+y*bias-1.
        ignored = np.flatnonzero(~free)
        if not len(ignored) or np.min(slackness[ignored])>=-1e-10:
            return weights,bias,it+1
        free[ignored[slackness[ignored].argmin()]] = True
    raise ArithmeticError('No KKT certificate')


@dataclass
class Rule:
    direction: np.ndarray
    intercept: float
    audit: dict

    def value(self,x):
        score = float(x@self.direction+self.intercept)
        if not math.isfinite(score):
            raise ArithmeticError('Non-finite score')
        return score

    def receipt(self):
        return dict(direction=sha256(self.direction.tobytes()).hexdigest(),
                    intercept=self.intercept,check=self.audit)


def margin(x,metric=None):
    """The first question is positive. Negative questions share half the loss."""
    n,v,d = x.shape
    z = x.reshape(-1,d)
    y = np.repeat(np.where(np.arange(n)==0,1.,-1.),v)
    signed = z*y[:,None]
    inv = signed if metric is None else metric.inverse(signed)
    reg = RIDGE*np.where(y>0,v,(n-1)*v)
    gram = signed@inv.T
    q = (gram+gram.T)*.5+np.diag(reg)
    alpha,bias,it = dual(q,y)
    w = alpha@inv
    hw = w if metric is None else metric.apply(w)
    margins = signed@w+bias*y
    xi = np.maximum(0.,1.-margins)
    primal = .5*(w@hw+xi@(xi/reg))
    lower = alpha.sum()-.5*alpha@q@alpha
    gap = abs(primal-lower)/max(1.,abs(primal),abs(lower))
    feasibility = max(abs(y@alpha),-alpha.min(),(1.-margins-xi).max(),0.)
    stationarity = max(np.abs(hw-alpha@signed).max(),np.abs(xi-reg*alpha).max(),
                       np.abs(alpha*(margins+xi-1.)).max())
    cert = np.array([gap,feasibility,stationarity])
    if not np.isfinite(cert).all() or cert.max()>TOL or np.linalg.norm(w)<1e-12:
        raise ArithmeticError('Dual verification failed')
    audit = dict(gap=float(gap),feasible=float(feasibility),stationarity=float(stationarity),
                 iterations=it,active=int(sum(alpha>1e-9)),objective=float(primal),
                 min_margin=float(margins.min()),slack=int(sum(xi>1e-9)))
    return Rule(w,bias,audit)


def fit(support,texts,metric):
    x = unit(support)
    assert 2<=len(x)<=5 and x.shape[1]==6
    assert len(texts)==len(x) and all(len(group)==6 for group in texts)
    means = x.mean(axis=1)
    model = fit_response(means[:1],means[1:],ridge=.01)
    w = model['axis']/model['scale']
    bias = -float(model['low']@model['axis'])-.5
    rules = dict(mean=Rule(w,bias,{}),margin=margin(x),consistent=margin(x,metric))
    tokens = [[words(text) for text in group] for group in texts]
    return rules,tokens


def score(model,x,text):
    rules,tokens = model
    u = unit(x)
    bag = words(text)
    scores = {name:rule.value(u) for name,rule in rules.items()}
    scores['words'] = (max(cosine(bag,r) for r in tokens[0])
                       -max(cosine(bag,r) for group in tokens[1:] for r in group))
    return scores
