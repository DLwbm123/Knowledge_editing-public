"""Affine scope certificates from paired changes in form, with no writer update."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import math
import re
import unicodedata

import numpy as np

from .decision_action import fit_response

FEATURES = ('response','inside','full','outside','style','joint')
METHODS = FEATURES + ('words',)
ANCHOR = 'joint'


def words(text):
    return Counter(re.findall(r'\w+',unicodedata.normalize('NFKC',text).casefold()))


def lexical(query,support):
    w = words(query)
    def norm(x):
        return math.sqrt(sum(t*t for t in x.values()))
    def cosine(y):
        return sum(v*y[k] for k,v in w.items())/max(1.,norm(w)*norm(y))
    # Positive ties with a negative reject. This control knows the quoting slot.
    pos = max(cosine(x) for x in support[:4])
    neg = max(cosine(x) for x in support[4:])
    return .5 + .5*(pos-neg)


def unit(x):
    n = np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or np.any(n==0):
        raise ValueError('Invalid prompt state')
    return x/n


def basis(rows):
    """Row basis from economy SVD. No hidden-dimension square operator is built."""
    _,s,v = np.linalg.svd(rows,full_matrices=False)
    return v[s>1e-10*s[0]]


@dataclass
class Affine:
    direction: np.ndarray
    bias: float
    removed: int
    projection_error: float
    folding_error: float
    rejected: bool

    def score(self,x):
        y = float(x@self.direction + self.bias)
        assert math.isfinite(y)
        return y

    def receipt(self):
        return dict(vector=sha256(self.direction.tobytes()).hexdigest(),bias=self.bias,
                    removed=self.removed,projection_error=self.projection_error,
                    folding_error=self.folding_error,rejected=self.rejected)


def affine(x,q=None,*,keep=False):
    """x indexes support questions, training frames and feature coordinates."""
    m = x.mean(axis=1)
    def project(array):
        if q is None:
            return array
        projected = (array@q.T)@q
        return projected if keep else array-projected
    h = project(m)
    removed = (0 if q is None else h.shape[1]-len(q) if keep else len(q))
    def reject():
        return Affine(np.zeros(h.shape[1]),0.,removed,0.,0.,True)
    if np.linalg.norm(h[:4],axis=1).mean()<=1e-12:
        return reject()
    try:
        endpoints = fit_response(h[:4],h[4:],ridge=.01)
    except ValueError as exc:
        if 'Indistinguishable response centers' not in str(exc):
            raise
        return reject()
    w = project(endpoints['axis'])/endpoints['scale']
    intercept = -float(endpoints['low']@endpoints['axis'])
    direction = unit(w)
    error = float(np.linalg.norm(direction-project(direction)))
    z = x.reshape(-1,x.shape[-1])
    direct = (project(z)/endpoints['scale']-endpoints['low'])@endpoints['axis']
    compressed = z@w + intercept
    folding = float(np.max(np.abs(direct-compressed)))
    assert max(error,folding)<=1e-7
    return Affine(w,intercept,removed,error,folding,False)


def fit(x,y,a):
    """No held features, prompts or labels accepted. First 4 questions are in scope."""
    assert x.ndim==y.ndim==3 and x.shape[:2]==y.shape[:2]
    assert x.shape[0] in (5,7) and x.shape[1]==4
    assert a.shape==(4,x.shape[2]) and all(t.dtype==np.float64 for t in (x,y,a))
    x = unit(x)
    nuisance = (x-x.mean(axis=1,keepdims=True)).reshape(-1,x.shape[-1])
    read = basis(a)
    assert read.shape[0]==4
    combined = basis(np.vstack((a,nuisance)))
    models = dict(response=affine(y),inside=affine(x,read,keep=True),full=affine(x),
                  outside=affine(x,read),style=affine(x,basis(nuisance)),joint=affine(x,combined))
    w = models[ANCHOR].direction
    if not models[ANCHOR].rejected:
        axis = unit(w)
        # Test the constraints against the original rows in addition to the SVD basis.
        err = max(float(np.linalg.norm(read@axis)),float(np.max(np.abs(nuisance@axis))))
        assert err<=1e-7
        models[ANCHOR].projection_error = max(err,models[ANCHOR].projection_error)
    return models


def predict(models,x,y,query,support):
    z = unit(x)
    scores = {a:f.score(y if a=='response' else z) for a,f in models.items()}
    scores['words'] = lexical(query,support)
    return scores


def folds(n):
    assert n in (7,9)
    for i in range(1,5):
        for j in range(5,n):
            support = tuple(t for t in range(n) if t!=i and t!=j)
            assert len(support)==n-2 and support[0]==0 and support[3]<5<=support[4]
            yield i,j,support
