"""Closest additional displacement in the cone of projected likelihood gradients."""
from itertools import combinations
import numpy as np


def generators(Q, gradients):
    """Rows are positive log-likelihood derivatives in normalized TT coordinates."""
    assert len(gradients)==6 and gradients.shape[1]==Q.shape[0]
    raw = gradients-(gradients@Q)@Q.T
    norms = np.linalg.norm(raw,axis=1)
    active = norms>1.e-14
    A = raw[active]/norms[active,None]
    assert np.isfinite(A).all() and np.linalg.norm(A@Q)<1.e-8
    return A,norms.tolist()


def project(v, A):
    """NNLS by active-face enumeration after a thin QR. Empty face is feasible."""
    assert A.ndim==2 and len(A)<=6 and A.shape[1]==len(v)
    assert np.isfinite(v).all() and np.isfinite(A).all()
    radius = np.linalg.norm(v)
    u = np.zeros_like(v)
    if radius>0. and len(A):
        Q,R = np.linalg.qr(A.T,mode='reduced')
        y = Q.T@(v/radius)
        best = y@y
        for k in range(1,len(A)+1):
            for face in combinations(range(len(A)),k):
                mat = R[:,face]
                w,_,rank,_ = np.linalg.lstsq(mat,y,rcond=None)
                if rank<k or np.min(w)<-1.e-12:
                    continue
                w = w.clip(0.)
                residual = y-mat@w
                cost = residual@residual
                if cost<best:
                    best = cost
                    u = radius*(w@A[list(face)])
    length = np.linalg.norm(u)
    diff = v-u
    polar = max(0.,float(np.max(A@diff,initial=0.)))
    orth = float(abs(u@diff))
    if radius:
        polar /= radius
        orth /= radius**2
    assert max(polar,orth)<=1.e-8 and length<=radius*(1.+1.e-8)
    frac = float(length/radius) if radius else 0.
    cosine = float(v@u/(radius*length)) if radius and length else None
    m = frac*v
    assert abs(np.linalg.norm(m)-length)<1.e-10
    return u,m,dict(length=float(length),radius=float(radius),ratio=frac,cosine=cosine,
                    polar=float(polar),orth=float(orth),angle_effect=float(np.linalg.norm(u-m)))


def displacements(geo,z,d,slack,A):
    b,n,alpha = geo.scalar_null(z,d,slack)
    # n-b is the part of the actual null proposal omitted by the scalar arm.
    v = n-b
    u,m,info = project(v,A)
    steps = dict(B=b,M=b+m,U=b+u)
    costs = np.asarray([geo.costs(z,s) for s in steps.values()])
    err = float(abs(costs-costs[0]).max())
    assert err<=1.e-10 and np.all(costs<=slack+1.e-9)
    return steps,dict(info,alpha=float(alpha),proxy_gap=err,rank=geo.constraint_basis.shape[1],
                      columns=len(A),proposal_norm=float(np.linalg.norm(d)))


def algebra_check():
    from scipy.optimize import nnls
    rng = np.random.default_rng(20261213)
    peak = angle = kkt = 0.
    for i in range(84):
        Q = np.linalg.qr(rng.normal(size=(53,13)))[0]
        G = rng.normal(size=(6,53))
        G[i%7:]=0.
        if i%5==0:
            G[1] = G[0]
        if i%9==0:
            G[2] = -G[0]
        A,_ = generators(Q,G)
        v = rng.normal(size=53)
        v -= Q@(Q.T@v)
        if i%11==0:
            v.fill(0.)
        u,m,r = project(v,A)
        w = nnls(A.T,v,maxiter=512)[0] if len(A) else np.zeros(0)
        peak = max(peak,float(np.linalg.norm(w@A-u)))
        angle = max(angle,float(np.linalg.norm(Q.T@u)),float(np.linalg.norm(Q.T@m)))
        kkt = max(kkt,r['polar'],r['orth'])
    assert max(peak,angle,kkt)<1.e-8
    return dict(tests=84,reference_error=peak,orth_error=angle,kkt=kkt)
