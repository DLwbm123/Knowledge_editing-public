"""A directional upper correction for a local KL model and a block proposal."""
from math import sqrt
import numpy as np

from .analytic_qcqp import Geometry, scalar_alpha

TOL = 1e-9
METHODS = ('S','S+','V','V+')
FRACTIONS = (.9,.5,.25)
FINE = tuple(2.**-j for j in range(1,9))


def correct(geo, d, observed, gradients):
    """Calibrate positive residuals at d, without assuming a global upper bound.

    gradients only needs entries for underestimated queries. All quantities
    are in the same relative coordinates as the frozen initial metric.
    """
    z = np.zeros_like(d)
    err = observed-geo.costs(z,d)
    if not np.isfinite(err).all():
        raise ValueError('Nonfinite endpoint measurement')
    rows = np.zeros_like(geo.g)
    labels = np.zeros(geo.m,dtype=int)
    if np.any(d):
        hd = geo.ridge*d+geo.decay*geo.F.T@(geo.F@d)
        assert d@hd>0.
        for i in np.flatnonzero(err>TOL):
            b = gradients[i]-geo.g[i]-geo.J[i].T@(geo.J[i]@d)
            if not np.isfinite(b).all():
                raise ValueError('Nonfinite endpoint gradient')
            align = b@d
            if abs(align)>0. and abs(align)>=.1*np.linalg.norm(b)*np.linalg.norm(d):
                a = b/align
                labels[i] = 1
            else:
                a = hd/(d@hd)
                labels[i] = 2
            rows[i] = sqrt(2*err[i])*a
    elif np.max(np.abs(err))>TOL:
        raise ValueError('A zero proposal changed KL')
    model = geo if not labels.any() else Geometry(
        np.concatenate((geo.J,rows[:,None,:]),axis=1),geo.g,positive_count=5,
        decay=geo.decay,ridge=geo.ridge,metric_F=geo.F)
    np.testing.assert_array_equal(model.F,geo.F)
    expected = np.where(err>TOL,observed,geo.costs(z,d))
    match = model.costs(z,d)-expected
    np.testing.assert_allclose(match,0.,rtol=0,atol=1e-10)
    return model,labels.tolist(),float(np.max(np.abs(match)))


def scalar(geo,d,slack):
    alpha = scalar_alpha(geo.g@d,.5*((geo.J@d)**2).sum(axis=1),slack)
    return alpha*d,alpha


def dry_run(geo,d,slack,store):
    """Use the exact FP32 candidate that will be evaluated. No in-place updates."""
    z = np.zeros_like(d)
    step = geo.direct(z,d,slack)
    assert step.status in ('feasible_adam','qcqp_certified','fallback_scalar')
    u = step.u
    trial,actual = store(u)
    gap = float(np.max(geo.costs(z,actual)-slack))
    fallback = step.status=='fallback_scalar' or gap>TOL
    if fallback:
        u,alpha = scalar(geo,d,slack)
        trial,actual = store(u)
        gap = float(np.max(geo.costs(z,actual)-slack))
    else:
        alpha = None
    return trial,actual,dict(status=step.status,analog=step.info,fallback=bool(fallback),
                             scalar=alpha,rounding_gap=gap)


def cpu_checks():
    rng = np.random.default_rng(20261212)
    # Different residuals at different questions, collinear and transverse
    # endpoint-gradient corrections, including one exactly represented query.
    for m in (7,11):
        p = 36
        j = rng.normal(size=(m,3,p))*.04
        g = rng.normal(size=(m,p))*.015
        d = rng.normal(size=p)
        z = np.zeros(p)
        geo = Geometry(j,g)
        delta = np.ones(m)*.002
        delta[0:2] = [0.,-.004]
        grad = g+np.einsum('ijk,ij->ik',j,j@d)
        grad[2] += d
        grad[3] -= d
        grad[4] += np.roll(d,2)-(d@np.roll(d,2))/(d@d)*d
        observed = geo.costs(z,d)+delta
        model,c,err = correct(geo,d,observed,grad)
        assert c[:5]==[0,0,1,1,2] and err<1e-10
        np.testing.assert_allclose(model.costs(z,d),np.maximum(observed,geo.costs(z,d)),atol=1e-12)
        assert correct(geo,z,np.zeros(m),{})[0] is geo
        for _ in range(7):
            x = rng.normal(size=p)
            assert np.all(model.costs(z,x)>=geo.costs(z,x)-1e-12)
        slack = np.full(m,.002)
        _,u,info = dry_run(model,d,slack,lambda x:(None,x))
        assert info['status']=='qcqp_certified' and np.max(model.costs(z,u)-slack)<1e-9
        assert model.distance(d,u)<=model.distance(d,scalar(model,d,slack)[0])+1e-8
    print('PASS finite correction, frozen metric, PSD, feasibility and distance',flush=True)
