"""Small FP64 solve for a direction that closes answer-prefix margin deficits."""
import numpy as np
from .analytic_qcqp import scalar_alpha


def corrections(Q, d, alpha, G, m):
    """B, N, C and R share the same displacement in the protected row space."""
    assert 0 <= alpha <= 1
    assert d.ndim == m.ndim == 1 and G.shape == (len(m), len(d))
    assert Q.ndim == 2 and Q.shape[0] == d.size
    b = alpha*d
    v = (1-alpha)*(d-Q@(Q.T@d))
    radius = np.linalg.norm(v)
    H = G-(G@Q)@Q.T
    f = np.clip(1.-m-G@b, 0., 2.)
    K = H@H.T
    ridge = max(1.e-12, .01*float(np.trace(K))/len(m))
    def solve(mu):
        return H.T@np.linalg.solve(K + (ridge+mu)*np.eye(len(m)), f)
    mu = 0.
    u = np.zeros_like(d)
    if radius > 0:
        u = solve(0.)
        if np.linalg.norm(u) > radius:
            lo, hi = 0., max(ridge, np.linalg.norm(H.T@f)/radius)
            # hi follows from the inverse spectral norm bound.
            for _ in range(64):
                mid = (lo+hi)/2.
                if np.linalg.norm(solve(mid)) > radius:
                    lo = mid
                else:
                    hi = mid
            mu = float(hi)
            u = solve(mu)
    length = float(np.linalg.norm(u))
    c = v*(length/radius) if radius else np.zeros_like(d)
    extra = dict(B=np.zeros_like(d), N=v, C=c, R=u)
    steps = {k:b+e for k,e in extra.items()}
    error = {k:float(np.linalg.norm(G@e-f)) for k,e in extra.items()}
    cosine = float(u@v/(length*radius)) if length and radius else None
    assert length <= radius+1.e-12 and abs(np.linalg.norm(c)-length)<1.e-12
    assert np.linalg.norm(Q.T@u) < 1.e-9 and np.linalg.norm(Q.T@v)<1.e-9
    assert error['R'] <= min(error['C'], error['B']) + 1.e-8
    return steps, dict(alpha=float(alpha), radius=float(radius), length=length, cosine=cosine,
                       error=error, ridge=ridge, mu=mu, rank=Q.shape[1])


def directions(geom, d, room, G, m):
    assert np.isfinite(room).all() and np.min(room)>=-1.e-9
    alpha = scalar_alpha(geom.g@d, .5*np.sum((geom.J@d)**2,axis=1), .9*room.clip(0.))
    steps, info = corrections(geom.constraint_basis, d, alpha, G, m)
    increments = np.array([geom.costs(np.zeros_like(d),step) for step in steps.values()])
    gap = float(np.abs(increments-increments[0]).max())
    assert np.all(increments <= .9*room.clip(0.) + 1.e-9)
    assert gap <= 1.e-10
    return steps, dict(info,gap=gap,norm=float(np.linalg.norm(d)))


def algebra_check():
    """Independent dense constrained-ridge reference on the orthogonal complement."""
    rng = np.random.default_rng(20261213)
    worst, active, interior = 0., 0, 0
    for j in range(36):
        basis = np.linalg.qr(rng.normal(size=(27,27)))[0]
        Q, Z = basis[:,:9],basis[:,9:]
        d = rng.normal(size=27)*(.01 if j%2 else .3)
        G = rng.normal(size=(6,27))
        if j%3==0:
            G[1] = G[0]
        m = rng.normal(size=6)
        alpha = (0., .2, .91, 1.)[j%4]
        steps, info = corrections(Q,d,alpha,G,m)
        b = steps['B']
        if alpha == 1.:
            assert all(np.array_equal(step,d) for step in steps.values())
            continue
        f = np.clip(1.-m-G@b,0.,2.)
        A = G@Z
        expected = Z@np.linalg.solve(A.T@A+(info['ridge']+info['mu'])*np.eye(Z.shape[1]),A.T@f)
        worst = max(worst,float(np.linalg.norm(steps['R']-b-expected)))
        assert np.allclose(Q.T@steps['R'],Q.T@b,atol=1.e-10)
        if info['mu']>0:
            active += 1
            assert abs(info['length']-info['radius'])<1.e-10
        else:
            interior += 1
    assert active and interior and worst<1.e-10
    return dict(worst=worst,active=active,interior=interior,tests=36)
