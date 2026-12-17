"""Pure branch selection. No labels, example identifiers, generated answers or panel tags."""
from .opening_guard_core import MOVES,LIMIT

ARMS=('A','M','F','D','H','P','K','PH','KH','LH','VH','RH','TH','PU','KU','PM','KM')


def acceptable(d):
    g=d['gate']
    return (d['hard'] and (g['Q'] or g['N'] or g['M']))


def want_length(d):
    if not acceptable(d) or not d['suffix']:
        return False
    cost=d['score']['delta']
    return any(LIMIT<cost[k]<=LIMIT*1024 for k in ('P','K'))


def choose(d,theta):
    g=d['gate']
    hard=d['hard']
    z=d['score']
    assert hard==(z is not None)
    if hard:
        assert d['visual'] and d['ratio']>1 and not d['same'] and d['target']
    old=g['M'] and hard
    joint=old and g['Q']
    rescue=old and not joint and theta is not None and z['delta']['P']<theta
    high=joint or rescue
    def back(x):
        return 'M' if x else 'A'
    out=dict(A='A',M=back(g['M']),F=back(old),D=back(joint),H=back(high))
    n=d.get('base_length')
    assert want_length(d)==(n is not None)
    if n is not None:
        assert 1<=n<=1024
    def take(k,check=True,fallback=True,mean=False):
        if acceptable(d) and (d['suffix'] or not check):
            cost=z['delta'][k]
            length=(n or 1) if mean else 1
            if cost is not None and cost/length<=LIMIT:
                return k
        return back(fallback and high)
    for k in MOVES:
        out[k+'H']=take(k)
    for k in ('P','K'):
        out[k]=take(k,fallback=False)
        out[k+'U']=take(k,check=False)
        out[k+'M']=take(k,mean=True)
    assert set(out)==set(ARMS)
    return out
