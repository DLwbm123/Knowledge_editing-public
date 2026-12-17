"""Pure, pre-registered two-factor decisions and separate training thresholds."""
from .opening_guard_core import REG as PREVIOUS, LIMIT, calibrate as calibrate_one

REG='a7416c62722b553bb72f3299e5c73f0b5854fba1'
WRAP='I am uncertain about the following. Based on this image, what is the answer?\n'
OLD=3005
SIZES=dict(train=150,policy=3278,decode=3278)
MAIN=('KK','KP','PK','PP')
DIAGNOSTIC=('KB','PB','KK0','KP0','PK0','PP0')
ARMS=MAIN+DIAGNOSTIC


def calibrate(records):
    def view(row,key):
        return dict(image=row['image'], **{
            field:[dict(mismatch=r['mismatch'],cost=r[key]) for r in row[field]]
            for field in ('pos','neg')})
    return {s:calibrate_one([view(r,s) for r in records]) for s in 'KP'}


def wins(d):
    return d['peer'] is None or d['own']>d['peer']


def admitted(d,x,theta):
    if not (d['hard'] and d['suffix'] and wins(d)):
        return False
    if not (d['N'] or d['Q'] or d['C']):
        return False
    return theta[x] is not None and d['cost'][x]<theta[x]


def choose(d,arm,theta):
    """One arm can be evaluated without ever accessing the alternate cost."""
    x,y=arm[:2]
    assert arm in ARMS
    if not admitted(d,x,theta):
        return 'A'
    if y!='B' and d['cost'][y]<=LIMIT:
        return y
    if not arm.endswith('0') and (d['Q'] or d['C']):
        return 'B'
    return 'A'


def actions(d,theta):
    return {arm:choose(d,arm,theta) for arm in ARMS}
