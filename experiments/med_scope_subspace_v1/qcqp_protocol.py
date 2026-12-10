"""Suggested protocol helpers. Names here are new; no imports from the private stack."""
from collections import Counter
import numpy as np

ARMS = ('A0', 'A1', 'B', 'C', 'N', 'D')

def chosen_views(arm, step):
    """Rows are [native, fit1, fit2, fit3, fit4, hard]; index by nominal step."""
    if arm not in ARMS or step not in range(1,161):
        raise ValueError('Bad arm or step')
    original = 1+(step-1)%4
    return (0,5 if arm!='A0' and step%5==0 else original)


def fp32_candidate(old,scales,u):
    """Torch dry-run of the original placement order: cast update, then add.

    old: list of original pre-Adam, on-device FP32 tensors, one per core.
    Returns uncommitted tensors and the measured normalized increment in FP64.
    Never call this on the untriggered path: leave the native Adam result intact.
    """
    import torch
    u=np.asarray(u,dtype=np.float64)
    if len(old)!=len(scales) or u.shape!=(sum(x.numel() for x in old),) or not np.isfinite(u).all():
        raise ValueError('Invalid step')
    pos=0; trial=[]; actual=[]
    with torch.no_grad():
        for x,scale in zip(old,scales,strict=True):
            if x.dtype!=torch.float32 or not np.isfinite(scale) or scale<=0:
                raise ValueError('Expected FP32 cores and positive fixed scales')
            delta=torch.from_numpy(u[pos:pos+x.numel()]*float(scale)).reshape(x.shape).to(x)
            new=x.detach()+delta
            if not torch.isfinite(new).all():
                raise ValueError('Nonfinite weights')
            trial.append(new)
            actual.append((new.double()-x.double()).reshape(-1).cpu().numpy()/scale)
            pos+=x.numel()
    return trial,np.concatenate(actual)


def paired(base, new):
    """Per-source dictionary of unique event id -> exact hit; no missing-as-zero."""
    if set(base)!=set(new):
        raise ValueError('Mismatched denominator')
    if any(type(v) not in (bool,np.bool_) for v in [*base.values(),*new.values()]):
        raise ValueError('Missing or nonboolean exact hit')
    r=sum(bool(new[k]) and not base[k] for k in base)
    l=sum(bool(base[k]) and not new[k] for k in base)
    return dict(n=len(base),repairs=r,losses=l,net=r-l,eligible=bool(base))


def check():
    import torch
    for arm in ARMS:
        schedule=[chosen_views(arm,t)[1] for t in range(1,161)]
        assert Counter(schedule)==({i:40 for i in range(1,5)} if arm=='A0' else {i:32 for i in range(1,6)})
        for j in range(0,160,40):
            assert sorted(Counter(schedule[j:j+40]).values())==([10]*4 if arm=='A0' else [8]*5)
        if arm!='A0':
            assert sum(s!=chosen_views('A0',i)[1] for i,s in enumerate(schedule,1))==32
    weights=[torch.ones(2),torch.full((2,1),2.)]; scales=[1.,2.]
    _,du=fp32_candidate(weights,scales,np.array([1e-18,1.,1e-20,-1.]))
    np.testing.assert_array_equal(du,[0.,1.,0.,-1.])
    assert paired({'e1':False,'e2':True},{'e1':True,'e2':False})['losses']==1
    assert not paired({},{})['eligible']
    for bad in ({'e1':None},{'e2':True}):
        try: paired({'e1':True},bad)
        except ValueError: pass
        else: raise AssertionError('Invalid result accepted')
    print('PASS: 6 schedules, 40-step balance, FP32 dry-run, pairing, missing/empty data. torch',torch.__version__)

if __name__=='__main__':
    check()
