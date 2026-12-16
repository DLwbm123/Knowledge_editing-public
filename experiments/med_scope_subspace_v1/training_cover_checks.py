"""Finite deterministic checks for the paired fold solver. No model or data loading."""
from types import SimpleNamespace
import numpy as np
import torch

from .training_cover_data import GROUPS, GRID, fold
from .training_cover_solve import Visible, cap, TOL, scalars
from .write_repair import Metric


def check_masks():
    counts = {k:0 for k in ('cross', 'style', 'topic', 'both')}
    for sets in GROUPS.values():
        for h, hidden in enumerate(sets):
            m = fold(sets, h)
            assert not any(z in hidden or k == 3 for z,k in m['cross'])
            assert {z for z,_ in m['both']} == set(hidden)
            assert set(m['sparse']) <= set(m['cross'])
            assert len(m['sparse']) == 1
            for key in counts:
                counts[key] += len(m[key])
    assert counts == dict(cross=207, style=69, topic=90, both=30)


def check_projection():
    # x1+x2 is protected, x1 is needed by the task. The nearest point
    # preserves the task while the radial correction violates the margin.
    class Toy(Visible):
        def __init__(self):
            self.metric = Metric(np.eye(2), .5, .5)
            self.v = np.array([1., 0.])
            self.radius = self.metric.norm(self.v)
            self.case = SimpleNamespace(put=lambda a:None)
            self.bv = np.r_[np.zeros(11), .0005]
            self.values = np.r_[np.zeros(11), .0008]
            self.initial_gap = .25
            self.initial_margin = 1.25
            self.cache = SimpleNamespace(fold_positive=None)
            self.floors = [np.array([1.])]
            self.pos_keys = ['p0']
            self.calls = 0
            self.first = None
            self.ncalls = 12

        def linearize(self, point):
            from .write_repair_correct import linear_limits
            self.calls += 1
            jac = np.zeros((13,2))
            jac[-2] = .0008
            jac[-1] = [-1., 0.]
            c = np.r_[self.values-self.caps, -.25]
            return jac, linear_limits(c+jac@point, jac, point)

        def place(self, *, step=None, alpha=None):
            return step

        def check(self, point):
            vals = self.values.copy()
            vals[-1] += .0008*point.sum()
            return self.stats(point, vals, .25+point[0], 1.25+point[0])

        def behavior(self, negative=True):
            return dict(ok=True)

    toy = Toy()
    for t in GRID:
        ans = toy.project(t)
        assert ans['accepted'] and ans['trials'][-1]['peak'] <= t + TOL
        assert ans['trials'][-1]['gap'] >= -1.e-5
        assert ans['trials'][-1]['orthogonal'] > .1
    assert toy.calls == 1
    toy.first = None
    toy.cache.fold_positive = None
    toy.values[-1] = .0001
    assert toy.project(.0005)['status'] == 'identity'
    assert np.allclose(cap(np.r_[np.zeros(11), -.0002, .0003, .2], GRID[1]),
                       [.001]*5 + [.00025]*6 + [0.,.00025,.00025])


def check_grid():
    # Nonmonotone feasibility. Different caps bind at distinct grid points.
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from hashlib import sha256

    class Line(Visible):
        def __init__(self):
            self.metric = Metric(np.eye(2), .5, .5)
            self.v = np.array([1., 0.])
            self.radius = 1.
            self.bv = np.r_[np.zeros(11), .0005]
            self.values = np.r_[np.zeros(11), .0007]
            self.negs = [None]*7
            self.case = SimpleNamespace(expert=torch.nn.Linear(1, 1))
            self.rt = SimpleNamespace(state_digest=lambda d:sha256(d['weight'].numpy().tobytes()).hexdigest())

        def place(self, *, alpha, step=None):
            self.case.expert.weight.data.fill_(alpha)
            return np.array([alpha-1.,0.])

        def scalar_point(self, a, d, active):
            k = int(a*64)
            value = {63:.0004, 62:.0006, 59:.0002, 55:.0001, 0:0.}.get(k,.0007)
            return np.r_[np.zeros(11), value], (-.1 if k == 63 else 0.), 1.

        def behavior(self, negative=True):
            return dict(ok=True, same=[True]*7, positive=[True]*6)

    with TemporaryDirectory() as d:
        picks = scalars(Path(d), 'check', Line())
        assert [r['selected']['alpha']*64 for r in picks.values()] == [59,59,55,0]
        assert picks['S0']['first_kl']['alpha'] == 63./64.



def check_calibration():
    from .training_cover_calibration import pick_scale, calibrate, deviation, PARTS
    from copy import deepcopy
    assert deviation(.0003,dict(style=[.0001],topic=[.0002],both=[.0007]))['style'] == 0.
    tables=[]
    for sets in GROUPS.values():
        group=[]
        for _ in sets:
            f = {}
            for a in ('P','S'):
                for k,t in enumerate(GRID):
                    f[a+str(k)]=dict(ok=True, internal_hit=True, intact=True, over=0,
                                     gaps=dict.fromkeys(PARTS,.0006))
            group.append(f)
        tables.append(group)
    ref=calibrate(tables)
    assert all(r[a]['selected']==1 for r in ref for a in ('P','S'))
    for i in range(8):
        bad=deepcopy(tables)
        for a in ('P','S'):
            for k in range(4):
                bad[i][0][a+str(k)]=dict(ok=False)
        out=calibrate(bad)
        assert out[i]==ref[i]
        assert all(d['P']['selected'] is None for j,d in enumerate(out) if j!=i)
    tables[3][0]['P1']['internal_hit']=False
    tables[1][0]['P2']['intact']=False
    tables[2][0]['P3']['over']=1
    assert pick_scale(tables,0,'P')['selected'] is None
    assert pick_scale(tables,3,'P')['selected']==1


def check_eval():
    from .training_cover_eval import keyset
    for sets in GROUPS.values():
        links = [{'X':i} for i,g in enumerate(sets)]
        table = keyset(sets,links)
        for h,g in enumerate(sets):
            for z in g:
                assert table[z,3] == set(range(len(sets)))
                assert all(table[z,k] == {h} for k in range(3))


def check_products():
    from contextlib import nullcontext
    from unittest.mock import patch
    from . import training_cover_fast as fast
    from .write_repair_correct import linear_limits

    torch.manual_seed(127)
    p=torch.randn(2,3,4,requires_grad=True)
    q=torch.randn(2,4,4,requires_grad=True)
    w=torch.randn(2,4,5)

    def attention():
        return torch.nn.functional.scaled_dot_product_attention(p,q,w).flatten().double()
    scales=[2.,3.]
    v=np.random.default_rng(8).normal(size=56)
    jac=[]
    for t in attention():
        grad=torch.autograd.grad(t,(p,q),retain_graph=True)
        jac.append(np.concatenate([a.detach().numpy().ravel()*k for a,k in zip(grad,scales,strict=True)]))
    assert np.max(np.abs(np.stack(jac)@v-fast.tangent(attention(),[p,q],scales,v))) < 1.e-4

    for c in (.25,1.5):
        p=torch.tensor([1.,0.],dtype=torch.float64,requires_grad=True)
        guard=SimpleNamespace(params=[p],scales=[1.],counters=dict(budget_backwards=0),
                constraints=[0],value=lambda _:(p.sum())*.8,
                gradient=lambda y,retain=False:torch.autograd.grad(y,p,retain_graph=retain)[0].detach())
        case=SimpleNamespace(guard=guard, attach=nullcontext,rt=None,pos=[None])
        f=SimpleNamespace(case=case,metric=Metric(np.eye(2),.5,.5),caps=[.5],ncalls=1,radius=1.,
                          floors=[np.ones(3)],origin=[p.detach().clone()])

        def jacobian(d):
            j=np.array([[.8,.8],[-1.,0.],[-1.,0.],[0.,-1.]])
            return j,linear_limits(np.array([.3,-c,-2.,-2.]),j,d)
        f.jacobian=jacobian
        stats={}
        d=np.array([0.,.005])
        with patch.object(fast,'margins',lambda *a:torch.stack([p[0]+c,p[0]+2,p[1]+3])):
            x=fast.solve(f,d,stats)
            y=fast.solve(f,d,stats)
        assert np.allclose(x.step,y.step,atol=1.e-12) and not stats['disabled'] and stats['certified']==1
        assert stats['explicit_rows']==int(c==.25)
        assert stats['rows_skipped']+stats['explicit_rows']==3


if __name__ == '__main__':
    check_products()
    check_masks()
    check_projection()
    check_grid()
    check_calibration()
    check_eval()
    print('Masks, shared linearization, scalar grid, calibration exclusions and shadow access passed.')
