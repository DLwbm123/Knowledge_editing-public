"""Independent optimizer checks on synthetic distributions, not model data."""
import unittest

import numpy as np
from scipy.optimize import minimize
import torch

from experiments.med_scope_subspace_v1.decision_cost import order_projection, first_branch_bound
from experiments.med_scope_subspace_v1.analytic_decision import project


class ProjectionTests(unittest.TestCase):
    def test_direct_minimum(self):
        rng = np.random.default_rng(1337)
        for d in (2,3,7,13):
            for _ in range(12):
                b = rng.dirichlet(np.ones(d)*2)
                y = int(rng.integers(d))
                gap = float(rng.choice([0.,.05,.1,.4]))
                ratio = np.exp(gap)
                p = order_projection(torch.tensor(np.log(b)[None]),torch.tensor([y]),
                                     torch.tensor([gap],dtype=torch.float64))
                indices = [i for i in range(d) if i!=y]
                A = -ratio*np.eye(d)[indices]
                A[:,y]=1.
                # Start from a strictly feasible point, not the proposed solution.
                init=np.ones(d)
                init[y]=ratio+1
                opt = minimize(lambda v: np.sum(b*np.log(b/v)),init/init.sum(),jac=lambda v:-b/v,
                    constraints=[dict(type='eq',fun=lambda v:v.sum()-1,jac=lambda v:np.ones(d)),
                                 dict(type='ineq',fun=lambda v:A@v,jac=lambda v:A)],
                    method='SLSQP',bounds=[(1e-12,1.)]*d,options=dict(ftol=1e-12,maxiter=1000))
                self.assertTrue(opt.success,opt.message)
                self.assertAlmostEqual(float(p.cost[0]),opt.fun,places=8)
                np.testing.assert_allclose(p.logp.exp()[0].numpy(),opt.x,atol=2e-6,rtol=1e-5)

    def test_ties_and_extremes(self):
        b=torch.tensor([[.1,.1,.4,.4],[.28,.25,.24,.23]],dtype=torch.float64).log()
        out=order_projection(b,torch.tensor([0,0]),torch.zeros(2))
        torch.testing.assert_close(out.logp[0].exp(),b.new_tensor([.3,.1,.3,.3]))
        self.assertTrue(torch.equal(out.logp[1],b[1]))
        self.assertEqual(out.cost[1],0)
        tail = b.new_tensor([[0.,-1e4,-2e4]])
        out = order_projection(tail,torch.tensor([1]),tail.new_tensor([.1]))
        self.assertTrue(torch.isfinite(out.logp).all())
        self.assertAlmostEqual(float(out.cost[0]),np.log1p(np.exp(.1)),places=10)

    def test_first_different_token(self):
        b=torch.tensor([[.6,.4],[.2,.8],[.99,.01]],dtype=torch.float64).log()
        base=torch.tensor([0,1,0])
        x=first_branch_bound(b,base,[0,0,1])
        self.assertEqual(x['positions'],2)
        self.assertAlmostEqual(x['floor'],(.8*np.log(1.6)+.2*np.log(.4))/3)
        self.assertEqual(first_branch_bound(b,base,[0,1,0,1])['floor'],0.)

    def test_matches_or_improves_whole_vocabulary(self):
        rng = torch.Generator().manual_seed(33)
        base,med,end=[torch.randn(5,32000,generator=rng).double() for _ in range(3)]
        base=base.log_softmax(1)
        line=project(med,end)[0].log_softmax(1)
        y=end.argmax(1)
        gaps=(end.topk(2,dim=1).values.diff(dim=1).flatten()*-.5).clamp_max(.1)
        gaps[y==med.argmax(1)]=0.
        q=order_projection(base,y,gaps)
        self.assertLessEqual(float((q.cost-(base.exp()*(base-line)).sum(1)).max()),1e-10)


if __name__=='__main__':
    unittest.main()
