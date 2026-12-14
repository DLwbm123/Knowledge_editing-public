"""CPU tests. Compare conditional code with explicit distributions on complete strings."""
import itertools
import math
import unittest
import torch

from experiments.med_scope_subspace_v1.sequence_mass import (
    GAMMA, local_cost, modified, requirement, solve, run_greedy)
from experiments.med_scope_subspace_v1.sequence_mass_data import trigger


class MassTest(unittest.TestCase):
    def test_disagreement(self):
        y=[2,5]
        self.assertFalse(trigger(y,[1], [4,5]))
        self.assertFalse(trigger(y,y,y))
        self.assertFalse(trigger([1]*128,[2],[1]*128))
        self.assertTrue(trigger(y,[1,5],y))

    def test_exact_tree(self):
        # Explicit product space, including branches falling off the target path.
        g=torch.Generator().manual_seed(20261214)
        words=torch.tensor(list(itertools.product(range(3),repeat=4)))
        y=words[29]
        def path(p):
            z=[]
            for i in range(len(y)):
                keep=(words[:,:i]==y[:i]).all(1)
                v=torch.stack([p[keep & (words[:,i]==j)].sum() for j in range(3)])
                z.append(v/v.sum())
            return torch.stack(z)
        for _ in range(12):
            p=torch.rand(len(words),dtype=torch.float64,generator=g).log().neg()
            p/=p.sum()
            a=path(p).log()
            l,_=requirement(a,y)
            if torch.isneginf(l):
                self.assertTrue(torch.equal(a.argmax(1),y))
                continue
            q=p.clone()
            q[29]+=l.exp()
            q/=q.sum()
            m=modified(a,y,l)
            torch.testing.assert_close(m.exp(),path(q),rtol=0,atol=2e-14)
            def minimum(x):
                return (x.gather(1,y[:,None])-x.scatter(1,y[:,None],-torch.inf).amax(1,keepdim=True)).min()
            self.assertAlmostEqual(float(minimum(m)),GAMMA,places=12)
            self.assertLess(float(minimum(modified(a,y,l-1e-5))),GAMMA)

    def test_cap_and_teacher_parity(self):
        z=torch.tensor([[0.,1.,0.],[0.,3.,1.],[0.,0.,4.]])
        u=torch.eye(3)*5
        y=torch.arange(3)
        self.assertTrue(solve(z,u,y,0)['accepted'])
        self.assertFalse(solve(z,u*.01,y,0)['accepted'])
        self.assertFalse(solve(z,u,y,1)['valid'])
        z[0,0]=1.
        self.assertTrue(solve(z,u,y,0)['tied'])

    def test_late_prefix_and_history(self):
        z=torch.tensor([[1.,-1.,0.],[-1.,3.,1.],[3.,0.,1.]])
        u=torch.eye(3)*6
        y=torch.arange(3)
        r=solve(z,u,y,2)
        self.assertEqual(r['critical'],2)
        for n in (1,2,3):
            h=y.clone()
            h[n-1]=(h[n-1]+1)%3
            a=local_cost(u,z,h,y,r['log_tau'])
            self.assertEqual(a['shared'],n)
            lp=z.double().log_softmax(1)
            lq=lp.clone()
            lq[:n]=modified(lp[:n],y[:n],r['log_tau'])
            b=u.double().log_softmax(1)
            self.assertAlmostEqual(a['projected'],float((b.exp()*(b-lq)).sum(1).mean()),places=12)

    def test_generation_hook_and_cleanup(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        z=torch.tensor([[0.,1.,0.],[0.,3.,1.],[0.,0.,4.]])
        y=torch.arange(3)
        tau=float(requirement(z.double().log_softmax(1),y)[0])
        def f(step):
            return SimpleNamespace(logits=z[step].clone()[None,None,:])
        obj=SimpleNamespace(forward=f)
        rt=SimpleNamespace(runtime=SimpleNamespace(llava_model=lambda:obj))
        def greedy(*_):
            return {'tokens':[int(obj.forward(j).logits[0,0].argmax()) for j in range(3)]}
        with patch('experiments.med_scope_subspace_v1.analytic_decision.decode',greedy):
            self.assertEqual(run_greedy(rt,{},None,y.tolist(),tau)['tokens'],y.tolist())
            self.assertEqual(run_greedy(rt,{},None,y.tolist(),-100.)['tokens'],[1,1,2])
            self.assertIs(obj.forward,f)

    def test_small_sequence_probability(self):
        v=torch.tensor([[0.,-60.,-80.]]*100,dtype=torch.float64)
        y=torch.tensor([0]*99+[2])
        a=solve(v,torch.nn.functional.one_hot(y,3).double()*100,y,99)
        self.assertTrue(a['accepted'] and math.isfinite(a['required']))
        self.assertAlmostEqual(a['log_tau'],GAMMA,places=9)


if __name__=='__main__':
    unittest.main()
