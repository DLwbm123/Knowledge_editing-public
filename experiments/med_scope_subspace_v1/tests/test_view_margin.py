import unittest
import numpy as np
from scipy.optimize import minimize

from experiments.med_scope_subspace_v1.view_margin import Metric, unit, margin, fit, score, RIDGE, words


class ViewMarginTests(unittest.TestCase):
    def test_woodbury_and_primal(self):
        rng = np.random.default_rng(45)
        metric = Metric([rng.normal(size=(3,6,12)) for _ in range(9)])
        direct = np.eye(12)+metric.u.T@metric.u
        sample = rng.normal(size=(4,12))
        np.testing.assert_allclose(metric.inverse(sample),sample@np.linalg.inv(direct),atol=1e-11)
        for n in (2,3,4,5):
            for case in (None,metric):
                # The same point can have opposite labels, so a hard-margin fit is infeasible.
                x = rng.normal(size=(n,6,12))
                x[1,1]=x[0,0]
                x = unit(x)
                rule = margin(x,case)
                z = x.reshape(-1,12)
                y = np.r_[np.ones(6),-np.ones((n-1)*6)]
                aug = np.column_stack([z,np.ones(len(y))])*y[:,None]
                reg = np.where(y>0,6,(n-1)*6)*RIDGE
                h = direct if case is not None else np.eye(12)
                def objective(vec):
                    diff = np.maximum(0.,1.-aug@vec)
                    w = vec[:-1]
                    return .5*(w@h@w+diff@(diff/reg)),np.r_[h@w,0.]-(diff/reg)@aug
                opt = minimize(objective,np.zeros(13),jac=True,method='BFGS',tol=1e-8)
                self.assertAlmostEqual(opt.fun,rule.audit['objective'],places=7)
                np.testing.assert_allclose(opt.x,np.r_[rule.direction,rule.intercept],atol=1e-5)

    def test_action_and_repeated_views(self):
        rng = np.random.default_rng(11)
        metric = Metric([rng.normal(size=(4,6,8)) for _ in range(9)])
        x = np.repeat(np.eye(8)[:2,None,:],6,axis=1)
        texts = [['肿块的位置']*6,['哪种切面']*6]
        model = fit(x,texts,metric)
        for i in (0,1):
            scores = score(model,x[i,0],texts[i][0])
            self.assertTrue(all((v>0)==(i==0) for v in scores.values()))
        self.assertEqual(score(model,x[0,0],'no matching terms')['words'],0.)
        self.assertEqual(words('CT切面')['切'],1)
        self.assertEqual(words('CT切面')['ct'],1)
        for i in (0,1):
            self.assertAlmostEqual(model[0]['mean'].value(x[i,0]),.5-i)

    def test_many_support_faces(self):
        rng = np.random.default_rng(137)
        for i in range(40):
            x = rng.normal(size=(2+i%4,6,48))
            x = unit(x+x[:,:1]*i)
            self.assertLess(margin(x).audit['gap'],1e-7)
