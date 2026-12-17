"""Synthetic checks for the frozen five-arm experiment."""
from unittest import TestCase

import numpy as np

from experiments.med_scope_subspace_v1.scope_direction_core import (
    actions, boundary, crossfit, decide, fit_one, test_score as score_passes, weights,
)


class DirectionChecks(TestCase):
    def test_dual_agrees_with_direct_solve_and_normalizes(self):
        gen = np.random.default_rng(7)
        x = gen.normal(size=(18,12))
        y = np.array([True,False]*9)
        imgs = np.array([1,1,2,2,2,2,3,4,5,5,5,6,6,6,7,8,8,8])
        w = weights(imgs,y)
        for side in [True,False]:
            mass = [w[(imgs==i)&(y==side)].sum() for i in set(imgs[y==side])]
            np.testing.assert_allclose(mass,.5/len(mass))
        p,n = [np.average(x[side],axis=0,weights=w[side]) for side in (y,~y)]
        cov = sum(m*np.outer(z,z) for m,z in zip(w,x-np.where(y[:,None],p,n)))
        u = np.linalg.solve(cov+np.eye(x.shape[1])*np.trace(cov)/len(x),p-n)
        (v,b),_ = fit_one(x,imgs,y)
        np.testing.assert_allclose(v,u/(u@(p-n)),atol=1e-11)
        self.assertAlmostEqual(float(p@v+b),.5)
        self.assertAlmostEqual(float(n@v+b),-.5)

    def test_image_holdout(self):
        x = np.random.default_rng(10).normal(size=(20,15))
        im = np.arange(20)//2
        y = np.tile([True,False],10)
        f = im%5
        _,scores,detail = crossfit(x,im,y,f)
        self.assertEqual([d['n'] for d in detail],[16]*5+[20])
        # Altering a neighbor held out with row zero must leave its score unchanged.
        x[1,:] += 20.
        _,z,_ = crossfit(x,im,y,f)
        self.assertAlmostEqual(scores[0],z[0])
        f[1] = 2
        with self.assertRaises(AssertionError):
            crossfit(x,im,y,f)

    def test_threshold_uses_entire_tie_block_and_strictest_optimum(self):
        r = boundary([0,0,.2,.6,.6,.9],[3,3,1,2,2,3],[False,False,False,True,True,True])
        self.assertEqual(r['positive'],3)
        self.assertEqual(r['negative'],0)
        self.assertTrue(score_passes(r,.4))
        self.assertFalse(score_passes(r,.399))
        self.assertEqual(boundary([3.,3.],[1,2],[False,True])['mode'],'none')
        self.assertIsNone(fit_one(np.ones((2,3)),[1,2],[True,False])[0])

    def test_independent_gates_actions_and_strata(self):
        d = dict(hard=True,suffix=True,peer=None,own=.4,N=False,Q=False,C=True,
                 cost={'K':.01,'P':-.01},choice={'PP':'A'})
        f = dict(D={'K':.45,'P':.25},score={'K':-.06,'P':.05})
        t = {k:dict(absolute=dict(mode='cut',cut=-.5),direction=dict(mode='cut',cut=0.)) for k in 'KP'}
        self.assertEqual(actions(d,f,t),dict(PP='A',KA='B',PA='P',KD='A',PD='P'))
        # K gates still work when no analytic information is available.
        scalar = dict(d,choice={},cost={'K':.001})
        f0 = dict(D={'K':.45},score={'K':-.06})
        self.assertEqual(decide(dict(scalar,N=True),f0,'KD',{'K':t['K']}),'K')
        self.assertEqual(decide(dict(scalar,N=True,Q=True),None,'KA',{}),'K')
        self.assertEqual(decide(dict(scalar,C=False),f0,'KA',{'K':t['K']}),'A')
        self.assertEqual(decide(dict(scalar,N=True,peer=.4),f0,'KD',{'K':t['K']}),'A')
        self.assertEqual(decide(dict(d,Q=True,N=True,suffix=False),None,'PD',t),'A')

    def test_n_only_no_amplitude_fallback_without_confidence(self):
        d = dict(hard=True,suffix=True,peer=None,own=1.,N=True,Q=False,C=False,cost={'P':.005})
        f = dict(D={'P':.01})
        self.assertEqual(decide(d,f,'PD',{'P':{'absolute':{'mode':'all'}}}),'A')
