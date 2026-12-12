"""All checks here use generated arrays or toy distributions."""
import unittest

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import minimize
import torch

from experiments.med_scope_subspace_v1.decision_action import (
    METHODS, calibrate_background, decide, disagreement, evidence, fingerprint,
    fit_response, registered_similarity,
)


class ActionTests(unittest.TestCase):
    def test_dual_matches_slsqp(self):
        rng = np.random.default_rng(45)
        for count in (2,4):
            for _ in range(16):
                x = rng.normal(size=(6+count,4))
                x[:6,0] += 2
                m = fit_response(x[:6],x[6:])
                signed = x/m['scale']
                signed[6:] *= -1
                gram = signed@signed.T+.01*np.eye(len(x))
                c = np.zeros((2,len(x)))
                c[0,:6]=c[1,6:]=1.
                sol = minimize(lambda v: v@gram@v, np.r_[[1./6]*6,[1./count]*count],
                               jac=lambda v: 2*gram@v, constraints=dict(type='eq',fun=lambda v:c@v-1),
                               method='SLSQP',bounds=[(0.,1.)]*len(x),tol=1e-12)
                self.assertTrue(sol.success)
                w=m['weights']
                np.testing.assert_allclose(w@gram@w,sol.fun,rtol=0,atol=1e-9)
                m2 = fit_response(7*x[:6],7*x[6:])
                np.testing.assert_allclose(evidence(m,x[-1]),evidence(m2,7*x[-1]),atol=1e-11)

    def test_degenerate_and_ties(self):
        with self.assertRaises(ValueError):
            fit_response(np.ones((2,4)),np.ones((2,4)))
        p = torch.tensor([2.,0.])
        b,e = disagreement(p,p.flip(0))
        self.assertAlmostEqual(b,e,places=12)
        self.assertGreater(b,0.)
        z=decide(.5,.5,0.,True,True,True,(b,e))
        self.assertEqual(set(z),set(METHODS))
        self.assertTrue(z['image'])
        self.assertFalse(z['full'] or z['binary'] or z['centroid'])
        self.assertFalse(any(decide(.9,.9,.6,True,True,True,None).values()))
        self.assertFalse(decide(.9,.9,.6,True,True,True,(100.,.1))['full'])
        self.assertFalse(decide(1.,1.,1.,True,True,False,(.01,1.))['full'])
        self.assertTrue(decide(.2,.2,-.1,True,False,True,(.001,1.))['full'])

    def test_geometry(self):
        cv2.setNumThreads(1)
        rng=np.random.default_rng(138)
        pixels=(cv2.GaussianBlur(rng.normal(size=(144,144)),(0,0),2.)*130+128).clip(0,255).astype('uint8')
        x=fingerprint(Image.fromarray(pixels))
        y=fingerprint(Image.fromarray(pixels[8:-18,19:-7]))
        best,raw=registered_similarity(x[0],y[0])
        self.assertGreater(best,.9)
        self.assertLess(raw,best-.25)
        self.assertGreater(registered_similarity(x[0],x[0])[1],.9999)
        blank=fingerprint(Image.new('L',(50,40)))
        self.assertEqual(registered_similarity(x[0],blank[0]),(-1.,-1.))

    def test_cutoff(self):
        rng = np.random.default_rng(34)
        data=[fingerprint(Image.fromarray(rng.integers(0,256,(64,64),dtype='uint8'))) for _ in range(100)]
        result=calibrate_background(data,['A','B']*50)
        self.assertEqual(result['rank'],100)
        self.assertEqual(result['exceed'],[0,0])


if __name__=='__main__':
    unittest.main()
