import unittest
import numpy as np

from experiments.med_scope_subspace_v1.reader_geometry import (
    basis, fit, folds, lexical, unit, words
)


class GeometryTest(unittest.TestCase):
    def test_constrained_axis_and_input_basis(self):
        rng = np.random.default_rng(840)
        a = rng.normal(size=(4,71))
        raw = rng.normal(size=(7,4,71))
        y = rng.normal(size=(7,4,27))
        z = unit(raw)
        u = (z-z.mean(axis=1,keepdims=True)).reshape(-1,z.shape[-1])
        models = fit(raw,y,a)
        w = models['joint'].direction
        np.testing.assert_allclose(a@w,0,atol=1e-10)
        np.testing.assert_allclose(u@w,0,atol=1e-10)
        # Use an independent pseudoinverse implementation of the projector.
        joined = np.vstack([a,u])
        p = np.eye(len(w))-np.linalg.pinv(joined,rcond=1e-10)@joined
        np.testing.assert_allclose(p@w,w,atol=1e-10)
        again = fit(raw,y,rng.normal(size=(4,4))@a)
        test = unit(rng.normal(size=(3,len(w))))
        for key in models:
            if key=='response':
                continue
            np.testing.assert_allclose(test@models[key].direction+models[key].bias,
                                       test@again[key].direction+again[key].bias,atol=1e-9)

    def test_numerical_ties_and_nested_holdout(self):
        for n in (7,9):
            cases = list(folds(n))
            assert len(cases)==4*(n-5)
            for i,j,support in cases:
                self.assertEqual(set(support),set(range(n))-{i,j})
        tied = [words('one two')]*5
        self.assertFalse(lexical('two one',tied)>.5)
        # All training representations collapse. The response must fail closed.
        models = fit(np.ones((5,4,12)),np.ones((5,4,8)),np.eye(12)[:4])
        self.assertTrue(all(v.rejected for v in models.values()))

    def test_known_erased_signal(self):
        # The scope direction is invisible to the read-in but unambiguous outside.
        a = np.eye(12)[:4]
        signals = np.zeros((5,4,12))
        signals[:,:,0] = 1.
        signals[:4,:,4] = 1.
        signals[4,:,4] = -1.
        signals[:,:,5:9] = np.eye(4)
        y = signals@a.T
        fits = fit(signals,y,a)
        self.assertTrue(fits['inside'].rejected)
        self.assertTrue(fits['response'].rejected)
        for i in (0,4):
            for f in range(4):
                self.assertEqual(fits['joint'].score(unit(signals[i,f]))>.5,i==0)
        self.assertEqual(len(basis(a)),4)
