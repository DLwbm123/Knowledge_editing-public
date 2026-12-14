"""Independent checks of the direction-only support rule (CPU, no model needed)."""
import unittest

import numpy as np
from scipy.optimize import nnls
import torch

from experiments.med_scope_subspace_v1.c21_scope import (
    Cone, COUNTS, RIDGE, Scope, training_blocks, unit, winner,
)


class TestScope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_face_solver_against_augmented_nnls(self):
        g = torch.Generator().manual_seed(401)
        for n in range(1, 9):
            r = torch.randn(n, 16, generator=g, dtype=torch.double)
            if n > 2:
                r[-1] = -r[0]
            if n > 4:
                r[-2] = r[1]
            u = unit(r)
            model = Cone(r)
            design = np.vstack((u.numpy().T, np.eye(n) * np.sqrt(RIDGE)))
            for z in [*unit(torch.randn(10, 16, generator=g)), u[0], -u[0], torch.zeros_like(u[0])]:
                target = np.r_[z.numpy(), np.zeros(n)]
                _, res = nnls(design, target)
                expected = float(target @ target - res**2)
                best, single, kkt = model.scores(z)
                self.assertAlmostEqual(best, expected, places=10)
                self.assertLessEqual(kkt, 1.e-8)
                self.assertLessEqual(single, best + 1.e-10)

    def test_anti_support_and_mixtures(self):
        rows = torch.eye(3, dtype=torch.double)
        m = Cone(rows)
        self.assertEqual(m.scores(-rows[0])[:2], (0.,0.))
        z = unit(rows[0] + rows[2])
        joint, near, _ = m.scores(z)
        self.assertAlmostEqual(joint, 1/(1+RIDGE), places=12)
        self.assertAlmostEqual(joint, 2*near, places=12)
        self.assertEqual(winner([.25,.25,.25,.25]), 'B')
        self.assertEqual(winner([.5,.5,.5,0]), 'D')
        self.assertEqual(winner([.5,.5,.1,0]), 'I')

    def test_invariant_question_offsets_and_pairing(self):
        g = torch.Generator().manual_seed(402)
        def sample(*dims):
            return torch.randn(*dims, generator=g, dtype=torch.double)
        x, o, h = sample(14, 64), sample(12, 4, 64), sample(2, 4, 64)
        z, c = sample(64), sample(64)
        shift = sample(12, 64)
        a = training_blocks(x, o, h)
        b = training_blocks(x+shift[list(range(12))+[0,0]], o+shift[:,None],
                            h+shift[[0,5]][:,None])
        self.assertEqual(tuple(len(a[k]) for k in 'pidb'), COUNTS)
        for key in ['p','i','d','b','old']:
            torch.testing.assert_close(a[key],b[key],atol=1.e-12,rtol=0)
        self.assertFalse(torch.equal(a['raw_d'],b['raw_d']))
        before = Scope(a).decide(z,c)
        after = Scope(b).decide(z+shift[0],c+shift[0])
        for key in ['centered','original','nearest']:
            np.testing.assert_allclose(before['scores'][key],after['scores'][key],atol=1.e-11,rtol=0)
        self.assertEqual(Scope(a).decide(z,z)['routes']['centered'],'B')


if __name__ == '__main__':
    unittest.main()
