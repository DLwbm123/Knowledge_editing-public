"""Small CPU checks of prefill isolation, cross-ledger replay and paired bounds."""
from itertools import product
import unittest

import numpy as np
import torch

from experiments.med_scope_subspace_v1.first_response_binding import check_a
from experiments.med_scope_subspace_v1.first_response_review import normalize
from experiments.med_scope_subspace_v1.first_response_run import Response, check_geometry
from experiments.med_scope_subspace_v1.first_response_summary import Clusters, label


class Residual:
    @staticmethod
    def residual(x):
        return x[..., :4096].clone()


class ResponseTest(unittest.TestCase):
    def test_prefill_only(self):
        x = torch.zeros(1, 3, 14336)
        x[0, 0, 1] = -4
        x[0, -1, :3] = torch.tensor([0., 3., 4.])
        target = torch.zeros(4096)
        target[0] = -12
        workers = {}
        for arm, expected in zip('ABCD', ([0,3,4], [0,7.2,9.6], [-5,0,0], [-12,0,0]), strict=True):
            w = workers[arm] = Response(Residual(), arm, 3, target)
            out = w.residual(x)
            torch.testing.assert_close(out[0, -1, :3], torch.tensor(expected, dtype=x.dtype))
            self.assertTrue(torch.equal(out[:, :-1], x[:, :-1, :4096]))
            self.assertTrue(torch.equal(w.residual(x[:, -1:]), x[:, -1:, :4096]))
            self.assertEqual(w.changed, int(arm != 'A'))
        metrics = check_geometry(workers, target)
        self.assertEqual((metrics['actual'],metrics['anchor'],metrics['cosine']), (5.,12.,0.))

    def test_matching_tokens_insufficient_for_replay(self):
        old = dict(raw_answer='x',raw_token_ids=[5,2],at_cap=False,eos=True,
                   trace=[dict(active_residual_norm=2.0)])
        current = dict(raw='x',ids=[5,2],cap=False,eos=True)
        check_a(old,current,2.0)
        with self.assertRaises(AssertionError):
            check_a(old,current,2.01)
        with self.assertRaises(AssertionError):
            check_a(old,dict(current,ids=[6,2]),2.0)

    def test_same_unresolved_text_across_events(self):
        r = dict(payload=1,core=None,cap=False)
        s = dict(payload=2,core=None,cap=False)
        yes = dict(payload=3,core=True,cap=False)
        no = dict(payload=4,core=False,cap=False)
        rows = [dict(image=i,arms=dict(D=d,B=b)) for i,d,b in
                ((1,r,yes),(1,s,no),(2,yes,r),(3,r,r),(3,dict(r,cap=True),no))]
        cl = Clusters(rows)
        p = cl.pair('D','B')
        self.assertEqual((p['count'],p['unresolved'],p['tied']), ([0,1],3,2))
        # Compare with all four joint assignments of the two unknowns.
        draws = []
        for b,c in product((0,1),repeat=2):
            group_net = np.array([b-1+c,1-b,0])
            draws.append(100*(cl.weights*group_net).sum(axis=1)/cl.n_boot)
        expected = np.quantile(np.min(draws,axis=0),.025),np.quantile(np.max(draws,axis=0),.975)
        np.testing.assert_allclose(p['ci95_pct'],expected)
        np.testing.assert_allclose(cl.pair('B','D')['ci95_pct'],np.negative(expected[::-1]))

    def test_raw_semantics_and_cap_are_separate(self):
        t = dict(core=True,cap=True,exact=True,origin='blind')
        self.assertFalse(label(t))
        self.assertTrue(label(t,'core'))
        self.assertFalse(label(t,'history'))
        self.assertIsNone(label(dict(t,cap=False),'history'))
        self.assertEqual(normalize(' ＭRi   Brain\n'), 'mri brain')
        self.assertNotEqual(normalize('yes.'), normalize('YES'))


if __name__ == '__main__':
    unittest.main()
