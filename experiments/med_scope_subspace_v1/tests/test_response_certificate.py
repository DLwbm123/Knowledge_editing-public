import math
import unittest

import torch

from ..response_certificate_train import quadrants
from ..response_certificate_policy import confident, multipliers


class CertificateTest(unittest.TestCase):
    def test_spatial_support_keeps_grid_axes(self):
        # A quadrant swap preserves the global visual mean.
        x=torch.eye(4).reshape(2,2,4).repeat_interleave(12,dim=0).repeat_interleave(12,dim=1)
        def blocks(z):
            raw={'input_ids':torch.tensor([[3,-1,4]])}
            data=torch.cat([torch.zeros(1,4),z.reshape(576,4),torch.zeros(1,4)])
            return quadrants((raw,[None]*4+[data[None]]))
        self.assertTrue(torch.equal(blocks(x),torch.eye(4)))
        y=x.flip(0)
        self.assertTrue(torch.equal(x.mean((0,1)),y.mean((0,1))))
        self.assertTrue(((blocks(x)-blocks(y)).norm(dim=-1)>1).all())

    def test_confidence_is_for_whole_sequence(self):
        # 0.7 at both tokens is insufficient, even when both greedy tokens match.
        self.assertFalse(confident(-2*math.log(.7),math.log(2.)))
        self.assertFalse(confident(math.log(2.),math.log(2.)))
        self.assertTrue(confident(.1,.1))
        def forbid(g):
            raise AssertionError('unqualified endpoint must not call probe')
        scopes=multipliers(3.,False,1.,.01,.02,forbid)['scales']
        self.assertEqual(scopes,dict(J=3.,E=3.,V=1.,Q=1.,S=1.))
        self.assertEqual(multipliers(3.,True,1.,.1,.02,forbid)['scales'],
                         dict(J=3.,E=1.,V=3.,Q=1.,S=1.))

    def test_secant_is_checked_not_assumed(self):
        result=multipliers(3.,True,1.,0.,.25,lambda g:.1)
        self.assertEqual(result['scales']['S'],2.5)
        rejected=multipliers(3.,True,1.,0.,.25,lambda g:.26)
        self.assertEqual(rejected['scales']['S'],3.)
        self.assertEqual(rejected['attempt'],2.5)
