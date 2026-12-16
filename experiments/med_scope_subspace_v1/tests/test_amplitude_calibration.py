"""CPU consistency checks of the scalar solver, shadow test and path KL."""
from types import SimpleNamespace
import unittest

import torch

from experiments.med_scope_subspace_v1.amplitude_calibration_core import (
    Once, answer_tokens, project_amplitude,
)
from experiments.med_scope_subspace_v1.amplitude_calibration_decode import Scaled, divergence
from experiments.med_scope_subspace_v1.amplitude_calibration_eval import authorize


class CalibrationTest(unittest.TestCase):
    def test_minimum_without_rotation_or_shrinkage(self):
        x=torch.tensor([1.,0.,0.])
        for y in (torch.tensor([2.5,3.,4.]),-x,0.4*x,5*x,torch.tensor([0.,2.,0.])):
            g=project_amplitude(x,y)
            z=g['proposed']*x
            grid=torch.linspace(1.,max(float(y.norm()),1.),501)
            assert float((z-y).norm())<=float((grid[:,None]*x-y).norm(dim=1).min())+1.e-6
            self.assertGreaterEqual(g['proposed'],1.)
        self.assertEqual(project_amplitude(x,torch.tensor([2.5,3.,4.]))['proposed'],2.5)

    def test_word_boundary_includes_all_subwords(self):
        fake=SimpleNamespace(
            _tokenize_prompt=lambda s:[4,5,6,7,8,2],
            adapter=SimpleNamespace(_prompt=lambda q,y:q,
                tokenizer=SimpleNamespace(decode=lambda ids,**kw:''.join({6:'Ex',7:'ample',8:' item'}[i] for i in ids))))
        rt=SimpleNamespace(runtime=fake,eos=2)
        ids,width=answer_tokens(rt,dict(question='q',reference='Example item'),dict(input_ids=torch.tensor([[4,5]])))
        self.assertEqual((ids,width),([6,7,8],2))
        def test(first,second,dist=1.):
            return authorize(1.3,True,True,first,second,width,1.,dist)
        self.assertEqual(test([True,False],[True,True],0.8),'apply')
        self.assertEqual(test([True,False],[True,True]),'loss')
        self.assertEqual(test([True,True],[True,True],0.6),'already')
        self.assertEqual(test([False,False],[True,False],0.6),'opening')
        self.assertEqual(authorize(1.2,False,True,[],[],width,None,None),'image')
        self.assertEqual(authorize(1.2,True,False,[],[],width,None,None),'question')

    def test_single_insert_and_kl(self):
        unit=SimpleNamespace(residual=lambda x:x.clone())
        prefill=torch.arange(1.,10.).view(1,3,3)
        w=Scaled(unit,3,1.6)
        begin=w.residual(prefill)
        self.assertTrue(torch.equal(w.residual(prefill[:,-1:]),prefill[:,-1:]))
        longer=torch.cat((prefill,prefill),dim=1)
        result=Once(unit,2,1.6).residual(longer)
        self.assertTrue(torch.equal(result[:,:3],begin))
        self.assertTrue(torch.equal(result[:,3:],prefill))
        p=torch.tensor([[.9,.1],[.7,.3]],dtype=torch.float64)
        q=torch.tensor([[.5,.5],[.7,.3]],dtype=torch.float64)
        kl=divergence(p.log(),q.log())
        self.assertTrue(kl[0]>0 and kl[1]==0)
        self.assertNotEqual(float(kl.mean()),float(kl.max()))
        self.assertNotAlmostEqual(float(kl[0]),float(divergence(q.log(),p.log())[0]))


if __name__=='__main__':
    unittest.main()
