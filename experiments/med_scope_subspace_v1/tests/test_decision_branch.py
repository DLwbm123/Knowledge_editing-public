"""A forced mismatch after a shared prefix must keep separate causal caches."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.med_scope_subspace_v1 import decision_action_run as driver


class ToyModel:
    def __init__(self, fork):
        self.fork=fork

    def forward(self,past_key_values):
        y=self.pair.residual(torch.ones(1,1,2))
        branch=int(y[0,0,0])
        # Neither cache is allowed to contain the other stream's hidden state.
        assert all(b==branch for b in past_key_values)
        n=len(past_key_values)
        past_key_values.append(branch)
        w=0 if n<self.fork else (1+branch if n==self.fork else 3+branch)
        z=torch.zeros(1,1,5)
        z[0,0,w]=5.
        return SimpleNamespace(past_key_values=past_key_values,logits=z)


class ToyRuntime:
    def __init__(self,fork):
        tower=SimpleNamespace(vision_model=SimpleNamespace(encoder=SimpleNamespace(
            layers=[torch.nn.Identity(),None])))
        self.prefill=(None,None,SimpleNamespace(vision_tower=tower))
        self.layer=SimpleNamespace(out_features=2)
        self.model=ToyModel(fork)
        self.runtime=SimpleNamespace(llava_model=lambda:self.model)
        self.seed=lambda _:None

    def generate(self,row,pair):
        self.model.pair=pair
        self.prefill[2].vision_tower.vision_model.encoder.layers[-2](torch.ones(1,2,3))
        kv=[]
        tokens=[]
        for _ in range(4):
            step=self.model.forward(past_key_values=kv)
            kv=step.past_key_values
            tokens.append(int(step.logits.argmax()))
        return result(tokens)


def result(tokens):
    return dict(tokens=tokens,answer=str(tokens))


class CausalTests(unittest.TestCase):
    def test_protected_boundary(self):
        from experiments.med_scope_subspace_v1.response_support_replay import support_selector
        rule=support_selector(.5)
        v=dict(score=.75,aligned=True,sufficient=True)
        self.assertFalse(rule(v,None)['full'])
        self.assertFalse(rule(v,(.5,.002))['full'])
        self.assertTrue(rule(v,(.5,.003))['full'])
        self.assertFalse(rule(dict(v,aligned=False),(.5,1.))['full'])
        self.assertFalse(support_selector(1.)(v,(.1,1.))['full'])

    def test_one_sided_callback_keeps_caches(self):
        from experiments.med_scope_subspace_v1.response_support_replay import support_selector
        with patch.object(driver,'pixels',return_value=(None,None)), \
             patch.object(driver,'registered_similarity',return_value=(1.,1.)):
            for upper in (0.,1.):
                rt=ToyRuntime(2)
                expert=SimpleNamespace(residual=lambda x:x)
                params=dict(vc=np.ones(3),offset=0.,reference=None,scale=1.,
                    low=np.zeros(2),axis=np.ones(2),centroid=np.ones(2),midpoint=np.zeros(2),
                    positive_norm=2.,negative_norm=0.)
                frozen=dict(calibration={'cut':[.5,.5]},threshold=2.)
                raw,trace,d=driver.branch_decode(rt,{'id':'x'},expert,params,frozen,
                                                 selector=support_selector(upper))
                driver.verify_choice(raw,trace,d,result([0,0,1,3]),result([0,0,2,4]))
                self.assertEqual(raw['tokens'],[0,0,2,4] if upper==0. else [0,0,1,3])


    def test_switch_and_cache(self):
        with patch.object(driver,'pixels',return_value=(None,None)), \
             patch.object(driver,'registered_similarity',return_value=(1.,1.)):
            for fork in (0,2,4):
                for supported in (True,False):
                    rt=ToyRuntime(fork)
                    expert=SimpleNamespace(residual=lambda x:x)
                    params=dict(vc=np.ones(3),offset=0.,reference=None,scale=1.,
                        low=np.zeros(2),axis=np.ones(2),centroid=np.ones(2),midpoint=np.zeros(2),
                        positive_norm=2.,negative_norm=0.)
                    frozen=dict(calibration={'cut':[.5,.5]},threshold=2 if supported else 4)
                    raw,trace,d=driver.branch_decode(rt,{'id':'x'},expert,params,frozen)
                    def branch(b):
                        return result(([0]*fork+[1+b]+[3+b]*3)[:4])
                    driver.verify_choice(raw,trace,d,branch(0),branch(1))
                    self.assertEqual(raw,branch(int(supported)))
                    self.assertEqual(d['fork'],fork if fork<4 else None)
                    self.assertEqual(d['choices']['full'],supported and fork<4)
                    self.assertNotIn('forward',vars(rt.model))


if __name__=='__main__':
    unittest.main()
