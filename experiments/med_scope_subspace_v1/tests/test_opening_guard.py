"""Behavioral tests for the locked first-token protocol without private cases."""
import unittest
import torch

from ..opening_guard_core import calibrate
from ..opening_guard_fit import conflict
from ..opening_guard_rules import choose,want_length
from ..opening_guard_decode import actual_deltas
from ..scope_pivot_math import solve


def sample(p=-.02,k=.02,old=True,q=False,suffix=True):
    costs=dict(P=p,K=k,L=None,V=k,R=k+.1,T=k+.01)
    return dict(hard=True,visual=True,ratio=2.,same=False,target=True,suffix=suffix,
                gate=dict(M=old,N=True,Q=q),score=dict(delta=costs))


class OpeningChecks(unittest.TestCase):
    def test_fit_weights_images_and_excludes_matching_negatives(self):
        def row(image,xs):
            return dict(image=image,pos=[dict(cost=-.02,mismatch=False)]*5,
                        neg=[dict(cost=v,mismatch=bad) for v,bad in xs])
        summary=calibrate([row(1,[(.21,True)]*3),row(1,[(.23,True)]),
                           row(2,[(.6,True),(.1,False)])])
        self.assertAlmostEqual(summary['theta'],.2025)
        self.assertEqual(summary['negative_already'],1)
        self.assertIsNone(calibrate([row(1,[(-.21,True)])])['theta'])

    def test_counterfactual_cost_is_exact_for_two_tokens(self):
        b=torch.tensor([.75,.25],dtype=torch.float64)
        r=conflict(b,b,1)
        p=torch.tensor([1.,1.0001],dtype=b.dtype)/2.0001
        self.assertAlmostEqual(r['cost'],float((b*(b/p).log()).sum()),places=12)
        self.assertTrue(r['mismatch'])
        self.assertFalse(conflict(b,b,0)['mismatch'])

    def test_no_later_pivot_and_symmetric_old_fallback(self):
        d=sample()
        self.assertTrue(want_length(d))
        d.update(base_length=20)
        out=choose(d,.15)
        self.assertEqual((out['PH'],out['KH'],out['P'],out['K']),('P','M','P','A'))
        self.assertEqual((out['PM'],out['KM']),('P','K'))
        d.update(hard=False,score=None,same=True,base_length=None)
        self.assertTrue(all(x=='A' for k,x in choose(d,.15).items() if k!='M'))

    def test_unready_suffix_cannot_trigger_single_step(self):
        d=sample(old=False,suffix=False)
        self.assertFalse(want_length(d))
        z=choose(d,.1)
        self.assertEqual((z['PH'],z['PM'],z['P'],z['PU']),('A','A','A','P'))

    def test_conflict_is_not_an_extra_kl_budget(self):
        d=sample(.1,.15)
        d['base_length']=30
        z=choose(d,.11)
        self.assertEqual((z['H'],z['PH'],z['KH'],z['P'],z['PM']),('M','M','M','A','M'))
        self.assertEqual(choose(d,.1)['H'],'A')
        self.assertEqual(choose(d,None)['H'],'A')
        d['gate']['Q']=True
        self.assertEqual(choose(d,None)['H'],'M')

    def test_full_path_effect_divides_by_length_only_once(self):
        b,a,u=torch.tensor([[.33,.35,.32],[.75,.03,.22],[.12,.72,.16]],dtype=torch.float64)
        q,s=solve(b,a,u)
        x,y=actual_deltas(b,a,u,q,s,b.log().repeat(7,1),a.log().repeat(7,1),
                          ['P','K','L','V','R','T'])
        for k,delta in x.items():
            self.assertAlmostEqual(delta,s['delta'][k]/7,places=7)
        self.assertLess(y,1e-6)
