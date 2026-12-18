"""Frozen comparisons, matching, error accounting and clustered uncertainty."""
from unittest import TestCase

from experiments.med_scope_subspace_v1.blind_scope_core import hit, paired, select
from experiments.med_scope_subspace_v1.blind_scope_summary import interval


class BlindScopeTest(TestCase):
    def setUp(self):
        self.d = dict(hard=True,suffix=True,peer=None,N=True,Q=True,C=False,
                      cost=dict(K=.002,P=.0009))
        self.f = dict(D=dict(K=.5,P=.1),score=dict(K=.2,P=.7))
        self.b = dict(K=dict(absolute=dict(mode='cut',cut=-.3),direction=dict(mode='cut',cut=.1)))

    def test_dual_is_the_only_branch_that_changes(self):
        # K falls back to full scaling, P can change just the first distribution.
        self.assertEqual(select(self.d,self.f,self.b),dict(A='A',B='B',C='B',D='P',E='A'))
        self.f['D']['K']=.3
        self.assertEqual(select(self.d,self.f,self.b)['E'],'P')
        self.f['score']['K']=.05
        self.assertEqual(select(self.d,self.f,self.b)['E'],'A')
        self.d['N']=False
        self.assertEqual(select(self.d,self.f,self.b)['E'],'P')
        self.d.update(peer=1.,own=1.)
        self.assertEqual(set(select(self.d,self.f,self.b).values()),{'A'})

    def test_no_silent_extension_of_k_dir_gate(self):
        # Even though P is feasible, K cannot fall back without Q or confidence.
        self.d.update(Q=False)
        self.f['D']['K']=.2
        self.assertEqual(select(self.d,self.f,self.b),dict(A='A',B='B',C='A',D='A',E='A'))

    def test_exact_answer_without_dropping_meaningful_characters(self):
        a=dict(raw='  NO   ３.５。',eos=True,cap=False)
        self.assertTrue(hit(a,'no 3.5'))
        for y in ('3.5','no 35','no -3.5'):
            self.assertFalse(hit(a,y))
        self.assertFalse(hit(dict(a,cap=True),'no 3.5'))
        self.assertFalse(hit(dict(a,eos=False),'no 3.5'))

    def test_previous_wrong_answers_are_retained(self):
        pos=dict(arms=dict(E=dict(ok=True)))
        neg=dict(arms=dict(A=dict(ok=False,copy=False),E=dict(ok=False,copy=False,delta=.001)))
        self.assertTrue(paired(pos,neg,'E'))
        neg['arms']['E']['delta']=.00100001
        self.assertFalse(paired(pos,neg,'E'))
        neg['arms']['E'].update(delta=0.,copy=True)
        self.assertFalse(paired(pos,neg,'E'))
        neg['arms']['E'].update(copy=False)
        neg['arms']['A']['ok']=True
        self.assertFalse(paired(pos,neg,'E'))

    def test_resampling_preserves_all_events_in_each_image(self):
        self.assertIsNone(interval([],[]))
        v=interval([1,1,2],[1,0,-1])
        self.assertEqual(v['mean'],0.)
        self.assertEqual(v['ci'],[-1.,.5])
        self.assertEqual(interval([1,2],[0,0])['ci'],[0.,0.])
