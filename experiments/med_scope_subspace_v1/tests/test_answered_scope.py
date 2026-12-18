"""Focused checks for ask-order isolation and preservation on unanswerable pairs."""
import unittest

from experiments.med_scope_subspace_v1.answered_scope import double
from experiments.med_scope_subspace_v1.answered_review import asked
from experiments.med_scope_subspace_v1.answered_summary import panel,interval
from experiments.med_scope_subspace_v1.cf_decision import ARMS,parse


class LocalityTest(unittest.TestCase):
    def test_roles_for_blind_review_are_separate_from_inference_parser(self):
        for a,b in [('Which part?','Which plane?'),('位置？','切面？')]:
            for flip in [False,True]:
                for name in ('context','explicit'):
                    q=double(a,b,flip,name)
                    self.assertEqual([asked(dict(question=t),name) for t in q],[a,b])
                    for t in q:
                        self.assertEqual(parse(t) is None,name=='context')

    def test_preservation_not_semantic_repair(self):
        def item(pos):
            a=dict(ok=pos,semantic=None if pos else 0,cap=False,same=True,delta=0.,copy=pos)
            return dict(phase='test',pos=pos,unit=4,cluster=1,source=True,
                        choices={k:'A' for k in ARMS},outcomes={'A':a})
        p,n=item(True),item(False)
        r=panel([p,n])
        self.assertEqual(r['paired']['count']['F'],1)
        self.assertEqual(r['joint']['count']['F'],0)
        self.assertEqual(r['semantic']['n'],0)
        n['outcomes']['A']['semantic']=1
        n['choices']['F']='B'
        n['outcomes']['B']=dict(n['outcomes']['A'],semantic=2,delta=.001,same=False)
        s=panel([p,n])
        self.assertEqual(s['paired']['count']['F'],0)
        self.assertEqual(s['semantic']['arms']['F']['exceed'],0)
        self.assertEqual(s['semantic']['arms']['F']['unsure'],1)
        self.assertEqual(interval([p,n],[1,-1])['ci'],[0.,0.])
