import unittest

import numpy as np

from ..matched_response_score import ARMS, score
from ..matched_response_summary import guard, joint_pairs, measure, paired


class MatchedResponseTests(unittest.TestCase):
    def test_strictness_and_content_are_separate(self):
        x=score('format_native','only this','Only this')
        self.assertEqual(x,dict(ok=False,prefix=False,content=True))
        self.assertTrue(score('format_t2g',' ANSWER：  Only  this ','only this')['ok'])
        self.assertFalse(score('format_t2g','Answer: only this.','only this')['ok'])
        self.assertFalse(score('count','two','2')['ok'])
        self.assertTrue(score('pair','a| b','a','B')['ok'])
        for bad in ('b | a','a | b | c','a b','a |'):
            self.assertFalse(score('pair',bad,'a','b')['ok'])

    def test_counterfactual_pair_requires_both_and_clusters_by_source(self):
        def row(pair,image,positive,a,m,active):
            return dict(pair=pair,positive=positive,image=image,edit=image,admit=active,
                        arms={k:dict(ok=m if k=='M' else a) for k in ARMS})
        rows=[row(3,8,True,True,True,False),row(3,8,False,False,True,True),
              row(4,8,True,True,True,False),row(4,8,False,True,True,False),
              row(5,9,True,False,False,False),row(5,9,False,True,True,False)]
        combos=joint_pairs(rows)
        self.assertEqual([x['admit'] for x in combos],[True,False,False])
        x,w=measure(combos,{8:0,9:1},np.array([[2,0],[0,2],[1,1]]))
        self.assertAlmostEqual(x[-1]-x[0],100/3)
        np.testing.assert_allclose(w[:,-1]-w[:,0],[50,0,100/3])
        self.assertGreater(paired(x,w)['M_vs']['A']['pp'],0)
        with self.assertRaises(AssertionError):
            joint_pairs(rows[1:])

    def test_no_average_cancellation_or_imputed_direct_kl(self):
        def row(i,delta):
            arms={k:dict(kl=None if k=='R' else (.01+delta if k=='M' else .01),
                         same_base=True,same_base_text=True,copied=False,source_hit=False) for k in ARMS}
            return dict(admit=True,arms=arms,input=i,base_cap=False)
        result=guard([row(1,.002),row(2,-.002)],'hold_ind')['arms']
        self.assertEqual(result['M']['over'],1)
        self.assertFalse(result['M']['pass_guard'])
        self.assertEqual(result['R']['undefined'],2)
        self.assertFalse(result['R']['pass_guard'])
        self.assertTrue(result['B']['pass_guard'])
