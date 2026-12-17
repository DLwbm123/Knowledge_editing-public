"""Factor isolation, numerical and scoring checks using synthetic cases."""
import unittest
import numpy as np
import torch

from ..scope_factorial_core import calibrate,choose,actions
from ..scope_factorial_math import scalar,solve
from ..scope_factorial_summary import counts,estimate,summarize,matched,safety
from ..scope_pivot_math import margin,solve as original


def example(p=.0007,k=.04):
    return dict(hard=True,suffix=True,peer=.4,own=.6,N=True,Q=True,C=False,cost=dict(P=p,K=k))


class ScopeFactorialChecks(unittest.TestCase):
    def test_separate_training_boundaries_balance_images(self):
        def row(img,negative):
            return dict(image=img,pos=[dict(P=-1.,K=-.2,mismatch=False)]*5,
                        neg=negative+[dict(K=100.,P=20.,mismatch=False)])
        data=[row(1,[dict(K=.6,P=.2,mismatch=True)]*5),row(2,[dict(K=.9,P=.4,mismatch=True)])]
        t=calibrate(data)
        self.assertAlmostEqual(t['P']['theta'],.15)
        self.assertAlmostEqual(t['K']['theta'],.375)
        self.assertEqual(t['K']['negative_already'],2)
        for item in data:
            for f in item['neg']:
                f['P']=-1.
        self.assertEqual(calibrate(data)['K'],t['K'])
        # KK must not depend on a projection cost or projection threshold.
        d=example()
        del d['cost']['P']
        self.assertEqual(choose(d,'KK',{'K':t['K']['theta']}),'B')

    def test_crossed_gate_and_write_actions(self):
        d=example()
        out=actions(d,dict(K=.03,P=.02))
        self.assertEqual([out[k] for k in ('KK','KP','PK','PP')],['A','A','B','P'])
        self.assertEqual((out['PB'],out['PK0'],out['PP0']),('B','A','P'))
        d['Q']=False
        out=actions(d,dict(K=.2,P=.2))
        self.assertEqual((out['KK'],out['PP'],out['PB']),('A','P','A'))
        d.update(N=False,C=True)
        self.assertEqual(choose(d,'KK',dict(K=.2)),'B')
        self.assertEqual(choose(d,'PP',dict(P=None)),'A')

    def test_tie_scope_and_budget_boundary(self):
        d=example(k=.001)
        self.assertEqual(choose(d,'KK',dict(K=.001)),'A')
        self.assertEqual(choose(d,'KK',dict(K=.1)),'K')
        for change in (dict(peer=.6),dict(hard=False),dict(suffix=False),dict(N=False,Q=False,C=False)):
            self.assertEqual(set(actions(dict(d,**change),dict(K=.1,P=.1)).values()),{'A'})

    def test_counterfactual_negative_with_infeasible_segments(self):
        b,a,u=torch.tensor([[.75,.19,.06],[.5,.4,.1],[.4,.55,.05]],dtype=torch.float64)
        k,cost,parts,_=scalar(b,a,u,2)
        self.assertIsNone(parts['L'])
        self.assertIsNone(parts['V'])
        self.assertGreaterEqual(margin(k,2),-1.e-12)
        q,delta,_,_=solve(b,a,u,2)
        self.assertLessEqual(delta['P'],cost+1.e-12)
        self.assertEqual(q['P'].argmax().item(),2)

    def test_matches_previous_when_candidate_wins(self):
        b,a,u=torch.tensor([[.6,.22,.18],[.72,.24,.04],[.13,.27,.60]],dtype=torch.float64)
        q,delta,parts,k=solve(b,a,u,2)
        p,score=original(b,a,u)
        self.assertTrue(torch.equal(p,q['P']))
        self.assertEqual(k,score['best'])
        self.assertTrue(all(score['delta'][m]==v for m,v in {**delta,**parts}.items()))

    def test_effects_and_cluster_weights(self):
        names=('KK','KP','PK','PP')
        rows=[dict(image=0,values=dict(zip(names,[0,0,1,1]))),
              dict(image=0,values=dict(zip(names,[0,1,1,1]))),
              dict(image=1,values=dict(zip(names,[0,0,0,1])))]
        samples=np.array([[1,1],[2,0],[0,2]])
        r=summarize(estimate(rows,names,{0:0,1:1},samples,lambda r,k:r['values'][k]))['paired']
        self.assertAlmostEqual(r['PP_KK']['pct'][0],100.)
        self.assertAlmostEqual(r['scope']['pct'][0],200/3)
        self.assertAlmostEqual(r['action']['pct'][0],100/3)
        self.assertAlmostEqual(r['interaction']['pct'][0],0.)

    def test_unknown_unseen_and_shared_output(self):
        arm=dict(core=None,payload=1)
        rows=[dict(arms=dict(PP=arm,KK=arm),image=1),
              dict(arms=dict(PP=arm,KK=dict(core=True,payload=2)),image=2)]
        delta=matched(rows,'PP','KK','core')
        self.assertEqual(delta['unknown_pair'],2)
        self.assertEqual(delta['net'],[-1,0])
        common=dict(cap=False,same_a=False,source_hit=True)
        new=dict(common,payload=2,core=True)
        old=dict(common,payload=1,core=None)
        data=[dict(image=1,input=7,arms=dict(A=old,PP=new))]
        summary=counts(data,('A','PP'),'core')['arms']['PP']
        self.assertEqual((summary['correct'],summary['unknown'],summary['unknown_pair']),(1,0,1))
        self.assertEqual(summary['net'],[0,1])

    def test_repeated_negative_is_not_an_independent_image(self):
        a=dict(kl=.008,source_hit=False,copied=False,same_base=True,same_base_text=True,same_a=True)
        b=dict(a,kl=.012,copied=True,same_base=False,same_a=False)
        rows=[dict(image=7,input=4,group='extra_ind',arms=dict(A=a,PP=b))]*3
        x=safety(rows)['arms']['PP']
        self.assertEqual(x['over'],dict(n=3,unique=1,images=1))
        self.assertFalse(x['passed'])
        self.assertEqual(x['same_base']['lost'],3)
