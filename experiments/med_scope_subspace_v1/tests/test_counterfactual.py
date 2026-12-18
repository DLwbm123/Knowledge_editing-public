"""Counterfactual symmetry, strict budget, veto semantics and uncertainty."""
import unittest
import numpy as np

from experiments.med_scope_subspace_v1.cf_decision import (
    four,parse,calibrate,choose,fit,safe_score)
from experiments.med_scope_subspace_v1.cf_summary import boot


class CounterfactualTest(unittest.TestCase):
    def test_swap_is_an_involution(self):
        for a,b in (('长轴？','切面？'),('Which side?', 'Which plane?')):
            for phase in ('fit','cal','test'):
                qs=list(four(a,b,phase))
                for text,i,j in qs:
                    asked,other,swap=parse(text)
                    self.assertEqual(asked,a if i==j else b)
                    self.assertEqual(parse(swap),(other,asked,text))
                    self.assertIn((swap,i,1-j),qs)
        self.assertIsNone(parse('What is the second finding?'))

    def test_ridge(self):
        rng=np.random.default_rng(98)
        x=rng.normal(size=(96,11))
        y=[1,-1,-1,1]*24
        for key,q in [('H',x[:,2:]),('S',x)]:
            ref=np.linalg.solve(np.dot(q.T,q)+.96*np.eye(q.shape[1]),np.dot(q.T,y))
            np.testing.assert_allclose(fit(x,y)[key],ref,atol=1e-12)

    def test_veto(self):
        no=dict(n=0,limit=None)
        ev=dict(g=.2,S=.2,H=-.1)
        self.assertEqual(choose('B','A',False,ev,.1,no)['F'],'A')
        self.assertEqual(choose('P','A',True,ev,.0001,no)['F'],'P')
        self.assertEqual(choose('P','A',True,dict(ev,S=0),0.,no)['F'],'A')
        self.assertEqual(set(choose('A','A',False,{},0.,no).values()),{'A'})
        row=dict(pos=False,D='B',copy=False,loss=False,delta=.001,u=safe_score(.2,.1))
        self.assertIsNone(calibrate([row])['limit'])
        for flag in (dict(copy=True),dict(loss=True),dict(delta=.001000001)):
            rule=calibrate([dict(row,**flag),dict(row,pos=True,copy=True,u=3),
                            dict(row,D='P',loss=True,u=5)])
            self.assertEqual(rule,dict(n=1,harm=1,limit=row['u']))
            self.assertEqual(choose('B','B',True,ev,.1,rule)['F'],'A')
            self.assertEqual(choose('B','B',True,ev,.09,rule)['F'],'B')

    def test_cluster(self):
        # Opposite differences on one image always travel together.
        x=boot([dict(cluster=i) for i in [1,1,2]],[1,-1,0])
        self.assertEqual(x['ci'],[0.,0.])
        self.assertEqual(x['plus'],x['minus'])
