"""Checks for the registered contrasts and for segregating candidate review inputs."""
from unittest import TestCase
from experiments.med_scope_subspace_v1.distribution_summary import paired, check_event, base_change, j
from experiments.med_scope_subspace_v1.distribution_challenge import (
    review_groups, proposals, twins, discloses, close,
)


class DriftTest(TestCase):
    def test_image_sampling_preserves_the_event_estimand(self):
        # Image 8 contributes two events. Its weight is 2/3, not 1/2.
        v=paired([8,8,11],[1.,2.,-6.])
        self.assertEqual(v['mean'],-1.)
        self.assertEqual(v['ci'],[-6.,1.5])
        self.assertEqual(paired([1,2],[0.,0.])['ci'],[0.,0.])

    def test_signed_change_and_positive_path_distance_are_distinct(self):
        x=dict(n=4,base_n=2,drift={'P':dict(total=.4)},
               base={'A':dict(total=2.),'P':dict(total=.4)})
        self.assertAlmostEqual(j(x,'P'),.1)
        self.assertAlmostEqual(base_change(x,'P'),-.8)

    def test_no_counterfactual_cost_for_a_real_fallback(self):
        r=dict(index=2,mode='r0',choice={'KD':'B'},step=dict(cost={'K':.02,'P':-.1}))
        def vals(first,rest):
            return dict(first=first,rest=rest,total=first+rest)
        x=dict(index=2,slot=5,start=1,n=3,base_n=2,base_cap=False,base_eos=True,
            actions=dict(A='A',K='B',B='B',P='P'),setup=dict(common=21.,K=1.,P=1.),
            answers={k:dict(same_text=k!='A',same_a=k=='A',n=3,cap=False,eos=True,
                            same_k=k!='A',ms=1.,peak=1024) for k in 'ABKP'},
            drift=dict(A=vals(0,0),K=vals(.8,.5),B=vals(.8,.5),P=vals(.9,0)),
            base=dict(A=vals(.3,.2),K=vals(1.2,1),B=vals(1.2,1),P=vals(.2,.2)))
        check_event(x,r)
        x['base']['K']=vals(.32,.2)
        with self.assertRaises(AssertionError):
            check_event(x,r)


class ReviewTest(TestCase):
    def test_choice_and_language(self):
        for a,b in [('Which side?', 'Which modality?'),('什么位置？','什么颜色？')]:
            x,y=twins(a,b,False)
            u,v=twins(a,b,True)
            self.assertGreater(close(x,y),.85)
            self.assertLess(x.index(a),x.index(b))
            self.assertGreater(u.index(a),u.index(b))
            self.assertEqual((x,y),tuple(reversed(twins(b,a,True))))
            self.assertNotEqual(u,v)
        a,b='Which side?', 'How many?'
        self.assertTrue(discloses(twins(a,b,False,numbered=True)[1],'2'))
        self.assertFalse(discloses(twins(a,b,False)[1],'2'))
        self.assertTrue(discloses('The answer is MRI.','MRI'))
        self.assertFalse(discloses('Is the node visible?', 'no'))
        self.assertTrue(discloses('能否看到脑部？','脑部'))
        self.assertIn(('side','Is this right?'),list(proposals('Is this left?')))
        self.assertEqual(list(proposals('Left and right?')),[])

    def test_repeated_sources_do_not_inflate_r0(self):
        item=dict(kind='cross',image='external',question='Where?',annotation_differs=True,
                  reference='top',eligible_for_scoring=False,pair=None,exposure='unused')
        a=dict(item,id='a',source='one')
        b=dict(item,id='b',source='two')
        c=dict(item,id='c',source='three',exposure='probe')
        entries,summary=review_groups([a,b,c])
        self.assertEqual(len(entries),1)
        self.assertEqual(entries[0]['bindings'],['a','b'])
        self.assertEqual(summary['cross_review']['inputs'],1)
        with self.assertRaises(AssertionError):
            review_groups([a,dict(b,reference='other')])
