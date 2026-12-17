"""Check that the conditional experiment cannot be triggered by repeated paths."""
from unittest import TestCase

from experiments.med_scope_subspace_v1.path_search_core import (
    add_path, costs, gate, ordered, opportunity, verdict,
)


def step(j,p,k):
    return dict(at=j,before=.4,P=p,K=k)


class ScreenTests(TestCase):
    def test_two_changes_do_not_average(self):
        v=costs([step(0,-.15,.0011),step(6,.001,.004)])
        self.assertEqual(v,dict(P=.001,K=.004))
        with self.assertRaises(AssertionError):
            costs([step(0,.002,.0005)])
        with self.assertRaises(AssertionError):
            costs([step(4,.001,.002),step(1,.001,.004)])

    def test_common_prefix_and_alternate(self):
        paths={}
        first=step(0,.001,.001)
        for kind in ('native','amplitude'):
            add_path(paths,kind,[31],[first])
        add_path(paths,'native',[31,8,40],[first,step(2,-.01,.1)])
        add_path(paths,'alternate',[5,4],[step(1,.7,.9)])
        ordered_paths=ordered(paths)
        self.assertEqual([p['tag']for p in ordered_paths],['native','alternate','native'])
        self.assertEqual(opportunity(ordered_paths),dict(n=3,P=2,K=1,extra=[2]))

    def test_count_new_repairs_once_per_event(self):
        p=dict(tag='native',steps=[step(0,.0001,.03)])
        q=dict(tag='native',steps=[step(0,.0001,.03),step(2,-.01,.1)])
        rows=[dict(query=i,image=i//2,reason='scan',correct=i>=31,
                   paths=[p,q] if i<4 or i>30 else [])for i in range(571)]
        v=verdict(rows)
        self.assertFalse(v['advance'])
        self.assertEqual(v['wrong']['extra_paths'],8)
        self.assertEqual(v['wrong']['images'],2)
        rows[5]['paths']=[p]
        self.assertTrue(verdict(rows)['advance'])

    def test_prior_decision_has_priority(self):
        for v in ('B','K'):
            self.assertEqual(gate(v,True,2.,False,True,True,True),'frozen')
        self.assertEqual(gate('A',True,2.,True,True,True,True),'already_target')
        self.assertEqual(gate('A',True,2.,False,False,True,True),'competition')
        self.assertEqual(gate('A',True,2.,False,True,False,False),'text')
        self.assertEqual(gate('A',True,2.,False,True,False,True),'scan')
