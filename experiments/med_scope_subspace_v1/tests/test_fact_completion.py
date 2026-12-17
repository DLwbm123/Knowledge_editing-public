"""Cheap checks for boundaries, attribution and the preregistered continuation rule."""
from unittest import TestCase
from experiments.med_scope_subspace_v1.fact_completion_core import (
    coverage, decision, opportunity, qualified, verdict,
)


def path(arms,full=True,delta=.03):
    return dict(arms=arms,complete=full,steps=[dict(P=-.02,K=delta)],gain=True)


def item(i,paths,different):
    return dict(query=i,image=i//2,reason='scan',paths=paths,pick=decision(paths),
                different=different,correct=i>=31)


class FactTests(TestCase):
    def test_content_with_contradictory_qualifiers(self):
        self.assertTrue(qualified('one blue square, red circle','One blue square and a red circle.'))
        self.assertFalse(qualified('a red circle','no evidence of a red circle'))
        self.assertFalse(qualified('red circle','red triangle and green circle'))
        self.assertFalse(qualified('left square','left square and right square'))
        self.assertFalse(qualified('1.5 cm','1.5 cm and 7 mm'))
        self.assertTrue(qualified('蓝色、红色','蓝色和红色'))
        self.assertFalse(qualified('蓝色、红色','蓝色但无红色'))

    def test_empty_and_repeated_terms(self):
        self.assertTrue(coverage('one', '   ')['empty'])
        self.assertEqual(coverage('red cup, blue cup', 'red and blue cup')['missing'],1)
        self.assertEqual(coverage('blue, green, red', 'blue, red')['present'],2)
        self.assertEqual(coverage('A，Ｂ', 'a b')['missing'],0)

    def test_only_content_can_count(self):
        many=[path('P',False),path('KP',True,.0009)]
        t=item(9,many,False)
        self.assertEqual(decision(many),dict(P=1,K=1))
        self.assertFalse(opportunity(t)['different'])
        self.assertEqual(opportunity(t)['only']['gain'],1)
        self.assertEqual(opportunity(t)['only']['full'],0)
        self.assertFalse(opportunity(item(4,[path('P'),path('KP',True,.001)],False))['exclusive'])

    def test_top_five_distinct_misses_only(self):
        rows=[item(i,[path('P')]*6,True) if i<4 or i>=31 else item(i,[],False) for i in range(571)]
        self.assertFalse(verdict(rows)['advance'])
        self.assertEqual(verdict(rows)['wrong']['possible'],4)
        rows[20]=item(20,[path('P')],True)
        self.assertTrue(verdict(rows)['advance'])
        self.assertEqual(verdict(rows)['wrong']['images'],3)

    def test_cap_difference_is_not_proof_of_lower_cost(self):
        info=opportunity(item(1,[path('P',True,.001)],True))
        self.assertTrue(info['different'])
        self.assertFalse(info['exclusive'])
        self.assertFalse(info['strict'])
