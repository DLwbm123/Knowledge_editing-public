"""Decision and locality checks on invented booleans and costs, no model needed."""
import unittest

from experiments.med_scope_subspace_v1.c21_scope_summary import (
    decision, difference, enrich, MAIN, RAW, RULES,
)


def sample(part):
    values = [float(k==part) for k in 'PIDB']
    branches = {k:dict(hit=None, target=False, cap=False, group=0, kl=0., same=False) for k in RAW}
    branches['U'].update(kl=.002, group=1)
    branches['BV'].update(kl=.001)
    branches['base'].update(same=True,group=2)
    return dict(arms=branches, role='new_same', valid=True, base_agreed=True, kkt=0.,
                scores={k:values for k in RULES},routes={k:part for k in RULES})


class TestSummary(unittest.TestCase):
    def test_same_decision_across_writers_and_boundary(self):
        r = enrich(sample('P'))
        self.assertEqual(r[MAIN]['choice'],'U')
        self.assertEqual(r['gBV']['choice'],'BV')
        self.assertTrue(r['gBV']['passes'])
        self.assertFalse(r[MAIN]['passes'])
        self.assertEqual(difference([{'arms':r}],MAIN,'gBV')['new_over'],1)
        for k in ('D','B','I'):
            s = enrich(sample(k))
            self.assertEqual(s[MAIN],s['gBV'])
            self.assertTrue(s[MAIN]['passes'])

    def test_med_agreement_is_distinct_from_base_and_kl(self):
        x = enrich(sample('D'))
        diff = difference([dict(arms=x)],MAIN,'BV')
        self.assertEqual(diff['lost_med'],1)
        self.assertEqual(diff['lost_base'],0)
        self.assertEqual(diff['new_over'],0)
        self.assertTrue(diff['harm'])

    def test_unknown_reference_cannot_be_passed_by_switching_off(self):
        item = sample('B')
        item.update(missing='cap',valid=False)
        for arm in item['arms'].values():
            arm.update(same=False,kl=None)
        row = enrich(item)
        self.assertIsNone(row[MAIN]['delta'])
        self.assertFalse(row[MAIN]['passes'])
        self.assertFalse(row[MAIN]['over'])

    def test_tie_and_score_mismatch(self):
        self.assertEqual(decision([0,0,0,0]),'B')
        item = sample('P')
        item['routes']['centered']='I'
        with self.assertRaises(AssertionError):
            enrich(item)


if __name__=='__main__':
    unittest.main()
