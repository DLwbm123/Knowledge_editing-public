"""Audit and metric invariants. These tests use only the published development records."""
from pathlib import Path
import unittest

from experiments.med_scope_subspace_v1.sequence_mass_summary import (
    adapt, read, select, without_model, pressure)
from experiments.med_scope_subspace_v1.sequence_mass_release import schema


class Comparisons(unittest.TestCase):
    def test_original_denominators(self):
        root=Path(__file__).resolve().parents[3]/'reports/med_scope_subspace_v1_20261128'
        x=without_model(read(root/'MDU_TASK_CONE20_RESULTS.json'),
                        read(root/'MDU_SEQUENCE_MASS_AUDIT.json'))
        c=x['totals']
        self.assertEqual(c['BV']['neg'],c['target']['neg'])
        self.assertEqual(c['target']['positive_vs_bv']['all'],dict(gain=6,loss=0,changed=6))
        self.assertEqual(c['target']['eligible'],[13])
        self.assertEqual(c['same']['negative_vs_bv']['new_over'],1)

    def test_switch_and_mass(self):
        def row(group,delta):
            return dict(kl=.01+delta,delta=delta,group=group,cap=False,same=False,
                        new_change=False,damaged=False,passes=delta<=.001,target=(group==1))
        r=dict(med=row(0,0.),BV=row(0,.0001),U=row(1,.005),mdu=row(0,.008))
        markers=dict(U=True,mdu=False)
        info=dict(values=dict(U=dict(accepted=True,valid=True,verified=True,
                                     cost=dict(projected=.0101))))
        self.assertEqual(adapt(r,'limited',markers,info),r['U'])
        q=adapt(r,'mass',markers,info)
        self.assertTrue(q['passes'])
        self.assertEqual(q['group'],r['U']['group'])
        self.assertFalse(r['U']['passes'])
        upper=pressure([dict(arms=r,role='fresh_other',info=info)])['all']
        self.assertEqual(upper['vs_switch']['fixed'],1)
        self.assertEqual(upper['stats']['mass']['new_copy'],1)
        info['values']['U'].update(accepted=False)
        self.assertEqual(adapt(r,'mass',markers,info),r['BV'])
        self.assertEqual(adapt(r,'limited',markers,info),r['BV'])
        self.assertEqual(select(r,'target',markers,info)[0],'U')
        info['values']['U'].update(accepted=True,verified=False)
        with self.assertRaises(AssertionError):
            adapt(r,'mass',markers,info)

    def test_schema(self):
        schema(dict(index=3,role='fresh_other',values=dict(U=dict(valid=True))))
        for value in (dict(raw=[1]),dict(role='arbitrary'),dict(kl=float('nan'))):
            with self.assertRaises(AssertionError):
                schema(value)


if __name__=='__main__':
    unittest.main()
