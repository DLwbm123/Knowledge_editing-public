"""Synthetic gate regressions. No checkpoint, image or test text is accessed."""
from experiments.med_scope_subspace_v1 import task_cone20_summary as S
import unittest

def ideal():
    return dict(cap=False,hit=True,group=0,same=None,kl=None,
                matches=True,generated_prefix=1,path=dict(size=1,prefix=1,chosen=0,minimum=1.))

def fixture():
    """Two different source gains with all protected labels kept."""
    events=[]
    fit=[]
    for i in range(20):
        for role,total in S.PANEL.items():
            n=4-(i<2) if role=='official' else total//20
            for j in range(n):
                family=S.LEGACY[j] if role=='held' else (S.FAMILIES[j//2] if role=='probe' else None)
                arms={a:ideal() for a in S.METHODS}
                if role in S.NEG:
                    arms={a:dict(cap=False,hit=(True if role=='hold' else None),group=0,
                           kl=.002,delta=0.,same=True,new_change=False,damaged=False,passes=True)
                          for a in S.METHODS}
                if i<2 and role=='probe' and j==1:
                    arms['BV'].update(hit=False,group=1,matches=False,generated_prefix=0)
                events.append(dict(index=i,role=role,number=j,family=family,arms=arms))
        trials=[]
        for arm in S.ARMS:
            ws=[dict(start=j,fraction=.9,added=int(arm=='U'),triggered=1,tried=10,changed=10,
                fallback=0,measured=[.0]*11,passed=True,proxy_gap=0.,kkt=0.) for j in range(1,161,10)]
            trials.append(dict(arm=arm,index=i,first=dict(call=1),baseline=1.,seconds=1.,
                   terminal_loss=.1,windows=ws,terminal=[0.]*11,backwards=320,ratios=[.5]*16 if arm=='U' else []))
        fit.append(trials)
    return dict(fit=fit,events=events,prereg=S.PREREG,runtime=dict(elapsed=1,sources=20,
            paired_answers=2392,training_prefixes=80,test_prefixes=180))


def event(data,i,r,j=0):
    return next(e['arms'] for e in data['events'] if e['index']==i and e['role']==r and e['number']==j)


class CohortGateTests(unittest.TestCase):
    def test_two_repairs_must_be_on_different_images(self):
        d=fixture()
        result=S.report(d)
        self.assertEqual(result['qualified'],[1,2])
        self.assertTrue(result['gate']['advance'])
        event(d,1,'probe',1)['BV']=ideal()
        event(d,0,'probe',0)['BV'].update(hit=False,group=1)
        result=S.report(d)
        self.assertEqual(result['qualified'],[1])
        self.assertFalse(result['gate']['advance'])

    def test_new_damage_elsewhere_blocks_expansion(self):
        for role,changes in [('fit',dict(hit=False)),('native',dict(hit=False)),
                ('official',dict(hit=False)),('held',dict(hit=False)),('probe',dict(hit=False)),
                ('new_same',dict(kl=.003001,delta=.001001,passes=False)),
                ('new_cross',dict(same=False,new_change=True,passes=False,group=1)),
                ('hold',dict(hit=False,damaged=True,passes=False))]:
            with self.subTest(role=role):
                d=fixture()
                event(d,4,role)['U'].update(changes)
                self.assertFalse(S.report(d)['gate']['advance'])

    def test_old_shared_overrun_and_exact_boundary(self):
        d=fixture()
        for a in S.ARMS:
            event(d,2,'new_cross')[a].update(kl=.004,delta=.002,passes=False)
        event(d,1,'new_cross')['U'].update(kl=.003,delta=.001)
        r=S.report(d)
        self.assertTrue(r['gate']['advance'])
        self.assertEqual(r['totals']['U']['local'],19)

    def test_truncated_base_never_passes_or_supplies_a_formal_kl(self):
        d=fixture()
        e=next(e for e in d['events'] if e['index']==9 and e['role']=='new_same')
        e.update(base_count=1024,base_eos=False,greedy_errors=0)
        for r in e['arms'].values():
            r.update(kl=None,delta=None,observed_kl=0.,passes=False,same=False)
        result=S.report(d)
        self.assertEqual(result['qualified'],[1,2])
        self.assertFalse(result['gate']['complete'])
        self.assertFalse(result['gate']['advance'])
        self.assertEqual(result['totals']['U']['neg']['all']['good'],199)
        self.assertEqual(result['totals']['U']['neg']['all']['valid'],199)
        self.assertEqual(result['pairs']['U vs BV']['negative']['all']['delta'],(0.,0.,0.))
        self.assertFalse(result['cases'][9]['profiles']['U']['joint'])
        e['arms']['U']['kl']=0.
        with self.assertRaises(AssertionError):
            S.report(d)

    def test_archive_replay_keeps_original_answer_and_separate_sensitivity(self):
        d=fixture()
        e=next(e for e in d['events'] if e['index']==9 and e['role']=='hold')
        e.update(archived_length=30,teacher_errors=1,teacher_gap=.008,cache_errors=1,cache_gap=.008)
        e['arms']['U'].update(delta=.002,kl=.004,passes=False)
        result=S.report(d)
        self.assertEqual(result['totals']['U']['neg']['all']['over'],1)
        self.assertFalse(result['gate']['no_added_harm'])
        self.assertEqual(result['reference_audit']['compatible'],199)
        self.assertEqual(result['reference_audit']['new_over'],0)

    def test_rejected_extra_motion_does_not_count(self):
        d=fixture()
        f=d['fit'][0][1]
        f['ratios']=[]
        for w in f['windows']:
            w.update(added=0)
        retry=dict(f['windows'][0],measured=[.002]*11,added=1,passed=False)
        f['windows'][0].update(fraction=.5)
        f['backwards']+=20
        f['windows'].insert(0,retry)
        r=S.report(d)
        self.assertEqual(r['qualified'],[2])
        self.assertFalse(r['gate']['advance'])

    def test_missing_and_duplicate_records(self):
        d=fixture()
        d['events'].pop()
        with self.assertRaises(AssertionError):
            S.report(d)
        d=fixture()
        d['events'][-1]['number']=0
        with self.assertRaises(AssertionError):
            S.report(d)

    def test_same_number_of_failures_can_hide_a_new_one(self):
        d=fixture()
        event(d,2,'hold')['U'].update(kl=.004,delta=.002,passes=False)
        event(d,3,'hold')['BV'].update(kl=.004,delta=.002,passes=False)
        r=S.report(d)
        self.assertEqual(r['totals']['U']['local'],r['totals']['BV']['local'])
        self.assertFalse(r['gate']['no_added_harm'])
        self.assertFalse(r['gate']['advance'])


if __name__=='__main__':
    unittest.main()
