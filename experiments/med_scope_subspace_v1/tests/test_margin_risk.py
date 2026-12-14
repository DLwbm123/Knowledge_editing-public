"""No accelerator or data access. Counterexamples for the registered release gate."""
import unittest

from experiments.med_scope_subspace_v1 import margin_risk_summary as M


def fixture():
    events,fit,cross=[],[],[]
    for i in range(5):
        for role,count in M.EXPECTED.items():
            n=(3 if i==2 else 4) if role=='official' else count//5
            for j in range(n):
                fam=M.LEGACY[j] if role=='held' else (M.FAMILIES[j//2] if role=='probe' else None)
                if role in (*M.NEG,'style'):
                    arms={a:dict(cap=False,hit=True if role=='hold' else None,group=0,
                              kl=.01,delta=0.,same=True,new_change=False,damaged=False,passes=True)
                          for a in M.METHODS}
                else:
                    arms={a:dict(cap=False,hit=True,group=0,matches=True,
                              path=dict(prefix=1,size=1,minimum=.1)) for a in M.METHODS}
                if i<2 and role=='probe' and j==0:
                    for a in ['BV','S']:
                        arms[a].update(hit=False,group=1,matches=False)
                events.append(dict(role=role,index=i,number=j,family=fam,arms=arms))
        trials=[]
        for arm in M.ARMS:
            windows=[]
            for k in range(16):
                prop=dict(active=False,written=.03,extra=0.)
                if arm=='R' and k==0:
                    parts=[dict(error=0.)]*8
                    prop.update(active=True,extra=.002,finite_error=1.e-5,reconstruction=1.e-15,
                         solver=dict(common=.1,relative=.1,trust=.4,gap=0.,saturated=False,
                                     objective=.1,fixed=dict(objective=.2,status=0),free=dict(objective=.1,status=0),used_ray=False),
                         proposal=parts,corrected=parts)
                windows.append(dict(first=k*10+1,fraction=.9,passed=True,triggered=2,
                          tried=10,proxy=0.,proposal=prop,measured=[0.]*13))
            trials.append(dict(index=i,arm=arm,windows=windows,backwards=320,terminal=[0.]*13,
                               baseline=.1,terminal_loss=.01,seconds=100,relative_med=.05))
        fit.append(trials)
        cost=dict(delta={a:.0001 for a in M.METHODS})
        cross.append([dict(parent=p,form=q,fixed=cost,own=cost) for p in range(2) for q in range(4)])
    return dict(events=events,fit=fit,cross=cross,runtime=dict(paired_answers=1014),prereg=M.PREREG)


def event(d,i,role):
    return next(e for e in d['events'] if e['index']==i and e['role']==role)


class Gate(unittest.TestCase):
    def test_must_repair_against_both_controls(self):
        d=fixture()
        self.assertTrue(M.report(d)['gate']['advance'])
        event(d,0,'probe')['arms']['S'].update(hit=True,matches=True)
        r=M.report(d)
        self.assertTrue(r['gate']['R-BV'])
        self.assertFalse(r['gate']['advance'])

    def test_solver_exception_disclosed_without_changing_gate(self):
        d=fixture()
        active=d['fit'][0][-1]['windows'][0]['proposal']['solver']
        active['free']['status']=9
        r=M.report(d)
        self.assertEqual(r['convergence']['R_free']['exceptions'],[(1,1,9)])
        self.assertTrue(r['gate']['advance'])

    def test_rejected_move_never_counts(self):
        d=fixture()
        t=d['fit'][1][-1]
        w=t['windows'][0]
        t['windows'].insert(0,dict(w,passed=False,measured=[.002]*13))
        w.update(fraction=.5,proposal=dict(active=False,written=.03,extra=0.))
        t['backwards']+=20
        self.assertEqual(M.report(d)['qualified']['R-S'],[1])

    def test_main_damage_and_auxiliary_separation(self):
        d=fixture()
        change=dict(kl=.012,delta=.002,passes=False)
        event(d,0,'style')['arms']['R'].update(change)
        self.assertTrue(M.report(d)['gate']['advance'])
        event(d,4,'new_cross')['arms']['R'].update(change)
        self.assertFalse(M.report(d)['gate']['advance'])

    def test_old_shared_failure_vs_missing_reference(self):
        d=fixture()
        e=event(d,3,'new_same')
        for r in e['arms'].values():
            r.update(cap=True,same=False,passes=False)
        self.assertTrue(M.report(d)['gate']['advance'])
        e.update(base_count=1024)
        for r in e['arms'].values():
            r.update(delta=None,kl=None)
        self.assertFalse(M.report(d)['gate']['advance'])

    def test_delta_at_limit_and_new_violations(self):
        d=fixture()
        a=event(d,3,'hold')['arms']['R']
        a.update(delta=.001,kl=.011)
        self.assertTrue(M.report(d)['gate']['advance'])
        a.update(delta=.001000000001,kl=.011000000001,passes=False)
        self.assertFalse(M.report(d)['gate']['advance'])


if __name__=='__main__':
    unittest.main()
