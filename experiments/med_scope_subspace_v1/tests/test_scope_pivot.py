"""Numerical and protocol-level checks without any private data."""
import unittest
from types import SimpleNamespace
import torch

from ..scope_pivot_fit import unit,solve as fit,scores,competition
from ..scope_pivot_math import kl,lift,margin,segment,solve
from ..scope_pivot_policy import gates
from ..scope_pivot_decode import first_split,with_head


def v(x):
    return torch.tensor(x,dtype=torch.float64)


class PivotChecks(unittest.TestCase):
    def test_dual_distance_matches_direct_whitening(self):
        gen=torch.Generator().manual_seed(27)
        x=unit(torch.randn(9,20,dtype=torch.float64,generator=gen))
        groups=[(0,5),(5,7),(7,9)]
        f=fit(x,groups)
        f['center']=v([0]*20)
        d=torch.cat([x[i:j]-x[i:j].mean(0) for i,j in groups])
        w=torch.linalg.inv(torch.eye(20)+d.T@d/(d.square().sum()/9))
        expected=x@w@x.T
        z=expected.diag().sqrt()
        actual=torch.stack([scores(f,r)[1] for r in x])
        torch.testing.assert_close(actual,expected/(z[:,None]*z[None,:]))
        f.update(own={1:0},against={1:[5,6,7,8]})
        self.assertTrue(competition(f,x[0],1)['Q']['admit'])
        self.assertFalse(competition(f,x[6],1)['Q']['admit'])

    def test_pooling_and_scalar_checks(self):
        gen=torch.Generator().manual_seed(212)
        used=0
        for _ in range(100):
            b,a,u=torch.randn(3,9,generator=gen,dtype=torch.float64).softmax(1)
            if a.argmax()==u.argmax():
                continue
            y=int(u.argmax())
            p,info=solve(b,a,u)
            self.assertEqual(int(p.argmax()),y)
            self.assertGreater(margin(p,y),-1.e-10)
            self.assertLessEqual(info['delta']['P'],info['delta']['K']+1.e-10)
            line=segment(b,a,u,y)
            t=torch.linspace(0,1,501,dtype=b.dtype)
            trial=(1.-t[:,None])*a+t[:,None]*u
            no=trial.clone()
            no[:,y]=0
            feasible=trial[trial[:,y]>=1.0001*no.max(1).values]
            if len(feasible):
                bound=(b*(b.log()-feasible.log())).sum(1).min()
                self.assertLessEqual(kl(b,line),float(bound)+1.e-10)
                self.assertLessEqual(kl(b,p),kl(b,line)+1.e-10)
            used+=1
        self.assertGreater(used,70)

    def test_unchanged_base_if_already_correct_and_infeasible_segments(self):
        base=v([.1,.3,.6])
        a=v([.75,.2,.05])
        u=v([.25,.3749999,.3750001])
        p,s=solve(base,a,u)
        torch.testing.assert_close(p,base)
        self.assertTrue(s['ok']['P'])
        self.assertGreaterEqual(margin(lift(base,a,2),2),-1.e-12)
        self.assertIsNone(segment(base,v([.1,.65,.25]),u,2))

    def test_shared_acceptance(self):
        z=gates(True,False,True,False,True)
        self.assertTrue(z['NM'] and not z['QM'] and z['Qtry'])
        self.assertFalse(gates(False,False,False,True,False)['Qtry'])
        a=dict(ids=[1,5,2])
        b=dict(ids=[1,2],cap=False,eos=True)
        self.assertEqual(first_split(a,b),1)
        self.assertIsNone(first_split(a,dict(b,cap=True)))

    def test_logit_hook_one_call_and_no_persistent_state(self):
        model=torch.nn.Identity()
        rt=SimpleNamespace(model=SimpleNamespace(get_output_embeddings=lambda:model))
        def run():
            return dict(ids=[int(model(torch.tensor([[[2.,1.,0.]]])).argmax()) for _ in range(3)])
        _,out=with_head(rt,run,1,0,v([.1,.1,.8]))
        self.assertEqual(out['ids'],[0,2,0])
        self.assertEqual(run()['ids'],[0,0,0])

    def test_shortcut_and_single_pivot_are_separate_comparisons(self):
        from ..scope_pivot_summary import dispatch
        z=dict(ok=dict(P=True,K=False))
        row=dict(gate=gates(True,False,False,True,True),pivot=z)
        self.assertEqual(dispatch(row,'QP'),('M',None))
        self.assertEqual(dispatch(row,'QK'),('M',None))
        self.assertEqual(dispatch(row,'NP'),('P','P'))
        self.assertEqual(dispatch(row,'P'),('P','P'))
        self.assertEqual(dispatch(row,'K'),('A',None))
        row.update(gate=gates(False,False,True,False,True))
        self.assertEqual(dispatch(row,'P'),('A',None))
        self.assertEqual(dispatch(row,'NP'),('P','P'))
        z['ok']['K']=True
        self.assertEqual(dispatch(row,'NK'),('P','K'))

    def test_different_failure_signals_do_not_cancel(self):
        from ..scope_pivot_summary import ARMS,protection
        start=dict(kl=0.,same_base=True,same_base_text=True,same_a=True,copied=False,source_hit=False)
        def unit(i,v):
            return dict(image=i,input=i,selected=i,edit=i,visual=True,gate={},
                        arms={k:dict(start,**v) if k=='QP' else start for k in ARMS})
        rows=[unit(1,dict(kl=.001)),unit(2,dict(same_base=False)),unit(3,dict(source_hit=True))]
        r=protection(rows,'new_ind')['arms']['QP']
        self.assertEqual(r['over'],0)
        self.assertEqual(r['source_hit']['added'],1)
        self.assertFalse(r['passed'])
        self.assertTrue(protection(rows[:1],'new_ind')['arms']['QP']['passed'])
        self.assertFalse(protection(rows[2:],'new_ind')['arms']['QP']['passed'])
        self.assertTrue(protection(rows[2:],'cross_aligned')['arms']['QP']['passed'])
        self.assertFalse(protection([unit(1,dict(kl=.00100001))],'cross_aligned')['arms']['QP']['passed'])
