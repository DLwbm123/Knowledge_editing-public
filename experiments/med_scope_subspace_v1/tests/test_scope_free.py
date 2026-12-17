import unittest
import torch

from ..scope_free_core import admissible,operation,similarity,thresholds,words
from ..scope_free_decode import new_prompt


class FreeScopeTests(unittest.TestCase):
    def test_disk_guard_only_retries_a_disappearing_temporary_file(self):
        import subprocess
        from types import SimpleNamespace
        from unittest.mock import patch
        from ..scope_free_queue import stable_usage
        def fail(reason):
            return subprocess.CompletedProcess([],1,'',reason)
        ok=subprocess.CompletedProcess([],0,'120 .','')
        disk=SimpleNamespace(free=10*2**30)
        with patch('os.stat',return_value=SimpleNamespace(st_dev=1)), patch('shutil.disk_usage',return_value=disk), \
                patch('subprocess.run') as run,patch('time.sleep'):
            run.side_effect=[fail('du: ./1.tmp: No such file or directory'),ok]
            self.assertEqual(stable_usage('.'),120)
            for message in ('du: ./1.json: No such file or directory','du: ./1.tmp: Permission denied'):
                run.side_effect=[fail(message),ok]
                with self.assertRaises(subprocess.CalledProcessError):
                    stable_usage('.')
            run.side_effect=[subprocess.CompletedProcess([],0,'2000000000 .','')]
            with self.assertRaises(AssertionError):
                stable_usage('.')

    def test_directed_nonnegative_ray_reconstruction(self):
        stats=dict(center=torch.zeros(2,dtype=torch.float64),
                   idfs=dict(words={'red':1.,'green':3.},pieces={1:1.,2:3.}))
        s=dict(words=['red','green'],pieces=[1,2],vectors=torch.eye(2))
        q=dict(words=['red'],pieces=[1],vectors=torch.tensor([[1.,0.]]))
        partial=similarity(s,q,stats)
        self.assertEqual(partial['context'],.25)
        # Red and green share the bigram re. The lexical channel retains it.
        self.assertAlmostEqual(partial['score'],.25+.375/(7*11))
        neg=dict(q,vectors=torch.tensor([[-1.,0.]]))
        self.assertEqual(similarity(s,neg,stats)['context'],0.)
        self.assertEqual(similarity(q,s,stats)['score'],1.)
        self.assertEqual(words('A，脑图?'),['a','脑','图'])

    def test_threshold_transfer_and_boundary(self):
        floor,t=thresholds({1:{'class':'a','negative':[.4]*525+[.7]},
                            2:{'class':'a','negative':[]},3:{'class':'b','negative':[]}})
        self.assertEqual(floor,.4)
        self.assertEqual(t,{1:.7,2:.7,3:.4})
        m=dict(valid=True,score=.7)
        self.assertEqual(admissible(True,m,t[2]),'question')
        self.assertEqual(admissible(False,m,t[3]),'image')
        self.assertEqual(admissible(True,m,t[3]),'accept')

    def test_extra_operator_only_and_no_forced_answer(self):
        ref='How many dots?'
        self.assertFalse(operation(ref,'Please answer: '+ref))
        self.assertTrue(operation(ref,'Give a single digit. '+ref))
        question=dict(question='What color is the cup?',id='x')
        empty=new_prompt(question,'Stored query')
        filled=new_prompt(question,'Stored query','Some evidence')
        self.assertNotIn('Some evidence',empty['question'])
        self.assertIn('Stored query Some evidence',filled['question'])
        self.assertEqual(empty['question'].split('Current picture:')[0],
                         filled['question'].split('Current picture:')[0])
        self.assertTrue(filled['question'].endswith('Request: What color is the cup?\nResponse:'))

    def test_combination_needs_both_branches_and_uses_image_weights(self):
        import numpy as np
        from ..scope_free_evaluate import ARMS,estimate,question_pairs
        def row(i,p,pass_edit):
            arms={k:dict(ok=p or (pass_edit and k=='F')) for k in ARMS}
            return dict(image=i,edit=i,pair=i,positive=p,op=True,admit=True,
                        arms=arms,pair_text={k:int(v['ok']) for k,v in arms.items()})
        cases=[row(i,p,i==1) for i in (1,2) for p in (True,False)]
        j=question_pairs(cases)
        self.assertFalse(j[0]['arms']['C']['ok'])
        self.assertTrue(j[0]['arms']['F']['ok'])
        pct,rep=estimate(j,{1:0,2:1},np.array([[2,0],[1,1],[0,2]]))
        self.assertEqual(pct[-1]-pct[-2],50.)
        np.testing.assert_allclose(rep[:,-1]-rep[:,-2],[100.,50.,0.])

    def test_no_hidden_kl_violation_when_answer_is_unchanged(self):
        from ..scope_free_summary import locality
        from ..scope_free_evaluate import ARMS
        a=dict(kl=.030,same_base=True,same_base_text=True,copied=False,source_hit=False)
        event=dict(image=1,input=1,edit=1,selected=1,reason='accept',admit=True,op=False,
                   arms={k:dict(a,kl=.032 if k=='F' else .030) for k in ARMS})
        audit=locality([event],'hold_ind')
        self.assertFalse(audit['arms']['F']['passed'])
        self.assertEqual(audit['arms']['F']['over'],1)
        self.assertTrue(audit['arms']['S']['passed'])
