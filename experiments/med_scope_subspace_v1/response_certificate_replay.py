"""Decode only distinct new multipliers once all actions have been sealed."""
import torch

from .amplitude_calibration_core import expert_for, logits, prepare, teacher_input
from .amplitude_calibration_decode import greedy, on_base_path
from .amplitude_calibration_collect import check_output


@torch.no_grad()
def replay(rt,record,old,choice,current,past):
    result={}
    for sid,action in current['actions'].items():
        k=int(sid)
        scales=action['scales']
        g=choice['actions'][sid]
        y=old[k]['y']+[rt.eos]
        a=past['experts'][sid]['arms']['A']
        p=past['experts'][sid]['arms']['P']
        check_output(a)
        check_output(p)
        if g['scale']==1.:
            assert a==p
            continue
        checks=dict(endpoint_tokens_match=p['ids']==y)
        endpoint=g['scale']
        new=scales['S']
        if new not in (1.,endpoint):
            rt.seed(rt.by_order[k]['seed'])
            prep=prepare(rt,record['prompt'])
            expert=expert_for(rt,k)
            anchor=old[k]['anchor'].to(rt.device)
            now=dict(g,scale=new)
            answer=greedy(rt,prep,expert,anchor,now,'P')
            check_output(answer)
            checks.update(new=answer,new_tokens_match=answer['ids']==y)
            if record['kind']!='T2G':
                base=past['base']
                check_output(base)
                batch=teacher_input(rt,prep,base['ids'])
                lb=logits(rt,batch).double().log_softmax(-1)
                local=on_base_path(rt,batch,lb,expert,now)
                assert abs(local['A']['kl']-past['kl'][sid]['A']['kl'])<1.e-8
                checks['kl']=local['P']
        result[sid]=checks
    return result
