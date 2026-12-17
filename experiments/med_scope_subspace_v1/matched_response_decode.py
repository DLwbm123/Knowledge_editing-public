"""Independent greedy generation. The direct-return arm has no predictive logits."""
import torch

from .amplitude_calibration_core import expert_for, logits, prepare, teacher_input
from .amplitude_calibration_decode import divergence, greedy
from .matched_response_inputs import LOCAL
from .prefix_budget150 import digest


def base_path(rt,prep,expert,base,action):
    """KL(Base || model) on each Base predictor, including its EOS when present."""
    if expert is None:
        return dict.fromkeys('ARBKM',0.)
    batch=teacher_input(rt,prep,base['ids'])
    lb=logits(rt,batch).double().log_softmax(-1)
    def kl(scale):
        lp=logits(rt,batch,expert,scale).double().log_softmax(-1)
        assert len(lp)==len(lb)==len(base['ids'])
        return float(divergence(lb,lp).mean())
    old=kl(1.)
    if not action['admit']:
        return dict.fromkeys('ARBKM',old)
    return dict(A=old,R=None,**{a:kl(g) for a,g in action['scales'].items()})


@torch.no_grad()
def decode(rt,trained,record,action):
    q=record['prompt']
    i=action['route']
    need_kl=record['group'] in LOCAL
    base=kl=None
    if need_kl or i is None:
        b=rt.generate(q)
        base=dict(raw=b['answer'],ids=b['tokens'],cap=b['at_cap'],eos=b['eos'])
    prep=prepare(rt,q)
    expert=None
    if i is None:
        assert not action['admit']
        answer=base
    else:
        expert=expert_for(rt,i)
        rt.seed(rt.by_order[i]['seed'])
        anchor=trained[i]['anchor'].to(rt.device)
        g=action['geometry']
        answer=greedy(rt,prep,expert,anchor,g,'A')
    arms=dict.fromkeys('ARBKM',answer)
    if action['admit']:
        arms['B']=greedy(rt,prep,expert,anchor,g,'B')
        for a in ('K','M'):
            arms[a]=greedy(rt,prep,expert,anchor,dict(g,scale=action['scales'][a]),'P')
        # Read only the selected training payload for R. Never feed it to generation.
        arms['R']=dict(raw=rt.by_order[i]['native']['reference'],ids=trained[i]['y']+[rt.eos],
                       cap=False,eos=True)
    if need_kl:
        kl=base_path(rt,prep,expert,base,action)
    return dict(action=digest(action),admit=action['admit'],arms=arms,base=base,kl=kl)
