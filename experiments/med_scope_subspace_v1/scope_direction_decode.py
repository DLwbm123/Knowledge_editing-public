"""Execute only missing actions after the decision ledger has been sealed."""
import torch

from .amplitude_calibration_collect import check_output
from .amplitude_calibration_core import expert_for, logits, prepare
from .amplitude_calibration_decode import greedy
from .prefix_budget150 import digest, read
from .scope_direction_policy import first, prior_action
from .scope_factorial_decode import measured
from .scope_factorial_math import solve
from .scope_pivot_decode import with_head


@torch.no_grad()
def decode(rt,ctx,r,j,action):
    old = prior_action(ctx,r,j)
    previous = read(ctx['prior']/'decode'/f'{j}.json')
    assert digest(previous)==ctx['archive'][j-1]
    assert previous['action']==digest(old)==action['prior']
    assert previous['binding']==old['binding'] and action['routes']==old['routes']
    assert set(action['decisions'])==set(previous['outcomes'])
    outcomes = {}
    prep = None
    for sid,entry in action['decisions'].items():
        d = old['decisions'][sid]
        last = previous['outcomes'][sid]
        local = last['kl'] is not None
        chosen = set(entry['choice'].values())
        head = sorted(chosen.intersection('KP'))
        need_b = 'B' in chosen
        arms = {'A':last['arms']['A']}
        work = ['old_A']
        for name,wanted in (('B',need_b),('Y',bool(head))):
            if wanted and name in last['arms']:
                arms[name] = last['arms'][name]
                work.append('old_'+name)
        delta = {}
        path = None
        recalc = False
        if local:
            path = dict(A=last['kl']['A'])
            recalc = ((need_b and 'B' not in arms)
                      or any(x not in last['audit']['deltas'] for x in head))
            if not recalc:
                delta = {k:last['audit']['deltas'][k] for k in head}
                if head:
                    path['Y'] = path['A']+delta[head[0]]
                if need_b:
                    path['B'] = last['kl']['B']
        audit = dict(same_B=None,first=None,suffix=None,length=last['audit']['length'])
        if head or need_b:
            i = int(sid)
            bank = ctx['bank'][i]
            target = bank['y']+[rt.eos]
            assert d['hard'] and d['suffix'] and target[0]==d['b0']!=d['a0']==arms['A']['ids'][0]
            if recalc or (need_b and 'B' not in arms) or (head and 'Y' not in arms):
                rt.seed(rt.by_order[i]['seed'])
                expert = expert_for(rt,i)
                if prep is None:
                    prep = prepare(rt,r['prompt'])
                anchor = bank['anchor'].to(rt.device)
                geom = dict(a=d['a'],b=d['b'],scale=d['ratio'])
                if need_b and 'B' not in arms:
                    arms['B'] = greedy(rt,prep,expert,anchor,geom,'P')
                    work.append('new_B')
                dist = {}
                if head:
                    batch,a,u = first(rt,prep,expert,target[0],d['ratio'])
                    b = logits(rt,batch)[0].double().softmax(0).cpu()
                    dist,cost,_,_ = solve(b,a,u,target[0])
                    assert all(abs(cost[k]-d['cost'][k])<1.e-9 for k in 'KP')
                    if 'Y' not in arms:
                        _,y = with_head(rt,lambda:greedy(rt,prep,expert,anchor,geom,'A'),
                                        0,d['a0'],dist[head[0]])
                        arms['Y'] = y
                        work.append('new_Y')
                if recalc:
                    path,delta = measured(rt,prep,last['base'],expert,d,path['A'],dist,head,need_b)
                    work.append('new_path')
            if head:
                audit.update(first=arms['Y']['ids'][0]==target[0],suffix=arms['Y']['ids']==target)
                assert audit['first']
            if need_b:
                assert arms['B']['ids'][0]==target[0]
                if head:
                    audit['same_B'] = arms['B']['ids']==arms['Y']['ids']
        for answer in arms.values():
            check_output(answer)
        if local:
            assert set(path)==set(arms) and set(delta)==set(head)
            assert len(last['base']['ids'])==audit['length']
        audit.update(deltas=delta)
        outcomes[sid] = dict(arms=arms,base=last['base'],kl=path,audit=audit,work=work)
    return dict(outcomes=outcomes)
