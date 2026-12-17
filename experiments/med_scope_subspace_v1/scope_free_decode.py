"""Use frozen training evidence only after admission. No answer prefix, ranking or parser."""
import torch

from .amplitude_calibration_collect import check_output
from .amplitude_calibration_core import expert_for,logits,prepare,teacher_input
from .amplitude_calibration_decode import divergence,greedy
from .amplitude_calibration_inputs import inputs as original_inputs
from .matched_response_inputs import check_inputs as matched_inputs
from .prefix_budget150 import digest,read
from .scope_free_core import REG
from .scope_free_fit import folders

LOCAL=('N3','T2L','hold_ind','n5a','n5b')
INSTRUCTION="""Use the image and the supplied evidence to answer the current request. Evidence may answer only part of the request. Do not repeat the evidence unless asked. Follow the requested output format exactly. Return only the final answer.

Examples for a different picture:
Evidence: Objects are a red cup, a green book and a pen. The table is white.
Request: Prefix the table color with "Result: ".
Response: Result: white
Request: Give the number of objects as one digit.
Response: 3
Request: Give the cup color and the table color, separated by a slash.
Response: red / white
Request: If the pen is present, give the table color. Otherwise return SKIP.
Response: white
Request: If the cup is blue, give the table color. Otherwise return SKIP.
Response: SKIP

Current picture:
"""


def history(root,body,lock,summary):
    data=read(root/'decisions.json')
    assert data['reg']==REG and data['lock']==lock
    evidence=read(root/'evidence.json')
    assert digest(evidence)==summary['evidence']
    first,_,matched=folders(root)
    inputs,lease=original_inputs(first)
    newer,other=matched_inputs(matched)
    assert lease==body['legacy'] and other==body['matched']
    prior={}
    for tag,folder,rows,check in (('legacy',first,inputs,lease),('matched',matched,newer['rows'],other)):
        policies=read(folder/'decisions.json')
        completed=read(folder/'sealed.json')
        assert policies['lock']==completed['lock']==check
        assert len(policies['receipts'])==len(completed['receipts'])==len(rows)
        prior[tag]=(folder,rows,policies['receipts'],completed['receipts'])
    return dict(actions=data['receipts'],prior=prior,evidence=evidence)


def previous(ctx,r,step):
    folder,rows,policy,output=ctx['prior'][r['source']]
    n=r['position']
    past=rows[n-1]['prompt']
    assert dict(past,id=r['prompt']['id'])==r['prompt']
    choice=read(folder/'policy'/f'{n}.json')
    answer=read(folder/'decode'/f'{n}.json')
    assert digest(choice)==policy[n-1] and digest(answer)==output[n-1]
    legacy=r['source']=='legacy'
    routed=choice['routes'] if legacy else {'r0':choice['route']}
    assert routed==step['routes'], 'R0 drift'
    store={}
    for sid,d in step['decisions'].items():
        if legacy:
            old=answer['experts'][sid]['arms']
            ka=answer['kl'][sid]['A']['kl'] if sid in answer['kl'] else None
            old_geometry=choice['actions'].get(sid)
            fixed=old['B']
        else:
            old=answer['arms']
            ka=answer['kl']['A'] if answer['kl'] is not None else None
            old_geometry=choice.get('geometry')
            fixed=old['B'] if choice['admit'] else None
        if d['admit']:
            for key in ('a','b'):
                assert abs(d[key]/old_geometry[key]-1)<1.e-7
        if r['kind'] in LOCAL:
            assert ka is not None and answer['base'] is not None
        store[sid]=(old['A'],fixed,answer['base'],ka)
    return store


def new_prompt(prompt,original,evidence=None):
    # Only free-generated training text can enter the evidence field.
    content='not supplied' if evidence is None else original+' '+evidence
    q=INSTRUCTION+'Evidence: '+content+'\nRequest: '+prompt['question']+'\nResponse:'
    return dict(prompt,question=q)


def free(rt,q):
    output=rt.generate(q)
    return dict(raw=output['answer'],ids=output['tokens'],cap=output['at_cap'],eos=output['eos'])


def local_kl(rt,original,base,previous,expert,d,conditioned):
    values=dict.fromkeys('ASCF',previous)
    if d['scale']==1. and not conditioned:
        return values
    template=teacher_input(rt,prepare(rt,original),base['ids'])
    lb=logits(rt,template).double().log_softmax(-1)
    def distance(batch,writer=None,g=1.):
        lp=logits(rt,batch,writer,g).double().log_softmax(-1)
        assert lp.shape==lb.shape and len(lb)==len(base['ids'])
        return float(divergence(lb,lp).mean())
    assert abs(distance(template,expert)-previous)<1.e-7
    if d['scale']!=1.:
        values['S']=distance(template,expert,d['scale'])
    for name in 'CF':
        if name not in conditioned:
            values[name]=values['S']
        else:
            test=teacher_input(rt,prepare(rt,conditioned[name]),base['ids'])
            values[name]=distance(test)
    return values


@torch.no_grad()
def decode(rt,ctx,r,step):
    cached=previous(ctx,r,step)
    out={}
    q=r['prompt']
    for sid,decision in step['decisions'].items():
        a,fixed,base,old_kl=cached[sid]
        arms=dict.fromkeys('ASCF',a)
        kl=None
        work=['frozen_A']
        conditioned={}
        expert=None
        if decision['admit']:
            index=int(sid)
            rt.seed(rt.by_order[index]['seed'])
            expert=expert_for(rt,index)
            if decision['scale']>1:
                if fixed is not None:
                    s=fixed
                    work.append('frozen_B')
                else:
                    anchor=ctx['visual'][index]['anchor'].to(rt.device)
                    s=greedy(rt,prepare(rt,q),expert,anchor,decision,'B')
                    work.append('greedy_B')
                arms.update(S=s,C=s,F=s)
            if decision['op']:
                original=ctx['policy']['records'][index]['native']
                conditioned['C']=new_prompt(q,original)
                conditioned['F']=new_prompt(q,original,ctx['evidence'][sid])
                for tag,prompt in conditioned.items():
                    arms[tag]=free(rt,prompt)
                    work.append('free_'+tag)
        if r['kind'] in LOCAL:
            kl=local_kl(rt,q,base,old_kl,expert,decision,conditioned)
        for x in arms.values():
            check_output(x)
        out[sid]=dict(arms=arms,kl=kl,base=base,work=work)
    return out
