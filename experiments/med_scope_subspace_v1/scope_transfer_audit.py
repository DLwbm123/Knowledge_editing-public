"""Check the first failed binding, then replay the 35 originals without a gate."""
from pathlib import Path

import cv2

from .analytic_adam_rejection import runtime_for
from .analytic_decision import decode
from .decision_action_run import branch_decode, deploy_inputs, verify_choice
from .g0_t1g import digest, save
from .response_support_replay import support_selector
from .scope_transfer import checkpoint, inputs, locked_panel, model_arrays


def mismatch(x,y):
    stop = None if len(x)==len(y) else min(len(x),len(y))
    return next((n for n,(a,b) in enumerate(zip(x,y)) if a!=b),stop)


def audit(root):
    out = root/'audit'
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    job,action,_,frozen,cuts = inputs(root)
    rt = runtime_for(out,job,8,60)
    panel = locked_panel(rt,root)
    # First observed stop was event 73 in the immutable query order.
    first = panel[72]
    tag = first['tag']
    assert first['kind']=='unused' and first['family']=='original'
    expert,_ = checkpoint(rt,first,first['state'])
    params = model_arrays(action/(tag+'.private.npz'),frozen['owners'][tag]['model'])
    samples = {}
    row = deploy_inputs(first['row'])
    for limit in (1024,128):
        rt.runtime.generation_config['max_new_tokens'] = limit
        samples['b'+str(limit)] = decode(rt,row,None)
    samples['e'] = decode(rt,row,expert)
    actual,trace,decision = branch_decode(rt,row,expert,params,frozen,
                                          selector=support_selector(cuts[tag]['coordinate']))
    save(out/'probe.private.json',dict(answers=samples,full=actual,trace=trace,decision=decision))
    for k,x in (('old_base',first['base']),('old_end',first['end']),*samples.items()):
        print(k,'length',len(x['tokens']),'base_diff',mismatch(x['tokens'],first['base']['tokens'][:128]),
              'end_diff',mismatch(x['tokens'],first['end']['tokens']),'trace_diff',
              *[mismatch(x['tokens'][:len(trace)],t) for t in zip(*trace)],flush=True)
    verify_choice(actual,trace,decision,samples['b1024'],samples['e'])
    assert samples['e']['tokens']==first['end']['tokens']
    assert samples['b128']['tokens']==samples['b1024']['tokens'][:128]
    print('LIVE_VERIFIED',flush=True)

    rt.runtime.generation_config['max_new_tokens'] = 1024
    checks = []
    for v in panel:
        if v['family']!='original':
            continue
        key = v['key']
        output = out/(key+'.base.private.json')
        fresh = samples['b1024'] if key==first['key'] else decode(rt,deploy_inputs(v['row']),None)
        save(output,dict(binding=rt.base_binding(v['row']),raw=fresh))
        same = v['base']['tokens']==fresh['tokens']
        print('PREFIX',key,int(same),len(fresh['tokens']),flush=True)
        checks.append(dict(key=key,kind=v['kind'],same=same,
                           first=mismatch(v['base']['tokens'],fresh['tokens']),binding=digest(output)))
    save(out/'audit.json',dict(records=checks,locked=digest(root/'paired.lock.json'),
                               forwards=rt.forwards,generations=rt.generations))
    print('AUDIT_COMPLETE',len(checks),sum(not r['same'] for r in checks),flush=True)


if __name__=='__main__':
    audit(Path.cwd())
