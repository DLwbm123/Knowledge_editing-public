"""One-sided support learned from the training prompts, no evaluation inputs for fitting."""
from pathlib import Path
import time

import numpy as np
import torch

from .analytic_adam_rejection import runtime_for
from .decision_action import evidence, fit_response
from .decision_action_run import train_items, train_response
from .g0_t1g import digest, read, save


def limits(pos,neg):
    model=fit_response(pos,neg)
    scores=np.stack([evidence(model,v) for v in neg])
    return model,scores[:,:2].max(0)


def omission(pos,neg):
    """Calibration sensitivity only. The upstream writer saw all of the prompts."""
    scores=[]
    for i in range(len(neg)):
        subset=np.delete(neg,i,axis=0)
        m,bounds=limits(pos,subset)
        held=evidence(m,neg[i])[:2]
        scores.append((np.array(held)-bounds).tolist())
    return scores


@torch.no_grad()
def run(out):
    cfg=read(out/'job.json')
    old=Path(cfg['action'])
    assert read(old/'exit.json')['code']==0 and Path(read(old/'job.json')['parent'])==Path(cfg['parent'])
    # Only the training lock and numeric training models are read here.
    frozen=read(old/'frozen.json')
    rt=runtime_for(out,cfg,100,0)
    training=read(Path(cfg['parent'])/'job.json')
    entries=[]
    for tag,owner,positive,negative,weights in train_items(training):
        meta=frozen['owners'][tag]
        assert meta['owner']==owner and meta['state']==digest(weights)
        source=old/(tag+'.private.npz')
        assert digest(source)==meta['model']
        state=torch.load(weights,map_location='cpu',weights_only=True)
        expert=rt.expert(owner,state)
        x=np.stack([train_response(rt,r,expert) for r in positive+negative])
        n=len(positive)
        model,bounds=limits(x[:n],x[n:])
        pred=np.array([evidence(model,v)[0] for v in x])
        with np.load(source,allow_pickle=False) as initial:
            error=max([float(np.max(np.abs(initial[k]-model[k]))) for k in
                       ('low','axis','scale','centroid','midpoint','positive_norm','negative_norm','weights')]
                      +[float(np.max(np.abs(initial['scores']-pred))),
                        float(abs(bounds[0]-meta['max_neg'])),abs(float(pred[:n].min())-meta['min_pos'])])
        assert error<=1e-6
        entries.append(dict(phase=tag[0],index=int(tag[2:])+1,n=len(negative),
                            coordinate=float(bounds[0]),amplitude=float(bounds[1]),
                            omission=omission(x[:n],x[n:]),max_error=error))
        print('CHECKED',tag,flush=True)
    assert len(entries)==10 and rt.forwards==90 and not rt.generations
    training_lock=dict(limits=entries,forwards=rt.forwards,generations=rt.generations,
                       peak_reserved=torch.cuda.max_memory_reserved(),seconds=time.time()-cfg['started'])
    save(out/'training.json',training_lock)
    save(out/'lock.json',dict(digest=digest(out/'training.json')))
    print('FROZEN',len(entries),flush=True)
