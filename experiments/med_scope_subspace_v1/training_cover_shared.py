"""Reuse immutable image-level training state; never persist a fold's gradients."""
from contextlib import contextmanager
from copy import copy

import numpy as np
import torch

from .analytic_hard_budget import make_batch
from .analytic_single_core import teacher, kl
from .directional_views_prefix import frozen_prefix
from .directional_views_run import metric_digest
from .write_repair_measure import open_case


class ImageBase:
    """Fixed initial Fisher, batches and labels shared by all pools of one image."""
    def __init__(self, root, rt, item, i):
        self.root, self.rt, self.item, self.i = root, rt, item, i
        with open_case(root,rt,item,i,[]) as base:
            self.base = base
        self.fixed = metric_digest(base.guard.initial_metric)
        assert len(base.guard.constraints)==11
        self.inputs = {}
        self.uses = 0

    @torch.no_grad()
    def extra(self, case, q):
        key=(q['id'],q['question'],q['image_sha256'],tuple(q['base_tokens']))
        if key not in self.inputs:
            assert self.rt.state_digest(case.expert.state_dict()) == self.item['initial']
            batch=make_batch(self.rt,q,'base')
            scores,y=teacher(self.rt,batch)
            assert y.tolist()==q['base_tokens'][:-1]
            target=scores.double().log_softmax(-1)
            with case.attach() as hook:
                center=float(kl(teacher(self.rt,batch,hook)[0].double(),target))
            self.inputs[key]=(batch,target,center)
        return self.inputs[key]

    @contextmanager
    def pool(self, rows):
        # Reconstruct each arm's list from scratch. No references to masked
        # prompts, previous iterates or per-candidate derivatives in its guard.
        self.rt.seed(self.item['task']['seed'])
        case=copy(self.base)
        case.pos=self.base.pos.copy()
        case.guard=copy(self.base.guard)
        case.back=case.guard.counters=dict(budget_backwards=0)
        case.put('med')
        case.guard.constraints=self.base.guard.constraints+[self.extra(case,r) for r in rows]
        assert metric_digest(case.guard.initial_metric)==self.fixed
        batches=case.pos+[c[0] for c in case.guard.constraints]
        self.uses+=1
        with frozen_prefix(self.rt, ([],[],[],batches)):
            yield case
        assert len(self.base.pos)==6 and len(self.base.guard.constraints)==11

    def parity(self, rows):
        # Direct uncached construction and reuse must be bitwise equal on
        # the first visible sparse pool, before correcting any model.
        def get(case):
            assert metric_digest(case.guard.initial_metric)==self.fixed
            z=case.put('U')
            values,gaps=case.exact()
            with case.attach():
                c=case.guard.constraints[-1]
                grad=case.guard.gradient(case.guard.value(c)).numpy()
            return [z,values,*gaps,grad]
        with open_case(self.root,self.rt,self.item,self.i,rows) as independent:
            expected=get(independent)
        with self.pool(rows) as cached:
            got=get(cached)
        assert all(np.array_equal(a,b) for a,b in zip(expected,got,strict=True))
        print('IMAGE_PARITY',self.i+1,len(got),flush=True)
