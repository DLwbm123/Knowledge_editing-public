"""Compare frozen and refreshed protection on one fixed short-training source."""
import time
from pathlib import Path

import numpy as np
import torch

from .analytic_mdu_qcqp5 import BLOCK, CAP, SLACK, cpu_checks, prepare, runtime_for, train_one
from .analytic_qcqp import Geometry
from .g0_t1g import digest, read, save

INDEX = 2


@torch.no_grad()
def fixed_task(runtime, hook, setup):
    from robust_objective import weights_and_value
    from span_train import terms

    batches, rows, lock = setup[:3]
    measured = [terms(runtime.runtime,hook,batch,row,lock['answer_tokens'],lock['spans'],view)
                for batch,row,view in zip(batches,rows,lock['views'],strict=True)]
    runtime.forwards += len(measured)
    runtime.budget()
    assert len(measured)==6
    native_ce, native_spans = measured[0]
    pairs = [float(.5*(native_ce+ce)+weights_and_value(native_spans,spans,1.)[1])
             for ce,spans in measured[1:]]
    return dict(mean=sum(pairs)/len(pairs),pairs=pairs,
                views=[dict(ce=float(ce),spans=spans.tolist()) for ce,spans in measured])


def check_fixed_metric():
    cpu_checks()
    factors = np.zeros((2,1,3))
    slopes = np.array([[1.,0.,0.],[0.,0.,0.]])
    metric = np.array([[1.,1.,0.]])
    geo = Geometry(factors,slopes,positive_count=1,decay=1.,ridge=1.,metric_F=metric)
    z, d, slack = np.zeros(3), np.array([1.,0.,2.]), np.array([.1,0.])
    step = geo.direct(z,d,slack)
    assert step.status == 'qcqp_certified' and geo.k == 2 and geo.constraint_basis.shape[1] == 1
    np.testing.assert_allclose(step.u,[.1,.45,2.],atol=1e-9)
    np.testing.assert_allclose(geo.scalar_null(z,d,slack)[1],[.1,0.,2.],atol=1e-9)
    print('FIXED_METRIC_PASS',flush=True)


def run(out, block, refresh):
    opened = time.monotonic()
    assert block in (5,10) and BLOCK == 40 and CAP == .001
    label = ('R' if refresh else 'F') + str(block)
    job = read(out/'job.json')
    previous = Path(job['previous'])
    panel = read(previous/'panel.json')
    train_path = previous/'train.private.json'
    assert panel['prereg']==job['parent_prereg'] and digest(train_path)==panel['train']
    item = read(train_path)[INDEX]
    archived = read(previous/f'fit{INDEX}.D.json')
    long = [a for a in archived['attempts'] if (a['start'],a['stop'])==(1,BLOCK)]
    assert tuple(a['fraction'] for a in long)==SLACK and not any(a['passed'] for a in long)
    assert all(s.get('skipped') for s in archived['trace'][:BLOCK])
    runtime = runtime_for(out,job,2400,0)
    result = train_one(runtime,item,prepare(runtime,item),out,INDEX,'D',limit=BLOCK,
                       block=block,refresh=refresh,assess=fixed_task)
    assert result['attempts'][0]['notes']==long[0]['notes'][:block]
    assert runtime.generations == 0 and max(result['terminal_kl'])<=CAP+1e-9
    result.update(label=label,wall_seconds=time.monotonic()-opened,
                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
    save(out/(label+'.json'),result)
    print('SHORT_COMPLETE',flush=True)
