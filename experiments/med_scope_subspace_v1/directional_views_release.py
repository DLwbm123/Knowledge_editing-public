"""Verify read-back and export only an explicitly limited numeric structure."""
from pathlib import Path
import json
from .g0_t1g import read,digest
from .directional_views_summary import report,ARMS,METHODS,POS,NEG


def check_public(value,sha):
    scalars = {sha,*ARMS,*POS,*NEG,'modal_record_holdout','context_record_holdout',
               'feasible_adam','qcqp_certified','fallback_scalar','numerical_error',
               'certificate_failure','inconsistent_zero_span','singular_zero_radius',
               'nonfinite_solution'}
    keys = set(ARMS)|set((
        'prereg events fit runtime cache prefix training evaluation forwards peak elapsed '
        'training_seconds eval_seconds fills reused disabled arm index caps windows seconds '
        'backwards budget_backwards before after before_pairs after_pairs first start '
        'optimizer_start optimizer_end raw estimated labels calibration_error raw_norm tries '
        'moved end fraction halved status analog fallback scalar rounding_gap predicted gap '
        'norm distance measured passed iterations primal stationarity complementarity '
        'excess_vs_bn scipy_success alpha reason role number family arms cap hit same kl '
        'delta new_change damaged passes'
    ).split())
    def walk(obj):
        if isinstance(obj,dict):
            if not set(obj)<=keys:
                raise ValueError(('Unexpected keys',sorted(set(obj)-keys)))
            for x in obj.values():
                walk(x)
        elif isinstance(obj,list):
            for x in obj:
                walk(x)
        elif isinstance(obj,str):
            if obj not in scalars:
                raise ValueError('Private string not in export schema')
        else:
            assert obj is None or isinstance(obj,(bool,int,float))
    walk(value)
    json.dumps(value,allow_nan=False)


def export(root):
    job = read(root/'job.json')
    seal = read(root/'results.lock.json')
    assert seal==dict(answers=digest(root/'answers.lock.json'),results=digest(root/'results.json'))
    assert read(root/'exit.json')['code']==0
    assert read(root/'weights.lock.json')['training']==digest(root/'train.lock.json')
    assert read(root/'eval.lock.json')['weights']==digest(root/'weights.lock.json')
    assert read(root/'evaluation.lock.json')==dict(tests=digest(root/'eval.lock.json'),
        panel=digest(root/'evaluation.private.json'))
    rec = read(root/'answers.lock.json')
    assert rec['inputs']==digest(root/'evaluation.lock.json')
    data = read(root/'results.json')
    assert data['prereg']==job['prereg']
    paths = [root/f'e{i}-{k}.private.json' for i,entries in
             enumerate(read(root/'evaluation.private.json')) for k in range(len(entries))]
    assert len(paths)==len(rec['events'])==69
    for dest,x,md in zip(paths,data['events'],rec['events'],strict=True):
        assert digest(dest)==md and read(dest)['event']==x
        assert read(dest)['seal']==rec['inputs'] and set(read(dest)['raw'])==set(ARMS)
    for i,row in enumerate(data['fit']):
        assert digest(root/f'{i}.case.lock.json')==read(root/'weights.lock.json')['cases'][i]
        for m,t in zip(METHODS,row,strict=True):
            f=root/f'{i}-{m}.fit.json'
            assert digest(f)==read(root/f'{i}.case.lock.json')['files'][m]
            assert read(f)['summary']==t
            for w in t['windows']:
                for trial in w['tries']:
                    trial.get('analog',{}).pop('detail',None)
    check_public(data,job['prereg'])
    report(data)
    return data
