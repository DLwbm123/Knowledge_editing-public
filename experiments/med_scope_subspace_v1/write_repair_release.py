"""One-way numeric export. Run only after the supervisor has finished successfully."""
import math

from .sequence_mass_data import digest, freeze, read
from .write_repair_fit import REG, IDS
from .write_repair_measure import screened

STRINGS={REG,*"""
plane modality T1G blur contrast crop noise cross_aligned cross_conflict cross_nogold
native fit practice held official probe hold new_same new_cross
accepted work_limit grid_exhausted round_limit stationary zero_normal lower_bound
zero radius optimal uncertified unreachable unavailable no_trigger active polished dual
completed stop_training_gate B C BV U
""".split()}

FIELDS=set("""
prereg training sources index records prefix tokens teacher cached ok
fit arm seconds verified forwards backwards generations attempted accepted changed
measurements rows flags questions valid triggered trigger viable joint_possible advance
u bv cap excess hard grad gv dual_sq lower radius scalar_fraction cost_ratio attribute base_med
min_margins positions relative bound_error old new
choices status trials attempt alpha local qp n retained solver active max_residual
gap complementarity stationarity radius_ratio rounding stationary parallel orthogonal
movement values max_excess min_margin passed greedy_hits
main aux number role arms hit same matches group kl delta new_change damaged passes target
runtime elapsed storage code peak stage stages reason
""".split()) | {'BV','U','A','B','C'}


def safe(obj):
    if isinstance(obj,dict):
        assert set(obj)<=FIELDS,set(obj)-FIELDS
        for v in obj.values():
            safe(v)
    elif isinstance(obj,list):
        for v in obj:
            safe(v)
    elif isinstance(obj,str):
        assert obj in STRINGS
    elif obj is not None:
        assert type(obj) in (int,float,bool) and math.isfinite(obj)


def training(root):
    prefix=read(root/'prefix.lock.json')['checks']
    fits=read(root/'fits.lock.json')
    assert len(fits['records'])==12
    result=[]
    for i in IDS:
        records=[]
        for arm in ('BV','U'):
            fit=read(root/f'fit{i}.{arm}.json')
            assert [x['step'] for x in fit['trace']]==list(range(1,161))
            records.append(dict(arm=arm,seconds=fit['seconds'],forwards=fit['forwards'],
                                attempted=len(fit['attempts']),
                                accepted=sum(w['passed'] for w in fit['attempts']),
                                changed=sum(t['applied'] for t in fit['trace'])))
        result.append(dict(index=i,prefix=prefix[str(i)],fit=records))
    return result


def export(root):
    end=read(root/'exit.json')
    assert end['code']==0
    _,t=screened(root)
    advance=t['advance']
    assert end['reason']==('completed' if advance else 'stop_training_gate')
    measurements={k:t[k] for k in ('rows','flags','advance')}
    bundle=dict(prereg=REG,training=training(root),measurements=measurements)
    stages=[(2,'fits'),(3,'trigger')]
    if advance:
        from .write_repair_correct import chosen
        from .write_repair_eval import bind
        _,_,choices=chosen(root)
        bind(root)
        result=read(root/'results.lock.json')
        assert result['paired']==digest(root/'paired.json')
        assert result['answers']==digest(root/'answers.lock.json')
        assert read(root/'answers.lock.json')['seal']==digest(root/'evaluation.lock.json')
        stats=[]
        for i in IDS:
            entry=dict(index=i,arms={})
            for arm,v in choices[i].items():
                entry['arms'][arm]={k:v[k] for k in (
                    'status','accepted','trials','forwards','backwards','generations') if k in v}
            stats.append(entry)
        bundle.update(choices=stats,**read(root/'paired.json'))
        stages.extend([(4,'choices'),(5,'results')])
    else:
        assert not any((root/name).exists() for name in
                       ('4.log','5.log','choices.lock.json','evaluation.lock.json','results.lock.json'))
    runtime=dict(end,stages=[])
    calls=[read(f) for f in root.glob('count.*.json')]
    for k,name in stages:
        lock=read(root/f'{name}.lock.json')
        done=read(root/f'{k}.exit.json')
        assert done['code']==0
        counted=[v for v in calls if v['stage']==k]
        assert counted
        record=dict(stage=k,peak=lock['peak'],**done)
        for key in ('forwards','generations'):
            record[key]=sum(v[key] for v in counted)
            assert record[key]>=lock[key]
        runtime['stages'].append(record)
    assert len(calls)>=len(stages)
    for key,limit in [('forwards',160000),('generations',1000)]:
        runtime[key]=sum(v[key] for v in runtime['stages'])
        assert runtime[key]==sum(v[key] for v in calls) and runtime[key]<=limit
    assert end['elapsed']<43200 and end['storage']<10**9
    bundle['runtime']=runtime
    safe(bundle)
    freeze(root/'anonymous.json',bundle)
    print('EXPORTED',len(bundle['training']),advance,runtime['forwards'],runtime['generations'])
