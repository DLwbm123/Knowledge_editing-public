"""Export anonymous counters and numerical decisions after both stages have closed."""
from collections import Counter
import math
import re

from .sequence_mass_data import PREREG, bound, digest, freeze, read, trigger, edit_sequence
from .sequence_mass_summary import report

ARMS=('med','mdu','BV','U')
ROLES={'fresh_same','fresh_other','cross_aligned','cross_conflict','cross_nogold',
       'owner_hold_vis','owner_n5b'}
FIELDS=set(ARMS)|set("""
prereg indices main extra runtime elapsed storage peak train_seconds eval_seconds
train_forwards eval_forwards generations existing additional removed reconstructed
index number role info arms target group cap same delta kl passes new_change damaged
values candidate anchor required length fork critical valid tied accepted verified
log_tau cost old projected error shared forwards errors costs
""".split())


def schema(x):
    """Whitelist all keys and strings, not merely the absence of path separators."""
    if type(x) is dict:
        for k,v in x.items():
            assert k in FIELDS or re.fullmatch(r'[0-9]{1,2}(-[0-9]{1,2})?',k),k
            schema(v)
    elif type(x) is list:
        for y in x:
            schema(y)
    elif type(x) is str:
        assert x==PREREG or x in ROLES
    elif x is not None:
        assert type(x) in (bool,int,float) and math.isfinite(x)


def verify(path,expected,seal,i,j,y,raw=None):
    assert digest(path)==expected
    v=read(path)
    assert v['seal']==seal and (v['index'],v['number'])==(i,j)
    if raw is None:
        raw=v['raw']
    else:
        assert not v['raw']
    info=dict(v['info'])
    assert info['target']=={a:raw[a]['tokens']==y for a in ARMS}
    fires=[a for a in ('U','mdu') if trigger(y,raw['BV']['tokens'],raw[a]['tokens'])]
    assert info.pop('fired')==fires and set(fires)==set(info['values'])
    assert set(v['actual'])=={a for a,z in info['values'].items() if z['accepted']}
    for a,z in info['values'].items():
        assert z['length']==len(y) and 0<=z['fork']<len(y)
        assert z['accepted']==(z['valid'] and z['required']<=z['candidate'])
        if 'cost' in z:
            assert z['cost']['error']<1e-9
            assert abs(z['cost']['old']-info['costs']['BV'])<1e-9
        if z['accepted']:
            assert z['verified'] and v['actual'][a]['tokens']==y and v['actual'][a]['eos']
    return raw,info


def extra_row(i,j,e,raw,info):
    role=e['role']
    assert role in ROLES
    hist=e['row']['base_tokens']
    costs=info.get('costs')
    assert bool(costs)==(1<len(hist)<1024)
    levels={}
    seqs={a:tuple(raw[a]['tokens']) for a in ARMS}
    arms={}
    for a,t in seqs.items():
        assert len(t)<=128 and (len(t)==128 or raw[a]['eos'])
        cap=len(t)>=128
        same=bool(not cap and list(t)==hist)
        change=arms['med']['same'] and not same if a!='med' else False
        d=costs[a]-costs['med'] if costs else None
        arms[a]=dict(target=info['target'][a],group=levels.setdefault(t,len(levels)),
           cap=cap,same=same,new_change=change,damaged=False,
           kl=costs[a] if costs else None,delta=d,
           passes=d is not None and d<=.001 and not cap and not change)
    return dict(index=i,number=j,role=role,arms=arms,info=info)


def export(root):
    job,old,ids=bound(root)
    finish=read(root/'exit.json')
    assert finish['code']==0 and finish['elapsed']<=16*3600 and finish['storage']<10**9
    assert all(read(root/f'{n}.exit.json')['code']==0 for n in (3,4))
    fit=read(root/'fits.lock.json')
    assert fit['inputs']==digest(root/'train.lock.json') and not fit['generations']
    assert len(fit['records'])==2*len(ids)
    for r in fit['records']:
        i,a=r['index'],r['arm']
        assert i in ids and a in ('BV','U')
        assert read(old/f'check{i}.{a}.json')['fingerprint']==r['fingerprint']
        assert digest(root/f's{i}.{a}.pt')==r['state']
        assert digest(root/f'fit{i}.{a}.json')==r['trial']
    data=read(root/'audit.json')
    ev=read(root/'evaluation.lock.json')
    seal=digest(root/'evaluation.lock.json')
    lock=read(root/'answers.lock.json')
    runtime=read(root/'results.lock.json')
    assert ev['fits']==digest(root/'fits.lock.json') and ev['history']==digest(old/'answers.lock.json')
    assert ev['stress']==digest(root/'stress.private.json')
    assert lock['evaluation']==seal and runtime['answers']==digest(root/'answers.lock.json')
    extras=read(root/'stress.private.json')
    main,pressure={},[]
    needed={(i,j) for i,j,u,m in data['switches'] if i in ids and (u or m)}
    for i in ids:
        y=edit_sequence(read(old/f'e{i}-0.private.json'))
        for j0,receipt in lock['main'][str(i)].items():
            j=int(j0)
            saved=read(old/f'e{i}-{j}.private.json')
            _,result=verify(root/f'r{i}-{j}.private.json',receipt,seal,i,j,y,saved['raw'])
            main[f'{i}-{j}']=result
            needed.remove((i,j))
        for j,e in enumerate(extras[str(i)]):
            assert e['number']==j
            raw,info=verify(root/f'x{i}-{j}.private.json',lock['extra'][f'{i}-{j}'],seal,i,j,y)
            pressure.append(extra_row(i,j,e,raw,info))
    assert not needed and len(pressure)==len(lock['extra'])==ev['existing']+ev['additional']
    assert len(pressure)+sum(ev['removed'].values())==14*len(ids)
    rt=dict(elapsed=finish['elapsed'],storage=finish['storage'],
            peak=max(fit['peak'],runtime['peak']),train_seconds=fit['elapsed'],eval_seconds=runtime['elapsed'],
            train_forwards=fit['forwards'],eval_forwards=runtime['forwards'],generations=runtime['generations'],
            existing=ev['existing'],additional=ev['additional'],removed=ev['removed'],reconstructed=len(fit['records']))
    public=dict(prereg=PREREG,indices=ids,main=main,extra=pressure,runtime=rt)
    schema(public)
    result=report(read(old/'anonymous.json'),data,public)
    freeze(root/'anonymous.json',public)
    freeze(root/'decision.json',dict(flags=result['flags'],qualified=result['qualified'],
           advance=result['advance'],file=digest(root/'anonymous.json')))
    return result['flags']
