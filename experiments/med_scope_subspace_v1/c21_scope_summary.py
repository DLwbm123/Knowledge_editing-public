"""Recompute the prompt-only decisions, comparisons and stop rule without torch.

python3 -m experiments.med_scope_subspace_v1.c21_scope_summary reports/med_scope_subspace_v1_20261128
"""
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
import sys

from .counterfactual_read_summary import IDS, GEN, TRAIN, OTHER, MORE, NEG, POS, T1, N3, STRESS, SETS
from .sequence_mass_summary import paired
from .task_cone20_summary import DAMAGE, METHODS, work

REG = '1792747493b1b7794c0a49c6d09fdda15b987cf5'
GROUPS = ('P','I','D','B')
RULES = ('centered','original','raw','nearest')
RAW = METHODS + ('base',)
VARIANTS = dict(gU=('centered','U'),gBV=('centered','BV'),
                gMED=('centered','med'),gMDU=('centered','mdu'),
                old=('original','U'),uncentered=('raw','U'),single=('nearest','U'))
ALL = RAW + tuple(VARIANTS)
PAIRS = ('BV','gBV','U','gMED','gMDU','old','uncentered','single')
MAIN = 'gU'
EXPECTED = dict(native=7, fit=28, practice=7, held=14, probe=56, official=27,
                hold=7, new_same=42, new_cross=21, fresh_same=42, fresh_other=21,
                cross_conflict=8, cross_aligned=9, cross_nogold=4, owner_hold_vis=7,
                owner_n5b=7, **dict.fromkeys(T1,7))
FIELDS = set(RAW + RULES) | set("""
prereg cases source events background parity checked native selected locality max_gap decodings
runtime forwards generations elapsed peak scores routes kkt arms role hit target cap group kl same
valid base_agreed missing
""".split())


def safe(v):
    if type(v) is dict:
        assert set(v) <= FIELDS, set(v)-FIELDS
        for x in v.values():
            safe(x)
    elif type(v) is list:
        for x in v:
            safe(x)
    elif type(v) is str:
        assert v in POS+NEG+GROUPS+(REG,'cap','empty')
    elif v is not None:
        assert type(v) in (float,int,bool) and isfinite(v)


def decision(scores):
    assert len(scores)==4 and all(0<=v<=1+1.e-10 for v in scores)
    # Reverse scan to give ties B, D, I, P priority.
    return next(g for g,x in zip(reversed(GROUPS),reversed(scores)) if x==max(scores))


def choose(routes,name):
    if name in RAW:
        return name
    rule,writer = VARIANTS[name]
    part = routes[rule]
    return writer if part=='P' else ('med' if part=='I' else 'base')


def enrich(e):
    base = e['arms']
    role = e['role']
    assert set(base)==set(RAW)
    assert set(e['scores'])==set(e['routes'])==set(RULES) and 0<=e['kkt']<=1.e-8
    assert {k:decision(x) for k,x in e['scores'].items()}==e['routes']
    assert all(x+1.e-10>=b for x,b in zip(e['scores']['centered'],e['scores']['nearest']))
    assert all(e['scores']['centered'][i]==e['scores']['original'][i] for i in (0,1,3))
    negative = role in NEG
    assert negative==('valid' in e)==('base_agreed' in e)
    valid = e.get('valid',False)
    assert ('missing' in e)==(negative and not valid)
    rows = {}
    groups = {}
    for name in RAW:
        r = base[name]
        assert set(r)=={'kl','hit','group','same','target','cap'}
        assert type(r['group']) is int and 0<=r['group']<5
        assert type(r['cap']) is type(r['target']) is bool
        assert (type(r['same']) is bool if negative else r['same'] is None)
        assert (type(r['hit']) is bool if role in POS+('hold',) else r['hit'] is None)
        assert not (r['cap'] and (r['hit'] or r['same'] or r['target']))
        expected = (r['target'],r['cap'],r['same'])
        assert groups.setdefault(r['group'],expected) == expected
        assert r['kl']>=-1.e-9 if valid else r['kl'] is None
        if valid and name=='base':
            assert r['kl']==0.
        delta = r['kl']-base['med']['kl'] if valid else None
        damaged = role=='hold' and (base['med']['hit'] or base['mdu']['hit']) and not r['hit']
        changed = negative and base['med']['same'] and not r['same']
        over = valid and delta>.001
        passes = valid and not (r['cap'] or changed or damaged or over)
        rows[name] = dict(r,choice=name,delta=delta,over=over,passes=passes)
    return {a:rows[choose(e['routes'],a)] for a in ALL}


def validate(data,previous,extra):
    safe(data)
    assert data['prereg']==REG and tuple(c['source'] for c in data['cases'])==IDS
    assert previous['prereg'].startswith('de407974') and extra['prereg'].startswith('788d32ac')
    assert tuple(i+1 for i in extra['indices'])==IDS
    check = data['checked']
    assert [check[k] for k in ('native','selected','locality','decodings')]==[28,14,28,489]
    assert 0<=check['max_gap']<=1e-8
    rt = data['runtime']
    assert all(len(rt[k])==4 for k in ('elapsed','forwards','generations','peak'))
    assert max(rt['peak'])<=46*(2**30) and sum(rt['forwards'])<=100000
    assert rt['generations'][:3]==[1,0,0] and 490<=sum(rt['generations'])<=600
    assert rt['forwards'][1]==490 and rt['forwards'][2]==335+sum(c['background'] for c in data['cases'])
    assert all(v>0 for v in rt['elapsed']) and sum(rt['elapsed'])<8*3600
    rows = []
    for c in data['cases']:
        no = c['source']
        assert c['parity']<=1.e-5 and c['background']%4==0
        main = [v for v in previous['events'] if v['index']==no-1]
        more = [v for v in extra['extra'] if v['index']==no-1]
        assert len(main) in (29,30) and len(more)==14
        past = main+more
        assert len(c['events'])==len(past)+4
        counts = Counter()
        for j,item in enumerate(c['events']):
            role = item['role']
            arms = enrich(item)
            if j<len(past):
                ref = past[j]
                assert role==ref['role']
                for a in METHODS:
                    before,now = ref['arms'][a],arms[a]
                    keys = ('cap','group','kl','same','hit') if j<len(main) else ('cap','group','kl','same','target')
                    assert all(before[k]==now[k] for k in keys),(no,j,a)
                    if role in NEG:
                        assert before['passes']==now['passes'] and before['delta']==now['delta']
                    if 'matches' in before:
                        assert now['target']==before['matches']
            else:
                assert role==T1[j-len(past)]
            counts[role]+=1
            rows.append(dict(item,source=no,number=counts[role],arms=arms))
        assert sum(counts[k] for k in OTHER)==10 and sum(counts[k] for k in MORE)==9
        assert counts['probe']==8 and sum(counts[k] for k in N3)==3
    assert len(rows)==335 and Counter(e['role'] for e in rows)==EXPECTED
    assert sum(e['valid'] for e in rows if e['role'] in NEG)==166
    return rows


def take(rows,key):
    return [e for e in rows if e['role'] in SETS[key]]


def avg(vals):
    return mean(vals) if vals else None


def info(rows,arm):
    out = [r['arms'][arm] for r in rows]
    good = [v for v in out if v['kl'] is not None]
    hits = [v['hit'] for v in out if v['hit'] is not None]
    yes = [v['same'] for v in out if v['same'] is not None]
    return dict(n=len(rows),hit=sum(hits),scored=len(hits),target=sum(v['target'] for v in out),
                same=sum(yes),cap=sum(v['cap'] for v in out),processed=len(good),
                reads=Counter(v['choice'] for v in out),
                good=sum(v['passes'] for v in out),over=sum(v['over'] for v in out),
                absolute=avg([v['kl'] for v in good]),delta=avg([v['delta'] for v in good]),
                median=median(v['delta'] for v in good) if good else None,
                peak=max((v['delta'] for v in good),default=None))


def difference(rows,a,b):
    triples = [(e['arms'][a],e['arms'][b],e['arms']['med']) for e in rows]
    def count(fn):
        return sum(bool(fn(x,y)) for x,y,_ in triples)
    r = dict(n=len(rows),gain=count(lambda x,y:x['hit'] and not y['hit']),
             lost_gold=count(lambda x,y:y['hit'] and not x['hit']),
             target_up=count(lambda x,y:x['target'] and not y['target']),
             target_down=count(lambda x,y:y['target'] and not x['target']),
             new_over=count(lambda x,y:x['over'] and not y['over']),
             fixed=count(lambda x,y:y['over'] and not x['over']),
             lost_base=count(lambda x,y:y['same'] and not x['same']),
             lost_med=sum(x['group']!=y['group']==z['group'] for x,y,z in triples),
             new_cap=count(lambda x,y:x['cap'] and not y['cap']),
             loss=count(lambda x,y:y['passes'] and not x['passes']),
             recovery=count(lambda x,y:x['passes'] and not y['passes']),
             changed=count(lambda x,y:x['group']!=y['group']))
    r['harm'] = any(r[k] for k in DAMAGE)
    return r


def rate_interval(rows,a,b,field):
    """Equal source weights. Group paired observations before bootstrapping."""
    diffs = []
    for index in IDS:
        v = [r['arms'][a][field]-r['arms'][b][field] for r in rows if r['source']==index
             and r['arms'][a][field] is not None and (field!='over' or r['valid'])]
        if v:
            diffs.append(mean(v))
    return dict(n=len(diffs),bounds=paired(tuple(diffs)))


def evaluate(rows,previous):
    per = {}
    for index in IDS:
        group = [e for e in rows if e['source']==index]
        steps = work(previous['fit'][index-1][1])['extra']
        by = {}
        for arm in ALL:
            new = take(group,'probe')
            joint = (info(take(group,'retained'),arm)['hit']==5
                     and info(take(group,'same'),arm)['good']==10
                     and not difference(take(group,'general'),arm,'mdu')['lost_gold'])
            by[arm] = dict(joint=joint,steps=steps,probe=info(new,arm)['hit'],
                change=difference(new,arm,'BV'),compared=difference(new,arm,'gBV'),
                t1=info(take(group,'T1G'),arm)['hit'],general=info(take(group,'general'),arm)['hit'],
                drop=difference(take(group,'general'),arm,'mdu')['lost_gold'],
                same=info(take(group,'same'),arm),supplement=info(take(group,'same_extra'),arm))
        per[index]=by

    fixed = [e for e in take(rows,'probe') if e['arms']['U']['hit'] and not e['arms']['BV']['hit']]
    over = [e for e in take(rows,'same') if e['arms']['U']['over'] and not e['arms']['BV']['over']]
    assert len(fixed)==5 and len(over)==19
    assert {e['source'] for e in fixed}=={1,5,10,14}
    assert all(not r['arms']['med']['hit'] for r in fixed)
    points = {a:{k:info(take(rows,k),a) for k in SETS} for a in ALL}
    pairs = {b:{k:difference(take(rows,k),MAIN,b) for k in SETS} for b in PAIRS}
    intervals = {b:{k+'_'+field:rate_interval(take(rows,k),MAIN,b,field) for k,field in [
        ('probe','hit'),('general','hit'),('T1G','hit'),('same','over'),('same','passes'),
        ('same_extra','over'),('cross_conflict','target')]} for b in PAIRS}
    q = points[MAIN]
    qualified = [i for i,p in per.items() if p[MAIN]['joint'] and p[MAIN]['steps']>0
                 and p[MAIN]['compared']['gain']>0]
    conflict = q['cross_conflict']
    conditions = dict(reliable=q['retained']['hit']==35,
             retained=all(r['arms'][MAIN]['choice']=='U' and r['arms'][MAIN]['hit'] for r in fixed),
             no_loss=all(pairs[a]['general']['lost_gold']==0 for a in ('BV','gBV')),
             source_support=len(qualified)>=2,
             main_protected=not any(pairs[a]['same']['harm'] for a in ('BV','gBV')),
             extra_protected=not any(pairs[a]['same_extra']['harm'] for a in ('BV','gBV')),
             cleared=all(not r['arms'][MAIN]['over'] for r in over),
             t1=q['T1G']['hit']==28,
             conflict_off=conflict['reads']['base']>=6,
             conflict_copy=conflict['n']-conflict['target']>=6,
             blur=q['owner_hold_vis']['target']==q['owner_n5b']['target']==0)
    return dict(metrics=points,pairs=pairs,by_source=per,intervals=intervals,
                qualified=qualified,conditions=conditions,advance=all(conditions.values()),
                retained=info(fixed,MAIN),excess=info(over,MAIN),
                routes={k:{s:Counter(e['routes'][k] for e in take(rows,s)) for s in SETS}
                        for k in RULES})


def load_all(folder):
    root = Path(folder)
    def get(name):
        return json.loads((root/('MDU_'+name+'_RESULTS.json')).read_bytes())
    data, previous, extra = get('C21_SCOPE'),get('TASK_CONE20'),get('SEQUENCE_MASS')
    rows = validate(data,previous,extra)
    return data,rows,evaluate(rows,previous)


if __name__=='__main__':
    print(json.dumps(load_all(sys.argv[1])[2],indent=2,allow_nan=False))
