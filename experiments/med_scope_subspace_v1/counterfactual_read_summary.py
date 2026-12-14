"""Recompute the frozen read-in screen from the anonymous JSON with Python 3."""
from collections import Counter
from math import isfinite
from statistics import median, mean
from pathlib import Path
import json
import sys

REG = 'e8e9d07c1be9a069be65cb7b14cacc94db8f7dd2'
IDS = (1,2,3,4,5,10,14)
T1 = ('blur','contrast','crop','noise')
N3 = ('cross_conflict','cross_aligned','cross_nogold')
STRESS = N3+('owner_hold_vis','owner_n5b')
OTHER = ('hold','new_same','new_cross')
MORE = ('fresh_same','fresh_other')
GEN = ('probe','held','official')
TRAIN = ('native','fit','practice')
POS = TRAIN+GEN+T1
NEG = OTHER+MORE+STRESS
ARMS = ('MED','MDU',*[k+str(l) for l in (13,21,29) for k in 'XCF'])
ALIGN = [a for a in ARMS if a[0] in 'XC']
SETS = {**{x:(x,) for x in POS+NEG},'T1G':T1,'N3':N3,'stress':STRESS,'general':GEN,
        'same':OTHER,'same_extra':MORE,'retained':('native','fit')}
NUM = set("""
pool aux_overlap text_overlap train_forwards test_forwards generations elapsed peak
cases source events extra_forwards parity matched checks ridge dual_error fold_error
rank pos_max neg_max pred size error cosine component align prereg counts role
""".split())|set(POS+NEG+ARMS)


def safe(v):
    if type(v) is dict:
        assert set(v)<=NUM
        for z in v.values():
            safe(z)
    elif type(v) is list:
        for z in v:
            safe(z)
    elif type(v) is str:
        assert v in POS+NEG or v==REG
    else:
        assert type(v) in (float,int) and isfinite(v)


def validate(data):
    safe(data)
    assert data['prereg']==REG and data['pool']>=4
    cases = data['cases']
    assert tuple(c['source'] for c in cases)==IDS and data['generations']==0
    assert data['train_forwards']==441 and data['train_forwards']+data['test_forwards']<=3000
    assert not data['aux_overlap'] and not data['text_overlap']
    all_events = [e for c in cases for e in c['events']]
    assert len(all_events)==335 and Counter(e['role'] for e in all_events)==data['counts']
    assert [data['counts'][k] for k in N3]==[8,9,4]
    assert data['test_forwards']==len(all_events)-42+sum(c['extra_forwards'] for c in cases)
    for c in cases:
        counts = Counter(e['role'] for e in c['events'])
        expected = dict(native=1,fit=4,practice=1,probe=8,held=2,hold=1,new_same=6,new_cross=3,
                        fresh_same=6,fresh_other=3,owner_hold_vis=1,owner_n5b=1,**dict.fromkeys(T1,1))
        assert counts['official'] in (3,4) and sum(counts[k] for k in N3)==3
        assert {k:n for k,n in counts.items() if k not in N3+('official',)}==expected
        assert c['parity']<1.e-4 and set(c['checks'])==set(ARMS[2:]) and 0<=c['matched']<=4
        for x in c['checks'].values():
            assert 0<x['rank']<=12 and max(x['dual_error'],x['fold_error'])<1e-8
        for e in c['events']:
            assert set(e['pred'])==set(ARMS) and set(e['align'])==set(ALIGN)
            assert e['pred']['MED']['error']==0
            for p in e['pred'].values():
                assert p['size']>=0 and abs(p['cosine'])<=1.0000001
                r = p['size']/e['pred']['MED']['size']
                assert abs(p['component']-r*p['cosine'])<1e-7
                assert abs(p['error']**2-(r*r+1-2*p['component']))<1e-7
    return all_events


def select(events,keys):
    return [e for e in events if e['role'] in keys]


def metric(e,arm):
    return e['pred'][arm]['error' if e['role'] in POS else 'size']


def ok(e,arm):
    return metric(e,arm)<=.5


def group(events,a):
    if not events:
        return dict(n=0,passed=0)
    return dict(n=len(events),passed=sum(ok(e,a) for e in events),
                median=median(metric(e,a) for e in events),
                size=median(e['pred'][a]['size'] for e in events),
                component=median(e['pred'][a]['component'] for e in events),
                cosine=median(e['pred'][a]['cosine'] for e in events))


def separation(pos,neg):
    # Empirical score separation. No threshold is transmitted to any operator.
    gap = min(pos)-max(neg)
    zero = sum(p>max(neg) for p in pos)
    options = [(sum(p>cut for p in pos),sum(n>cut for n in neg))
               for cut in [float('-inf'),*sorted(set(pos+neg))]]
    tp,fp = max(options,key=lambda k:(k[0]*len(neg)-k[1]*len(pos),-k[1]))
    return dict(gap=gap,zero_fp_tp=zero,best_tp=tp,best_fp=fp,
                best_balanced=.5*(tp/len(pos)+1-fp/len(neg)),
                auc=mean((x>y)+.5*(x==y) for x in pos for y in neg))


def profile(events,a):
    result = {k:group(select(events,roles),a) for k,roles in SETS.items()}
    result['joint'] = result['T1G']['passed']>=3 and result['stress']['passed']>=3
    def size(keys):
        return [e['pred'][a]['size'] for e in select(events,keys)]
    for name,left,right in [('image',T1,STRESS),('text',GEN,OTHER)]:
        result[name] = separation(size(left),size(right))
    return result


def paired(events,arm,ref):
    return dict(gained=sum(ok(e,arm) and not ok(e,ref) for e in events),
                lost=sum(ok(e,ref) and not ok(e,arm) for e in events))


def summary(data):
    events = validate(data)
    cases = data['cases']
    result = {}
    for a in ARMS:
        table = profile(events,a)
        table.pop('joint')
        by = {c['source']:profile(c['events'],a) for c in cases}
        joint = [k for k,v in by.items() if v['joint']]
        gates = dict(native_fit=table['retained']['passed']==35,probe=table['probe']['passed']>=42,
                     t1g=table['T1G']['passed']>=21,pressure=table['stress']['passed']>=25,
                     conflict=table['cross_conflict']['passed']>=6,multiple=len(joint)>=4)
        result[a] = dict(groups=table,per_source=by,joint=joint,checks=gates)
    align = {}
    for k in ALIGN:
        def values(keys):
            return [e['align'][k] for e in select(events,keys)]
        align[k] = dict(medians={key:median(values(roles)) for key,roles in SETS.items()},
                        same_question=separation(values(T1),values(N3)),
                        same_image=separation(values(GEN),values(OTHER)))
    changes = {}
    for arm,ref in [('F21','X21'),('C21','X21'),('F21','C21'),('F21','MED')]:
        changes[arm+'-'+ref] = {k:paired(select(events,roles),arm,ref) for k,roles in SETS.items()}
    # Exploratory signed component along the original effective write direction.
    signed = {}
    for a in ARMS:
        failed = [e['pred'][a] for e in events if e['role']=='probe' and not ok(e,a)]
        opposite = [p for p in failed if p['component']<0]
        conflict = [e['pred'][a] for e in events if e['role']=='cross_conflict' and not ok(e,a)]
        signed[a] = dict(failed=len(failed),negative=len(opposite),
                         below_minus_half=sum(p['component']<-.5 for p in failed),
                         reversed=sum(p['cosine']<-.9 for p in opposite),
                         weak=sum(0<=p['component']<.5 for p in failed),
                         large=sum(p['component']>1.5 for p in failed),
                         other=sum(.5<=p['component']<=1.5 for p in failed),
                         conflicts_left=len(conflict),
                         min_conflict_cosine=min((p['cosine'] for p in conflict),default=None))
    return dict(arms=result,hidden=align,paired=changes,exploratory_sign=signed,
                advance=all(result['F21']['checks'].values()))


def historical(data,history):
    """Descriptive only. No historical answers supplied to the frozen operators."""
    assert len(history['events'])==598 and history['prereg'].startswith('de407974')
    overlap = {'repaired':[],'newly_over':[],'not_newly_over':[],'incomplete':[]}
    for c in data['cases']:
        i = c['source']-1
        old = [e for e in history['events'] if e['index']==i]
        now = c['events']
        assert len(now)==len(old)+18
        for x,z in zip(old,now[:len(old)],strict=True):
            assert x['role']==z['role']
            b,u=x['arms']['BV'],x['arms']['U']
            if x['role']=='probe' and u['hit'] and not b['hit']:
                tag='repaired'
            elif x['role'] in OTHER:
                if u['delta'] is None or b['delta'] is None:
                    tag='incomplete'
                else:
                    tag='newly_over' if u['delta']>.001>=b['delta'] else 'not_newly_over'
            else:
                continue
            overlap[tag].append(z)
    assert len(overlap['repaired'])==5 and sum(map(len,overlap.values()))==75
    return {k:{a:group(rows,a) for a in ('MED','X21','C21','F21')} for k,rows in overlap.items()}


if __name__=='__main__':
    panel = json.loads(Path(sys.argv[1]).read_text())
    result = summary(panel)
    if len(sys.argv)>2:
        result['exploratory'] = historical(panel,json.loads(Path(sys.argv[2]).read_text()))
    print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
