"""Hold every archived source fixed. Build the routing manifest before GPU access."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

PREREG = '788d32aca892034d36b032fe96cdafe011c07aa2'
PANELS = (
    (65, 'B', 'T', 244, ('style','hold','restyle','extra','new_same','new_cross','outer_same','outer_cross')),
    (66, 'BV', 'U', 184, ('style','hold','restyle','extra','new_same','new_cross')),
    (67, 'BV', 'U', 598, ('hold','new_same','new_cross')),
    (68, 'BV', 'S', 169, ('hold','new_same','new_cross')),
)
SOURCES = ('cacf2f654685e97d2ed9965ee6d6f13030e8d2bd','2335506da97b9c47aa4094b3345c680fd92aea84',
           'de407974e8a1a8ce18ce14751e11e1b82abe67a8','be0154bcd17ad2b99cb3d946f2f5eb7086a3a3dd')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(path, value):
    if path.exists():
        assert read(path) == value, path.name
        return
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def edit_sequence(native):
    # Each native target was verified against the teacher sequence including EOS.
    seqs = {tuple(native['raw'][a]['tokens']) for a,r in native['event']['arms'].items()
            if r['hit'] and r['matches'] and not r['cap'] and native['raw'][a]['eos']}
    assert native['event']['role'] == 'native' and len(seqs) == 1
    return list(seqs.pop())


def trigger(y, base, proposal):
    return len(proposal)<128 and proposal==y and base!=y


def history(p, number):
    answers = read(p/'answers.lock.json')
    assert read(p/'exit.json')['code']==0
    assert digest(p/'answers.lock.json')==read(p/'results.lock.json')['answers']
    assert digest(p/'evaluation.lock.json')==answers['questions']
    q = p
    if number==66:
        q = Path(read(p/'job.json')['previous'])
        assert digest(q/'evaluation.lock.json')==read(p/'evaluation.lock.json')['questions']
    assert digest(q/'evaluation.private.json')==read(q/'evaluation.lock.json')['questions']
    panels = read(q/'evaluation.private.json')
    files = iter(answers['files'])
    for i,entries in enumerate(panels):
        for j,item in enumerate(entries):
            f = p/f'e{i}-{j}.private.json'
            assert digest(f)==next(files)
            r = read(f)
            assert r['seal']==answers['questions']
            e = r['event']
            assert (e['index'],e['role'],e['number'])==(i,item['role'],item['number'])
            if j==0:
                y = edit_sequence(r)
                owner = item['row']['owner']
            assert item['row']['owner']==owner and len(y)<128
            yield i,j,item,y,r
    assert next(files,None) is None


def bind(root):
    cfg = read(root/'job.json')
    assert cfg['prereg']==PREREG and cfg['panels'][2]==cfg['previous']
    needed = set(range(5))
    audits, switches = [], []
    for dirname,spec,orig in zip(cfg['panels'],PANELS,SOURCES,strict=True):
        p = Path(dirname)
        number,b,a,count,negative = spec
        assert read(p/'job.json')['prereg']==orig
        diff,active,copy,both,tracked = [],[],[],[],[]
        totals = Counter()
        for i,j,item,y,r in history(p,number):
            g = item['role']
            t = [r['raw'][k]['tokens'] for k in (b,a)]
            assert (t[0]==t[1])==(r['event']['arms'][b]['group']==r['event']['arms'][a]['group'])
            fire = trigger(y,*t)
            totals[g]+=1
            if number==67:
                flags = [trigger(y,t[0],r['raw'][k]['tokens']) for k in ('U','mdu')]
                switches.append([i,j,*flags])
                if fire:
                    needed.add(i)
            if g in negative:
                if t[0]!=t[1]:
                    diff.append([i,j])
                if fire:
                    active.append([i,j])
                if t[1]==y:
                    copy.append([i,j])
                if t[1]==t[0]==y:
                    both.append([i,j])
            if fire:
                tracked.append([i,j])
        assert sum(totals.values())==count
        row = dict(panel=number,n=count,negatives=sum(totals[g] for g in negative),
                   changed=diff,active=active,copied=copy,both=both,all_active=tracked)
        audits.append(row)
        print('PANEL',number,row['negatives'],len(diff),len(active),len(copy),len(both),len(tracked),flush=True)
    assert len(switches)==598
    freeze(root/'audit.json',dict(audits=audits,switches=switches))
    freeze(root/'train.lock.json',dict(prereg=PREREG,indices=sorted(needed),
           audit=digest(root/'audit.json'),job=digest(root/'job.json')))
    print('SOURCES',[i+1 for i in sorted(needed)],flush=True)


def bound(root):
    cfg = read(root/'job.json')
    row = read(root/'train.lock.json')
    assert cfg['prereg']==row['prereg']==PREREG and row['job']==digest(root/'job.json')
    assert row['audit']==digest(root/'audit.json')
    return cfg,Path(cfg['previous']),row['indices']
