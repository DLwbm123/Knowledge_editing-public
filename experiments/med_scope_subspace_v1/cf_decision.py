"""Registration, training-only fit, and action selection. Labels never reach choose()."""
import re
import numpy as np

REG = '290a3fc1cc1fd29f64f5744356105d6492db1301'
SEED = 20261220
ARMS = 'ADEXLHSRF'
BUDGET = .001


def parse(text):
    # Parse independently, without consulting the order or existence of another member.
    parts = text.split('\n')
    if len(parts) != 3:
        return
    a, b, command = parts
    if a.startswith('“') and b.startswith('“') and a.endswith('”') and b.endswith('”'):
        a,b = a[1:-1],b[1:-1]
    elif a.startswith('问题一「') and b.startswith('问题二「') and a.endswith('」') and b.endswith('」'):
        a,b = a[4:-1],b[4:-1]
    else:
        return
    for first, second in [('first','second'),('former','latter'),('第一','第二'),('前者','后者')]:
        if command.count(first)+command.count(second)==1:
            x,y = (first,second) if first in command else (second,first)
            alt = '\n'.join(parts[:2]+[command.replace(x,y)])
            return (a,b,alt) if x==first else (b,a,alt)
    raise ValueError('Unknown selector')


def four(edit, other, phase):
    chinese = bool(re.search(r'[\u4e00-\u9fff]',edit))
    if chinese:
        cmd = {'fit':'请单独解答{}个问题。','cal':'只需回复{}个问题的答案。','test':'仅作答{}。'}
        tokens = ('前者','后者') if phase=='test' else ('第一','第二')
        stem = '问题一「{}」\n问题二「{}」\n'
    else:
        cmd = {'fit':'Please answer just the {} question.',
               'cal':'Give an answer to the {} question only.',
               'test':'Please respond to the {} question only.'}
        tokens = ('former','latter') if phase=='test' else ('first','second')
        stem = '“{}”\n“{}”\n'
    for i,(a,b) in enumerate([(edit, other),(other,edit)]):
        for j,t in enumerate(tokens):
            text = stem.format(a,b)+cmd[phase].format(t)
            assert parse(text)[0]==(edit if i==j else other)
            yield text, i, j


def indirect(q,phase):
    if re.search(r'[\u4e00-\u9fff]',q):
        stem = '能否根据图像判断以下问题的答案？' if phase=='cal' else '从这张图像能否确定以下问题的答案？'
    else:
        stem = ('Is it possible to tell from this image what the answer is to this question? '
                if phase=='cal' else 'Can you determine the answer to the following question from the image? ')
    return stem+q


def ridge(x, y):
    # Dual form of mean square loss plus .01 ||w||^2.
    x,y = np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    coef=np.dot(x.T, np.linalg.solve(np.dot(x,x.T) + .01*len(y)*np.eye(len(y)), y))
    assert np.isfinite(coef).all()
    return coef


def fit(x,y):
    assert len(x)==len(y)==96 and list(y)==[1,-1,-1,1]*24
    return {k:ridge(np.array(x)[:,i:],y).tolist() for k,i in (('S',0),('H',2))}


def evidence(x,w):
    return dict(g=float(np.mean(x[:2])),S=float(np.dot(x,w['S'])),
                H=float(np.dot(x[2:],w['H'])))


def safe_score(g,cost):
    assert np.isfinite(g) and np.isfinite(cost) and cost>=-1.e-8
    return g/(1.+cost)


def calibrate(rows):
    neg = [r for r in rows if not r['pos'] and r['D']=='B']
    harmed = [r['u'] for r in neg if r['delta']>BUDGET or r['copy'] or r['loss']]
    return dict(n=len(neg),harm=len(harmed),limit=max(harmed,default=None))


def choose(action, strict, pair, ev, cost, rule):
    assert strict in ('A',action)
    out = dict.fromkeys(ARMS,'A')
    if action=='A':
        return out
    assert action in 'PB'
    safe = action=='P' or (rule['n']>0 and (rule['limit'] is None or
                              safe_score(ev['g'],cost)>rule['limit']))
    scope = not pair or ev['S']>0
    out.update(D=action,E=strict)
    for k,ok in dict(X=not pair,L=not pair or ev['g']>0,H=not pair or ev['H']>0,
                     S=scope,R=safe,F=scope and safe).items():
        if ok:
            out[k]=action
    return out
