"""Closed-form question support, calibrated on the 750 training views only."""
from collections import Counter
import math
import re
import time

import numpy as np
from scipy.sparse import csr_matrix, hstack

from .prefix_budget150 import digest, norm, read, records, save
from .runtime import load

REG = '6d28ea6ee11bb3181ab5232906f287d85b8b386a'


def blocks(text):
    tokens = re.findall(r'[^\W_]+', norm(text))
    words = ' '.join(tokens)
    return ({tuple(tokens[j:j+n]) for n in (1,2) for j in range(len(tokens)-n+1)},
            {words[j:j+n] for n in (3,4,5) for j in range(len(words)-n+1)})


def basis(texts):
    data = [blocks(t) for t in texts]
    ds = []
    for part in range(2):
        freq = Counter(f for v in data for f in v[part])
        ds.append({k:(i,1.+math.log((len(data)+1)/(freq[k]+1))) for i,k in enumerate(sorted(freq))})
    return ds


def unit(x):
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    norms[norms==0] = 1.
    return x.multiply(1./norms[:,None]).tocsr()


def transform(ds, texts):
    data = [blocks(t) for t in texts]
    arrays = []
    for part, vocab in enumerate(ds):
        idx, col, weights = [], [], []
        for j,t in enumerate(data):
            for f in sorted(t[part]):
                if f in vocab:
                    c,w = vocab[f]
                    idx.append(j)
                    col.append(c)
                    weights.append(w)
        a = csr_matrix((weights,(idx,col)),shape=(len(texts),len(vocab)),dtype=np.float64)
        arrays.append(unit(a))
    return unit(hstack(arrays,format='csr'))


def score(gram, k):
    fit = np.linalg.solve(gram + .01*np.eye(len(gram)), k)
    return np.stack([(k*fit).sum(0), (k*k).max(0)],axis=-1)


def train(tasks):
    qs = [[t['native']['question'],*t['fit_questions']] for t in tasks]
    assert len(qs)==150 and all(len(q)==5 for q in qs)
    words = [q for view in qs for q in view]
    own = [set(map(norm,v)) for v in qs]
    other = set(map(norm,words))
    images = [t['native']['image_sha256'] for t in tasks for _ in range(5)]
    assert len(set(images))==129
    ds = basis(words)
    X = transform(ds,words)
    K = (X @ X.T).toarray()
    assert np.allclose(K.diagonal(), 1.)
    neg,loo,grams = [],[],[]
    for i in range(150):
        j = 5*i
        sub = K[j:j+5,j:j+5]
        grams.append(sub)
        ix = [k for k,q in enumerate(words) if images[k] != images[j] and norm(q) not in own[i]]
        neg.append(score(sub, K[j:j+5,ix]))
        for a in range(5):
            keep = [k for k in range(5) if k!=a]
            loo.append(score(sub[np.ix_(keep,keep)],sub[keep,a]))
    neg = np.vstack(neg)
    threshold = np.sort(neg,axis=0)[-(len(neg)//100+1)]
    proxy = (neg>threshold).sum(0)
    assert (proxy*100<=len(neg)).all()
    stats = dict(training=750, negative_pairs=len(neg), thresholds=threshold.tolist(),
                 above=proxy.tolist(), leave_one_view_above=(np.stack(loo)>threshold).sum(0).tolist())
    return X,ds,grams,own,other,threshold,stats


def choose(root):
    start = time.time()
    old = read(root/'choices.json')
    seal = read(root/'results.lock.json')
    assert digest(old)==seal['choices']
    o = root.parent
    tasks = sorted(load(o/'med150-v1-20261027/run/retained/MED150.pt')['tasks'],key=lambda t:t['order'])
    index = {t['edit_id']:i for i,t in enumerate(tasks)}
    X,ds,grams,own,all_train,threshold,stats = train(tasks)
    save(root/'span.train.json',dict(reg=REG,train=stats))
    inputs = []
    for j,q,eid,a,u in records(o):
        i = index[eid]
        y = norm(tasks[i]['native']['reference'])
        assert y
        answers = [a['R0']['raw_answer'],u['raw_answer']]
        done = [a['EOS'] and not a['at_cap'], u['eos'] and not u['at_cap']]
        hit = [bool(z and norm(s)==y) for z,s in zip(done,answers)]
        answer = 'm' if hit[0] else ('u' if hit[1] else 'y')
        assert (answer=='u')==old[j]['choices']['switch']
        inputs.append((j,i,q['question'],answer))
    mat = transform(ds,[v[2] for v in inputs])
    kn = (X @ mat.T).toarray()
    rows = {}
    for n,(j,i,q,response) in enumerate(inputs):
        s = score(grams[i],kn[i*5:i*5+5,n])
        exact = norm(q) in own[i]
        allow = np.array([exact,exact]) if norm(q) in all_train else (s>threshold)
        yes,nn = map(bool,allow)
        paths = dict(span=response if yes else 'm', near=response if nn else 'm',
                     writer='u' if yes else 'm', always=response,
                     hybrid=response if yes else ('p' if old[j]['choices']['project'] else 'm'))
        rows[j] = dict(paths=paths,accept=[yes,nn])
    assert len(rows)==2148
    save(root/'span.choices.json',rows)
    assert read(root/'span.choices.json')==rows
    save(root/'span.lock.json',dict(reg=REG,choices=digest(rows),train=digest(stats),
                                     seconds=time.time()-start))
    print('LOCKED',len(rows),stats,flush=True)


def export(root):
    seal = read(root/'span.lock.json')
    selected = read(root/'span.choices.json')
    stats = read(root/'span.train.json')['train']
    assert seal['reg']==REG and seal['train']==digest(stats) and seal['choices']==digest(selected)
    o = root.parent
    tasks = load(o/'med150-v1-20261027/run/retained/MED150.pt')['tasks']
    targets = {t['edit_id']:t['native']['reference'] for t in tasks}
    prior = read(root/'join.private.json')['rows']
    for j,q,eid,a,u in records(o):
        out = selected[j]
        ref = a['binding']['input']['reference']
        def key(value):
            return digest(dict(protocol='MEDPROP_SMALL4_CORE_FULL_SOURCE_V1',
                               model='gpt-6-astra', reasoning='medium',question=q['question'],
                               gold_answer=ref,raw_base_answer=value))
        answers = dict(m=a['R0']['raw_answer'],u=u['raw_answer'],y=targets[eid])
        assert key(answers['m'])==prior[j]['med'] and key(answers['u'])==prior[j]['mdu']
        out['target_key'] = key(answers['y'])
        out['exact'] = {k:bool(norm(ref) and norm(v)==norm(ref)) for k,v in answers.items()}
        out['exact']['m'] &= bool(a['EOS'] and not a['at_cap'])
        out['exact']['u'] &= bool(u['eos'] and not u['at_cap'])
    save(root/'span.join.private.json',dict(reg=REG,train=stats,seconds=seal['seconds'],rows=selected))
