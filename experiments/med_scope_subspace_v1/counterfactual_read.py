"""Small dual solves for three matched residual reconstructions.

Row vectors throughout. The training-only null projection is absorbed in
the reader. Exact per-question centering is a separate, costlier diagnostic.
"""
import torch

from .counterfactual_read_data import LAYERS, IDS, checked
from .runtime import load
from .sequence_mass_data import read, freeze, digest


def complement(x, q):
    return x-(x@q.T)@q


def basis(means):
    _,s,vh = torch.linalg.svd(means,full_matrices=False)
    q = vh[s>s[0]*1e-10]
    assert len(q) and (means@q.T@q-means).norm() < 1e-8*means.norm()
    return q


def matrices(u):
    x = u['rows'].double()
    bg = u['background'].double()
    assert x.shape==(14,3,14336) and bg.shape==(12,4,3,14336)
    means = bg.mean(1)
    # native, four FIT, hard, gamma, six same-image guards, 2x4 swaps, strong blur
    ids = list(range(6))+[12]+list(range(6,12))
    rows = torch.cat([x[ids],bg[[0,5]].flatten(0,1),x[13:14]])
    by_q = list(range(6))+[0]+list(range(6,12))+[0]*4+[5]*4+[0]
    assert len(rows)==len(by_q)==22
    return rows,means,means[by_q]


def ridge(z,y):
    gram = z@z.T
    strength = 1.e-4*gram.diag().mean()
    op = gram+strength*torch.eye(len(z),dtype=z.dtype)
    dual = torch.linalg.solve(op,y)
    h = z.T@dual
    err = float((z@h+strength*dual-y).norm()/y.norm())
    assert err < 1.e-8 and torch.isfinite(h).all()
    return h,err,float(strength)


def solve_case(u):
    rows,mu,means = matrices(u)
    (b,a),(bm,am) = [tuple(t.double() for t in pair) for pair in u['factors']]
    y = rows[:,1]@a.T
    y[7:] = 0
    scale = (y[:5]@b.T).norm(dim=1).median()
    assert scale>0
    projections,trace = {},{}
    for j,l in enumerate(LAYERS):
        x = rows[:,j]
        q = basis(mu[:,j])
        z = dict(X=x,C=x-means[:,j],F=complement(x,q))
        for key,w in z.items():
            name = key+str(l)
            h,gap,lam = ridge(w,y)
            fold = 0.
            if key=='F':
                h = complement(h.T,q).T
                fold = float(((x@h)-(w@h)).norm()/y.norm())
                assert fold<1.e-8 and (mu[:,j]@h).norm()/y.norm()<1.e-8
            projections[name] = h
            error = ((w@h-y)@b.T).norm(dim=-1)/scale
            trace[name] = dict(ridge=lam,dual_error=gap,fold_error=fold,rank=len(q),
                               pos_max=float(error[:7].max()),neg_max=float(error[7:].max()))
    return dict(operators=projections,b=b,a=a,bm=bm,am=am,scale=float(scale),
                anchor=rows[0],center=mu[0]),trace


def solve_all(root):
    checked(root)
    rec = read(root/'train.lock.json')
    assert rec['inputs']==digest(root/'inputs.lock.json') and rec['forwards']==441
    solves = []
    for i,d in zip(IDS,rec['cases'],strict=True):
        f = root/f'z{i}.pt'
        assert d['index']==i and d['data']==digest(f)
        u = load(f)
        case,trace = solve_case(u)
        out = root/f'w{i}.pt'
        if not out.exists():
            tmp = out.with_suffix('.pending')
            torch.save(case,tmp)
            tmp.replace(out)
        else:
            existing = load(out)
            for k,v in case['operators'].items():
                assert torch.equal(existing['operators'][k],v)
        solves.append(dict(index=i,parameters=digest(out),checks=trace))
    freeze(root/'solutions.lock.json',dict(train=digest(root/'train.lock.json'),cases=solves))
    print('LOCKED',len(solves),flush=True)


def cosine(x,y):
    return float(torch.nn.functional.cosine_similarity(x,y,dim=-1))


def score(case,x,m):
    x,m = x.double(),m.double()
    b,a = case['b'],case['a']
    med = b@(a@x[1])
    predictions = dict(MED=med,MDU=case['bm']@(case['am']@x[1]))
    align = {}
    for j,l in enumerate(LAYERS):
        anchor,c = case['anchor'][j],case['center'][j]
        for key,z,v in [('X',x[j],anchor),('C',x[j]-m[j],anchor-c)]:
            align[key+str(l)] = cosine(z,v)
        for key in 'XCF':
            name = key+str(l)
            h = case['operators'][name]
            z = x[j]-m[j] if key=='C' else x[j]
            predictions[name] = b@(z@h)
    assert med.norm()>0
    def stats(r):
        return dict(size=float(r.norm()/case['scale']),error=float((r-med).norm()/med.norm()),
                    cosine=cosine(r,med),component=float(r@med/med.square().sum()))
    return dict(pred={k:stats(v) for k,v in predictions.items()},align=align)
