"""Compute V0's shared Fisher denominators and freeze editor-specific directions."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky,cho_solve,eigvalsh,solve_triangular

from .g0_t1g import digest,read,save
from .v0_features import LANGUAGE,VISION


AXES=('prop','case','null')


def covariance(background,differences):
    if min(len(background),len(differences))<2:
        raise ValueError('Insufficient background support')
    z=np.asarray(differences,dtype=np.float64)/np.sqrt(2)
    n,d=z.shape
    empirical=z.T@z/n
    mu=np.trace(empirical)/d
    scale=np.einsum('ij,ij->',empirical,empirical)
    radius=scale/d-mu**2
    fourth=np.mean(np.einsum('ij,ij->i',z,z)**2)
    noise=max(0.,(fourth-scale)/(n*d))
    shrinkage=min(1.,noise/radius) if radius>0. else 0.
    x=background-background.mean(0)
    bg=x.T@x/(len(x)-1)
    if min(mu,np.trace(bg))<=0:
        raise ValueError('Degenerate nuisance or background covariance')
    gamma=.1*np.trace(empirical)/np.trace(bg)
    combined=(1-shrinkage)*empirical+gamma*bg
    i=np.diag_indices(d)
    combined[i]+=shrinkage*mu
    ridge=.001*np.trace(combined)/d
    combined[i]+=ridge
    return combined,dict(shrinkage=float(shrinkage),gamma=float(gamma),epsilon=float(ridge),
                         nuisance_pairs=n,background_samples=len(x))


def fingerprint(value):
    normalized=np.ascontiguousarray(value,dtype='<f8')
    return sha256(normalized.tobytes()).hexdigest()


def signed_axes(factor,positive,negatives):
    vector=positive[:,None,:]-negatives
    directions=cho_solve((factor,True),vector.reshape(-1,vector.shape[-1]).T).T.reshape(vector.shape)
    length=np.einsum('oad,oad->oa',directions,vector)
    if not np.isfinite(length).all() or np.any(length<=0):
        raise ValueError('Nonpositive Fisher separation')
    offset=np.einsum('oad,oad->oa',directions,negatives)/length
    return directions/length[...,None],offset


def positive_space(factor,x):
    # The small Gram gives the eigenspace without a dense second factorization.
    b=solve_triangular(factor,x.T,lower=True)/np.sqrt(len(x))
    values,u=np.linalg.eigh(b.T@b)
    keep=np.flatnonzero(values>values[-1]*1e-10)[-3:]
    if len(keep)<1:
        raise ValueError('Positive covariance is rank deficient')
    whitened=(b@u[:,keep])/np.sqrt(values[keep])
    mapped=solve_triangular(factor.T,whitened,lower=False)
    basis=np.linalg.qr(mapped,mode='reduced')[0].T
    scale=float(np.median(np.linalg.norm(x@basis.T,axis=1)))
    if scale<=0:
        raise ValueError('Zero projection scale')
    return np.pad(basis/scale,((0,3-len(keep)),(0,0)))


def main():
    import torch
    data=read('train.private.json')
    receipt=read('train_features.json')
    assert receipt['digest']==digest('train.pt') and receipt['roster']==digest('train.private.json')
    assert not Path('eval.pt').exists()
    features=torch.load('train.pt',map_location='cpu',weights_only=True)
    assert features['ids']==[r['id'] for r in data['rows']]
    rows={r['id']:r for r in data['rows']}
    positions={rid:i for i,rid in enumerate(features['ids'])}
    owners=sorted(map(int,data['means']))
    assert len(owners)==30
    background_ids=data['background']
    image_ids={}
    for rid in background_ids:
        image_ids.setdefault(rows[rid]['image_sha256'],rid)
    image_roster=set(image_ids.values())
    frozen={}
    report={}
    for name in (*LANGUAGE,*VISION):
        arr=features['features'][name].numpy().astype('float64')
        def batch(keys):
            return arr[[positions[i] for i in keys]]
        def editor(key,mean=True):
            items=[batch(data['means'][str(o)][key]) for o in owners]
            return np.stack([m.mean(0) for m in items]) if mean else items
        pos=editor('positive')
        strict=editor('strict')
        negatives=np.stack([editor(axis) for axis in AXES],axis=1)
        bg=batch(background_ids if name in LANGUAGE else image_ids.values())
        all_pairs=[(a,b,k) for a,b,k in data['pairs'] if name in LANGUAGE or
                   (k=='image' and a in image_roster)]
        packs={}
        details={}
        for choice in ('main','image','language'):
            roster=[(a,b) for a,b,k in all_pairs if choice=='main' or choice==k]
            if not roster or name in VISION and choice!='main':
                continue
            left,right=zip(*roster)
            denom,stats=covariance(bg,batch(left)-batch(right))
            f=cholesky(denom,lower=True,check_finite=False)
            w,b=signed_axes(f,pos,negatives)
            packs[choice]=dict(w=torch.from_numpy(w),b=torch.from_numpy(b))
            stats.update(covariance_digest=fingerprint(denom),
                         directions_digest=fingerprint(w),
                         direction_norm_median=np.median(np.linalg.norm(w,axis=-1),axis=0).tolist())
            if choice=='main':
                stats['spectrum']=eigvalsh(denom,check_finite=False).tolist()
                w0,b0=signed_axes(f,strict,negatives)
                packs['strict']=dict(w=torch.from_numpy(w0),b=torch.from_numpy(b0))
                uu=np.stack([positive_space(f,x) for x in editor('positive',mean=False)])
                packs['numerator_eq']=dict(basis=torch.from_numpy(uu))
                stats.update(strict_directions_digest=fingerprint(w0),eq_subspace_digest=fingerprint(uu))
            details[choice]=stats
        packs['raw_cosine']=dict(center=torch.from_numpy(pos))
        frozen[name]=packs
        centers=np.concatenate((pos[:,None,:],negatives,strict[:,None,:]),axis=1)
        report[name]=dict(variants=details,mean_digest=fingerprint(centers),
                          median_center_norm=np.median(np.linalg.norm(centers,axis=-1),axis=0).tolist())
        print('SOLVED',name,flush=True)
    with Path('solve.pt').open('xb') as out:
        torch.save(dict(owners=owners,features=frozen),out)
    save('solve_receipt.json',dict(features=report,solution=digest('solve.pt'),data=read('data_receipt.json'),
         training_features=receipt['digest'],center_order=['positive',*AXES,'perturbed_only']))


if __name__=='__main__':
    main()
