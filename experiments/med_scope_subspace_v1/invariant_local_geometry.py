"""Compare frozen global scoring and local correspondence with optional geometry."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter
import torch

from .c2_ceiling import negative_metrics
from .g0_t1g import digest, read, save
from .invariant_support_domain import boundary, oracle
from .pair_rerank import NEG, candidate_arrays, locked, prior_sources
from .r0_topk import paired
from .v0_eval import scores
from .v0dprime import checked_state, index
from .v0dprime_data import image_path, save_torch, vision_pooler


ARMS = ('c2','local','geometry')
GRID = 24
COORDS = np.stack(np.meshgrid(np.arange(GRID)+0.5,np.arange(GRID)+0.5),axis=-1).reshape(-1,2)
CAP = 3_000_000_000


def valid_patches(width,height):
    side = max(width,height)
    x,y = (side-width)//2,(side-height)//2
    start = np.arange(GRID)*side/GRID
    end = start+side/GRID

    def fraction(offset,length):
        return np.maximum(0,np.minimum(end,offset+length)-np.maximum(start,offset))/(side/GRID)

    mask = (fraction(y,height)[:,None]*fraction(x,width)[None,:]>=0.75-1e-12).ravel()
    return (x,y),mask


def capture(rows,tag,output,embed,background):
    filenames = {r['image_sha256']:r for r in rows}
    expected = len(filenames)*(GRID*GRID*(1024*2+1))+1_048_576
    current = sum(f.stat().st_size for f in output.iterdir() if f.is_file())
    assert current+expected<CAP
    values, masks = [], []
    for i,(h,row) in enumerate(filenames.items(),1):
        path = image_path(row)
        assert digest(path)==h
        with Image.open(path) as frame:
            rgb = frame.convert('RGB').filter(ImageFilter.GaussianBlur(3.0))
        offset,mask = valid_patches(*rgb.size)
        side = max(rgb.size)
        square = Image.new('RGB',(side,side),background)
        square.paste(rgb,offset)
        token = embed(square)
        assert token.shape==(GRID*GRID,1024) and token.dtype==torch.float16 and mask.any()
        values.append(token)
        masks.append(torch.from_numpy(mask))
        if i==1 or i%50==0:
            print('PROGRESS',tag,i,len(filenames),flush=True)

    path = output/f'{tag}.pt'
    state = dict(keys=list(filenames),tokens=torch.stack(values),valid=torch.stack(masks))
    assert torch.isfinite(state['tokens']).all()
    save_torch(path,state)
    receipt = dict(images=len(filenames),digest=digest(path),
                   valid_token_min=int(state['valid'].sum(1).min()),
                   valid_token_median=float(np.median(state['valid'].sum(1).numpy())),
                   valid_token_max=int(state['valid'].sum(1).max()))
    save(output/f'{tag}.json',receipt)
    return state,receipt


def descriptors(state):
    result = {}
    for h,t,mask in zip(state['keys'],state['tokens'],state['valid'],strict=True):
        valid = mask.numpy()
        data = t.numpy()[valid].astype('float32')
        norm = np.linalg.norm(data,axis=1,keepdims=True)
        result[h] = (data/np.maximum(norm,1e-12),COORDS[valid])
    return result


def matches(query,reference):
    q,x = query
    a,y = reference
    sim = q@a.T
    forward = sim.argmax(1)
    reverse = sim.argmax(0)
    i = np.arange(len(q))
    weight = np.clip(sim[i,forward],0,1)
    keep = (reverse[forward]==i)&(weight>0)
    return x[keep],y[forward[keep]],weight[keep].astype('float64'),len(q)


def residual(x,y,w):
    if len(w)<3:
        return None
    weight = w/w.sum()
    xmean,ymean = weight@x,weight@y
    a,b = x-xmean,y-ymean
    if np.linalg.matrix_rank(a)<2 or np.linalg.matrix_rank(b)<2:
        return None
    u,s,v = np.linalg.svd(a.T@(weight[:,None]*b))
    sign = -1 if np.linalg.det(u@v)<0 else 1
    scale = (s[0]+sign*s[1])/np.einsum('n,nd,nd->',weight,a,a)
    if scale<=1e-12:
        return None
    rotation = (u*np.array([1,sign]))@v
    return np.linalg.norm(scale*(a@rotation)-b,axis=1)


def check_geometry():
    x = np.array([[0.,0.],[4.,1.],[1.,3.],[3.,4.]])
    w = np.array([1.,0.8,0.7,0.4])
    y = 1.4*(x@np.array([[0.,-1.],[1.,0.]]))+np.array([3.,-2.])
    np.testing.assert_allclose(residual(x,y,w),0,atol=1e-12)
    reflected = residual(x,x*np.array([-1.,1.]),w)
    assert reflected is not None and np.linalg.norm(reflected)>1
    line = np.stack((np.arange(4),np.zeros(4)),axis=1)
    assert residual(line,y,w) is None
    _,square = valid_patches(336,336)
    _,portrait = valid_patches(168,336)
    assert square.sum()==576 and portrait.sum()==288


def sources(c,base,owners):
    dprime = Path(c['dprime'])
    source = dprime/'training.private.json'
    assert digest(source)==read(dprime/'training_roster.json')['digest']
    train = read(source)
    bank = Path(read(base/'layout.json')['bank'])
    roster = bank/'events.private.json'
    assert digest(roster)==read(bank/'lock.json')['digest']==read(bank/'complete.json')['lock']
    anchors = {r['owner']:r['image_sha256'] for r in read(roster) if r['role']=='owner_native'}
    assert set(anchors)==set(owners) and len(set(anchors.values()))==123
    pairs = set()
    for e in owners:
        h = anchors[e]
        items = Counter(train['means'][str(e)]['positive'])
        assert len(items)==6 and items.pop(h)==5 and set(items.values())=={1}
        pairs.update((h,k) for k in items)
    training_images = set(k for pair in pairs for k in pair)
    rows = [train['images'][k] for k in sorted(training_images)]
    for split in ('cal','test'):
        private_rows = locked(c,split)
        assert not training_images & {r['image_sha256'] for r in private_rows}
        assert all(anchors[r['owner']]==r['anchor_sha256'] for r in private_rows)
    return anchors,sorted(pairs),rows


def setup(c,output,base,owners):
    check_geometry()
    vp = Path(os.environ['M3BENCH_VISION_PATH'])
    pc = read(vp/'preprocessor_config.json')
    vision = read(vp/'config.json')
    vision = vision.get('vision_config',vision)
    assert vision['image_size']==336 and vision['patch_size']==14 and vision['hidden_size']==1024
    assert pc['size']==pc['crop_size']==336 and pc['do_resize'] and pc['do_center_crop']
    background = tuple(int(x*255) for x in pc['image_mean'])
    embed = vision_pooler(c,'tokens')
    anchors,pairs,rows = sources(c,base,owners)
    state,receipt = capture(rows,'train',output,embed,background)
    features = descriptors(state)
    anchors_tokens = {h:features[h] for h in set(anchors.values())}
    errors = []
    for h,k in pairs:
        x,y,w,_ = matches(features[k],features[h])
        r = residual(x,y,w)
        if r is not None:
            errors.append(np.median(r))
    sigma = max(1.,float(np.quantile(errors,.9)))
    fit = dict(token_receipt=receipt,source_images=len(anchors_tokens),train_pairs=len(pairs),
               valid_geometry_pairs=len(errors),scale_in_patches=sigma,
               median_pair_median_residual=float(np.median(errors)), geometry_checks_passed=True)
    save(output/'geometry_fit.json',fit)
    return embed,background,anchors,anchors_tokens,sigma,fit


def evaluate_split(c,split,pack,evidence,vc_limit,output,setup):
    embed,background,anchors,reference,sigma,_ = setup
    rows = locked(c,split)
    rank = checked_state(f'{split}_rank.pt',read(f'{split}_rank.json')['digest'])
    assert rank['ids']==[r['id'] for r in rows]
    old = checked_state(f'{split}_vision.pt',read(f'{split}_vision.json')['digest'])

    def features(field):
        lookup = index(old['keys'],old[field])
        return torch.stack([lookup[r['image_sha256']] for r in rows]).numpy().astype('float64')

    case = scores(features('vp'),pack['models']['C2'])[:,:,0]
    vc = scores(features('vc'),evidence)[:,:,0]
    order, candidates, eligible = candidate_arrays(rank,case,vc,pack['owners'],vc_limit)
    own = np.array([r['owner'] for r in rows])
    coverage = (eligible&(order==own[:,None])).any(axis=1)
    pos = np.array([r['role']=='T1G' for r in rows])
    by_owner = {o:j for j,o in enumerate(pack['owners'])}
    own_col = np.array([by_owner[o] for o in own])
    own_vc = vc[np.arange(len(rows)),own_col]>vc_limit
    supported = pos&own_vc
    state,receipt = capture(rows,split,output,embed,background)
    queries = descriptors(state)
    needed = {(rows[i]['image_sha256'],anchors[int(order[i,j])]) for i,j in zip(*np.where(eligible))}
    needed.update((r['image_sha256'],anchors[r['owner']]) for r,use in zip(rows,supported) if use)
    lookup = {}
    valid_fits = 0
    for query,anchor in sorted(needed):
        x,y,w,n = matches(queries[query],reference[anchor])
        r = residual(x,y,w)
        valid_fits += int(r is not None)
        local = w.sum()/n
        geometry = 0. if r is None else float(w@np.exp(-0.5*(r/sigma)**2)/n)
        assert 0<=geometry<=local+1e-12 and local<=1.
        lookup[query,anchor] = (local,geometry)

    by_name = {}
    for j,name in enumerate(ARMS):
        if name=='c2':
            selected = np.where(eligible,candidates[:,:,0],float('-inf'))
            gold = np.where(supported,case[np.arange(len(rows)),own_col],float('-inf'))
        else:
            selected = np.full(order.shape,float('-inf'))
            gold = np.full(len(rows),float('-inf'))
            for i,k in zip(*np.where(eligible)):
                selected[i,k] = lookup[rows[i]['image_sha256'],anchors[int(order[i,k])]][j-1]
            for i in np.flatnonzero(supported):
                gold[i] = lookup[rows[i]['image_sha256'],anchors[own[i]]][j-1]
        top = selected.argmax(axis=1)
        high = selected[np.arange(len(rows)),top]
        chosen = np.where(np.isfinite(high),order[np.arange(len(rows)),top],-1)
        by_name[name] = (high,chosen,gold)

    groups = defaultdict(list)
    for i,row in enumerate(rows):
        groups[row['role']].append(i)
        if row['role']=='T1G':
            groups[f"T1G/{row['transform']}"].append(i)
    return rows,own,coverage,by_name,{k:np.array(v) for k,v in groups.items()},dict(
        token_receipt=receipt,image_source_pairs=len(needed),valid_geometry_pairs=valid_fits)


def run(c,prereg,output):
    base,pack,evidence,vc_limit = prior_sources(c)
    previous = read('result.json')
    assert previous['prereg'].startswith('1972fab1') and Path('complete.json').is_file()
    assert previous['cal_release']['digest']==digest('calibration.json')
    setup_data = setup(c,output,base,pack['owners'])
    print('SCALE_LOCKED',flush=True)
    calib,_,_,cal_scores,cal_groups,cal_meta = evaluate_split(c,'cal',pack,evidence,vc_limit,output,setup_data)
    assert len(calib)==96 and set(cal_groups)==set(NEG)
    assert tuple(len(cal_groups[k]) for k in NEG)==(37,37,22)
    cuts = {k:boundary(calib,cal_groups,cal_scores[k][0]) for k in ARMS}
    assert np.isfinite(list(cuts.values())).all()
    assert cuts['c2']==previous['calibration']['methods']['top5']['limit']
    cal_path = output/'calibration.json'
    save(cal_path,dict(prereg=prereg,thresholds=cuts,fit=digest(output/'geometry_fit.json'),
                       local_features=cal_meta['token_receipt']['digest'],roster=digest('cal.private.json')))
    print('CALIBRATION_LOCKED',flush=True)

    test,own,coverage,test_scores,groups,test_meta = evaluate_split(c,'test',pack,evidence,vc_limit,output,setup_data)
    anchors = setup_data[2]
    pos = {k:ix for k,ix in groups.items() if k.startswith('T1G')}
    assert len(test)==417 and tuple(len(groups[k]) for k in NEG)==(64,64,28)
    assert [len(pos[k]) for k in ('T1G','T1G/crop','T1G/blur')]==[261,65,66]
    assert int(coverage[pos['T1G']].sum())==251
    out = dict(prereg=prereg,fit=setup_data[-1],calibration_lock=digest(cal_path),methods={},
               calibration=cal_meta,evaluation=test_meta,peak_cuda_reserved=torch.cuda.max_memory_reserved(),
               forwards=sum(m['token_receipt']['images'] for m in (setup_data[-1],cal_meta,test_meta)))
    for name in ARMS:
        high,_,gold = test_scores[name]
        cut = cuts[name]
        empirical = boundary(test,groups,high)
        cal_neg = negative_metrics(calib,cal_groups,cal_scores[name][0],cut)
        assert all(d['events_open']==0 for d in cal_neg.values())
        out['methods'][name] = dict(calibration_threshold=cut,calibration_negatives=cal_neg,
                             empirical_evaluation_threshold=empirical,
                             oracle_calibrated=oracle(gold,coverage,pos,cut),
                             oracle_empirical_zero_open=oracle(gold,coverage,pos,empirical))
    print('ORACLE_COMPLETE',flush=True)

    policies = {}
    for name in ARMS:
        high,chosen,_ = test_scores[name]
        cut = cuts[name]
        chosen_correct = chosen==own
        source_correct = np.array([anchors.get(e)==anchors[o] for e,o in zip(chosen,own,strict=True)])
        opened = high>cut
        same_wrong = source_correct&~chosen_correct
        different = (chosen>=0)&~source_correct
        assert np.array_equal((chosen>=0)&~chosen_correct,same_wrong|different)
        policies[name] = chosen_correct&opened
        metrics = {k:dict(n=len(ix),candidate_coverage=int(coverage[ix].sum()),
                         correct_winner=int(chosen_correct[ix].sum()),
                         same_source_wrong_winner=int(same_wrong[ix].sum()),
                         wrong_source_winner=int(different[ix].sum()),
                         correct_open=int(policies[name][ix].sum()),
                         same_source_wrong_open=int((opened[ix]&same_wrong[ix]).sum()),
                         wrong_source_open=int((opened[ix]&different[ix]).sum()),
                         closed=int((~opened[ix]).sum()))
                   for k,ix in pos.items()}
        negative = negative_metrics(test,groups,high,cut)
        t,b = metrics['T1G'],metrics['T1G/blur']
        criteria = dict(t1g=t['correct_open']>=248,blur=b['correct_open']>=60,
                        wrong=t['same_source_wrong_open']+t['wrong_source_open']<=1,
                        negatives=all(v['events_open']==0 for v in negative.values()))
        out['methods'][name].update(top5=metrics,evaluation_negatives=negative,criteria=criteria,
                                    passed=all(criteria.values()))
    for name,ref in [('local','c2'),('geometry','local'),('geometry','c2')]:
        out['methods'][name].setdefault('top5_paired',{})[ref] = {
            k:paired(policies[name],policies[ref],pos[k],test) for k in ('T1G','T1G/crop','T1G/blur')}
    c2 = out['methods']['c2']
    for k in ('T1G','T1G/crop','T1G/blur'):
        historical = previous['metrics']['top5']['families'][k]
        t = c2['top5'][k]
        assert t['correct_open']==historical['correct']
        assert t['wrong_source_open']+t['same_source_wrong_open']==historical['other']
        assert t['correct_open']+t['wrong_source_open']+t['same_source_wrong_open']+t['closed']==t['n']
    upper = out['methods']['geometry']['oracle_empirical_zero_open']
    control = out['methods']['local']['oracle_empirical_zero_open']
    out['advance_geometry'] = upper['T1G']['correct']>=248 and all(
        upper[k]['correct']>control[k]['correct'] for k in ('T1G','T1G/crop'))
    save(output/'result.json',out)


if __name__=='__main__':
    run(read('config.json'),sys.argv[1],Path(sys.argv[2]))
