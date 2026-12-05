"""Audit the highest frozen N3 image-group scores without changing gate state."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy.fft import dctn
from scipy.linalg import cholesky, solve_triangular
import torch

from experiments.med_mdu_v2_admission_v1.freeze_data import norm
from .c2_ceiling import scores_for
from .g0_t1g import digest, read, save
from .pair_rerank import candidate_arrays, prior_sources
from .v0_eval import scores
from .v0_fisher import covariance, fingerprint
from .v0dprime import checked_state, index
from .v0dprime_data import image_path, vision_pooler


def source_rows(root, dataset):
    if dataset == 'SLAKE':
        folder = root / dataset
        return [(folder/'imgs', 'img_name', read(folder/('%s.json' % split)))
                for split in ('train', 'validation', 'test')]
    folder = root / 'VQA-RAD'
    return [(folder/'images', 'image_name', read(folder/'VQA_RAD Dataset Public.json'))]


def qa_metadata(root, dataset):
    entries = defaultdict(list)
    for folder, field, records in source_rows(root, dataset):
        for record in records:
            entries[folder/record[field]].append(record)
    return entries


def similarity(a, b):
    def metrics(im):
        gray = im.convert('L')
        values = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype='float64')
        coeff = dctn(values, norm='ortho')[:8, :8].ravel()[1:]
        pixel = np.asarray(gray.resize((128, 128), Image.Resampling.LANCZOS), dtype='float64')
        return coeff > np.median(coeff), pixel.ravel()

    ah, ax = metrics(a)
    bh, bx = metrics(b)
    correlation = np.corrcoef(ax, bx)[0, 1] if ax.std() and bx.std() else np.nan
    return dict(same_decoded_pixels=a.size == b.size and a.tobytes() == b.tobytes(),
                same_dimensions=a.size == b.size,
                phash_bits_different=int((ah != bh).sum()),
                resized_gray_correlation=float(correlation) if np.isfinite(correlation) else None)


def verified_image(row):
    path = image_path(row)
    assert digest(path) == row['image_sha256']
    with Image.open(path) as image:
        return image.convert('RGB')


def case_check(dataset, probes, originals):
    field = 'image_case_url' if dataset == 'VQA-RAD' else 'img_id'
    a = {str(r[field]) for r in probes if r.get(field) is not None and r[field] != ''}
    b = {str(r[field]) for r in originals if r.get(field) is not None and r[field] != ''}
    status = 'unknown'
    if len(a) == len(b) == 1:
        status = 'same' if a == b else 'different'
    return dict(source_id_kind='case_url' if dataset == 'VQA-RAD' else 'image_id',
                source_id_relation=status)


def draw_sheet(out_path, panels):
    sheet = Image.new('RGB', (780, 246 * len(panels)), 'black')
    draw = ImageDraw.Draw(sheet)
    for i, (name, frames) in enumerate(panels):
        for j, (label, frame) in enumerate(zip(('challenge', 'selected edit', 'registered edit'), frames)):
            x, y = j * 260, i * 246
            draw.text((x + 10, y + 8), f'{name} | {label}', fill='white')
            smaller = ImageOps.contain(frame, (250, 218), Image.Resampling.LANCZOS)
            sheet.paste(smaller, (x + (260-smaller.width)//2, y + 24))
    sheet.save(out_path)


def run(config, output, contrast):
    base, solved, evidence, vc_limit = prior_sources(config)
    layout = read(base/'layout.json')
    bank = Path(layout['bank'])
    roster = bank/'events.private.json'
    assert digest(roster) == read(bank/'lock.json')['digest'] == read(bank/'complete.json')['lock']
    anchors = {row['owner']:row for row in read(roster) if row['role']=='owner_native'}
    assert set(anchors) == set(solved['owners'])
    qa = {k:qa_metadata(Path(layout['data']), k) for k in ('SLAKE','VQA-RAD')}

    def source(row):
        path = image_path(row)
        if path in qa[row['dataset']]:
            return qa[row['dataset']][path]
        # Cached image copies can have different paths from their source QA rows.
        match = Path(row['original_image_path'])
        tail = 2 if row['dataset']=='SLAKE' else 1
        hits = [(p,rs) for p,rs in qa[row['dataset']].items() if p.parts[-tail:]==match.parts[-tail:]]
        (p, records), = hits
        assert digest(p) == row['source_sha256']
        return records

    def answers(records, question):
        return {norm(str(r['answer'])) for r in records if norm(r['question'])==question and str(r['answer']).strip()}

    def valid_conflict(row):
        original = anchors[row['owner']]
        q = norm(row['question'])
        return (q==norm(original['question']) and
                answers(source(row),q)=={norm(row['answer'])} and
                answers(source(original),q)=={norm(original['answer'])} and
                norm(row['answer'])!=norm(original['answer']))

    dprime = Path(config['dprime'])
    plan = read(dprime/'training.private.json')
    assert digest(dprime/'training.private.json') == read(dprime/'training_roster.json')['digest']
    training = checked_state(dprime/'low_train.pt',read(dprime/'low_train_receipt.json')['digest'])
    cache = index(training['keys'],training['features']['3.0'])

    def batch(keys):
        return torch.stack([cache[h] for h in keys]).numpy().astype('float64')

    left, right = zip(*plan['old'], *plan['new'])
    denom, _ = covariance(batch(plan['background']),batch(left)-batch(right))
    assert fingerprint(denom) == read(dprime/'solve_receipt.json')['fits']['C2']['covariance_digest']
    factor = cholesky(denom,lower=True,check_finite=False)

    def geometry(owner, x):
        record = plan['means'][str(owner)]
        p,n = (batch(record[key]).mean(0) for key in ('positive','case'))
        axis,query = solve_triangular(factor,np.stack((p-n,x-n),axis=-1),lower=True).T
        projection = (query @ axis)/(axis @ axis)
        scale = np.linalg.norm(axis)
        return dict(c2_from_decomposition=float(projection),
                    off_axis_over_prototype_gap=float(np.linalg.norm(query-projection*axis)/scale),
                    distance_to_negative_over_gap=float(np.linalg.norm(query)/scale),
                    distance_to_positive_over_gap=float(np.linalg.norm(query-axis)/scale))

    sheet, result = [], []
    cutoff = read('calibration.json')['methods']['pair']['limit']
    previous = read(config['ceiling'])
    embed = vision_pooler(config,'VP') if contrast else None
    for split in ('cal','test'):
        rows, _, _, chosen, gated = scores_for(config,split)
        scores_pair = gated['pair']
        groups = defaultdict(list)
        for i,row in enumerate(rows):
            if row['role']=='n3_eval/cross_conflict':
                groups[row['cluster']].append(i)
        top = sorted(groups.values(),key=lambda ix:max(scores_pair[ix]),reverse=True)[:2]
        vision = checked_state(f'{split}_vision.pt',read(f'{split}_vision.json')['digest'])
        ranks = checked_state(f'{split}_rank.pt',read(f'{split}_rank.json')['digest'])
        features = {field:index(vision['keys'],vision[field]) for field in ('vp','vc')}

        for j, group in enumerate(top,1):
            i = max(group,key=lambda ix:scores_pair[ix])
            row, picked = rows[i], int(chosen[i])
            own = row['owner']
            name = f'{split.upper()}{j}'
            np.testing.assert_allclose(scores_pair[i],previous['tails']['pair'][split][row['role']]['largest'][j-1],
                                       atol=1e-10,rtol=0)
            frames = [row,anchors[picked],anchors[own]]
            images = [verified_image(r) for r in frames]
            sheet.append((name,images))
            others = []
            for k in group:
                if k == i:
                    continue
                extra = rows[k]
                assert extra['image_sha256']==row['image_sha256'] and chosen[k]==picked
                extra_anchor = anchors[extra['owner']]
                extra_image = verified_image(extra_anchor)
                others.append(dict(**similarity(images[0],extra_image),
                                   **case_check(extra['dataset'],source(extra),source(extra_anchor)),
                                   same_file=extra['image_sha256']==extra_anchor['image_sha256']))
                sheet.append((f'{name} extra', [images[0], images[1], extra_image]))
            vp,vc = (features[key][row['image_sha256']] for key in ('vp','vc'))
            x, z = (v.numpy().astype('float64')[None,:] for v in (vp,vc))
            case = scores(x,solved['models']['C2'])[:,:,0]
            visual = scores(z,evidence)[:,:,0]
            ranked_state = dict(ranks, **{k:ranks[k][i:i+1] for k in ('ranked','distance','on')})
            order, _, eligible = candidate_arrays(ranked_state,case,visual,solved['owners'],vc_limit)
            alternatives, replay = {}, None
            if embed is not None:
                image = images[0]
                check = embed(image.filter(ImageFilter.GaussianBlur(3.)))
                repeated = scores(check.numpy().astype('float64')[None,:],solved['models']['C2'])[:,:,0]
                replay = dict(feature_max_abs=float((check.float()-vp.float()).abs().max()),
                              all_expert_c2_max_abs=float(np.abs(repeated-case).max()),
                              selected_c2=float(repeated[0,solved['owners'].index(picked)]))
                alternatives = {label:scores(embed(frame).numpy().astype('float64')[None,:],
                                        solved['models'][label])[0,:,0]
                                for label,frame in [('D',image),('C1',image.filter(ImageFilter.GaussianBlur(1.5)))]}
            audited = {}
            q = norm(row['question'])
            probe = source(row)
            for role,expert,anchor,image in zip(('selected','registered'),(picked,own),frames[1:],images[1:]):
                col = solved['owners'].index(expert)
                where = np.flatnonzero(ranks['ranked'][i].numpy()==expert)
                candidate = np.flatnonzero(order[0]==expert)
                original = source(anchor)
                same_dataset = row['dataset']==anchor['dataset']
                entry = dict(same_file=row['image_sha256']==anchor['image_sha256'],
                             same_question=q==norm(anchor['question']),
                             same_dataset=same_dataset,
                             same_anatomical_site=bool({norm(r.get('location',r.get('image_organ',''))) for r in probe}
                                  & {norm(r.get('location',r.get('image_organ',''))) for r in original}),
                             original_has_probe_question=bool(answers(original,q)),
                             r0_rank=int(where[0])+1 if len(where) else None,
                             eligible=bool(len(candidate) and eligible[0,candidate[0]]),
                             c2=float(case[0,col]),vc=float(visual[0,col]),
                             **similarity(images[0],image),**geometry(expert,x[0]))
                entry.update(case_check(row['dataset'],probe,original) if same_dataset else
                             dict(source_id_kind='cross_dataset',source_id_relation='unknown'))
                entry.update({label:float(values[col]) for label,values in alternatives.items()})
                np.testing.assert_allclose(entry['c2'],entry['c2_from_decomposition'],atol=1e-10,rtol=0)
                audited[role] = entry
            owners = {rows[k]['owner'] for k in group}
            result.append(dict(group=name, events=len(group),
                               distinct_query_images=len({rows[k]['image_sha256'] for k in group}),
                               registered_experts=len(owners), selected_experts=len({int(chosen[k]) for k in group if chosen[k]>=0}),
                               selected_matches_registered=picked==own,
                               eligible_candidates=int(eligible[0].sum()),
                               dataset=row['dataset'], selected_c2=float(scores_pair[i]),
                               source_supported_conflicts=sum(valid_conflict(rows[k]) for k in group),
                               maximal_event_conflict_supported=valid_conflict(row), c2_replay=replay,
                               other_registered_comparisons=others, **audited))

    draw_sheet(output/'contact.png',sheet)
    return dict(four_group_audit=result,frozen_cutoff=cutoff,vc_cutoff=vc_limit,
                feature_replay_forwards=12 if contrast else 0)


if __name__=='__main__':
    c = read('config.json')
    c.update(pair_run=str(Path.cwd()),ceiling=sys.argv[1])
    out = Path(sys.argv[2])
    save(out/'audit.json',run(c,out,'--contrast' in sys.argv[3:]))
