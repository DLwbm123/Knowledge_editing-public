"""Inference-only G0 collection and frame-matched solve on the frozen pilot."""
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path

import torch

from .dense_writer import principal_angles
from .experiment import bound_solution, json_read, json_write, write_state
from .features import capture, normalized_positions, read_features
from .g0_prepare import norm
from .runtime import FrozenRuntime
from .s1_dense import digest
from .scope_solver import BackgroundInverse, Moment, unrestricted
from .solve_panel import keyed
from .train_value import validate_kl


def usable(result, eos=None):
    tokens = result['tokens']
    return bool(result['eos'] and not result['at_cap'] and tokens and (eos is None or tokens[0] != eos))


def matched_moment(ordinary, framed, features):
    rows = []
    for event in ordinary:
        family = [features[event['id']]['feature'], *framed[event['id']]]
        rows.extend(q.to(dtype=torch.float64) / (len(ordinary)*len(family)*len(q))**.5 for q in family)
    return Moment(torch.cat(rows))


@torch.no_grad()
def prompt_keys(runtime, row, image_key=True):
    from llava.constants import IMAGE_TOKEN_INDEX

    layer = runtime.runtime.get_module(runtime.routing_layer)
    with runtime.tokenize_images():
        batch = runtime.runtime.build_question_batch(runtime.record(row))
    if batch.image_sha256 != row['image_sha256']:
        raise ValueError('Prompt image differs from the locked event')
    inputs = batch.forward_kwargs()
    inputs['inputs_embeds'] = inputs['inputs_embeds'].float()
    with capture(runtime.layer) as prompt, (
            capture(layer) if image_key else nullcontext([])) as visual:
        runtime.forward(inputs)
    x = prompt[0][0,batch.key_token_index].float()
    x = x/(x.square().mean().sqrt()+1e-6)
    if not image_key:
        return x.half().cpu(), None
    # The R0 layer supplies the key. Restrict pooling to the visual span,
    # which precedes the question, so same-image queries share an IMG key.
    marker, = (batch.raw_input_ids[0]==IMAGE_TOKEN_INDEX).nonzero().flatten().tolist()
    count = prompt[0].size(1)-batch.raw_input_ids.size(1)+1
    if count <= 1 or len(prompt)!=1 or len(visual)!=1:
        raise ValueError('Unexpected multimodal key shape')
    k = visual[0][0,marker:marker+count].float().mean(0)
    return x.half().cpu(), k.cpu()


def collect_frames(runtime, rows):
    framed = defaultdict(list)
    runtime.allow_base_generation = True
    with torch.no_grad(), Path('frame_status.private.jsonl').open('x',buffering=1) as log:
        for i,row in enumerate(rows,1):
            continuation = runtime.base_answer(row)
            if not usable(continuation, runtime.eos):
                # The solver needs the complete autoregressive prefix, including
                # the token predicted at t0. Keep rejected cases in the receipt.
                log.write(json.dumps(dict(id=row['id'],usable=False,at_cap=continuation['at_cap']))+'\n')
                continue
            batch = runtime.teacher_batch(row,'base')
            with capture(runtime.layer) as found:
                runtime.forward(batch)
            framed[row['parent']].append(normalized_positions(found[0],batch['labels']).half().cpu())
            log.write(json.dumps(dict(id=row['id'],usable=True))+'\n')
            if i==1 or i%20==0:
                print('FRAMES',i,len(rows),flush=True)
    json_write('frame_prefixes.private.json',runtime.generated_prefixes())
    # A capped prefix is excluded, with remaining versions reweighted within
    # the same parent query rather than changing the parent query's weight.
    write_state('frame_features.pt',dict(framed))
    return framed


def solve_frames(runtime, pilot, solutions, features, framed):
    grouped = keyed(features)
    rows = defaultdict(list)
    for r in pilot['rows']:
        if r['role'] in ('train_ind','train_vis'):
            rows[r['owner'],r['role']].append(r)
    background = Moment.from_queries(grouped[None]['bg'])
    inverses = {}
    output = {}
    for owner, reference in sorted(solutions.items()):
        gamma = reference['K-U']['gamma']
        ridge = .001*(2+gamma)
        if gamma not in inverses:
            inverses[gamma] = BackgroundInverse(background,gamma,ridge,14336)
        development = grouped[owner]
        positive = Moment.from_queries(development['native']+development['fit']+development['train_eq'])
        negatives = [(1.,matched_moment(rows[owner,role],framed,features)) for role in ('train_ind','train_vis')]
        values, a = unrestricted(positive,negatives,inverses[gamma])
        output[owner] = dict(A=a,gamma=gamma,eigenvalues=values.tolist(),
                             angles=principal_angles(a,reference['K-U']['A']))
        runtime.budget()
        print('SOLVED',len(output),len(solutions),flush=True)
    write_state('solution.pt',output)


def collect_eval(runtime, pilot, roster, features, paths, held_prefixes):
    from experiments.med_mdu_v2_admission_v1.reference_scores import PROTOCOL, digest as score_digest

    hold = read_features([paths['s0']/'held0.pt',paths['s0']/'held1.pt'])
    prior = {}
    for lane in (0,1):
        prior.update({r['id']:r for r in json_read(paths['s1']/f'behavior{lane}.json')['rows'] if r['route']=='P4'})
    runtime.load_prefixes(held_prefixes, pilot['rows'])
    runtime.allow_base_generation = True
    standard = {'native','fit','hold_pos','hold_ind','hold_vis','cal_ind','cal_vis','official_ind','t1g'}
    rows = [r for r in pilot['rows'] if r['role'] in standard or (
            r['role']=='train_eq' and r.get('transform')=='gamma')]
    rows += [r for r in roster if not r['role'].startswith('fm_')]
    results, key_rows = [], {}
    keys_by_image = {}
    for i,row in enumerate(rows,1):
        rid, role, owner, image = (row[k] for k in ('id','role','owner','image_sha256'))
        cached = (features if role in ('native','fit','train_eq') else hold).get(rid)
        if cached and (cached['owner'],cached['image'],cached['role']) != (owner,row['source_sha256'],role):
            raise ValueError('S0 cached prompt binding differs')
        if cached is None or image not in keys_by_image:
            x,k = prompt_keys(runtime,row,image not in keys_by_image)
            if k is not None:
                keys_by_image[image] = k
        if cached is not None:
            x = cached['feature'][0]
        key_rows[rid] = dict(x=x,k=keys_by_image[image])
        if role not in {'cal_ind','cal_vis','n3_cal','n5a','n5b','train_eq'}:
            bindings = dict(id=rid,role=role,group=row['source_sha256'],
                            owner=owner, family=row.get('family'),cross_label=row.get('cross_label'))
            reused = prior.get(rid)
            if reused and (reused['owner'],reused['role'],reused['question'],reused['image']) != (
                    owner,role,row['question'],row['source_sha256']):
                raise ValueError('S1 P4 output binding differs')
            base = runtime.base_answer(row)
            if reused:
                p4, kl = reused['raw'],reused['metric'].get('base_kl')
            else:
                runtime.seed(runtime.by_order[owner]['seed'])
                expert = runtime.expert(owner,runtime.checkpoint('P4',owner))
                p4 = runtime.generate(row,expert)
                kl = validate_kl(runtime,row,expert) if role=='n3_eval' and usable(base,runtime.eos) else None
            target = native_target(pilot,owner)
            for name,output in (('Base',base),('P4',p4)):
                gold = row.get('answer') if role!='hold_vis' else None
                scored = bool(gold and usable(output))
                answer = output['answer']
                key = score_digest([PROTOCOL,row['question'],gold,answer]) if scored else None
                if name=='P4' and reused and key is not None and key!=reused['score_id']:
                    raise ValueError('S1 P4 scoring identity differs')
                results.append(dict(bindings,arm=name,valid=usable(output),cap=output['at_cap'],
                                    kl=(0. if name=='Base' else kl) if role in ('hold_vis','hold_ind','n3_eval') else None,
                                    exact=norm(answer)==norm(target),score_id=key,
                                    question=row['question'],gold=gold,answer=answer))
        if i==1 or i%20==0:
            print('EVAL',i,len(rows),flush=True)
    write_state('prompt_keys.pt',key_rows)
    json_write('base_prefixes.private.json',runtime.generated_prefixes())
    json_write('outputs.private.json',results)


def native_target(pilot, owner):
    return next(r['answer'] for r in pilot['rows'] if r['role']=='native' and r['owner']==owner)


def main():
    paths = {k:Path(v) for k,v in json_read('layout.json').items()}
    lock = json_read('binding.json')
    registration = json_read('registration.json')
    if (digest('events.private.json') != lock['digest'] or registration['roster'] != lock['digest']
            or not registration['commit']):
        raise ValueError('Missing pushed registration or changed challenge roster')
    def verified(root, names):
        files = [root/name for name in names]
        if any(digest(f)!=lock['input_digests'][f.name] for f in files):
            raise ValueError('Frozen S0/S1 input digest differs')
        return files

    verified(paths['s0'], ['panel_run.json','solution.pt'])
    development = verified(paths['s0'], [f'{tag}{lane}.pt' for tag in ('parity','dev') for lane in (0,1)])
    pilot = json_read(paths['manifest'])
    owners = set(pilot['stage1_owners'])
    roster = [r for r in json_read('events.private.json') if r['owner'] in owners]
    solutions = bound_solution(paths['s0']/'solution.pt',paths['manifest'])
    assert set(solutions)==owners and len(owners)==30
    dev = read_features(development)
    by_id = {r['id']:r for r in pilot['rows']}
    if any((v['owner'],v['role'],v['image']) != (by_id[k]['owner'],by_id[k]['role'],by_id[k]['source_sha256'])
           for k,v in dev.items()):
        raise ValueError('S0 development features do not match the admitted manifest')
    runtime = FrozenRuntime(Path.cwd(),json_read('config.json'))
    row = next(r for r in pilot['rows'] if r['role']=='native')
    x,k = prompt_keys(runtime,row)
    cached = dev[row['id']]['feature'][0]
    diff = float((x.float()-cached.float()).abs().max())
    assert diff < .005 and k.norm()>0
    print('PROMPT_PARITY',diff,flush=True)
    frames = [r for r in roster if r['role'].startswith('fm_')]
    framed = collect_frames(runtime,frames)
    solve_frames(runtime,pilot,solutions,dev,framed)
    verified(paths['s0'],['held0.pt','held1.pt'])
    held_prefixes = verified(paths['s0'],[n for n in lock['input_digests'] if n.endswith('.base.json')])
    verified(paths['s1'],[f'behavior{i}.json' for i in (0,1)])
    collect_eval(runtime,pilot,roster,dev,paths,held_prefixes)
    json_write('complete.json',dict(forwards=runtime.forwards,generations=runtime.generations,
                                     roster=lock['digest'],frames=len(frames),
                                     frames_admitted=sum(len(v) for v in framed.values())))


if __name__ == '__main__':
    main()
