"""Freeze the G0 and expansion challenge rosters from the upstream QA metadata."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import random

from experiments.med_mdu_v2_admission_v1.freeze_data import norm
from .expand_panel import load, write


DEVELOPMENT = {'native','fit','train_eq','train_ind','train_vis','val_pos','val_neg','bg'}
SEED = 20261129


def source_index(directory):
    root = Path(directory)
    records = {}
    names = ('train','validation','test')
    corpora = (
        ('SLAKE', [(root/'SLAKE'/f'{name}.json', root/'SLAKE/imgs') for name in names]),
        ('VQA-RAD', [(root/'VQA-RAD/VQA_RAD Dataset Public.json',root/'VQA-RAD/images')]),
    )
    for dataset, files in corpora:
        for qafile, images in files:
            for row in load(qafile):
                if dataset == 'SLAKE':
                    name, organ, modality, patient = row['img_name'], row['location'], row['modality'], row['img_id']
                else:
                    name, organ, modality = row['image_name'], row['image_organ'], ''
                    patient = row.get('image_case_url') or name
                path = images/name
                if not path.is_file():
                    continue
                if (dataset, name) not in records:
                    records[dataset,name] = dict(path=str(path), sha=sha256(path.read_bytes()).hexdigest(),
                                                  patient=patient, organ=norm(organ), modality=norm(modality),
                                                  answers=defaultdict(dict))
                gold = row.get('answer')
                if gold is not None and str(gold).strip():
                    records[dataset,name]['answers'][norm(row['question'])][norm(str(gold))] = str(gold)
    return records


def frame(row, native, role, question, suffix):
    return dict(row, id=f"{row['id']}-{role}-{suffix}", role=role, question=question,
                answer=native['answer'], parent=row['id'])


def templates(rows, native, role):
    marker = '“' + native['question'].strip() + '”'
    result = {}
    for row in rows:
        question = row['question']
        if row['role'] == role and question.count(marker) == 1:
            left, right = question.split(marker)
            result[row['family']] = (left, right)
    if not result:
        raise ValueError('No locked framed view for editor')
    return sorted(result.items())


def compose(parts, question):
    return parts[0] + '“' + question.strip() + '”' + parts[1]


def build(plan, sources, old):
    pilot = set(old['stage1_owners'])
    new = set(map(int,plan['independent_only_schedules']))
    calibration = set(plan['calibration_owners'])
    blocked = set(plan['protected_image_sha256'])
    blocked.update(r['image_sha256'] for r in plan['rows'] if r['role'] in DEVELOPMENT)
    blocked.update(r['source_sha256'] for r in plan['rows'] if r['role'] in DEVELOPMENT)
    source_by_sha = {(dataset,row['sha']):row for (dataset,_),row in sources.items()}
    blocked_patients = {(dataset,row['patient']) for (dataset,_),row in sources.items() if row['sha'] in blocked}
    eligible = defaultdict(list)
    for (dataset,_), row in sources.items():
        if row['sha'] not in blocked and (dataset,row['patient']) not in blocked_patients:
            eligible[dataset].append(row)
    grouped = defaultdict(list)
    for row in plan['rows']:
        if row.get('owner') in pilot | new:
            grouped[row['owner']].append(row)
    ordered = sorted(grouped)
    random.Random(SEED).shuffle(ordered)
    sides, result = {}, []
    counts = Counter()
    for owner in ordered:
        rows = grouped[owner]
        native, = [r for r in rows if r['role']=='native']
        source = source_by_sha[native['dataset'],native['source_sha256']]
        dataset, q, target = native['dataset'],norm(native['question']),norm(native['answer'])
        side = 'cal' if owner in calibration else 'eval'
        choices = []
        for candidate in eligible[dataset]:
            answers = candidate['answers'].get(q,{})
            gold = next(iter(answers.values())) if len(answers)==1 else None
            match = (candidate['organ']==source['organ'],candidate['modality']==source['modality'])
            choices.append((gold is None,-sum(match),-int(match[0]),candidate['sha'],candidate,gold))
        patients = set()
        for _,_,_,_,other,gold in sorted(choices,key=lambda r:r[:4]):
            patient = (dataset,other['patient'])
            if patient in patients or sides.get(patient,side) != side:
                continue
            sides[patient] = side
            patients.add(patient)
            label = 'cross_nogold' if gold is None else 'cross_aligned' if norm(gold)==target else 'cross_conflict'
            result.append(dict(native,id=f'{owner}-n3-{len(patients)}', role=f'n3_{side}', answer=gold,
                               source_sha256=other['sha'], image_sha256=other['sha'], image_path=other['path'],
                               original_image_path=other['path'], cross_label=label, group=native['source_sha256']))
            counts['/'.join(('pilot' if owner in pilot else 'expansion',f'n3_{side}',label))] += 1
            if len(patients)==3:
                break
        if not patients:
            raise ValueError('Missing cross-image support for one owner')
        frames = templates(rows,native,'train_eq')
        for negative in rows:
            if negative['role'] not in ('train_ind','train_vis'):
                continue
            for name, parts in frames:
                augmented = frame(negative,native,'fm_'+negative['role'],compose(parts,negative['question']),name)
                augmented.pop('base_tokens',None)
                result.append(augmented)
        if side=='eval':
            # Bind one negative from each family and rotate the two reserved wrappers by owner.
            hold = templates(rows,native,'hold_pos')
            name, parts = hold[owner % len(hold)]
            for kind, role in (('n5a','hold_ind'),('n5b','hold_vis')):
                available = sorted((r for r in rows if r['role']==role),key=lambda r:r['id'])
                row = available[0]
                result.append(frame(row,native,kind,compose(parts,row['question']),name))
    assert len({r['id'] for r in result}) == len(result)
    cal = {r['image_sha256'] for r in result if r['role']=='n3_cal'}
    evaluation = {r['image_sha256'] for r in result if r['role']=='n3_eval'}
    assert not cal & evaluation and not (cal | evaluation) & blocked
    for r in result:
        counts['/'.join(('pilot' if r['owner'] in pilot else 'expansion',r['role']))] += 1
    return result, dict(counts), len(cal), len(evaluation)


def main():
    config = load(Path('layout.json'))
    plan, old = load(config['expansion']),load(config['manifest'])
    # Use the admitted S0 rows as the authority for pilot role bindings.
    pilot_owners = set(old['stage1_owners'])
    plan['rows'] = old['rows'] + [r for r in plan['rows'] if r.get('owner') not in pilot_owners | {None}]
    events, counts, cal, evaluation = build(plan,source_index(config['data']),old)
    output = Path('events.private.json')
    write(output,events)
    write(Path('roster.json'),dict(digest=sha256(output.read_bytes()).hexdigest(),counts=counts,
                                   cross_image_groups={'calibration':cal,'evaluation':evaluation},
                                   seed=SEED,generations=0))


if __name__ == '__main__':
    main()
