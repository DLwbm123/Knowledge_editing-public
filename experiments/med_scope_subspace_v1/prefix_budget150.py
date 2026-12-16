"""Replay only frozen target candidates. No evaluation roles or scores are inputs."""
import json
import os
import time
import unicodedata
from hashlib import sha256
from pathlib import Path

import torch

from .analytic_adam_rejection import runtime_for
from .directional_views_prefix import frozen_prefix
from .train_value import mounted, shifted_scores

REG = '555585312901079b4d1034b91c5f31e8e927529e'
C = 1.0001
LIMIT = .001
NAMES = ('switch', 'raw', 'line', 'project', 'point')


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(',', ':')))
    tmp.replace(path)


def norm(x):
    return ' '.join(unicodedata.normalize('NFKC', x).casefold().split())


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(',', ':')).encode()).hexdigest()


def records(o):
    v = o / 'med-mdu150-v1-20261105/run/MDU'
    m = o / 'med150-v1-20261027/run'
    seen = set()
    for r in read(v / 'BANK_INPUTS_PRIVATE.json')['records']:
        i = sha256(r['consumer_id'].encode()).hexdigest()
        q = r['query']
        name = r['original_filename']
        assert Path(name).name == name and q['query_id'] not in seen
        seen.add(q['query_id'])
        u = read(v / 'predictions' / (i + '.json'))
        a = read(m / 'eval_outputs' / name)
        assert a['consumer_id'] == u['consumer_id'] == r['consumer_id']
        assert u['query_id'] == q['query_id']
        assert a['route'] == r['route'] == u['original_route'] and r['route']['activated']
        assert a['effective_expert'] == r['effective_expert'] == r['route']['logical_edit_id']
        assert all(r['judge_input'][k] == u[k] for k in
                   ('question', 'image_sha256', 'prompt_ids', 'attention_mask', 'generation'))
        assert all(a['binding']['input'][k] == q[k] for k in ('question', 'image_sha256', 'query_id'))
        assert all(q[k] == u[k] for k in ('question', 'image_sha256'))
        yield i, q, r['effective_expert'], a, u
    assert len(seen) == 2148


def trigger(target, a, u, eos):
    assert norm(target)
    for x, end, cap in [(a['R0'], a['EOS'], a['at_cap']), (u, u['eos'], u['at_cap'])]:
        ids = x['raw_token_ids']
        assert end == (ids[-1] == eos) and cap == (len(ids) >= 1024)
        assert eos not in ids[:-1] and (end or cap)
    med = a['EOS'] and not a['at_cap'] and norm(a['R0']['raw_answer']) == norm(target)
    yes = u['eos'] and not u['at_cap'] and norm(u['raw_answer']) == norm(target)
    return bool(yes and not med)


def row(o, q, owner, task, tokens):
    name = q['image_path']
    if '/DataP/' in name:
        p = Path(os.environ['FROZEN_IMAGE_ROOT']) / name.split('/DataP/', 1)[1]
    else:
        p = o / name.split('/outputs/', 1)[1]
    assert p.is_file()
    return dict(id=q['query_id'], image_sha256=q['image_sha256'], question=q['question'],
                owner=owner, dataset=task['native']['dataset'], image_path=str(p),
                base_tokens=tokens)


def close(paths, out):
    assert len(paths) == 2148
    save(out / 'choices.json', paths)
    check = read(out / 'choices.json')
    assert check == paths
    return digest(check)


def project(b, y):
    """Pool the violating competitors, row by row. b is FP64."""
    by = b.gather(1, y[:, None])
    other = b.scatter(1, y[:, None], 0.)
    s = other.sort(dim=1, descending=True).values
    k = torch.arange(s.shape[1], dtype=b.dtype, device=b.device)
    z = (by + torch.nn.functional.pad(s[:, :-1].cumsum(1), (1, 0))) / (C + k)
    first = (s <= z).long().argmax(1, keepdim=True)
    level = z.gather(1, first)
    q = torch.minimum(other, level).scatter(1, y[:, None], C * level)
    q = torch.where(first == 0, b, q)
    assert (q.sum(1) - 1.).abs().max() < 1.e-10
    assert (q.argmax(1) == y).all()
    assert (q.gather(1, y[:, None]) + 1.e-13 >= C * q.scatter(1, y[:, None], 0.).amax(1, keepdim=True)).all()
    return q


def mix(b, u, y):
    """Intersection of the probability segment with all target-margin halfspaces."""
    def slack(x):
        return (x.gather(1, y[:, None]) - C*x).scatter(1, y[:, None], 0.)
    a, d = slack(b), slack(u)
    step = d - a
    lower = torch.where(step > 0., -a / step, 0.).amax(dim=1, keepdim=True)
    upper = torch.where(step < 0., -a / step, 1.).amin(dim=1, keepdim=True)
    if (lower > upper).any() or ((step == 0.) & (a < 0.)).any():
        return None
    q = b * (1. - lower) + u * lower
    assert (q.argmax(1) == y).all() and slack(q).min() >= -1.e-13
    assert (q.sum(1) - 1.).abs().max() < 1.e-10
    return q


def kl(b, q):
    assert torch.isfinite(q).all() and (q > 0.).all()
    return (b * (b.log() - q.log())).sum(1)


def stats(delta):
    n = torch.arange(1, 1 + len(delta), device=delta.device)
    values = delta.cumsum(0) / n
    assert torch.isfinite(values).all()
    return dict(peak=float(values.max()), last=float(values[-1]), token=float(delta.max()))


def measure(b, m, u, y):
    base = kl(b, m)
    qp = project(b, y)
    line = mix(b, u, y)
    dp = kl(b, qp) - base
    joint = dict(raw=stats(kl(b, u) - base), project=stats(dp))
    if line is not None:
        dl = kl(b, line) - base
        assert (dp - dl).max() < 1.e-10
        joint['line'] = stats(dl)
    ok = bool((u.argmax(1) == y).all())
    choice = {k:ok and k in joint and joint[k]['peak'] <= LIMIT for k in ('raw','line','project')}
    choice.update(switch=True, point=ok and joint['project']['token'] <= LIMIT)
    assert not choice['line'] or choice['project']
    assert not choice['point'] or choice['project']
    return dict(choices=choice, numbers=joint, replay=ok, length=len(y),
                mismatches=int((u.argmax(1) != y).sum()))


@torch.no_grad()
def distributions(rt, r):
    owner = r['owner']
    rt.seed(rt.by_order[owner]['seed'])
    batch = rt.teacher_batch(r, 'base')
    with frozen_prefix(rt, ([], [], [], [batch])):
        logits, y = shifted_scores(rt, batch)
        assert y.tolist() == r['base_tokens']
        outputs = [logits.double().softmax(-1)]
        for code in ('MED','MDU'):
            expert = rt.expert(owner, rt.checkpoint(code, owner))
            with mounted(rt, expert) as hook:
                hook.set_teacher_routing(batch['labels'])
                pred, yy = shifted_scores(rt, batch)
                assert torch.equal(y, yy)
                outputs.append(pred.double().softmax(-1))
    return *outputs, y


def run(root):
    job = read(root / 'job.json')
    assert job['prereg'] == REG
    o = Path(job['outputs'])
    start = time.time()
    rt = runtime_for(root, job, 20000, 0)
    assert len(rt.by_order) == 150
    choices, work = {}, []
    for i, q, eid, a, u in records(o):
        owner = rt.by_edit[eid]
        task = rt.by_order[owner]
        take = trigger(task['native']['reference'], a, u, rt.eos)
        choices[i] = dict(choices=dict.fromkeys(NAMES, False))
        if take:
            work.append((i, row(o, q, owner, task, u['raw_token_ids'])))
    print('CANDIDATES', len(work), len(choices), flush=True)
    for j, (i, r) in enumerate(work, 1):
        slot = root / ('result-%04d.json' % j)
        binding = digest([i, r['base_tokens'], REG])
        if slot.exists():
            x = read(slot)
            assert x['binding'] == binding
            value = x['result']
        else:
            value = measure(*distributions(rt, r))
            save(slot, dict(binding=binding, result=value))
        choices[i] = value
        if j == 1 or j % 10 == 0:
            print('DONE', j, len(work), round(time.time()-start, 2), flush=True)
    lock = close(choices, root)
    assert rt.generations == 0
    save(root/'results.lock.json', dict(choices=lock, events=len(choices), triggers=len(work),
         seconds=time.time()-start, forwards=rt.forwards, generations=rt.generations,
         peak_allocated=torch.cuda.max_memory_allocated(), prereg=REG))
    print('LOCKED', len(choices), flush=True)
