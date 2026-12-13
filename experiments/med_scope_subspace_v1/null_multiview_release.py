"""Validate original files privately, then export just predeclared numeric fields."""
from pathlib import Path
import json
import math

from .directional_views_data import norm
from .g0_t1g import read, digest
from .null_multiview import OLD, NEW, REPLAY, caps
from .null_multiview_eval import checked, ARMS, UNLABELLED
from .null_multiview_summary import report, validate_fit

STATUS = {'fallback_B','rejected_fp32'}


def compact(t, arm):
    """A record for each attempt, counting even overwritten and rolled-back proposals."""
    limits = caps(arm)
    assert len(t['trace']) == 160 and t['train_caps'] == limits
    selected = []
    window = []
    for row in t['attempts']:
        steps = row['notes']
        active = [x for x in steps if x['trigger']]
        assert [x['step'] for x in steps] == list(range(row['start'],row['start']+len(steps)))
        assert all(x['view'] == (5 if x['step']%5==0 else 1+(x['step']-1)%4) for x in steps)
        if row['passed']:
            selected.extend(steps)
        assert all(x['status'] in STATUS | {'scalar','null'} for x in active)
        # Common fields work for the two historical states as well.
        info = dict(first=row['start'],fraction=row['fraction'],passed=row['passed'],
                    measured=row['measured'],tried=len(steps),trigger=len(active),
                    fallback=sum(x['status'] in STATUS for x in active),
                    applied=sum(x['applied'] for x in steps),
                    triggered_applied=sum(x['applied'] for x in active),
                    alpha=[x.get('original',x)['solver']['alpha'] for x in active],
                    length=sum(x['norm'] for x in steps),
                    proxy_error=row['proxy_error'])
        if arm not in OLD:
            pair = [x['paired'] for x in active]
            info.update(gap=max((p['proxy_gap'] for p in pair),default=0.),
                        restored=sum(p['restored_norm'] for p in pair),
                        proposed=sum(p['proposal_norm'] for p in pair),
                        rank=max((p['rank'] for p in pair),default=0))
            assert all(abs(x-y['alpha']) <= 1e-15 for x,y in zip(info['alpha'],pair,strict=True))
        window.append(info)
    assert selected == [a for a in t['trace'] if not a.get('skipped')]
    assert t['backwards'] == 2*sum(w['tried'] for w in window)
    item = dict(arm=arm,caps=limits,windows=window,terminal=t['terminal_kl'],
                before=t['baseline']['mean'],after=t['terminal_task']['mean'],
                refresh=len(t['refreshes']),first_trigger=t.get('first_trigger'),
                forwards=t['forwards'],backwards=t['backwards'],seconds=t['seconds'],
                protection_backwards=t['budget_backwards'])
    validate_fit(item)
    return item


def public_data(obj):
    # Neither model-facing strings nor arbitrary field names may leave the private store.
    values = {obj['prereg'],*ARMS,REPLAY,*UNLABELLED,'native','fit','official','held',
              'style','hold','fresh','modal_record_holdout','context_record_holdout'}
    fields = set(ARMS) | set((
        'prereg runtime history_flags history_kl generations training forwards peak train_sec '
        'eval_sec cache elapsed fills reused disabled events index role family number arms cap hit '
        'same kl delta new_change damaged passes fit replay arm caps windows terminal before after '
        'refresh first_trigger backwards seconds protection_backwards first fraction passed measured '
        'tried trigger fallback applied triggered_applied alpha length proxy_error gap restored '
        'proposed rank call proxy_gap restored_norm proposal_norm start B N loss'
    ).split())
    def visit(x):
        if type(x) is dict:
            if not set(x) <= fields:
                raise ValueError(('Unknown release fields',sorted(set(x)-fields)))
            for v in x.values():
                visit(v)
        elif type(x) is list:
            for v in x:
                visit(v)
        elif type(x) is str:
            if x not in values:
                raise ValueError('String outside export schema')
        elif x is not None and (type(x) not in (float,int,bool) or not math.isfinite(x)):
            raise ValueError('Invalid scalar')
    visit(obj)
    return obj


def audit_raw(raw,event,q):
    assert set(raw) == set(event['arms']) == set(ARMS)
    for label,value in raw.items():
        m = event['arms'][label]
        assert value['tokens'] and m['cap'] == (len(value['tokens'])>=128)
        assert value['eos'] or m['cap']
        if m['hit'] is not None:
            got = norm(value['answer'])
            assert m['hit'] == (not m['cap'] and bool(got) and got == norm(q['answer']))
        if m['same'] is not None:
            assert m['same'] == (not m['cap'] and value['tokens']==q['base_tokens'])


def export(root):
    assert read(root/'exit.json')['code'] == read(root/'eval.exit.json')['code'] == 0
    items, archive, links = checked(root)
    assert read(root/'results.lock.json') == dict(answers=digest(root/'answers.lock.json'),
                                               results=digest(root/'result.private.json'))
    assert read(root/'test.lock.json')['weights'] == digest(root/'weights.lock.json')
    assert read(root/'evaluation.lock.json') == dict(test=digest(root/'test.lock.json'),
                                                     questions=digest(root/'evaluation.private.json'))
    answers = read(root/'answers.lock.json')
    assert answers['questions'] == digest(root/'evaluation.lock.json')
    result = read(root/'result.private.json')
    assert result['prereg'] == read(root/'job.json')['prereg']
    k = 0
    for i,group in enumerate(read(root/'evaluation.private.json')):
        for j,entry in enumerate(group):
            path = root/f'e{i}-{j}.private.json'
            assert digest(path) == answers['files'][k]
            record = read(path)
            assert record['seal'] == answers['questions']
            event = result['events'][k]
            assert event == record['event']
            assert (i,entry['role'],entry['number']) == (event['index'],event['role'],event['number'])
            audit_raw(record['raw'],event,entry['row'])
            k += 1
    assert k == len(answers['files']) == len(result['events']) == 99
    fit = []
    for i in range(5):
        case = []
        for a in OLD + NEW:
            t = read((archive if a in OLD else root)/f'fit{i}.{a}.json')
            assert t['fixed_metric'] == links[i]['metric']
            if a in OLD:
                assert links[i]['states'][a] == t['state']
            case.append(compact(t,a))
        fit.append(case)
    replay = compact(read(root/'fit1.replay.json'),REPLAY)
    data = public_data(dict(result,fit=fit,replay=replay))
    report(data)
    json.dumps(data,allow_nan=False)
    return data


def endpoint_audit(root):
    """Post hoc CPU description only. No downstream selection or model calls."""
    from math import sqrt
    import torch
    from .runtime import load
    from .null_multiview import bind

    def low_rank(state):
        g1,g2,g3,g4 = (state['G'+str(j)].double() for j in range(1,5))
        b = torch.einsum('ia,ajb->ijb',g1[0],g2).reshape(4096,4)
        a = torch.einsum('aib,bj->aij',g3,g4[:,:,0]).reshape(4,14336)
        return b,a

    def inner(left, right):
        b, a = left
        d, c = right
        return float(((b.T @ d) * (a @ c.T)).sum())

    def delta(f, m):
        return torch.cat((f[0], -m[0]), 1), torch.cat((f[1], m[1]), 0)

    panel, archive, _ = bind(root)
    bank = load(Path(read(root/'job.json')['outputs'])/'med150-v1-20261027/run/retained/MED150.pt')
    questions = read(root/'evaluation.private.json')
    seals = read(root/'answers.lock.json')
    assert read(root/'results.lock.json')['answers'] == digest(root/'answers.lock.json')
    assert seals['questions'] == digest(root/'evaluation.lock.json')
    out = []
    k = 0
    for i, item in enumerate(panel):
        base = low_rank(bank['states'][item['task']['edit_id']])
        shifts = {}
        for a in OLD + NEW:
            parent = archive if a in OLD else root
            file = parent/f's{i}.{a}.pt'
            assert digest(file) == read(parent/f'fit{i}.{a}.json')['state']
            shifts[a] = delta(low_rank(load(file)), base)
        size = {a:sqrt(inner(v,v)/inner(base,base)) for a,v in shifts.items()}
        n,b = shifts['NV'],shifts['BV']
        cos = inner(n,b)/sqrt(inner(n,n)*inner(b,b))
        different = []
        negative_changes = {a:0 for a in ('NV','BV')}
        for j,q in enumerate(questions[i]):
            path = root/f'e{i}-{j}.private.json'
            assert digest(path) == seals['files'][k]
            result = read(path)
            assert result['seal'] == seals['questions']
            raw = result['raw']
            if raw['NV']['tokens'] != raw['BV']['tokens']:
                different.append([q['role'],q['number']+1])
            if q['role'] in ('style','hold','restyle','extra'):
                for a in negative_changes:
                    negative_changes[a] += int(raw[a]['tokens'] != raw['med']['tokens'])
            k += 1
        out.append(dict(index=i+1,relative_shift=size,cosine=cos,
                        different=different,negative_changes=negative_changes))
    assert k == len(seals['files']) == 99
    return out
