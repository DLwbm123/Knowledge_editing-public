"""Training-only early stop. Never imports an evaluation ledger or reads probes."""
from collections import Counter
from .training_cover_release import descriptor, outcome, training
from .training_cover_solve import LABELS, record
from .training_cover_data import read, digest, GRID


def partial(root):
    status = read(root/'pause.json')
    assert status['fit'] == digest(root/'fits.lock.json')
    assert not status['test_started'] and not status['inner_started']
    assert not any((root/f'{n}.lock.json').exists() for n in ('calibration','test_access','results'))
    train, runs = read(root/'train.lock.json'), read(root/'fits.lock.json')
    assert len(runs['records']) == 16
    assert all(t['ok'] for group in train['checks'] for t in group)
    ledger = read(root/'ledger.json')
    assert len(ledger) == 8
    people, complete, incomplete = [], [], []
    for i, img in enumerate(ledger):
        aud = img['audit']
        people.append(dict(image=i+1, groups=len(img['groups']), candidates=len(aud),
                           used=sum(r['used'] for r in aud),
                           previous=sum(r['prior_other_guard'] for r in aud),
                           fits={a:training(root,i,a) for a in ('BV','U')}))
        for h in range(len(img['groups'])):
            n = root/f'solve{i}.{h}.a.json'
            if not n.exists():
                continue
            if not (root/f'solve{i}.{h}.b.json').exists():
                sparse = read(n)
                incomplete.append(dict(image=i+1, fold=h+1, sparse=descriptor(sparse),
                                       decision=outcome(sparse['trials']['A'])))
                continue
            a,b,w = record(root,i,h)
            complete.append(dict(image=i+1, fold=h+1, sparse=descriptor(a), cross=descriptor(b),
                                 decisions={k:outcome(w[k]) for k in LABELS}))
    assert len(complete) == status['complete'] == 9 and len(incomplete) == 1
    counts = {k:dict(Counter(f['decisions'][k]['status'] for f in complete)) for k in LABELS}
    failed = {k:sorted({f['image'] for f in complete if not f['decisions'][k]['accepted']})
              for k in LABELS}
    assert all(len(failed[k]) >= 2 for k in LABELS if k != 'A')
    return dict(status='STOPPED_TRAINING_ONLY', original_folds=25,
                fit_seconds=runs['elapsed'], checked_prefixes=sum(map(len,train['checks'])),
                images=people, complete=complete, incomplete=incomplete,
                thresholds=list(GRID), status_counts=counts, failed_images=failed,
                evaluation_started=False, calibration_completed=False)
