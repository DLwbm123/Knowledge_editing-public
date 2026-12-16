"""Export only typed, anonymous ordinals and statistics; no model responses."""
from .training_cover_data import BUDGET, GRID, GROUPS, digest, fold, freeze, read
from .training_cover_fit import REG
from .training_cover_solve import LABELS, record
from .training_cover_eval import METHODS, calibrated

STATUS = {'accepted', 'identity', 'positive', 'sequence', 'cap', 'no_radius', 'stationary',
          'lower_bound', 'zero_normal', 'radius', 'uncertified', 'round_limit', 'grid_exhausted'}


def selected(x, names):
    data = {}
    for name in names.split():
        if name in x:
            val = x[name]
            assert val is None or type(val) in (int, float, bool), (name,type(val))
            data[name] = val
    return data


def numbers(items):
    assert all(type(u) in (int,float,bool) for u in items)
    return list(items)


def outcome(r):
    assert r['status'] in STATUS
    o = dict(status=r['status'], **selected(r, 'triggered accepted t attempted'))
    if 'attempted' not in r:
        o['rounds'] = len(r['trials'])-1
    if r.get('first_kl') is not None:
        t = r['first_kl']
        o['first_kl'] = dict(**selected(t,'alpha gap peak'), positive=numbers(t['positive']))
    if r['accepted']:
        t = r['selected']
        assert t['behavior']['ok']
        o['selected'] = dict(**selected(t, 'alpha peak max_excess gap min_margin radius_ratio parallel orthogonal movement'),
                             values=numbers(t['values']), positives=numbers(t['behavior']['positive']),
                             same=numbers(t['behavior']['same']))
    if r['trials']:
        end = r['trials'][-1]
        o['last'] = selected(end, 'max_excess gap min_margin radius_ratio movement peak alpha')
        if 'behavior' in end:
            behavior=end['behavior']
            o['last']['positive']=numbers(behavior['positive'])
            if 'first' in behavior:
                o['last']['first_sequence_rejection']=int(behavior['first'])
        if 'qp' in end:
            o['qp'] = selected(end['qp'],'active n retained max_residual relative gap complementarity stationarity lower radius_ratio')
    if 'attempted' in r:
        o['kl_steps'] = len(r['trials'])
        o['margin_steps'] = sum(v['passed'] for v in r['trials'])
        o['rejections'] = {k:sum(t.get('behavior',{}).get('reason') == k for t in r['trials'])
                           for k in ('positive','sequence','cap')}
    return o


def descriptor(package):
    meta = package['meta']
    info = selected(meta,'n radius min_margin positions')
    for k in ('extra_hits', 'bv', 'u', 'same_med', 'same_u', 'rule'):
        info[k] = numbers(meta[k])
    info.update(selected(package,'seconds forwards generations backwards'))
    return info


def summary_fold(root,i,h,inner,test):
    first,second,solutions = record(root,i,h)
    refs = {}
    refs['M'] = read(root/f'metric{i}.json')['initial']
    for k in ('BV','U'):
        refs[k] = read(root/f'check{i}.{k}.json')['fingerprint']
    refs.update({a:v['fingerprint'] for a,v in solutions.items()})
    sets = list(GROUPS.values())[i]
    idx = fold(sets,h)
    assert first['meta']['guards'][6:] == [f'n{z}.{k}' for z,k in idx['sparse']]
    assert second['meta']['guards'][6:] == [f'n{z}.{k}' for z,k in idx['cross']]
    pos = {a:numbers(test[a]) for a in METHODS}
    assert {k:v[8] for k,v in pos.items()} == inner['context']
    neg = {}
    for role in ('style','topic','both'):
        events = inner['negatives'][role]
        assert [(x['z'],x['form']) for x in events] == idx[role]
        neg[role] = [dict(**selected(v, 'z form'),
                          data={a:selected(v['data'][a], 'kl delta seq same cap') for a in METHODS})
                     for v in events]
    unique = {}
    groups = {k:unique.setdefault(refs[k],len(unique)) for k in METHODS}
    return dict(fold=h+1, weights=groups, sparse=descriptor(first), cross=descriptor(second),
                decisions={k:outcome(solutions[k]) for k in LABELS}, positives=pos, negatives=neg)


def training(root,i,a):
    r = read(root/f'fit{i}.{a}.json')
    return dict(steps=len(r['trace']), applied=sum(bool(t['applied']) for t in r['trace']),
                attempts=len(r['attempts']), accepted=sum(bool(t['passed']) for t in r['attempts']),
                terminal=numbers(r['terminal_kl']),
                **selected(r, 'seconds forwards backwards budget_backwards'))


def publishable(root):
    cfg, panel, groups = calibrated(root)
    assert cfg['prereg'] == REG
    access = read(root/'test_access.lock.json')
    assert access['receipt'] == digest(root/'calibration.lock.json')
    seal = read(root/'results.lock.json')
    assert seal['calibration'] == access['receipt'] and seal['access'] == digest(root/'test_access.lock.json')
    ledger = read(root/'ledger.json')
    public = []
    checks = read(root/'train.lock.json')['checks']
    cal = read(root/'calibration.lock.json')['decided']
    for i,sets in enumerate(GROUPS.values()):
        assert list(map(tuple,ledger[i]['groups'])) == list(sets)
        assert seal['files'][i] == digest(root/f'test{i}.json')
        raw = read(root/f'test{i}.json')
        assert raw['answers'] == digest(root/f'test{i}.private.json')
        internal = read(root/f'shadow{i}.json')
        assert internal['answers'] == digest(root/f'shadow{i}.private.json')
        assert raw['unique'] == internal['unique']
        folds = [summary_fold(root,i,h,inner,test) for h,(inner,test) in
                 enumerate(zip(internal['folds'],raw['results'],strict=True))]
        assert len(folds) == len(sets)
        audit = [selected(v,'position draft_train prior_other_guard used') for v in ledger[i]['audit']]
        counters=read(root/f'solve{i}.{len(sets)-1}.b.json').get('product') or {}
        product=selected(counters, 'checked disabled full_seconds trial_seconds fallback certified '
                         'rows_skipped jvps explicit_rows max_product_error max_scaled_error '
                         'max_step_error min_interior fp32_equal full_residual triggered')
        public.append(dict(image=i+1, audit=audit, groups=sets, product=product,
                           prefix=dict(n=len(checks[i]), pass_n=sum(c['ok'] for c in checks[i]),
                                       teacher_errors=sum(c['teacher'] for c in checks[i])),
                           training={a:training(root,i,a) for a in ('BV','U')},
                           unique=int(raw['unique']), folds=folds,
                           selection={a:selected(cal[i][a],'selected')['selected'] for a in ('P','S')}))
    stages = {k:selected(read(root/(k+'.lock.json')), 'forwards generations peak elapsed')
              for k in ('fits','choices','calibration','results')}
    work = [selected(read(f),'stage forwards generations') for f in sorted(root.glob('count.*.json'))]
    assert read(root/'exit.json')['reason'] == 'completed'
    final = selected(read(root/'exit.json'),'elapsed storage')
    if (root/'handoff.json').exists():
        log = read(root/'handoff.json')
        assert log['original_deadline'] == cfg['deadline'] and log['rev']=='82e8eaa5d395d72ddd93e693f05c7ce2c7c8dbe0'
        for name,sha in log['saved'].items():
            assert digest(root/name)==sha
        assert len(log['saved']) == 18
        final['prior_folds']=len(log['saved'])//2
        final['prior_elapsed']=float(log['earlier']['elapsed'])
        final['prior_code']=int(log['earlier']['code'])
    freeze(root/'public.json',dict(schema=1, prereg=REG, budget=BUDGET, grid=GRID, images=public,
                                  stages=stages, work=work, total=final))
    print('EXPORT',len(public),sum(len(x['folds']) for x in public),flush=True)
