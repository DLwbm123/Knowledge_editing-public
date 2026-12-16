"""Join locked decisions to the historical full-bank CORE ledger. No new judges."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import random
import sys

NAMES = ('MED','MDU150','switch','raw','line','project','point')
SEED = 20261104


def read(p):
    return json.loads(Path(p).read_text())


def digest(q):
    return sha256(json.dumps(q, ensure_ascii=False, sort_keys=True,
                             separators=(',',':')).encode()).hexdigest()


def bootstrap(pairs):
    groups = defaultdict(list)
    for key, x in pairs:
        groups[key].append(x)
    clusters = [(sum(v), len(v)) for v in groups.values()]
    rng = random.Random(SEED)
    def sample():
        sums, sizes = zip(*rng.choices(clusters, k=len(clusters)))
        return 100*sum(sums)/sum(sizes)
    out = sorted(sample() for _ in range(10000))
    return [out[249], out[9749]]


def summary(rows, methods, pairs, source, ci):
    def group(status):
        by = defaultdict(list)
        count = Counter()
        for owner,val in status:
            by[owner].append(val)
            count[val] += 1
        bounds = [100 * mean(mean(int(v is True or (v is None and i)) for v in t)
                             for t in by.values()) for i in (0,1)]
        return dict(correct=count[True], unknown=count[None], bounds=bounds)
    info = {k:group((o,t[k]) for o,t in rows) for k in methods}
    delta = {}
    for a,b in pairs:
        count = Counter()
        low, high = defaultdict(list), defaultdict(list)
        for o,t in rows:
            x,y = t[a], t[b]
            if None in (x,y):
                count['unknown'] += 1
            elif x != y:
                count['gain' if y else 'loss'] += 1
            same = t['_identities'][a] == t['_identities'][b]
            low[o].append(0 if same else int(y is True) - int(x is not False))
            high[o].append(0 if same else int(y is not False) - int(x is True))
        d = {k:count[k] for k in ('gain','loss','unknown')}
        lo = [mean(t) for t in low.values()]
        hi = [mean(t) for t in high.values()]
        d['bounds'] = [100*mean(lo), 100*mean(hi)]
        if ci:
            d['edit_ci'] = bootstrap(list(zip(low,lo)))
            d['image_ci'] = bootstrap([(source[o],mean(v)) for o,v in low.items()])
            if lo != hi:
                d['edit_ci'][1] = bootstrap(list(zip(high,hi)))[1]
                d['image_ci'][1] = bootstrap([(source[o],mean(v)) for o,v in high.items()])[1]
            d['edits_up_down'] = [sum(v>0 for v in lo), sum(v<0 for v in hi)]
            d['images_with_gain'] = len({source[o] for o,t in rows if t[a] is False and t[b] is True})
        delta[a+'_to_'+b] = d
    return dict(events=len(rows), edits=len({o for o,t in rows}),
                images=len({source[o] for o,t in rows}), scores=info, pairs=delta)


def bank(folder):
    src = read(folder/'BASELINE.private.json')
    extra = read(folder/'DECISIONS.json')
    scores = {**src['decisions'], **extra['decisions']}
    assert src['roles']['status']=='EVALUATION_ROLES_FROZEN'
    assert src['routing']['status']=='ROUTING_FROZEN'
    consumers = {(r['arm'],r['query_id']):r for r in src['consumers']}
    assert len(consumers)==len(src['consumers'])==8592
    qids = {e['query_id'] for e in src['routing']['records']}
    assert len(qids)==2148
    return consumers, scores, qids, src['roles']['roles']


def analyze(folder, private, original):
    consumers,scores,qids,roles = bank(folder)
    rows = private['rows']
    source = {int(k):v for k,v in private['source'].items()}
    assert len(rows)==2148 and len(source)==150
    lookup, events = {}, {}
    for q in qids:
        cm, cu = (consumers[k,q] for k in ('MED','MDU150'))
        assert cm['consumer_id']==cu['consumer_id']
        j = sha256(cm['consumer_id'].encode()).hexdigest()
        t = lookup[q] = rows[j]
        assert digest(q) == t['query'] and t['med']==cm['key'] and t['mdu']==cu['key']
        match = t['choices']
        keys = {k:(t['mdu'] if k=='MDU150' or match.get(k) else t['med']) for k in NAMES}
        events[q] = {k:scores.get(v,{}).get('core_correct') for k,v in keys.items()}
        events[q]['_identities'] = keys
        if match['switch']:
            nums = t['numbers']
            for k in ('line','raw','project'):
                assert match[k] == (t['replay'] and k in nums and nums[k]['peak'] <= .001)
            assert match['point'] == (t['replay'] and nums['project']['token'] <= .001)
        else:
            assert not any(match.values())
    pairs = [('MED',a) for a in NAMES[1:]] + [(a,'project') for a in NAMES[1:] if a!='project']
    out = {}
    touched = set()
    for role in roles['1']:
        instances = [(o,q) for o in range(1,151) for q in roles[str(o)][role] if q in qids]
        touched.update(q for _,q in instances)
        values = [(o,events[q]) for o,q in instances]
        stats = summary(values,NAMES,pairs,source,role=='T2G')
        for a in ('MED','MDU150'):
            frozen = original['groups']['all'][role]['core_correct']['arms'][a]
            assert all(frozen[k]==stats[k] for k in ('events','edits'))
            assert all(frozen[k]==stats['scores'][a][k] for k in ('bounds','unknown'))
        stats['queries'] = len(set(q for _,q in instances))
        stats['taken'] = {a:sum(lookup[q]['choices'][a] for _,q in instances) for a in NAMES[2:]}
        stats['retained_repairs'] = {a:sum(t['MED'] is False and t['MDU150'] is True
                                             and t[a] is True for o,t in values) for a in NAMES[2:]}
        if role in ('T1L','T2L'):
            assert not stats['taken']['switch'], 'measure frozen Base paths before release'
            stats['additional_kl_over'] = dict.fromkeys(NAMES[2:],0)
            stats['med_token_changes'] = dict.fromkeys(NAMES[2:],0)
        out[role] = stats
    trials = [v for v in rows.values() if v['choices']['switch']]
    notes = dict(events=len(qids), distinct_scored_queries=len(touched),
                 triggers=len(trials), tokens=sum(t['length'] for t in trials),
                 mismatches=sum(t['mismatches'] for t in trials),
                 matched_score_keys=2*len(rows),
                 selected={a:sum(t['choices'][a] for t in trials) for a in NAMES[2:]},
                 project_not_line=sum(t['choices']['project'] and not t['choices']['line'] for t in trials),
                 line_infeasible=sum('line' not in t['numbers'] for t in trials),
                 limits={a:max((t['numbers'][a]['peak'] for t in trials if t['choices'][a]),default=None)
                         for a in ('project','raw','line')})
    t2 = out['T2G']['pairs']
    ok = t2['MED_to_project']['edit_ci'][0] > 0
    ok &= all(out[k]['scores']['project']['bounds'][0]==100 for k in ('T0','FIT'))
    ok &= out['T2L']['pairs']['MED_to_project']['loss']==0
    ok &= out['T2L']['additional_kl_over']['project']==0
    benefit = all(t2[a+'_to_project']['gain']>t2[a+'_to_project']['loss'] for a in ('raw','line'))
    return dict(status='EXPOSED_FROZEN_BANK_REPLAY',seed=SEED,run=private['run'],audit=notes,
                development_pass=ok, incremental_count_pass=benefit, roles=out)


if __name__=='__main__':
    answer = analyze(Path(sys.argv[1]),read(sys.argv[2]),read(sys.argv[3]))
    print(json.dumps(answer,allow_nan=False,indent=2))
