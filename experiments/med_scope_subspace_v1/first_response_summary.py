"""Replay gate 1 on the public anonymous event table. No private data or GPU needed.

Run with Python 3.10+ and NumPy. The optional command-line argument is the
public MDU_FIRST_RESPONSE_EVENTS.json. Results are printed as JSON on stdout.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ARMS = 'ABCD'
PAIRS = ('DB', 'CA', 'CB', 'BA', 'DC', 'DA')
REG = '78c2ff7b78fe4abfcdbceb4d7c80f3158da94e06'
SEED = 20261216
BOOT = 10000


def validate(bundle):
    assert bundle['registration'] == REG
    events = bundle['events']
    assert len(events) == 557
    assert sum(r['old_mdu'] for r in events) == 488
    assert sum(r['old_med'] for r in events) == 442
    assert sum(not r['routed_owner'] for r in events) == 7
    assert sum(r['arms']['A']['cap'] for r in events) == 3
    assert bundle['max_geometry_error'] < 1e-6 and bundle['stats']['max_a_norm_error'] < 1e-6
    known, origins, owner_image = {}, {}, {}
    for r in events:
        assert r['native_over_query'] > 0 and abs(r['cosine']) <= 1.00000001
        assert owner_image.setdefault(r['edit'], r['image']) == r['image']
        assert r['old_mdu'] or (not r['old_med'] and r['routed_owner'])
        arms = r['arms']
        assert set(arms) == set(ARMS)
        assert arms['A']['core'] is r['old_mdu'] and not arms['A']['changed']
        assert arms['A']['origin'] == 'ledger'
        for a in arms.values():
            assert a['changed'] == (a['first'] or a['suffix'])
            token = a['payload']
            origin = a['origin']
            assert origin in ('ledger','legacy','blind','unknown')
            assert (origin == 'unknown') == (a['core'] is None)
            assert type(a['core']) in (bool, type(None))
            identity = (a['core'], a['exact'], origin)
            assert known.setdefault(token, identity) == identity
            assert origins.setdefault(token, origin) == origin
            if not a['changed']:
                assert token == arms['A']['payload'] and a['cap'] == arms['A']['cap']
    assert dict(Counter(origins.values())) == bundle['unique_by_origin']
    return events


def label(a, mode='strict'):
    if mode == 'raw_exact':
        return a['exact']
    if mode != 'core' and a['cap']:
        return False
    if mode == 'exact':
        return a['exact']
    if mode == 'history' and a['origin'] not in ('ledger', 'legacy'):
        return None
    assert mode in ('strict', 'core', 'history')
    return a['core']


def span(values):
    values = list(values)
    return [values.count(True), len(values) - values.count(False)]


def percent(n, d):
    return round(100*float(n)/float(d), 6)


class Clusters:
    """Draw whole source images; each occurrence contributes all its events."""
    def __init__(self, rows):
        self.rows = rows
        images = sorted({r['image'] for r in rows})
        self.index = {v:i for i,v in enumerate(images)}
        self.n = len(images)
        self.groups = np.array([self.index[r['image']] for r in rows])
        self.count = np.bincount(self.groups)
        rng = np.random.default_rng(SEED)
        draw = rng.integers(0, self.n, size=(BOOT, self.n))
        self.weights = np.zeros((BOOT, self.n), dtype=np.int64)
        np.add.at(self.weights, (np.arange(BOOT)[:,None], draw), 1)
        self.n_boot = self.weights @ self.count

    def difference(self, terms, mode='strict', ci=True):
        # A repeated (question, reference, exact decoded string) has one decision.
        # Unknown signs can cancel within AND across events in each resample.
        observed = np.zeros(self.n, dtype=np.int64)
        uncertain = {}
        for g,r in zip(self.groups, self.rows, strict=True):
            for arm, sign in terms.items():
                a = r['arms'][arm]
                val = label(a, mode)
                if val is None:
                    k = a['payload']
                    if k not in uncertain:
                        uncertain[k] = np.zeros(self.n, dtype=np.int64)
                    uncertain[k][g] += sign
                else:
                    observed[g] += sign*int(val)
        terms_left = [x for x in uncertain.values() if x.any()]
        coef = np.stack(terms_left, axis=1) if terms_left else np.zeros((self.n, 0), dtype=np.int64)
        def endpoints(y, coeff):
            return y + np.minimum(coeff,0).sum(axis=-1), y + np.maximum(coeff,0).sum(axis=-1)
        lo, hi = endpoints(observed.sum(), coef.sum(axis=0))
        lower, upper = endpoints(observed, coef)
        result = dict(count=[int(lo),int(hi)], pct=[percent(x,len(self.rows)) for x in (lo, hi)],
                      images_net_positive=int((lower>0).sum()), images_net_negative=int((upper<0).sum()),
                      images_undetermined=int(((lower<=0)&(upper>=0)&(lower!=upper)).sum()))
        if ci:
            obs = self.weights @ observed
            lows, highs = endpoints(obs, self.weights @ coef)
            result['ci95_pct'] = [round(float(np.quantile(100*arr/self.n_boot,q)),6)
                                  for arr,q in ((lows,.025),(highs,.975))]
        return result

    def pair(self, first, second, mode='strict', ci=True):
        # Positive sign denotes the first arm winning over the second.
        out = self.difference({first:1, second:-1}, mode, ci)
        gain = loss = unresolved = tied = 0
        for r in self.rows:
            a,b = (r['arms'][t] for t in (first,second))
            x,y = label(a,mode), label(b,mode)
            if None in (x,y):
                if x is None and y is None and a['payload'] == b['payload']:
                    tied += 1
                else:
                    unresolved += 1
            elif x == y:
                tied += 1
            elif x:
                gain += 1
            else:
                loss += 1
        assert gain+loss+unresolved+tied == len(self.rows)
        equal_text = sum(r['arms'][first]['payload'] == r['arms'][second]['payload']
                         for r in self.rows)
        out.update(gain=gain, loss=loss, tied=tied, unresolved=unresolved, equal_text=equal_text)
        return out


def arm_counts(cluster, t):
    rows = cluster.rows
    arm = [r['arms'][t] for r in rows]
    ref = [r['arms']['A'] for r in rows]
    joint = list(zip(arm,ref,strict=True))
    kept = [a for a,b in joint if not b['cap']]
    inherited = [a for a,b in joint if b['cap']]
    origin = Counter(a['origin'] for a in arm)
    return dict(strict=cluster.difference({t:1}),
                historical_only=span(label(a,'history') for a in arm),
                core_including_caps=span(label(a,'core') for a in arm),
                norm_exact=sum(label(a,'exact') for a in arm),
                norm_exact_including_caps=sum(a['exact'] for a in arm),
                origin=dict(origin), caps=sum(a['cap'] for a in arm),
                new_caps=sum(a['cap'] for a in kept), same_event_caps=sum(a['cap'] for a in inherited),
                originally_capped_pass=span(label(a) for a in inherited),
                originally_uncapped_pass=span(label(a) for a in kept),
                unchanged_tokens=sum(not a['changed'] for a in arm),
                different_first=sum(a['first'] for a in arm),
                different_suffix=sum(a['suffix'] for a in arm),
                different_suffix_only=sum(a['suffix'] and not a['first'] for a in arm),
                different_raw_text=sum(a['payload']!=b['payload'] for a,b in joint),
                correct_after_first_change=span(label(a) for a in arm if a['first']),
                correct_after_suffix_only=span(label(a) for a in arm if a['suffix'] and not a['first']),
                uncapped_incorrect=sum(not a['cap'] and a['core'] is False for a in arm),
                new_uncapped_wrong=sum(not a['cap'] and a['core'] is False for a in kept),
                new_core_wrong_any_stop=sum(a['core'] is False for a in kept))


def patterns(rows, mode):
    def code(row):
        return ''.join({True:'1',False:'0',None:'?'}[label(row['arms'][k], mode)] for k in 'BCD')
    return dict(sorted(Counter(map(code, rows)).items()))


def geometry(rows):
    def quantile(field):
        return [round(float(x), 7) for x in np.quantile([r[field] for r in rows], [.25,.5,.75])]
    return dict(native_over_query_q25_50_75=quantile('native_over_query'),
                cosine_q25_50_75=quantile('cosine'),
                native_stronger=sum(r['native_over_query']>1 for r in rows))

def summarize(rows, main=True):
    cluster = Clusters(rows)
    arms = {t:arm_counts(cluster,t) for t in ARMS}
    metrics = dict(events=len(rows), edits=len({r['edit'] for r in rows}), images=cluster.n,
                   arms=arms, geometry=geometry(rows), pairs={k:cluster.pair(*k) for k in PAIRS})
    if main:
        metrics.update(hist_pairs={k:cluster.pair(*k,mode='history') for k in PAIRS},
                       exact_pairs={k:cluster.pair(*k,mode='exact') for k in PAIRS},
                       semantic_pairs={k:cluster.pair(*k,mode='core') for k in PAIRS},
                       patterns=patterns(rows,'strict'), exact_patterns=patterns(rows,'exact'),
                       interaction=cluster.difference(dict(D=1,B=-1,C=-1,A=1)))
    return metrics


def build(bundle):
    events = validate(bundle)
    errors = [r for r in events if not r['old_mdu']]
    controls = [r for r in events if r['old_mdu']]
    fixed = [r for r in controls if not r['old_med']]
    assert len(errors) == 69 and len(fixed) == 46
    repair, preserve = summarize(errors), summarize(controls)
    assert (repair['edits'],repair['images']) == (60,58)
    assert (preserve['edits'],preserve['images']) == (149,129)
    assert repair['arms']['A']['strict']['count'] == [0,0]
    assert preserve['arms']['A']['strict']['count'] == [485,485]

    def balance(t):
        r = repair['arms'][t]['strict']['count']
        p = preserve['arms'][t]['strict']['count']
        return [r[i] + p[i] - 488 for i in range(2)]

    points = dict(at_least_15=repair['arms']['D']['strict']['count'][0]>=15,
                  retain_all_488=preserve['arms']['D']['strict']['count'][0]==488,
                  positive_net_D_over_B=repair['pairs']['DB']['count'][0]>0,
                  two_images_D_over_B=repair['pairs']['DB']['images_net_positive']>=2,
                  no_new_damage_D_over_B=(preserve['pairs']['DB']['loss']==0 and
                                         preserve['pairs']['DB']['unresolved']==0))
    c_signal = (repair['arms']['C']['strict']['count'][0] >= 15 and
                preserve['arms']['C']['strict']['count'][0] == 488)
    result = dict(registration=REG,seed=SEED, replicates=BOOT, stats=bundle['stats'],
                  max_geometry_error=bundle['max_geometry_error'], unique_by_origin=bundle['unique_by_origin'],
                  repair=repair, preserve=preserve,
                  previously_fixed=summarize(fixed,False),
                  off_owner_preserve=summarize([r for r in controls if not r['routed_owner']], False),
                  balance_vs_archived_488={t:balance(t) for t in ARMS},
                  criteria=points, passed=all(points.values()), C_signal=c_signal)
    return result


if __name__ == '__main__':
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).resolve().parents[2]/'reports'/'med_scope_subspace_v1_20261128'/
        'MDU_FIRST_RESPONSE_EVENTS.json')
    print(json.dumps(build(json.loads(path.read_text())), indent=2, allow_nan=False))
