"""Merge the locked verification without modifying original outcomes or reading raw text."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from .analytic_decision_summary import metrics, summarize


def paired(rows, arm):
    totals = Counter()
    effects = []
    for row in rows:
        a = row['arms']
        raw, switch, pr = [a[arm+s] for s in ('','/switch','/project')]
        assert all(raw[k]==switch[k]==pr[k] for k in ('hit','trigger','agrees_base','same_med','cap'))
        if 'delta' not in pr:
            totals['missing'] += 1
            continue
        n = pr['changes']
        assert n==switch['changes']==raw['changes']
        diff = pr['delta']-switch['delta']
        assert abs(diff*pr['positions']-pr['changed_effect']) < 1e-8
        totals['flips'] += n
        totals['n'] += 1
        totals['affected'] += int(n>0)
        totals['lower'] += int(diff < -1e-12)
        totals['higher'] += int(diff > 1e-12)
        totals['saved'] += int(pr['delta']<=.001<switch['delta'])
        totals['lost'] += int(switch['delta']<=.001<pr['delta'])
        totals['raw_over'] += int(raw['delta']>.001)
        totals['switch_over'] += int(switch['delta']>.001)
        totals['project_over'] += int(pr['delta']>.001)
        totals['changed_from_med'] += int(not pr['same_med'])
        totals['target'] += int(pr['trigger'])
        effects.append(dict(source=row['index'],ordinal=row['ordinal'],role=row['role'],
                            raw=raw['delta'],switch=switch['delta'],project=pr['delta'],
                            raw_base_kl=raw['base_kl'],med_base_kl=a['med']['base_kl'],
                            flips=n,positions=pr['positions'],same_med=raw['same_med'],
                            target=raw['trigger']))
    assert totals['lower']+totals['higher']<=totals['affected']
    avg = mean(e['project']-e['switch'] for e in effects) if effects else None
    return dict(**totals,mean_delta_difference=avg,events=effects)


def closeout(root):
    def read(name):
        return json.loads((root/name).read_text())
    assert read('exit.json')['code']==read('4/exit.json')['code']==0
    results = summarize(root)
    corrected = read('4/verified.json')
    rows = [read(p.name) for p in sorted(root.glob('[01]-*.json')) if not p.name.endswith('.private.json')]
    inherited = [r for r in rows if r['role'].startswith('n5a')]
    def keys(values):
        return sorted((r['phase'],r['index'],r['role'],r['ordinal']) for r in values)
    assert keys(corrected['events'])==keys(inherited) and len(inherited)==10
    assert max(r['replay_error'] for r in corrected['events'])<=1e-6
    results['prefix_check'] = dict(runtime=corrected['runtime'],n=len(inherited),
            valid=sum(r['valid'] for r in corrected['events']),
            unchanged=sum(r['parent_tokens_same'] for r in corrected['events']),
            beyond_128=sum(r['length']>128 for r in corrected['events']),
            replay_max=max(r['replay_error'] for r in corrected['events']))
    results['notes'] = ['All original n5a/n5a_overlap role statistics use the inherited parent prefix.',
        'Original N5a exact is target trigger only. Use framed_verified for the correct Base path.',
        'Verified N5a exact denotes matching the parent reference. It is not an independent question.',
        'All official/held scores are normalized exact matches. No external judging.']
    for phase,main in [('0','D'),('1','D2')]:
        panel = results['panels'][phase]
        sub = [r for r in rows if r['phase']==phase]
        framed = [r for r in corrected['events'] if r['phase']==phase]
        assert len(framed)==5 and set(r['index'] for r in framed)==set(range(1,6))
        for k,arm in panel['arms'].items():
            arm['roles']['framed_verified'] = metrics(framed,k)
        groups = {role:[r for r in sub if r['role']==role] for role in (
                'hold_ind','cross_conflict','cross_nogold','cross_aligned')}
        groups.update(framed_verified=framed,stress=[r for r in sub if r['role'].startswith('cross_')]+framed)
        panel['paired'] = {a:{k:paired(values,a) for k,values in groups.items()}
                            for a in sub[0]['trace']}
        panel['main']=main
        assert sum(e['steps'] for r in sub for e in r['trace'].values())==panel['checked_tokens']
        for k in ('official','held','native','fit'):
            for a in sub[0]['trace']:
                for suffix in ('/switch','/project'):
                    assert panel['arms'][a]['roles'][k]==panel['arms'][a+suffix]['roles'][k]
    results['storage_bytes_at_verification']=read('4/exit.json')['storage']
    results['total_elapsed']=read('4/exit.json')['elapsed']
    return results


if __name__=='__main__':
    print(json.dumps(closeout(Path.cwd()),ensure_ascii=False,indent=2,allow_nan=False))
