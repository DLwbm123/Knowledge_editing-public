"""Candidate identities, cost bounds and pre-registered stopping rule (CPU only)."""
from collections import Counter
from math import isfinite

LIMIT = .001
NEED = 5
ARMS = ('P','K')
KINDS = ('native','amplitude','answer','it','based','image','alternate')
INTRO = ('The answer is ', 'It is ', 'Based on the image, ', 'The image shows ')


def gate(action,visual,ratio,match,won,n,q):
    if action!='A':
        return 'frozen'
    if not visual or ratio<=1:
        return 'visual_or_scale'
    if match:
        return 'already_target'
    if not won:
        return 'competition'
    return 'scan' if n or q else 'text'


def costs(steps):
    assert 1<=len(steps)<=2
    assert all(0<=s['at']<16 and isfinite(s['P']) and isfinite(s['K'])
               and s['P']<=s['K']+1.e-9 and s['before']>=0 for s in steps)
    if len(steps)==2:
        assert steps[0]['at']<steps[1]['at']
    out = {key:max(t[key] for t in steps) for key in ARMS}
    assert not (out['K']<=LIMIT<out['P'])
    return out


def key_for(prefix,steps):
    return tuple(prefix),tuple(t['at'] for t in steps)


def add_path(paths,tag,prefix,steps):
    assert tag in KINDS and steps[-1]['at']==len(prefix)-1
    identity = key_for(prefix,steps)
    old = paths.get(identity)
    if old is None:
        paths[identity] = dict(tag=tag,prefix=list(prefix),steps=list(steps))
    else:
        assert all(old['steps'][i]==s for i,s in enumerate(steps))


def ordered(paths):
    def order(p):
        return len(p['steps']),len(p['prefix']),KINDS.index(p['tag']),p['prefix']
    return sorted(paths.values(),key=order)


def opportunity(paths):
    diff = []
    count = Counter()
    for i,p in enumerate(paths):
        v = costs(p['steps'])
        for k in ARMS:
            count[k] += v[k]<=LIMIT
        if v['P']<=LIMIT<v['K']:
            diff.append(i)
    return dict(n=len(paths),P=count['P'],K=count['K'],extra=diff)


def verdict(rows):
    # These labels are joined only after every candidate list is sealed.
    assert len(rows)==571 and len({r['query'] for r in rows})==571
    assert all(type(r['correct']) is bool for r in rows)
    misses = [r for r in rows if not r['correct']]
    assert len(misses)==31
    def stats(sub):
        opportunities = [(r,opportunity(r['paths'])) for r in sub]
        extra = [(r,o) for r,o in opportunities if o['extra']]
        return dict(n=len(sub),scanned=sum(r['reason']=='scan' for r in sub),
                    paths=sum(o['n'] for r,o in opportunities),
                    P=sum(o['P'] for r,o in opportunities),K=sum(o['K'] for r,o in opportunities),
                    P_events=sum(o['P']>0 for r,o in opportunities),
                    K_events=sum(o['K']>0 for r,o in opportunities),
                    extra_paths=sum(len(o['extra']) for r,o in extra),events=len(extra),
                    images=len({r['image'] for r,o in extra}),
                    with_scalar=sum(o['K']>0 for r,o in extra),
                    queries=sorted(r['query'] for r,o in extra))
    summary = dict(all=stats(rows),wrong=stats(misses),right=stats([r for r in rows if r['correct']]))
    return dict(summary,advance=summary['wrong']['events']>=NEED)
