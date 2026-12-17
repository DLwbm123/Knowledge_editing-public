"""Frozen content checks and accounting without access to any T2G reference."""
from collections import Counter
import re
import unicodedata

REG = 'bbada9b4657e7b2bcbb7c334dd0cd2ced13971e5'
EPS = .001
WIDTH = 160
WRAPPERS = ('Please give a complete response to the question below.\n',
            'What is your answer to the following question?\n')


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def terms(s):
    return re.findall(r'[a-z0-9]+|[\u4e00-\u9fff]', norm(s))


def chunks(s):
    # Do not split on a decimal point, a modifier or an internal hyphen.
    pieces = re.split(r'[,;、。]|\band\b', norm(s))
    return [terms(v) for v in pieces if terms(v)]


def contains(words, part):
    n = len(part)
    return any(words[j:j+n] == part for j in range(len(words)-n+1))


def coverage(target, text):
    goal, words = terms(target), terms(text)
    assert goal
    parts = chunks(target)
    need = Counter(goal) - Counter(words)
    return dict(terms=len(goal), missing=sum(need.values()), empty=not words,
                parts=len(parts), present=sum(contains(words, p) for p in parts),
                exact=norm(text)==norm(target))


def qualified(target, text):
    """Conservative lexical endpoint. A substitute for neither CORE nor a scope test."""
    v = coverage(target, text)
    if v['missing'] or v['parts'] != v['present']:
        return False
    # Match qualifiers in order. Keep numbers with their decimals and units.
    marker = (r'\d+(?:[.]\d+)?(?:\s*(?:mm|cm|ml|kg|%))?|'
              r'\b(?:no|not|none|never|without|negative|absent|absence|denies|cannot|'
              r'unclear|possible|possibly|unlikely|uncertain|unable|lack|left|right|'
              r'bilateral|unilateral|only|neither|either|except|more|less|'
              r'one|two|three|four|five|six|seven|eight|nine|ten)\b|[无不未否左右双]')
    def markers(s):
        return [w.replace(' ', '') for w in re.findall(marker, norm(s))]
    return markers(text)==markers(target)


def decision(paths):
    """Paths are ordered by depth, then by the shared order of their edges."""
    return {key:next((i for i,p in enumerate(paths) if key in p['arms'] and p['complete']), None)
            for key in ('K','P')}


def public_steps(steps):
    return [{k:s[k] for k in ('at','before','K','P','best','tag')} for s in steps]


def opportunity(t):
    paths = t['paths']
    idx = decision(paths)
    assert t['pick']==idx
    flags = {}
    for key in 'KP':
        subset = [v for v in paths if key in v['arms']]
        flags[key] = dict(n=len(subset),gain=sum(v['gain'] for v in subset),
                          full=sum(v['complete'] for v in subset))
    only = [p for p in paths if 'P' in p['arms'] and max(s['K'] for s in p['steps'])>EPS]
    flags['only'] = dict(n=len(only),gain=sum(p['gain'] for p in only),
                         full=sum(p['complete'] for p in only))
    p = paths[idx['P']] if idx['P'] is not None else None
    flags.update(different=bool(p and t['different']),
                 exclusive=bool(p and t['different'] and max(s['K'] for s in p['steps'])>EPS),
                 strict=bool(p and not flags['K']['full'] and flags['only']['full']))
    return flags


def verdict(rows):
    assert len(rows)==len({r['query'] for r in rows})==571
    assert sum(not r['correct'] for r in rows)==31
    def group(sub):
        values=[(v,opportunity(v)) for v in sub]
        marks=[v for v,r in values if r['different']]
        result=dict(n=len(sub),reasons=dict(Counter(v['reason'] for v in sub)),
                    possible=len(marks),images=len({v['image'] for v in marks}),
                    queries=sorted(v['query'] for v in marks),
                    strict=sum(r['strict'] for _,r in values),
                    exclusive=sum(r['exclusive'] for _,r in values),
                    alternative=sum(r['only']['full']>0 and r['K']['full']>0 for _,r in values))
        for kind in ('K','P','only'):
            result[kind]={stat:dict(paths=sum(r[kind][stat] for _,r in values),
                          events=sum(r[kind][stat]>0 for _,r in values),
                          images=len({v['image'] for v,r in values if r[kind][stat]>0}))
                          for stat in ('n','gain','full')}
        return result
    bad=group([r for r in rows if not r['correct']])
    return dict(all=group(rows),wrong=bad,right=group([r for r in rows if r['correct']]),
                advance=bad['possible']>=5)
