"""No answers, question IDs or group names enter these five policies."""
import unicodedata

from .scope_direction_core import eligible, test_score, decide, tier

ARMS = 'ABCDE'
LIMIT = .001


def select(step,feat,bounds):
    ans = dict.fromkeys(ARMS,'A')
    if not eligible(step):
        return ans
    if step['N'] or step['Q']:
        ans['B']='B'
    k=decide(step,feat,'KD',{'K':bounds['K']})
    ans['C']=k
    if k=='A':
        return ans
    assert step['cost']['P']<=step['cost']['K']+1.e-9
    ans['D']='P' if step['cost']['P']<=LIMIT else 'B'
    assert ans['D']!='B' or k=='B'
    if tier(step)!='dual' or (test_score(bounds['K']['absolute'],-feat['D']['K'])
                         and test_score(bounds['K']['direction'],feat['score']['K'])):
        ans['E']=ans['D']
    return ans


def tidy(s):
    # Preserve medically informative signs, units and internal punctuation.
    t=' '.join(unicodedata.normalize('NFKC',s).casefold().split())
    return t.strip(' \t.!?。！？')


def hit(answer,ref):
    return bool(answer['eos'] and not answer['cap'] and tidy(answer['raw'])==tidy(ref))


def damage(a,x):
    return (a['ok'] and not x['ok']) or (not a['copy'] and x['copy'])


def paired(pos,neg,k):
    y=neg['arms'][k]
    return (pos['arms'][k]['ok'] and not damage(neg['arms']['A'],y)
            and y['delta']<=LIMIT)
