"""Score training-only question decisions and retain unknown outcomes."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys

from .prefix_budget150_score import bank, read, summary, digest

METHODS = ('MED','MDU150','span','near','writer','hybrid','always')
PAIRS = [('MED','span'),('MDU150','span'),('near','span'),('writer','span'),
         ('span','hybrid'),('MDU150','hybrid'),('MDU150','writer')]


def legacy(input_dir, be_dir, consumers, scores):
    packet = read(be_dir/'PACKET_PRIVATE.json')
    cfg = read(be_dir/'config.json')
    old = read(cfg['accepted_contract'])
    current = read(input_dir.parents[1]/'med146_single_sequential_v133_20261027/scoring_recovery1/SCORING_CONTRACT.json')
    for field in ('protocol','prompt','model','reasoning_effort'):
        assert old[field]==current[field]
    assert old['model']=='gpt-6-astra' and old['reasoning_effort']=='medium'
    assert old['protocol']=='MEDPROP_SMALL4_CORE_FULL_SOURCE_V1'
    aliases = {}
    for t in packet['consumers']:
        if t['mode']!='bank' or t['prefix']!=150:
            continue
        q = t['query_id']
        assert consumers['BE',q]['key']==t['key']
        p = packet['payloads'][t['key']]
        h = digest(dict(protocol=old['protocol'],model=old['model'],reasoning=old['reasoning_effort'],
                        question=p['question'],gold_answer=p['gold_answer'],raw_base_answer=p['raw_base_answer']))
        v = scores[t['key']]['core_correct']
        assert aliases.setdefault(h,v)==v
        if h in scores:
            assert v==scores[h]['core_correct']
    return aliases


def score(folder, be_dir, work):
    co,scores,qids,roles = bank(folder)
    extra = legacy(folder,be_dir,co,scores)
    packet = read(work/'span.join.private.json')
    prior = read(work/'join.private.json')
    source = {int(k):v for k,v in prior['source'].items()}
    assert len(packet['rows'])==len(qids)==len(prior['rows'])
    indexed = {}
    for q in qids:
        j = sha256(co['MED',q]['consumer_id'].encode()).hexdigest()
        t = packet['rows'][j]
        h = prior['rows'][j]
        assert h['query']==digest(q)
        assert h['med']==co['MED',q]['key'] and h['mdu']==co['MDU150',q]['key']
        keys = dict(m=h['med'],u=h['mdu'],p=h['mdu'],y=t['target_key'])
        branch = dict(MED='m',MDU150='u',**t['paths'])
        if branch['hybrid']=='p':
            assert h['choices']['project']
        key = {a:keys[c] for a,c in branch.items()}
        e = {a:t['exact']['u' if c=='p' else c] for a,c in branch.items()}
        core = {a:scores.get(k,{}).get('core_correct') for a,k in key.items()}
        strict = dict(core)
        for a,c in branch.items():
            if c=='y' and core[a] is None and key[a] in extra:
                core[a] = extra[key[a]]
        for v in (core,strict,e):
            v['_identities'] = key
        indexed[q] = (core,e,strict,branch,t['accept'])
    result = {}
    for role in roles['1']:
        rows = [(o,indexed[q]) for o in range(1,151) for q in roles[str(o)][role] if q in qids]
        c,e,strict = [summary([(o,t[i]) for o,t in rows],METHODS,PAIRS if i!=2 else [],source,
                               i!=2 and role=='T2G') for i in range(3)]
        result[role] = dict(core=c,exact=e,key_only=strict['scores'],
            taken={a:dict(Counter(t[3][a] for o,t in rows)) for a in METHODS},
            accepted={a:sum(t[4][i] for o,t in rows) for i,a in enumerate(('span','near'))})
    s = result['T2G']['core']
    primary = s['scores']['span']['bounds'][0] > s['scores']['MDU150']['bounds'][1]
    primary &= all(result[a]['core']['scores']['span']['bounds'][0]==100 for a in ('T0','FIT'))
    primary &= result['T2L']['taken']['span']=={'m':54}
    g = result['T1G']['core']['scores']
    primary &= g['span']['bounds'][0]>=g['MED']['bounds'][0]
    secondary = s['pairs']['near_to_span']['image_ci'][0]>0
    secondary &= result['T2L']['taken']['span']==result['T2L']['taken']['near']=={'m':54}
    return dict(status='FROZEN_RETRIEVAL_REPLAY', pass_primary=primary, pass_vs_near=secondary,
                train=packet['train'],seconds=packet['seconds'],queries=len(indexed),
                direct_all={a:sum(t[3][a]=='y' for t in indexed.values()) for a in METHODS},roles=result)


if __name__=='__main__':
    print(json.dumps(score(*map(Path,sys.argv[1:])),allow_nan=False,indent=2))
