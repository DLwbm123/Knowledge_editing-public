"""Rebuild the anonymous opportunity audit and check every decision against the frozen ledgers."""
import json
from collections import Counter
from math import isfinite
from pathlib import Path

from .fact_completion_core import EPS, REG, WIDTH, decision, opportunity, verdict
from .scope_direction_summary import group_records, SOURCES, REG as PARENT


def check_step(s,n):
    assert 0<=s['at']<n and 0<=s['before'] and s['best'] in ('L','R','V','T')
    assert all(isfinite(s[k]) and s[k]+s['before']>=-1.e-9 for k in 'KP')
    assert s['P']<=s['K']+1.e-9


def training(items):
    assert len(items)==150 and len({t['fold_image'] for t in items})==129
    results={}
    for j,key in enumerate(('complete','question','independent')):
        rows=[t['views'][j] for t in items if j<len(t['views'])]
        assert len(rows)==(142 if j==2 else 150)
        counts=Counter()
        for row in rows:
            v=row['coverage']
            counts['exact']+=v['exact']
            counts['missing']+=v['missing']>0
            counts['partial']+=0<v['present']<v['parts']
            counts['empty']+=v['empty']
            counts['cap']+=row['cap']
            assert len(row['steps'])==min(row['mismatches'],2)
            counts['mismatch']+=bool(row['steps'])
            counts['two']+=len(row['steps'])==2
            allow,extra={'K':True,'P':True},False
            for pos,s in enumerate(row['steps'],1):
                check_step(s,row['n'])
                for a in 'KP':
                    allow[a]=allow[a] and s[a]<=EPS
                    counts[a+str(pos)]+=allow[a]
                extra |= allow['P'] and not allow['K']
            counts['extra']+=extra
        results[key]=dict(n=len(rows),**{k:counts[k] for k in
             ('exact','missing','partial','empty','cap','mismatch','two','K1','P1','K2','P2','extra')})
    return results


def verify(r,prior,screen):
    assert all(r[k]==prior[k]==screen[k] for k in ('index','query','edit','image'))
    assert r['correct']==prior['arms']['KD']['core']==screen['correct']
    assert r['kd']==prior['choice']['KD']==screen['kd']
    assert all(r.get(k)==screen.get(k) for k in ('visual','above','won','N','Q'))
    if screen['reason']=='scan':
        assert r['reason']==('scan' if r['original']['missing'] else 'covered')
    else:
        assert screen['reason']==r['reason']
    paths=r['paths']
    assert r['pick']==decision(paths)
    if r['reason']!='scan':
        assert not paths and not r['parents'] and not r['different']
        return
    assert r['kd']=='A' and r['stable']==screen['stable']
    nodes=r['parents']
    assert nodes[0]['depth']==0 and nodes[0]['arms']=='KP'
    expanded=[]
    for node in nodes:
        cap=(12,4)[node['depth']]
        used=Counter()
        assert node['proposed']>=len(node['edges']) and len(node['prior'])==node['depth']
        assert len(node['edges'])<=64
        if not node['mismatch']:
            assert len(node['edges'])==min(64,node['proposed'])
        for s in node['edges']:
            check_step(s,WIDTH)
            assert s['at'] not in node['mismatch']
            ok=''.join(a for a in node['arms'] if s[a]<=EPS)
            take=''.join(a for a in ok if used[a]<cap)
            assert ok==s['ok'] and take==s['take']
            if take:
                used.update(take)
                expanded.append((take,node['prior'],s))
    for p,(arms,prior_at,edge) in zip(paths,expanded,strict=True):
        steps=p['steps']
        assert p['arms']==arms
        assert all(v==edge[k] for k,v in steps[-1].items())
        at=[s['at'] for s in steps]
        assert at[:-1]==prior_at and at==sorted(set(at))
        assert all(max(s[k] for s in steps)<=EPS for k in arms)
        v=p['coverage']
        assert p['gain']==(v['missing']<r['original']['missing'])
        assert p['phrase']==(v['present']>r['original']['present'])
        if p['complete']:
            assert p['gain'] and v['missing']==0 and v['present']==v['parts']
    if r['pick']['K']==r['pick']['P']:
        assert not r['different']


def details(rows):
    paths=[p for r in rows for p in r['paths']]
    nodes=[n for r in rows for n in r['parents']]
    return dict(paths=len(paths),nodes=len(nodes),proposed=sum(n['proposed'] for n in nodes),
                solved=sum(len(n['edges']) for n in nodes),
                cut64=sum(n['proposed']>64 for n in nodes),
                truncated={k:sum(any(k in s['ok'] and k not in s['take'] for s in n['edges'])
                              for n in nodes) for k in 'KP'},
                mismatches=sum(len(n['mismatch']) for n in nodes),
                changed_after_16=sum(p['steps'][-1]['at']>=16 for p in paths),
                two=sum(len(p['steps'])==2 for p in paths),
                empty_rollouts=sum(p['coverage']['empty'] for p in paths),
                same_prior=sum(bool(r.get('stable')) for r in rows),
                gained_phrase={k:sum(k in p['arms'] and p['phrase'] for p in paths) for k in 'KP'},
                extra_phrase=sum('P' in p['arms'] and max(s['K'] for s in p['steps'])>EPS and
                                 p['phrase'] for p in paths),
                exclusive_by_step={str(j):sum(len(p['steps'])==j and 'P' in p['arms'] and
                                  max(s['K'] for s in p['steps'])>EPS for p in paths) for j in (1,2)})



def posthoc(rows,annotations,history):
    """Post-seal exact-text lookup; it never changes candidate admission or the gate."""
    index={(v['query'],v['edit']):v['arms'] for v in history
           if v['group']=='T2G' and v['route']=='r0'}
    labels={v['query']:v for v in annotations}
    assert len(labels)==len(annotations) and set(labels)=={r['query'] for r in rows if r['paths']}
    output=[]
    for r in rows:
        if not r['paths']:
            continue
        keys=index[r['query'],r['edit']]
        label=labels[r['query']]
        result={}
        for k in 'KP':
            o=label['selected'][k]
            votes={keys[m]['core'] for m in o['match']}-{None}
            assert len(votes)<=1
            assert all(o['exact']==keys[m]['exact'] for m in o['match'])
            score=next(iter(votes),None)
            if r['pick'][k] is None:
                assert 'A' in o['match'] and score==r['correct']
            result[k]=dict(acted=r['pick'][k] is not None,exact=o['exact'],known=score,
                           possible_exact=label['possible'][k]['exact'],
                           any_old_correct=any(keys[a]['core'] is True for a in label['possible'][k]['matches']))
        output.append(dict(query=r['query'],correct=r['correct'],**result))
    return sorted(output,key=lambda v:v['query'])



def disposition(rows,matching,labels,prev):
    """Describe, never rescore, the choices and the broadest historical evidence bounds."""
    byq={m['query']:m for m in matching}
    old={t['query']:t['arms']['KD'] for t in prev}
    table={t['query']:t for t in labels}
    terminal,extras=Counter(),Counter()
    cap,total=0,0
    for r in rows:
        if not r['paths']:
            continue
        for p,t in zip(r['paths'],byq[r['query']]['termination'],strict=True):
            assert (t['why']=='complete')==p['complete']
            cap+=t['capped']
            total+=1
            if not r['correct']:
                terminal[t['why']]+=1
                if 'P' in p['arms'] and max(a['K'] for a in p['steps'])>EPS:
                    extras[t['why']]+=1
    d=dict(identical_choices=sum(t['pick']['P']==t['pick']['K'] for t in rows),
           changed_rows=[t for t in labels if t['K']['acted'] or t['P']['acted']],
           n=total,cap=cap,wrong_termination=dict(terminal),wrong_exclusive=dict(extras))
    for k in 'KP':
        exact=hits=unknown=kept=0
        for r in rows:
            q=r['query']
            changed=r['pick'][k] is not None
            if changed:
                assert r['kd']=='A'
                a=table[q][k]
                hit=a['known']
                exact+=a['exact']
            else:
                hit=old[q]['core']
                exact+=old[q]['ok']
                kept+=int(r['correct'])
            hits+=hit is True
            unknown+=hit is None
        d[k]=dict(exact=exact,unknown=unknown,bounds=[hits,hits+unknown],unchanged_correct=kept)
    return d

def rebuild(folder):
    def read(tag):
        return json.loads((folder/('MDU_'+tag+'_EVENTS.json')).read_text())
    data=read('FACT_COMPLETION')
    assert data['registration']==REG and data['parent']==PARENT
    rows=data['screen']
    prev=group_records(*(read(x) for x in SOURCES))['T2G']
    assert sum(not r['arms']['A']['core'] and r['arms']['KD']['core'] for r in prev)==52
    assert sum(r['choice']['KD']!='A' for r in prev)==75
    by_item=[]
    for t,r,z in zip(rows,prev,read('PATH_SEARCH')['screen'],strict=True):
        verify(t,r,z)
        if not t['correct'] or t['reason']=='scan':
            by_item.append(dict(query=r['query'],image=r['image'],correct=t['correct'],
                                reason=t['reason'],**opportunity(t)))
    gate=verdict(rows)
    assert gate==data['decision']
    from .response_margin_summary import reconstruct
    labels=posthoc(rows,data['posthoc'],reconstruct(*(read(x) for x in SOURCES[4:7])))
    return dict(registration=REG,parent=PARENT,decision=gate,training=training(data['fit']),posthoc=labels,
                selected=disposition(rows,data["posthoc"],labels,prev),
                usage=data['usage'],all=details(rows),wrong=details([r for r in rows if not r['correct']]),
                right=details([r for r in rows if r['correct']]),
                audit=sorted(by_item,key=lambda v:v['query']))


if __name__=='__main__':
    folder=Path(__file__).resolve().parents[2]/'reports/med_scope_subspace_v1_20261128'
    print(json.dumps(rebuild(folder),allow_nan=False,ensure_ascii=False,indent=2))
