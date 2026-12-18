"""Bind the primary negative support before exposing any genuinely different answers."""
from . import cf_run,cf_lock
from .answered_scope import REG,SEED,previous
from .blind_scope_core import hit,tidy
from .blind_text_support import blind,load_votes
from .cf_lock import collected
from .cf_decision import parse,ARMS
from .prefix_budget150 import digest,read,save
from .scope_free_queue import stable_usage


def events(root):
    cf_lock.REG=cf_run.REG=REG
    for j,row,l,x in collected(root):
        yield j,row,l,x
    old=previous(root)
    cf_lock.REG=cf_run.REG=read(old/'sealed.json')['reg']
    for j,row,l,x in collected(old):
        if not row.get('replay') and not l['pos']:
            yield 1000+j,row,dict(l,phase='supplement',targets=[l['target']],unit=None),x


def asked(prompt,phase):
    q=prompt['question']
    if phase in ('explicit','supplement'):
        return parse(q)[0]
    if phase=='context':
        if 'My question is “' in q:
            return q.split('My question is “')[-1].split('” Please answer')[0]
        return q.split('我的问题是「')[-1].split('」。请只')[0]
    return q


def review(root,post=False):
    if post:
        audit=load_votes(root,'before')
    def cases():
        for j,r,l,x in events(root):
            if l['pos']:
                continue
            q=asked(r['prompt'],l['phase'])
            raw=x['out']['answers']
            if not post:
                yield j,q,l['ref'],raw['A']
            else:
                for a,item in raw.items():
                    if a!='A' and item['raw']!=raw['A']['raw']:
                        yield str(j)+a,q,l['ref'],item
    blind(root,'after' if post else 'before',cases(),SEED,audit['known'] if post else None)


def export(root):
    before=load_votes(root,'before')['answers']
    after=load_votes(root,'after')['answers']
    records=[]
    clusters={}
    for j,row,l,x in events(root):
        r=x['out']
        a=r['answers']['A']
        p=x['policy']
        labels={}
        for k,y in r['answers'].items():
            same=y['raw']==a['raw']
            sem=None
            if not l['pos']:
                sem=before[str(j)] if same else after[str(j)+k]
                if y['cap'] or not y['eos']:
                    sem=0
            labels[k]=dict(ok=hit(y,l['ref']),semantic=sem,
                copy=tidy(y['raw']) in [tidy(t) for t in l['targets']],same=same,cap=y['cap'],
                delta=r['delta'][k])
        cl=clusters.setdefault(row['prompt']['image_sha256'],len(clusters)+1)
        assert set(p['choice'])==set(ARMS) and set(labels)==set(p['choice'].values())
        assert p['pair']==(l['phase'] in ('explicit','supplement'))
        records.append(dict(index=j,cluster=cl,phase=l['phase'],unit=l['unit'],pos=l['pos'],
            source=p['i'] in l['owners'],base_cap=bool(r['base'] and r['base']['cap']),
            choices=p['choice'],outcomes=labels))
    exit=read(root/'policy.exit.json')
    assert exit['code']=={'5':0,'6':0}
    data=dict(registration=REG,inventory=read(root/'inventory.json'),records=records,
        counts=[len(read(root/f'policy.{i}.end.json')['completed']) for i in (5,6)],
        time=exit['elapsed'],bytes=stable_usage(root),
        blind=[len(read(root/(name+'.sheet.json'))) for name in ('before','after')])
    save(root/'numeric.json',data)
    print('EXPORTED',len(records),data['counts'],data['bytes'])
