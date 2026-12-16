"""Post-lock verification, locality measurements and private packets for CORE review."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .amplitude_calibration_core import REG
from .amplitude_calibration_eval import step_key
from .amplitude_calibration_inputs import inputs, validated
from .first_response_binding import BoundBank,check_a
from .prefix_budget150 import read,digest,norm,save
from .runtime import load


def profile(root):
    ledger=read(root/'trained.json')
    stats=dict(owners=ledger['owners'],images=ledger['images'],training_negative=ledger['neg'],
               fallback_owners=ledger['pooled'],fallback=ledger['fallback'],
               overlapping_train_ranges=ledger['nonpositive'],stages={})
    for part in ('train','policy','decode'):
        status=read(root/(part+'.exit.json'))
        assert status['code']=={'5':0,'6':0} and status['done']==status['all']
        cards={}
        for s in (5,6):
            end=read(root/f'{part}.{s}.end.json')
            cards[str(s)]=dict(completed=len(end['completed']),peak=end['peak'],
                               seconds=end['elapsed'],generated=end['gen'])
        stats['stages'][part]=dict(seconds=status['seconds'],units=status['done'],cards=cards)
    stats.update(seconds_total=status['elapsed'],bytes_before_join=status['used'])
    return stats


def check_output(x):
    assert 1<=len(x['ids'])<=1024 and x['cap']==(len(x['ids'])==1024)
    assert x['eos'] or x['cap']
    assert type(x['raw']) is str


def flags(ans,a,base,edited,ref,targets):
    check_output(ans)
    text=norm(ans['raw'])
    attrs=dict(cap=ans['cap'],length=len(ans['ids']),
               copied=edited is not None and text==targets[edited],
               hits=[i for i,v in targets.items() if text==v],
               exact=None if ref is None else text==norm(ref),
               same_a=ans['ids']==a['ids'],same_a_text=ans['raw']==a['raw'],
               same_first=ans['ids'][0]==a['ids'][0])
    if base is not None:
        attrs.update(same_base=ans['ids']==base['ids'],same_base_text=base['raw']==ans['raw'])
    return attrs


def collect(root):
    rows,lease=inputs(root)
    cap=read(root/'sealed.json')
    choices=read(root/'decisions.json')
    assert all(s['lock']==lease and s['reg']==REG and len(s['receipts'])==len(rows) for s in (choices,cap))
    trained,_=validated(root)
    weights=BoundBank(root.parent)
    bank=load(root.parent/'med150-v1-20261027/run/retained/MED150.pt')
    targets={t['order']:norm(t['native']['reference']) for t in bank['tasks']}
    assert len(targets)==150 and all(targets.values())
    images={i:r['source'] for i,r in trained.items()}
    paths=read(root/'paths.json')
    n3={digest(['cross',v['id']]):v for v in read(Path(paths['cross'])) if v['role']=='n3_eval'}
    hist=read(root.parent/'med-mdu150-v1-20261105/run/MDU/BANK_INPUTS_PRIVATE.json')['records']
    by_key={sha256(v['consumer_id'].encode()).hexdigest():v for v in hist}
    info,outputs={},{}
    reuses=0
    for j,r in enumerate(rows,1):
        key=r['key']
        q=r['prompt']
        pol=read(root/'policy'/f'{j}.json')
        record=read(root/'decode'/f'{j}.json')
        assert digest(pol)==choices['receipts'][j-1]==record['policy']
        assert digest(record)==cap['receipts'][j-1]
        assert pol['binding']==record['binding']==step_key(r,lease)
        if r['kind']=='N3':
            external=n3[key]
            ref,sub=external['answer'],external['cross_label']
            assert external['question']==q['question'] and external['image_sha256']==q['image_sha256']
            assert (ref is None)==(sub=='cross_nogold')
        else:
            v=by_key[key]
            ifile=root.parent/'med150-v1-20261027/run/eval_outputs'/v['original_filename']
            binding=read(ifile)['binding']['input']
            assert binding['question']==q['question'] and binding['image_sha256']==q['image_sha256']
            ref,sub=binding['reference'],r['kind']
            assert digest(binding['query_id'])==r['query']
            out=record['experts'][str(r['index'])]
            check_a(weights.prior(r),out['arms']['A'],pol['actions'][str(r['index'])]['a'])
            reuses+=int(out['reused'])
            if out['reused']:
                assert sub=='T2G'
            outputs[key]=dict(question=q['question'],reference=ref,
                              outputs={k:ans['raw'] for k,ans in out['arms'].items()})
        b=record['base']
        local=r['kind']!='T2G'
        assert (b is not None)==local
        if local:
            check_output(b)
        results={}
        for route,index in pol['routes'].items():
            sid=str(index)
            outcomes=record['experts'][sid]['arms']
            assert set(outcomes)==set('ABP')
            decision=pol['actions'].get(sid,dict(reason='off',scale=1.))
            assert index is not None or decision['reason']=='off'
            assert decision['scale']>1 or outcomes['A']==outcomes['P']
            metrics={tag:flags(x,outcomes['A'],b,index,ref,targets) for tag,x in outcomes.items()}
            if index is not None:
                width=trained[index]['width']
                for tag,ans in outcomes.items():
                    metrics[tag]['opening_match']=(ans['ids'][:width]==trained[index]['y'][:width])
            if local:
                metrics['Base']=flags(b,outcomes['A'],b,index,ref,targets)
                for tag,kl in record['kl'][sid].items():
                    assert kl['positions']==len(b['ids'])
                    assert abs(kl['kl']-record['kl'][sid]['A']['kl']-kl['increase'])<1.e-8
                    if tag=='P' and decision['scale']==1.:
                        assert kl['peak']==kl['increase']==kl['a_kl']==0.
                    metrics[tag].update(kl)
            results[route]=dict(index=index,action=decision,arms=metrics)
        info[key]=dict(source=r['index'],image=q['image_sha256'],group=sub,results=results)
    assert len(info)==986 and len(outputs)==623 and reuses==557
    assert Counter(r['group'] for r in info.values())==dict(T2G=571,T2L=52,
        cross_conflict=101,cross_aligned=64,cross_nogold=198)
    stats=profile(root)
    stats['training_support']=dict(
        original=sum(r['positive'][0]-r['center']<r['limit'] for r in trained.values()),
        fit=sum(x-r['center']<r['limit'] for r in trained.values() for x in r['positive'][1:]),
        independent=sum(x-r['center']<r['limit'] for r in trained.values() for x in r['negative']),
        unique_queries=len({k for r in trained.values() for k in r['seen']}))
    save(root/'joined.private.json',dict(reg=REG,stats=stats,reused=reuses,rows=info,
                                         edits=images,scoring=outputs,lock=digest(cap)))
    print('LOCKED & JOINED',len(info),len(outputs),reuses)
