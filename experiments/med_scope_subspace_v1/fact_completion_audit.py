"""Post-seal check of changed T2G texts. Never used for the opportunity gate."""
from .fact_completion_core import verdict
from .fact_completion_screen import inputs
from .prefix_budget150 import digest, norm, read
from .response_certificate_train import origin
from .scope_free_fit import folders


def matches(root):
    report=read(root/'indicators.json')
    roster,sig=inputs(root)
    seal=read(root/'decisions.json')
    assert seal['lock']==sig and report['decision']==verdict(report['screen'])
    prev=origin(root)
    entries=read(prev/'inputs.json')['rows']
    first,_,_=folders(origin(origin(origin(origin(prev)))))
    old=read(first/'inputs.json')['rows']
    archive=read(first/'joined.private.json')
    assert archive['lock']==digest(read(first/'sealed.json'))
    ledger=archive['scoring']
    results=[]
    for k,r in enumerate(report['screen'],1):
        if not r['paths']:
            continue
        t=read(root/'policy'/f'{k}.json')
        assert digest(t)==seal['receipts'][k-1]
        j=t['index']
        assert j==roster['rows'][k-1]==r['index'] and t['pick']==r['pick']
        current=entries[j-1]
        hist=old[current['position']-1]
        assert current['kind']==hist['kind']=='T2G' and current['source']=='legacy'
        lookup=ledger[hist['key']]
        assert current['prompt']['question']==hist['prompt']['question']==lookup['question']
        assert current['prompt']['image_sha256']==hist['prompt']['image_sha256']
        answers=lookup['outputs']
        result=dict(query=r['query'],selected={},possible={})
        def keys(raw):
            return [arm for arm,text in answers.items() if text==raw]
        for arm,ix in t['pick'].items():
            raw=answers['A'] if ix is None else t['paths'][ix]['answer']['raw']
            result['selected'][arm]=dict(match=keys(raw),exact=norm(raw)==norm(lookup['reference']))
            options=[v['answer']['raw'] for v in t['paths'] if arm in v['arms']]
            result['possible'][arm]=dict(exact=any(norm(z)==norm(lookup['reference']) for z in options),
                                         matches=sorted({a for z in options for a in keys(z)}))
        def reason(v):
            cov,reply=v['coverage'],v['answer']
            if v['complete']:
                return 'complete'
            if cov['missing']:
                return 'missing'
            if cov['present']<cov['parts']:
                return 'fragmented'
            if reply['cap'] or not reply['eos']:
                return 'length'
            from .fact_completion_core import qualified
            if not qualified(native,reply['raw']):
                return 'qualifier'
            return 'free'
        if not results:
            tasks=load_train_targets(root)
        sid=read(prev/'policy'/f'{j}.json')['routes']['r0']
        native=tasks[sid]
        result['termination']=[dict(capped=v['answer']['cap'],why=reason(v)) for v in t['paths']]
        results.append(result)
    return results


def load_train_targets(root):
    import torch
    path=root.parent/'med150-v1-20261027/run/retained/MED150.pt'
    # Trusted original training checkpoint, same source as FrozenRuntime.
    original=torch.load(path,map_location='cpu',weights_only=False)
    return {v['order']:v['native']['reference'] for v in original['tasks']}
