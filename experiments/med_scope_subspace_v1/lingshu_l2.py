"""Bind the common L2 cohort and provide its ordinary-CE LLaVA-Med reference."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from .expand_panel import load, write


def panel(qualified, inventory, pilot, candidates, negatives, benchmark, variants, output):
    admission = load(qualified)
    ready = {r['owner']:r for r in admission if r['eligible']}
    assert len(ready)==116
    data = load(inventory)
    source = data['sources']
    pilot = {r['owner']:r for r in load(pilot)['entries']}
    by_views, by_negative, by_variant = (defaultdict(list) for _ in range(3))
    for r in load(candidates):
        if r['role'] in ('holdout_modal','holdout_context'):
            by_views[r['owner']].append(r)
    for r in load(negatives):
        if r['label']=='independent' and r['role']=='holdout':
            by_negative[r['owner']].append(r)
    packet = load(benchmark)
    refs = {r['query_id']:packet['payloads'][r['key']]['record'] for r in packet['consumers'] if r['arm']=='MED'}
    for r in (json.loads(line) for line in variants.open()):
        if r['role']=='T2G':
            ref = refs[r['query']]
            by_variant[r['owner']].append(dict(role='official_'+r['variant'],question=ref['question'],
                                                reference=ref['gold_answer']))
    records = []
    for o,item in sorted(ready.items()):
        task = source[str(o)]
        native = task['source_rows'][0]
        assert native['image_sha256']==item['image'] and task['dataset']==item['dataset']
        views = [r for r in pilot[o]['views'] if r['role'].startswith('holdout_')] if o in pilot else by_views[o]
        assert {r['role'] for r in views}=={'holdout_modal','holdout_context'}
        # Retain the locked reference's split and report missing negative support.
        negatives = pilot[o]['negative']['holdout'] if o in pilot else by_negative[o]
        records.append(dict(owner=o,source=task,views=views,negative=dict(holdout=negatives),
                            official_t2g=by_variant[o],base_core=False,base_eos=True,split=item['split']))
    write(output,records)
    print(json.dumps(dict(editors=len(records),independent_events=sum(len(r['negative']['holdout']) for r in records),
                          official_events=sum(len(r['official_t2g']) for r in records))))


def llava():
    import torch
    from .features import capture, normalized_positions
    from .runtime import FrozenRuntime
    from .scope_solver import row_basis
    from .train_value import mounted, shifted_scores

    lock=load(Path('protocol.json'))
    if sha256(Path('panel.json').read_bytes()).hexdigest()!=lock['digest']:
        raise ValueError('L2 cohort changed')
    entries=load(Path('panel.json'))
    assert len(entries)==116
    runtime=FrozenRuntime(Path.cwd(),load(Path('config.json')))
    weights=Path('weights')
    weights.mkdir()
    with Path('metrics0.jsonl').open('x',buffering=1) as out:
        for index,e in enumerate(entries,1):
            o,source=e['owner'],e['source']
            native,*fits=source['source_rows']
            binding=dict(owner=o,dataset=source['dataset'],image_sha256=native['image_sha256'],
                         image_path=native['image_path'],original_image_path=native['original_image_path'])
            specs = [dict(r,role=r['audit_role'].lower()) for r in (native,*fits)]
            specs += e['views']+e['official_t2g']+[dict(r,role='independent',reference=r['gold_answer'])
                                                   for r in e['negative']['holdout']]
            rows=[dict(binding,id=f'{o}-{i}',question=r['question'],answer=r['reference'],role=r['role'])
                  for i,r in enumerate(specs)]
            train=[runtime.teacher_batch(r,'reference') for r in rows[:5]]
            runtime.seed(source['seed'])
            expert=runtime.expert(o)
            a,b=expert.parameter_groups()
            opt=torch.optim.Adam([dict(params=a,lr=1e-4),dict(params=b,lr=1e-3)])
            measures=[]
            base=[]
            with torch.no_grad():
                for row in rows:
                    batch=runtime.teacher_batch(row,'reference')
                    with capture(runtime.layer) as cached:
                        logits,tokens=shifted_scores(runtime,batch)
                    base.append((batch,tokens,logits.log_softmax(-1),
                                 normalized_positions(cached[0],batch['labels'])[0].cpu()))
            with mounted(runtime,expert) as hook:
                for j in range(160):
                    opt.zero_grad(set_to_none=True)
                    for k in (0,1+j%4):
                        batch=train[k]
                        hook.set_teacher_routing(batch['labels'])
                        scores,labels=shifted_scores(runtime,batch)
                        (.5*torch.nn.functional.cross_entropy(scores,labels)).backward()
                    torch.nn.utils.clip_grad_norm_(expert.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                with torch.no_grad():
                    b,a=expert.factors()
                    basis=row_basis(a)
                    for row,(batch,tokens,base_logp,x) in zip(rows,base,strict=True):
                        hook.set_teacher_routing(batch['labels'])
                        logits,_=shifted_scores(runtime,batch)
                        logp=logits.log_softmax(-1)
                        mask=tokens!=runtime.eos
                        losses=-logp.gather(-1,tokens[:,None])[mask,0]
                        kl=(base_logp.exp()*(base_logp-logp)).sum(-1)[mask].mean()
                        x=x.to(a)
                        value=dict(role=row['role'],question=row['question'],reference=row['answer'],
                            projection=float((x@basis.T).norm()),residual=float((x@a.T@b.T).norm()),
                            first_nll=float(losses[0]),nll=float(losses.mean()),kl=max(0.,float(kl)))
                        measures.append(value)
            for row, metric in zip(rows,measures,strict=True):
                if row['role']!='fit':
                    metric['answer']=runtime.generate(row,expert)
            torch.save(dict(state={k:v.detach().cpu() for k,v in expert.state_dict().items()},
                            owner=o,seed=source['seed'],steps=160),weights/f'{o}.pt')
            write_row=dict(owner=o,measurements=measures)
            print(json.dumps(write_row,ensure_ascii=False,allow_nan=False),file=out)
            print('PROGRESS',index,len(entries),flush=True)
    write(Path('done0.json'),dict(owners=len(entries),counts=dict(updates=160*len(entries),
                              generations=runtime.generations,forwards=runtime.forwards)))


if __name__=='__main__':
    if sys.argv[1]=='panel':
        panel(*(Path(x) for x in sys.argv[2:]))
    else:
        llava()
