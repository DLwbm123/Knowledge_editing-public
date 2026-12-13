"""Run all four arms after sealing all forty endpoints, without answer selection."""
from collections import Counter
from pathlib import Path
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_qcqp_scale import evaluation
from .directional_views_data import norm
from .analytic_decision import decode
from .analytic_hard_budget import make_batch
from .analytic_single_core import teacher, kl
from .train_value import mounted
from .g0_t1g import digest, read, save
from .prefix_direction_eval import evaluate_one
from .prefix_direction_train import change
from .runtime import load
from .scope_transfer import once
from .task_cone20_data import contracts
from .task_cone20_train import ARMS,METHODS,locked

EXPECTED = dict(native=20,fit=80,practice=20,held=40,official=78,probe=160,
                hold=20,new_same=120,new_cross=60)


def bind_questions(root):
    job,panel=locked(root)
    _,source,_,lock,_=contracts(root)
    old=evaluation(source.parent,'1',lock,panel)
    new=read(root/'prompts.private.json')
    frames=read(root/'frames.private.json')
    assert len(frames)==3 and all(f.count('{q}')==1 for f in frames)
    groups=[]
    for i,(item,held,probes) in enumerate(zip(panel,old,new,strict=True)):
        b=item['bundle']
        native=b['native']
        entries=[]
        def add(role,rows):
            for j,q in enumerate(rows):
                assert q['image_sha256']==native['image_sha256'] and q['owner']==b['owner']
                entries.append(dict(role=role,number=j,row=q))
        assert len(probes)==8 and len(held['hold'])==1 and len(held['held'])==2
        assert len(held['official']) in (3,4)
        add('native',[native])
        add('fit',b['fit'])
        add('practice',[item['hard']])
        add('held',held['held'])
        add('official',held['official'])
        add('probe',[dict(native,question=text,role='probe',id=f'probe-{i}-{j}')
                     for j,text in enumerate(probes)])
        add('hold',held['hold'])
        for role,rows in [('new_same',b['train_ind']),('new_cross',held['hold'])]:
            variants=[]
            for j,row in enumerate(rows):
                assert row['relation']=='independent' and row['base_tokens']
                for v,frame in enumerate(frames):
                    q=dict(native,question=frame.format(q=row['question'].strip()),answer='',
                           role=role,id=f'test-{i}-{role}-{j}-{v}')
                    assert 'base_tokens' not in q
                    variants.append(q)
            add(role,variants)
        keys=[norm(e['row']['question']) for e in entries]
        keys.extend(norm(r['question']) for r in b['train_ind']+item['extra'])
        assert all(keys) and len(set(keys))==len(keys),(i,'duplicate question')
        groups.append(entries)
    assert Counter(e['role'] for g in groups for e in g)==EXPECTED
    once(root/'combined.private.json',groups)
    once(root/'combined.lock.json',dict(fits=digest(root/'fits.lock.json'),
             questions=digest(root/'combined.private.json'),count=sum(EXPECTED.values())))
    return job,panel,groups


def nets(root,rt,item,i):
    owner=item['bundle']['owner']
    states=dict(med=rt.checkpoint('MED',owner),mdu=rt.checkpoint('MDU',owner))
    for a in ARMS:
        states[a]=load(root/f's{i}.{a}.pt')
        assert rt.state_digest(states[a])==read(root/f'check{i}.{a}.json')['fingerprint']
    assert tuple(states)==METHODS and rt.state_digest(states['med'])==item['initial']
    shift = {a:change(states[a],states['med']) for a in ARMS}
    once(root/f'change{i}.json',shift)
    assert abs(shift['U']-read(root/f'fit{i}.U.json')['relative_med'])<1.e-12
    return ({k:rt.expert(owner,v).requires_grad_(False) for k,v in states.items()},
            {k:rt.state_digest(v) for k,v in states.items()})


def test_prefix(rt,root,row):
    """Return the original greedy path. A capped/empty Base reply remains ineligible."""
    path=root/(row['id']+'.base.private.json')
    cfg=rt.runtime.generation_config
    cfg['max_new_tokens']=1024
    try:
        binding=rt.base_binding(row)
        if not path.exists():
            save(path,dict(binding=binding,raw=decode(rt,row,None)))
        record=read(path)
        assert record['binding']==binding
        y=record['raw']
        seq=y['tokens']
        assert 0<len(seq)<=1024 and y['at_cap']==(len(seq)==1024)
        assert y['eos']==(seq[-1]==rt.eos) and rt.eos not in seq[:-1]
        assert y['eos'] or y['at_cap']
        return dict(row,base_tokens=seq)
    finally:
        cfg['max_new_tokens']=128


def missing_reference(rt,i,entry,experts):
    """Diagnostic observed KL only. Neither censoring nor empty EOS is a pass."""
    assert entry['role'] in ('new_same','new_cross')
    q=entry['row']
    seq=q['base_tokens']
    assert len(seq)==1024 or seq==[rt.eos]
    eos=seq[-1]==rt.eos
    count=len(seq)-int(eos)
    errors=None
    if count:
        batch=make_batch(rt,q,'base')
        base,t=teacher(rt,batch)
        assert t.tolist()==seq[:count]
        errors=int((base.argmax(-1)!=t).sum())
        ref=base.double().log_softmax(-1)
        del base
    arms,raw,groups={},{},{}
    for arm,expert in experts.items():
        value=None
        if count:
            with mounted(rt,expert) as hook:
                z,tok=teacher(rt,batch,hook)
            assert torch.equal(tok,t)
            value=float(kl(z.double(),ref))
            del z
        y=raw[arm]=decode(rt,q,expert)
        key=tuple(y['tokens'])
        cap=len(key)>=128
        assert cap or y['eos']
        same=not cap and y['tokens']==seq
        arms[arm]=dict(cap=cap,hit=None,same=same,kl=None,delta=None,observed_kl=value,
                       group=groups.setdefault(key,len(groups)),damaged=False,passes=False)
    for row in arms.values():
        row['new_change']=arms['med']['same'] and not row['same']
    return dict(index=i,role=entry['role'],number=entry['number'],family=None,arms=arms,
                base_count=len(seq),base_eos=eos,greedy_errors=errors),raw


def archived_answer(rt,root,i,entry,experts):
    """Audit the archived Base sequence without changing or regenerating its tokens."""
    from .directional_views_eval import event_metrics
    assert entry['role']=='hold'
    audit={}
    def check(q,batch,logits,t):
        _,_,catalog,_,_=contracts(root)
        lock=read(catalog/'panel.json')
        bank=Path(read(catalog/'job.json')['bank'])
        manifest=Path(read(bank/'layout.json')['expansion'])
        assert digest(manifest)==lock['expansion']
        assert [v for v in read(manifest)['rows'] if v['id']==q['id']]==[q]
        assert q['role']=='hold_ind' and q['relation']=='independent'
        assert q['base_tokens']==t.tolist()+[rt.eos]
        assert len(t)>0 and len(t)<1023
        # Force each known token with the KV cache, never sampling or substituting.
        errors=(logits.argmax(-1)!=t)
        gaps=logits.amax(-1)-logits.gather(1,t[:,None])[:,0]
        start=int((batch['labels'][0]!=-100).nonzero()[0,0])
        assert start+len(t)+1==batch['labels'].shape[1]
        cache=None
        cached_errors=0
        largest=0.
        for j in range(len(t)):
            rt.forwards+=1
            rt.budget()
            end=start+j
            first=end-1 if j else 0
            pos=batch.get('position_ids')
            att=batch.get('attention_mask')
            out=rt.model(inputs_embeds=batch['inputs_embeds'][:,first:end],
                         attention_mask=None if att is None else att[:,:end],
                         position_ids=None if pos is None else pos[:,first:end],
                         past_key_values=cache,use_cache=True,return_dict=True)
            cache=out.past_key_values
            assert cache is not None
            scores=out.logits[0,-1].float()
            cached_errors+=int(scores.argmax()!=t[j])
            largest=max(largest,float(scores.max()-scores[t[j]]))
            del out
        audit.update(teacher_errors=int(errors.sum()),teacher_gap=float(gaps.max()),
                     cache_errors=cached_errors,cache_gap=largest,archived_length=len(t))
        print('ARCHIVE_REPLAY',i+1,audit,flush=True)
    event,raw=event_metrics(entry,i,experts,None,rt,audit_archive=check)
    event.update(audit)
    groups={}
    for arm,r in event['arms'].items():
        r['group']=groups.setdefault(tuple(raw[arm]['tokens']),len(groups))
    return event,raw


@torch.no_grad()
def evaluate(root):
    started=time.time()
    cfg,panel,groups=bind_questions(root)
    rt=runtime_for(root,cfg,5000,2572)
    for i,group in enumerate(groups):
        for entry in group:
            if entry['role'] in ('new_same','new_cross'):
                entry['row']=test_prefix(rt,root,entry['row'])
                if len(entry['row']['base_tokens']) in (1,1024):
                    print('INCOMPLETE',i+1,entry['role'],entry['number'],flush=True)
        print('PREFIX',i+1,rt.generations,flush=True)
    once(root/'evaluation.private.json',groups)
    once(root/'evaluation.lock.json',dict(combined=digest(root/'combined.lock.json'),
          questions=digest(root/'evaluation.private.json')))
    seal=digest(root/'evaluation.lock.json')
    ids,events=[],[]
    for i,(item,group) in enumerate(zip(panel,groups,strict=True)):
        experts,states=nets(root,rt,item,i)
        for j,entry in enumerate(group):
            path=root/f'e{i}-{j}.private.json'
            if not path.exists():
                if entry['role'] in ('new_same','new_cross') and len(entry['row']['base_tokens']) in (1,1024):
                    event,raw=missing_reference(rt,i,entry,experts)
                elif entry['role']=='hold':
                    event,raw=archived_answer(rt,root,i,entry,experts)
                else:
                    event,raw=evaluate_one(rt,i,entry,experts)
                save(path,dict(event=event,raw=raw,seal=seal,states=states))
            saved=read(path)
            event=saved['event']
            assert saved['seal']==seal and saved['states']==states
            assert (event['index'],event['role'],event['number'])==(i,entry['role'],entry['number'])
            assert tuple(event['arms'])==METHODS and tuple(saved['raw'])==METHODS
            ids.append(digest(path))
            events.append(event)
            if len(ids)%10==0:
                print('EVALUATED',len(ids),rt.generations,flush=True)
        del experts
        print('GROUP_DONE',i+1,len(events),rt.generations,flush=True)
    assert Counter(e['role'] for e in events)==EXPECTED
    assert len(ids)==len(events)==len(list(root.glob('e*-*.private.json')))==598
    assert len(list(root.glob('*.base.private.json')))==260
    once(root/'answers.lock.json',dict(files=ids,questions=seal))
    runtime=dict(forwards=rt.forwards,generations=rt.generations,seconds=time.time()-started,
                 peak=torch.cuda.max_memory_reserved())
    once(root/'result.private.json',dict(prereg=cfg['prereg'],events=events,runtime=runtime))
    once(root/'results.lock.json',dict(answers=digest(root/'answers.lock.json'),
                                     results=digest(root/'result.private.json')))
    print('COMPLETE',len(events),rt.generations,flush=True)
