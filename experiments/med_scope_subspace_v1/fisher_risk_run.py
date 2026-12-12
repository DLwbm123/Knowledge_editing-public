"""Predict within-image leakage before loading either historical endpoint."""
from itertools import combinations
from pathlib import Path
import random
import time

import numpy as np
import torch
from scipy.linalg import solve_triangular

from .analytic_adam_rejection import runtime_for
from .analytic_hard_budget import make_batch
from .analytic_mdu_integrated import Budget, CORES
from .analytic_qcqp_scale import file_for
from .analytic_single_core import kl, seed_for, teacher
from .finalize_expansion import split_independent
from .g0_t1g import digest, norm, read, save
from .scope_transfer import checkpoint, once
from .train_value import mounted
from .view_margin import words, cosine
from .view_margin_run import row as natural_row


EXPECTED = {'0-1':4, '0-3':3, '0-4':5, '1-0':6, '1-1':6, '1-2':3, '1-3':4, '1-4':4}
RELATED = {('0-4',6), ('0-4',7), ('1-0',8), ('1-2',6)}


def training_keys(config, transfer, owners):
    """Verify the original assignment, ignoring stale inherited role fields."""
    action = Path(read(transfer/'job.json')['action'])
    bank = Path(read(action/'job.json')['bank'])
    manifest = Path(read(bank/'layout.json')['expansion'])
    catalog = Path(read(Path(config['new'])/'job.json')['catalog'])
    assert digest(manifest)==read(catalog/'panel.json')['expansion']
    pool = read(manifest.parent/'expansion.private.json')['negatives']
    labels = read(manifest.parent/'llm_review/results.private.json')['negative']['decisions']
    fixed = [r for r in read(manifest)['rows'] if r['owner'] in owners and
             r['role'] in {'train_ind','hold_ind','cal_ind'}]
    rows = [r for r in pool if r['owner'] in owners and labels.get(r['review_id'])=='independent']
    roles = split_independent(rows, fixed)
    eligible = {(q['owner'],q['image_sha256'],norm(q['question']))
                for q,role in roles if role=='train'}
    assert len(roles)==65 and len(eligible)==55
    return eligible


def inventory(root):
    job = read(root/'job.json')
    views = Path(job['previous'])
    source = Path(read(views/'job.json')['previous'])
    cfg = read(Path(read(source/'job.json')['parent'])/'job.json')
    assert read(views/'exit.json')['code']==0
    assert read(views/'items.lock.json')['items']==digest(views/'items.private.json')
    assert read(source/'panel.lock.json')['questions']==digest(source/'panel.private.json')
    audit = source/'audit/audit.json'
    live = read(source/'live.lock.json')
    assert live['audit']==digest(audit)
    audit_index = {r['key']:r for r in read(audit)['records'] if r['kind']=='unused'}
    old = [p for p in read(source/'panel.private.json')
           if p['kind']=='unused' and p['family']=='original']
    assert len(old)==len(audit_index)==25
    cases = read(views/'items.private.json')
    eligible = training_keys(cfg, source, {c['image']['owner'] for c in cases.values()})
    seen, prompts, registry = set(), set(), {}
    seal = digest(views/'decisions.lock.json')
    corrected = 0
    for tag,count in EXPECTED.items():
        phase, number = map(int, tag.split('-'))
        out = Path(cfg[['old','new'][phase]])/str(phase)
        lock = read(out/'weights.lock.json')
        assert lock['panel']==digest(out/'panel.json')
        item = read(file_for(out,'train'))[number]
        bundle = item['bundle']
        rows = bundle['train_ind']
        case = cases[tag]
        image = case['image']
        assert image['owner']==bundle['owner']
        assert image['image_sha256']==bundle['native']['image_sha256']
        assert len(rows)==2 and len(item.get('extra',[]))==2*phase
        assert len(case['contents'])==7+2*phase
        assert [v['question'] for v in case['contents'][5:]]==[
            x['question'] for x in rows+item.get('extra',[])]
        qset = [dict(original=r,ordinal=k,related=False) for k,r in enumerate(rows,1)]
        for k,r in enumerate(item.get('extra',[]),3):
            qset.append(dict(original=r,ordinal=k,related=False,slot='neg'))
        for q in sorted((q for q in old if q['tag']==tag),key=lambda q:q['ordinal']):
            k = q['ordinal']
            path = source/'audit'/(q['key']+'.base.private.json')
            check = audit_index[q['key']]
            assert digest(path)==check['binding']
            rec = read(path)
            assert (q['base']['tokens']==rec['raw']['tokens'])==check['same']
            assert live['entries'][q['key']]['changed']==(not check['same'])
            corrected += int(not check['same'])
            v = dict(q['row'],role='train_ind',base_tokens=rec['raw']['tokens'])
            qset.append(dict(original=v,ordinal=k,related=(tag,k) in RELATED,slot='extra',
                             original_binding=rec['binding']))
        assert len(qset)==count+2
        for idx,ent in enumerate(qset):
            v = ent['original']
            assert v['owner']==image['owner'] and v['image_sha256']==image['image_sha256']
            assert v['relation']=='independent' and v['role']=='train_ind'
            key = v['owner'],v['image_sha256'],norm(v['question'])
            assert key in eligible and key not in seen
            seen.add(key)
            if idx<2:
                continue
            forms = [q for q in case['queries'] if q[:2]==[ent['slot'],ent['ordinal']]]
            assert [q[2] for q in forms]==[0,1,2]
            ent['views'] = []
            for spec in forms:
                row = natural_row(case,*spec)
                rec = read(views/(row['id']+'.private.json'))
                assert rec['seal']==seal
                base = rec['outputs']['base']
                assert base['eos'] and not base['at_cap']
                k = row['owner'],row['image_sha256'],norm(row['question'])
                assert k not in prompts and k not in eligible
                prompts.add(k)
                ent['views'].append(dict(row,base_tokens=base['tokens'],binding=rec['binding']))
        paths = {}
        for arm in ('D','N'):
            suffix = arm+('0' if phase else '')
            paths[arm] = [str(out/f's{number}.{suffix}.pt'),lock['states'][number][suffix]]
        registry[tag] = dict(contents=qset,paths=paths,initial=item['initial'],owner=bundle['owner'])
    assert len({r[1] for r in seen})==8 and len(seen)==51 and len(prompts)==105
    assert corrected==3 and sum(q['related'] for c in registry.values() for q in c['contents'])==4
    once(root/'registry.private.json',registry)
    once(root/'registry.lock.json',dict(prereg=job['prereg'],registry=digest(root/'registry.private.json'),
         counts=EXPECTED,corrected=corrected,views=seal,train=digest(source/'panel.lock.json')))
    print('INPUTS',len(seen),len(prompts),corrected,flush=True)
    return registry

class Probes(Budget):
    def __init__(self, expert):
        self.params = [getattr(expert,k) for k in CORES]
        self.scales = [float(p.detach().norm()) for p in self.params]
        assert all(s>0 for s in self.scales) and sum(p.numel() for p in self.params)==7168
        self.counters = dict(budget_backwards=0)

    def gradient(self, value, retain=False):
        return super().gradient(value, self.block<3 or retain)

    def compute(self, logits, seed):
        # The first 8 rows retain the exact training sketch, before pooling.
        blocks = []
        for j in range(4):
            self.block = j
            blocks.append(self.sketch(logits,seed+j))
        return torch.cat(blocks)


def ranks(z, indices, ridge):
    """Return trace and conditional trace. Rows already include sqrt weights."""
    s = z[list(indices)].reshape(-1,z.shape[-1])
    lower = np.linalg.cholesky(s@s.T+ridge*np.eye(s.shape[0]))
    coeff = solve_triangular(lower,s@z.reshape(-1,z.shape[-1]).T,lower=True)
    original = (z*z).sum(axis=(1,2))
    residual = original-(coeff*coeff).sum(axis=0).reshape(len(z),-1).sum(axis=1)
    assert np.isfinite(residual).all() and np.all(residual>0) and np.all(residual<=original)
    return original/ridge,residual/ridge


def check_ranks():
    for n,k,dim in [(5,2,7),(7,4,11),(6,3,5)]:
        z = np.random.default_rng(72).normal(size=(n,k,dim))
        z[2] = z[0]
        ridge = .01*(z[:2]**2).sum()
        expect = np.linalg.inv(ridge*np.eye(dim)+sum(g.T@g for g in z[:2]))
        direct = [np.trace(g.T@g@expect) for g in z]
        np.testing.assert_allclose(ranks(z,(0,1),ridge)[1],direct,rtol=1e-12,atol=1e-12)


def freeze_selection(qset, sketches, rng):
    choices = list(combinations(range(len(qset)),2))
    terms = [words(q['original']['question']) for q in qset]
    random_pair = sorted(rng.sample(range(len(qset)),2))
    lex = list(min(choices,key=lambda pair:cosine(*(terms[i] for i in pair))))
    predictions = {}
    for size in (8,32):
        z = sketches[:,:size].numpy()/np.sqrt(size/8)
        reg = max(1e-5,.01*float(np.sum(z[:2]**2)))
        raw, conditional = ranks(z,(0,1),reg)
        predictions[str(size)] = dict(ridge=reg,raw=raw.tolist(),risk=conditional.tolist(),
                                      fraction=(conditional/raw).tolist())
        if size==32:
            def worst(pair):
                unselected = [i for i in range(len(qset)) if i not in pair]
                return float(ranks(z,pair,reg)[1][unselected].max())
            maxima = {pair:worst(pair) for pair in choices}
            selected = dict(random=random_pair,lexical=lex,fisher=list(min(maxima,key=maxima.get)))
            costs = {k:maxima[tuple(p)] for k,p in selected.items()}
    return dict(pair=selected,worst=costs,predictions=predictions)


def start_expert(rt,case):
    state = rt.checkpoint('MED',case['owner'])
    assert rt.state_digest(state)==case['initial']
    return rt.expert(case['owner'],state)


def validate(rt,registry):
    rt.runtime.generation_config['max_new_tokens'] = 1024
    try:
        for c in registry.values():
            for q in c['contents']:
                row = q['original']
                if 'original_binding' in q:
                    assert q['original_binding']==rt.base_binding(row)
                for v in q.get('views',[]):
                    assert v['binding']==rt.base_binding(v)
                for t in [row]+q.get('views',[]):
                    assert 1<len(t['base_tokens'])<=1024 and t['base_tokens'][-1]==rt.eos
                    assert t['base_tokens'].count(rt.eos)==1
    finally:
        rt.runtime.generation_config['max_new_tokens'] = 128


def predict(rt,root,registry):
    assert not any(p.requires_grad for p in rt.model.parameters())
    rng = random.Random(20261212)
    outputs, sketches = {}, {}
    for tag,case in registry.items():
        expert = start_expert(rt,case).requires_grad_(True)
        probe = Probes(expert)
        all_z = []
        with mounted(rt,expert) as hook:
            for ent in case['contents']:
                q = ent['original']
                batch = make_batch(rt,q,'base')
                logits, tokens = teacher(rt,batch,hook)
                assert tokens.tolist()==q['base_tokens'][:-1]
                all_z.append(probe.compute(logits,seed_for(q)))
                del batch,logits,tokens
        assert probe.counters['budget_backwards']==len(all_z)*32
        sketches[tag] = torch.stack(all_z)
        outputs[tag] = freeze_selection(case['contents'],sketches[tag],rng)
        print('PREDICTED',tag,rt.forwards,flush=True)
    assert rt.generations==0
    once(root/'prediction.lock.json',dict(registry=digest(root/'registry.lock.json'),groups=outputs))
    print('LOCKED',len(outputs),flush=True)
    return outputs,sketches

def displacement(initial,final):
    values = []
    for k in CORES:
        before, after = getattr(initial,k),getattr(final,k)
        values.append(((after.double()-before.double())/before.norm()).reshape(-1).cpu())
    return torch.cat(values)


def scores(rt,batch,model):
    with mounted(rt,model) as hook:
        return teacher(rt,batch,hook)[0].double()


def observe(rt,row,initial,models):
    batch = make_batch(rt,row,'base')
    base, truth = teacher(rt,batch)
    assert truth.tolist()==row['base_tokens'][:-1]
    ref = base.double().log_softmax(-1)
    med = scores(rt,batch,initial)
    center = med.log_softmax(-1)
    before = float(kl(med,ref))
    diff = center.exp()-ref.exp()
    event = dict(length=len(truth),initial=before,greedy_disagreements=int((base.argmax(-1)!=truth).sum()))
    for arm,model in models.items():
        end = scores(rt,batch,model)
        after = float(kl(end,ref))
        move = float(kl(end,center))
        # Exact Bregman identity on the same prefix.
        linear = float((diff*(end-med)).sum(-1).mean())
        assert abs(after-before-linear-move)<1e-10 and min(before,after,move)>-1e-10
        event[arm] = dict(final=after,delta=after-before,movement=move,linear=linear)
    return event


@torch.no_grad()
def evaluate(rt,root,registry,predictions,sketches):
    receipt = digest(root/'prediction.lock.json')
    assert read(root/'prediction.lock.json')==dict(registry=digest(root/'registry.lock.json'),
                                                  groups=predictions)
    all_events = []
    for tag,case in registry.items():
        initial = start_expert(rt,case)
        models = {}
        for arm,(path,expected) in case['paths'].items():
            assert digest(path)==expected
            models[arm] = checkpoint(rt,case,path)[0]
        steps = {k:displacement(initial,m) for k,m in models.items()}
        for j,q in enumerate(case['contents']):
            if j<2:
                continue
            dest = root/f'{tag}-{j}.event.json'
            if not dest.exists():
                measurements = [observe(rt,r,initial,models) for r in [q['original']]+q['views']]
                quadratic = {k:float((sketches[tag][j]@v).square().sum()/8) for k,v in steps.items()}
                event = dict(group=tag,position=j,ordinal=q['ordinal'],related=q['related'],
                             extension=q['slot']=='neg',responses=measurements,quadratic=quadratic)
                save(dest,dict(receipt=receipt,event=event))
            record = read(dest)
            assert record['receipt']==receipt
            e = record['event']
            assert e['group']==tag and e['position']==j
            all_events.append(e)
        print('OBSERVED',tag,len(all_events),rt.forwards,flush=True)
    return all_events


def run(root):
    started = time.time()
    check_ranks()
    job = read(root/'job.json')
    registry = inventory(root)
    rt = runtime_for(root,job,1000,0)
    validate(rt,registry)
    predictions,sketches = predict(rt,root,registry)
    events = evaluate(rt,root,registry,predictions,sketches)
    assert rt.generations==0 and len(events)==35 and len(sketches)==8
    data = dict(prereg=job['prereg'],groups=predictions,events=events,
                runtime=dict(seconds=time.time()-started,elapsed=time.time()-job['started'],
                             generations=rt.generations,forwards=rt.forwards,
                             backwards=32*sum(len(v) for v in sketches.values()),
                             peak_reserved=torch.cuda.max_memory_reserved()))
    once(root/'results.json',data)
    once(root/'results.lock.json',dict(predictions=digest(root/'prediction.lock.json'),
                                       results=digest(root/'results.json')))
    print('COMPLETE',len(events),data['runtime'],flush=True)
