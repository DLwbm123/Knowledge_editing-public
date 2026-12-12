"""Frozen MED-to-candidate decision projection. No training or routing."""
from collections import Counter
from copy import deepcopy
from functools import wraps
import json
from pathlib import Path
import time

import torch

from .analytic_adam_rejection import runtime_for
from .analytic_hard_budget import make_batch
from .analytic_qcqp_scale import evaluation, file_for
from .analytic_single_core import seed_for, teacher
from .g0_t1g import digest, norm, read, save
from .train_value import mounted


def project(med, end):
    """[positions, vocabulary]. No targets or query roles enter this function."""
    y = end.argmax(-1, keepdim=True)
    same = med.argmax(-1, keepdim=True) == y
    z, e = med.double(), end.double()
    margin = e.gather(1, y) - e.scatter(1, y, -torch.inf).amax(1, keepdim=True)
    delta = e - z
    gain = delta.gather(1, y) - delta
    need = (.5 * margin).clamp_max(.1) + z - z.gather(1, y)
    alpha = torch.where(gain > 0, need / gain, 0.).amax(1, keepdim=True).clamp(0., 1.)
    alpha = torch.where(same, 0., alpha)
    mixed = (z + alpha * delta).to(end.dtype)
    fallback = ~same & ((margin <= 0) | (mixed.argmax(-1, keepdim=True) != y))
    return (torch.where(fallback, end, mixed), torch.where(same, med, end),
            torch.where(fallback, 1., alpha), fallback)


def mechanical():
    z = torch.tensor([[3.,0.,1.],[0.,2.,0.],[1.,0.,0.],[1.,2.,0.]])
    e = torch.tensor([[0.,2.,1.],[1.,3.,2.],[0.,1.,1.],[2.,0.,1.95]])
    p,s,a,f = project(z,e)
    assert torch.equal(p.argmax(1), e.argmax(1)) and torch.equal(s.argmax(1), e.argmax(1))
    assert abs(a[0,0]-.62)<1e-7 and a[1,0]==0 and f[2,0] and abs(a[3,0]-1.025/3)<1e-7
    assert torch.equal(project(z,z)[0],z)


def roster(job):
    old, new = (Path(job[k]) for k in ('old','new'))
    hist = Path(read(old/'job.json')['previous'])
    catalog = Path(read(new/'job.json')['catalog'])
    bank = Path(read(catalog/'job.json')['bank'])
    assert digest(bank/'events.private.json') == read(bank/'lock.json')['digest'] == read(bank/'complete.json')['lock']
    records = []
    for root,phase,names in [(old,'0',('N','D')), (new,'1',('N2','D2'))]:
        out = root/phase
        panel,lock = read(out/'panel.json'),read(out/'weights.lock.json')
        assert lock['panel']==digest(out/'panel.json') and panel['n']==5
        items = read(file_for(out,'train'))
        held = evaluation(root,phase,panel,items)
        assert sum(len(h['official']) for h in held)==18+int(phase)
        for i,(item,h) in enumerate(zip(items,held,strict=True)):
            b = item['bundle']
            assert (len(b['fit']),len(h['held']),len(h['hold']))==(4,2,1)
            paths = {}
            legacy = read(out/f'case{i}.json')
            past = {a:legacy for a in ('med','mdu',*names)}
            for a in names:
                path = out/f's{i}.{a}.pt'
                assert digest(path)==lock['states'][i][a]
                paths[a]=path
            if phase=='0':
                assert read(file_for(hist,'train'))[i]==item and read(file_for(hist,'eval'))[i]==h
                path = hist/f's{i}.A1.pt'
                assert digest(path)==read(hist/'weights.lock.json')['states'][i]['A1']
                paths['A1']=path
                past['A1']=read(hist/f'case{i}.json')
                # The A1 archive uses held_family for the same ordered holdout rows.
                events = past['A1']['events']
                assert [v['family'] for v in events['held_family']]==[v['family'] for v in h['held']]
                events['held'] = events['held_family']
            groups = dict(hold_ind=h['hold'],native=[b['native']],fit=b['fit'],
                          official=h['official'],held=h['held'])
            records.append((phase,i,item,groups,paths,past))
    owners = {rec[2]['bundle']['owner'] for rec in records}
    assert len(owners)==len({r[2]['bundle']['native']['image_sha256'] for r in records})==10
    extra = [r for r in read(bank/'events.private.json') if r['owner'] in owners and
             r['role'] in ('owner_n5a','owner_n3_eval')]
    assert Counter(r.get('cross_label','n5a') for r in extra)==dict(
        n5a=10,cross_conflict=7,cross_nogold=22,cross_aligned=1)
    wanted = {r['id'] for r in extra if r['role']=='owner_n3_eval'}
    with (bank/'outputs.private.jsonl').open() as stream:
        base = {v['id']:v['arms']['Base']['raw'] for v in map(json.loads,stream)
                if v['id'] in wanted and 'Base' in v['arms']}
    for _,_,item,groups,_,_ in records:
        b = item['bundle']
        seen = {norm(r['question']) for r in [b['native'],*b['fit'],*b['train_ind'],
                *item.get('extra',()),item['hard'],*groups['hold_ind'],*groups['official'],*groups['held']]}
        for r in extra:
            if r['owner']!=b['owner']:
                continue
            if r['role']=='owner_n5a':
                role = 'n5a_overlap' if norm(r['question']) in seen else 'n5a'
            else:
                role = r['cross_label']
                raw = base.get(r['id'])
                r['base_tokens'] = raw['tokens'] if raw and not raw['at_cap'] else []
            groups.setdefault(role,[]).append(r)
    return records


class Pair:
    def __init__(self, end):
        self.active = end

    def residual(self,x):
        return self.active.residual(x)


def decode(rt,row,expert):
    rt.seed(seed_for(row))
    return rt.generate(row,expert)


def paired_decode(rt,row,med,end,half=False):
    """The adapter drives one greedy sequence. Each decoder keeps its own KV state."""
    model = rt.runtime.llava_model()
    forward = model.forward
    pair = Pair(end)
    cache = None
    history = []
    @wraps(forward)
    def dual(*args,**kwargs):
        nonlocal cache
        if not history:
            cache = deepcopy(kwargs.get('past_key_values'))
        pair.active = end
        result = forward(*args,**kwargs)
        pair.active = med
        anchor = forward(*args,**dict(kwargs,past_key_values=cache))
        cache = anchor.past_key_values
        z,e = anchor.logits[:,-1,:],result.logits[:,-1,:]
        if half:
            mixed = .5*z+.5*e
        else:
            mixed,s,a,f = project(z,e)
        token = mixed.argmax(-1)
        if half:
            history.append(token)
        else:
            history.append(torch.stack([token,e.argmax(-1),s.argmax(-1),a[:,0],f[:,0]],1))
        result.logits[:,-1,:] = mixed
        return result
    original = vars(model).get('forward')
    model.forward = dual
    try:
        answer = decode(rt,row,pair)
    finally:
        if original is None:
            del model.forward
        else:
            model.forward = original
    trace = torch.cat(history)
    tokens = torch.tensor(answer['tokens'],device=trace.device)
    if half:
        assert torch.equal(trace,tokens)
        return answer
    assert torch.equal(trace[:,:3],tokens[:,None].expand(-1,3))
    return answer,dict(steps=len(trace),fallback=int(trace[:,4].sum()),
                       kept_med=int((trace[:,3]==0).sum()),alpha_sum=float(trace[:,3].sum()))


@torch.no_grad()
def locality(rt,row,experts):
    if not row.get('base_tokens') or not any(t!=rt.eos for t in row['base_tokens']):
        return {}
    batch = make_batch(rt,row,'base')
    y,t = teacher(rt,batch)
    assert t.tolist()==[x for x in row['base_tokens'] if x!=rt.eos]
    base = y.double().log_softmax(-1)
    q = base.exp()
    stats = {}
    def add(name,z):
        kl = (q*(base-z.double().log_softmax(-1))).sum(-1)
        stats[name]=dict(base_kl=float(kl.mean()),positions=len(t),
                         changes=int((z.argmax(-1)!=anchor.argmax(-1)).sum()))
        stats[name]['delta']=stats[name]['base_kl']-stats['med']['base_kl']
        return kl
    for name,expert in experts.items():
        with mounted(rt,expert) as hook:
            logits,_ = teacher(rt,batch,hook)
        if name=='med':
            anchor = logits
            start = add(name,anchor)
            continue
        p,s,a,f = project(anchor,logits)
        assert torch.equal(p.argmax(1),logits.argmax(1)) and torch.equal(s.argmax(1),logits.argmax(1))
        end = add(name,logits)
        add(name+'/half',.5*anchor+.5*logits)
        switch = add(name+'/switch',s)
        proj = add(name+'/project',p)
        changed = logits.argmax(-1)!=anchor.argmax(-1)
        stats[name+'/project'].update(fallback=int(f.sum()),changed_effect=float((proj-switch)[changed].sum()),
                                     alpha_sum=float(a.sum()))
        assert (proj-start-a[:,0]*(end-start)).max()<1e-5
    return stats

def flags(raw,base_text,med_text,target,gold):
    text = norm(raw['answer'])
    ok = bool(text) and len(raw['tokens'])<128
    return dict(hit=ok and text==gold if gold else None,cap=len(raw['tokens'])>=128,
                agrees_base=ok and text==base_text if base_text else None,
                same_med=raw['answer']==med_text,trigger=ok and text==target)


@torch.no_grad()
def run(out):
    mechanical()
    job = read(out/'job.json')
    records = roster(job)
    print('BOUND',len(records),flush=True)
    rt = runtime_for(out,job,3000,2600)
    for phase,i,item,groups,paths,past in records:
        b = item['bundle']
        owner = b['owner']
        states = {a:rt.checkpoint(a.upper(),owner) for a in ('med','mdu')}
        assert rt.state_digest(states['med'])==item['initial']
        assert all(item['task'][k]==rt.by_order[owner][k] for k in ('edit_id','seed'))
        states.update({a:torch.load(p,map_location='cpu',weights_only=True) for a,p in paths.items()})
        experts = {a:rt.expert(owner,w) for a,w in states.items()}
        print('SOURCE',phase,i+1,flush=True)
        for role,rows in groups.items():
            for j,row in enumerate(rows):
                key = f'{phase}-{i}-{role}-{j}'
                target = out/(key+'.json')
                private = out/(key+'.private.json')
                if target.exists():
                    prev = read(target)
                    saved = read(private)
                    assert saved['id']==row['id'] and saved['owner']==owner
                    assert saved['weights']=={a:rt.state_digest(w) for a,w in states.items()}
                    assert set(prev['trace'])==set(experts)-{'med'}
                    # Carry forward completed work, excluding any interrupted attempt.
                    rt.generations += len(prev['seconds'])
                    if 'delta' in prev['arms']['med']:
                        rt.forwards += 1+len(experts)
                    rt.budget()
                    continue
                metrics = locality(rt,row,experts) if role not in ('native','fit','official','held') else {}
                base_text = norm(rt.runtime.adapter.tokenizer.decode(row['base_tokens'],
                                 skip_special_tokens=True)) if row.get('base_tokens') else None
                samples,timing,trace = {},{},{}
                def measure(name,call):
                    torch.cuda.synchronize()
                    tic = time.monotonic()
                    raw = call()
                    torch.cuda.synchronize()
                    timing[name]=time.monotonic()-tic
                    return raw
                for a,expert in experts.items():
                    samples[a] = measure(a,lambda: decode(rt,row,expert))
                    if a=='med':
                        continue
                    result,trace[a] = measure(a+'/project',lambda: paired_decode(rt,row,experts['med'],expert))
                    assert samples[a]['tokens']==result['tokens'] and samples[a]['answer']==result['answer'],key
                    samples[a+'/project']=samples[a+'/switch']=result
                    samples[a+'/half']=measure(a+'/half',lambda: paired_decode(rt,row,experts['med'],expert,True))
                arms = {a:dict(**flags(raw,base_text,samples['med']['answer'],norm(b['native']['answer']),
                                       norm(row.get('answer') or '')),**metrics.get(a,{}))
                        for a,raw in samples.items()}
                for a,old in past.items():
                    if role in ('official','held'):
                        assert arms[a]['hit']==old['events'][role][j]['arms'][a]['exact'],(key,a)
                    elif role in ('native','fit','hold_ind'):
                        prev = [v for v in old['protected'] if v['role']==role][j]['arms'][a]
                        assert arms[a]['hit']==prev['hit'],(key,a)
                        if role=='hold_ind':
                            assert abs(prev['base_kl']-arms[a]['base_kl'])<=1e-6 and (
                                prev['agrees_base']==arms[a]['agrees_base']),(key,a)
                if not private.exists():
                    save(private,dict(id=row['id'],owner=owner,answers=samples,
                                     weights={a:rt.state_digest(w) for a,w in states.items()}))
                else:
                    assert read(private)['answers']==samples
                save(target,dict(phase=phase,index=i+1,role=role,ordinal=j+1,arms=arms,trace=trace,seconds=timing))
                print('OK',key,rt.generations,flush=True)
    save(out/'done.json',dict(generations=rt.generations,forwards=rt.forwards,
         peak_reserved=torch.cuda.max_memory_reserved(),elapsed=time.time()-job['started']))
    print('COMPLETE',flush=True)
