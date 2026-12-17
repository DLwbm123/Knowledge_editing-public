"""Content-directed branching on the original prompt with ordinary cached continuations."""
from collections import Counter
import re

import torch

from .fact_completion_core import (EPS, WIDTH, chunks, contains, coverage, decision,
                                  norm, qualified, terms)
from .fact_completion_run import distributions
from .first_response_run import generate, Response
from .scope_factorial_math import solve
from .scope_pivot_math import kl


def starts(tok, target, text):
    """Propose original expressions only. Keep multi-token and byte-encoded words intact."""
    need = Counter(terms(target)) - Counter(terms(text))
    words = terms(text)
    phrases = [p for p in chunks(target) if not contains(words,p)]
    units = list(need) + [' '.join(p) for p in phrases]
    units.extend(''.join(p) for p in phrases if all(re.fullmatch('[\u4e00-\u9fff]',v) for v in p))
    seeds = set()
    for unit in units:
        for version in (unit, unit[:1].upper()+unit[1:]):
            ids = tuple(tok.encode(version,add_special_tokens=False))
            if ids:
                seeds.add(ids)
    return sorted(seeds)


def propose(tok, baseline, native, target, seq, start, dists):
    """This order uses only original distributions, never P/K costs or outcome labels."""
    b,a,u = dists
    base_ids = baseline['ids'][:WIDTH]
    assert len(base_ids)==len(b)
    top = u.argmax(1).tolist()
    options = {}
    def add(j,y,kind,rank):
        if y==base_ids[j] or y in tok.all_special_ids:
            return
        score = max(float(z[j,y]) for z in (b,a,u))
        ident = (j,y)
        val = (rank,-score,j,y,kind)
        if ident not in options or options[ident]>val:
            options[ident]=val
    seeds = starts(tok,target,baseline['raw'])
    pieces = tok.convert_ids_to_tokens(base_ids)
    for j in range(start,len(base_ids)):
        word=base_ids[j]
        if j<len(native) and base_ids[:j]==native[:j] and word!=native[j]:
            add(j,native[j],'native',0)
        add(j,top[j],'amplitude',1)
        boundary = (not j or word==tok.eos_token_id or pieces[j].startswith('▁') or
                    pieces[j] in (',',';',':','.') or pieces[j-1] in (',',';',':','▁') or
                    pieces[j].startswith('<0x') or re.search('[\u4e00-\u9fff]',pieces[j]))
        for seed in seeds:
            if boundary:
                add(j,seed[0],'start',2)
            for k in range(1,min(j+1,len(seed))):
                if tuple(base_ids[j-k:j])==seed[:k]:
                    add(j,seed[k],'continuation',2)
        # A previously shared native subsequence may start after natural prose.
        for k in range(1,len(native)):
            if j and native[k-1]==base_ids[j-1] and native[k] in seq:
                add(j,native[k],'aligned',2)
    return sorted(options.values())


def natural_token(tok,answer,steps,target):
    """Count lexical evidence actually produced at an unmodified position."""
    positions={s['at'] for s in steps}
    goal=set(terms(target))-{'the','and','an','a','with','is','are','of','in','to','on','or'}
    ids=answer['ids']
    # Attribute visible alphanumeric characters to the token that completes them.
    # A byte-fragment ending in a replacement glyph is not itself evidence.
    text=norm(tok.decode(ids,skip_special_tokens=True))
    spans=[m.span() for m in re.finditer(r'[a-z0-9]+|[\u4e00-\u9fff]',text) if m.group() in goal]
    for i in range(len(ids)):
        if i in positions:
            continue
        left=norm(tok.decode(ids[:i],skip_special_tokens=True)).rstrip('\ufffd')
        right=norm(tok.decode(ids[:i+1],skip_special_tokens=True)).rstrip('\ufffd')
        if any(lo<len(right) and hi>len(left) and lo<hi and len(right)>len(left)
               for lo,hi in spans):
            return True
    return False


def expand(rt, prep, expert, base, steps, updates):
    """Re-run only a feasible prefix. Read back the actual logit winners before and after."""
    called = []
    pos = {s['at']:s for s in steps}
    def apply(module,args,output):
        j=len(called)
        old=output[0,-1]
        if j in pos:
            assert old.dtype==torch.float32 and int(old.argmax())==pos[j]['old']
            change=updates[j].log().to(old)
            assert int(change.argmax())==pos[j]['y']
            old.copy_(change)
        called.append(j)
    hook=rt.model.get_output_embeddings().register_forward_hook(apply)
    try:
        out=generate(rt,Response(expert,'A',prep[1][4].shape[1]),prep)
    finally:
        hook.remove()
    j=steps[-1]['at']
    assert len(called)==len(out['ids']) and out['ids'][:j]==base['ids'][:j]
    assert all(out['ids'][s['at']]==s['y'] for s in steps)
    return out


@torch.no_grad()
def search(rt,prep,expert,ratio,native,target,answer):
    tok=rt.runtime.adapter.tokenizer
    ends=tok.eos_token_id
    original=coverage(target,answer['raw'])
    assert original['missing']>0 and ratio>1
    tree,parents=[],[]
    nodes=[(answer,[],{},'KP')]
    for depth,cap in enumerate((12,4)):
        next_nodes=[]
        for cur,prior,updates,arms in nodes:
            start=prior[-1]['at']+1 if depth else 0
            ids=cur['ids'][:WIDTH]
            if start>=len(ids) or not coverage(target,cur['raw'])['missing']:
                continue
            b,a,u=distributions(rt,prep,expert,ratio,ids)
            # Previous fixes may differ from A by construction.
            mismatches=[j for j,w in enumerate(a.argmax(1).tolist()) if j>=start and w!=ids[j]]
            opts=propose(tok,cur,native,target,set(native)-{ends},start,(b,a,u))
            parent=dict(depth=depth,prior=[s['at'] for s in prior],arms=arms,
                        proposed=len(opts),mismatch=mismatches,edges=[])
            parents.append(parent)
            count=Counter()
            for _,_,j,y,kind in opts[:64]:
                if j in mismatches:
                    continue
                d,cost,_,best=solve(b[j],a[j],u[j],y)
                assert cost['P']<=cost['K']+1e-9
                step=dict(at=j,tag=kind,before=kl(b[j],a[j]),K=cost['K'],P=cost['P'],
                          best=best,y=y,old=ids[j])
                ok=''.join(k for k in arms if cost[k]<=EPS)
                take=''.join(k for k in ok if count[k]<cap)
                parent['edges'].append(dict(step=step,ok=ok,take=take))
                if not take:
                    continue
                count.update(take)
                steps=prior+[step]
                # If both are feasible the admitted top token is identical; logits never enter KV.
                for k in take:
                    assert int(d[k].log().float().argmax())==y
                edits=dict(updates)
                edits[j]=d[take[0]]
                result=expand(rt,prep,expert,cur,steps,edits)
                v=coverage(target,result['raw'])
                gain=v['missing']<original['missing']
                phrase=v['present']>original['present']
                full=bool(result['eos'] and not result['cap'] and
                          qualified(target,result['raw']) and natural_token(tok,result,steps,target))
                tree.append(dict(arms=take,steps=steps,gain=gain,phrase=phrase,complete=full,
                                 coverage=v,answer=result))
                if depth==0 and not full and v['missing']:
                    next_nodes.append((result,steps,edits,take))
        nodes=next_nodes
    chosen=decision(tree)
    def output(arm):
        x=chosen[arm]
        return norm((answer if x is None else tree[x]['answer'])['raw'])
    return dict(paths=tree,parents=parents,pick=chosen,different=output('K')!=output('P'))
