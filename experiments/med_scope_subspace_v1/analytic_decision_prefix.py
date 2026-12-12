"""Verify the separate wrapped-question Base prefixes, never overwrite the inherited rows."""
from pathlib import Path
import time

import torch

from .analytic_decision import decode, flags, locality, roster
from .analytic_decision_summary import summarize
from .g0_run import usable
from .g0_t1g import digest, norm, read, save
from .runtime import FrozenRuntime


def states_for(rt,item,paths):
    owner = item['bundle']['owner']
    states = {a:rt.checkpoint(a.upper(),owner) for a in ('med','mdu')}
    assert rt.state_digest(states['med'])==item['initial']
    assert all(item['task'][k]==rt.by_order[owner][k] for k in ('edit_id','seed'))
    states.update({a:torch.load(p,map_location='cpu',weights_only=True) for a,p in paths.items()})
    return states


def framed(records):
    for phase,i,item,groups,paths,_ in records:
        role = 'n5a' if 'n5a' in groups else 'n5a_overlap'
        row, = groups[role]
        parent, = groups['hold_ind']
        assert parent['question'].strip() in row['question'] and row['question']!=parent['question']
        assert row['parent']==parent['id'] and row['base_tokens']==parent['base_tokens']
        assert parent['image_sha256']==row['image_sha256']==item['bundle']['native']['image_sha256']
        assert norm(row['answer'])==norm(item['bundle']['native']['answer'])
        yield f'{phase}-{i}-{role}-0',row,parent,item,paths


@torch.no_grad()
def run(out):
    start = time.monotonic()
    root = out.parent
    job = read(root/'job.json')
    assert read(root/'exit.json')['code']==0
    summarize(root)
    rows = list(framed(roster(job)))
    assert len(rows)==len({r[1]['id'] for r in rows})==10
    rt = FrozenRuntime(out,dict(job,max_generations=10,max_forwards=150))
    assert rt.runtime.generation_config['max_new_tokens']==1024
    seals = {}
    for k,row,*_ in rows:
        dst = out/(k+'.private.json')
        if not dst.exists():
            # Only the image and the rephrased prompt are used in generation.
            raw = decode(rt,dict(row,answer='',base_tokens=None),None)
            save(dst,dict(binding=rt.base_binding(row),raw=raw))
        assert read(dst)['binding']==rt.base_binding(row)
        seals[k]=digest(dst)
    lock = out/'lock.json'
    if not lock.exists():
        save(lock,seals)
    assert read(lock)==seals
    print('BASE_LOCKED',len(seals),flush=True)
    records = []
    for k,row,parent,item,paths in rows:
        dst = out/(k+'.private.json')
        assert digest(dst)==seals[k]
        base = read(dst)['raw']
        valid = usable(base,rt.eos) and bool(norm(base['answer']))
        old,ledger = read(root/(k+'.json')),read(root/(k+'.private.json'))
        assert ledger['id']==row['id'] and ledger['owner']==row['owner']
        states = states_for(rt,item,paths)
        assert ledger['weights']=={a:rt.state_digest(w) for a,w in states.items()}
        experts = {a:rt.expert(row['owner'],w) for a,w in states.items()}
        inherited = locality(rt,row,experts)
        error = max(abs(v['base_kl']-old['arms'][a]['base_kl']) for a,v in inherited.items())
        assert error<=1e-6
        corrected = locality(rt,dict(row,base_tokens=base['tokens']),experts) if valid else {}
        answers = ledger['answers']
        arms = {}
        for a,raw in answers.items():
            status = flags(raw,norm(base['answer']) if valid else None,answers['med']['answer'],
                           norm(row['answer']),norm(parent['answer']))
            for b in ('same_med','trigger','cap'):
                assert status[b]==old['arms'][a][b]
            arms[a]=dict(**status,**corrected.get(a,{}))
        records.append(dict(phase=old['phase'],index=old['index'],role=old['role'],ordinal=1,
                            valid=valid,base_cap=base['at_cap'],length=len(base['tokens']),
                            parent_tokens_same=row['base_tokens']==base['tokens'],replay_error=error,arms=arms))
        print('VERIFIED',k,flush=True)
    save(out/'verified.json',dict(events=records,runtime=dict(generated=rt.generations,forwards=rt.forwards,
         seconds=time.monotonic()-start,peak_reserved=torch.cuda.max_memory_reserved())))
