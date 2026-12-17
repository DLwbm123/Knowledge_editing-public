"""Post-seal CPU checks of sequence accounting and the two instruction contexts."""
from collections import Counter
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from .prefix_budget150 import digest,read
from .scope_free_core import REG
from .scope_free_decode import new_prompt
from .scope_free_policy import roster
from .scope_free_fit import check_fit


def output_form(root,data,receipt):
    """Post-seal diagnostics. Never change scores, thresholds or configuration."""
    import re
    from statistics import median
    from collections import defaultdict
    from .scope_free_fit import folders
    from .matched_response_inputs import material,check_inputs
    from .scope_free_core import CONTROL,norm
    first,_,previous=folders(root)
    source,hold,cross=material(root,first)
    parents,_=check_inputs(previous)
    emitted=defaultdict(list)
    new_violations=[]
    markers=Counter()
    for j,r in enumerate(data['rows'],1):
        kind=r['kind']
        if kind not in ('hold_ind','n5a','T2G','count','pair','cond','format_native','format_t2g'):
            continue
        out=read(root/'decode'/f'{j}.json')
        assert digest(out)==receipt['receipts'][j-1]
        step=read(root/'policy'/f'{j}.json')
        assert out['step']==digest(step)
        idx=step['routes']['r0']
        v=out['outcomes'][str(idx)]
        if kind in ('hold_ind','n5a'):
            if v['kl']['F']-v['kl']['A']>.001:
                i=parents['rows'][r['position']-1]['item']
                new_violations.append(hold[i]['id'] if kind=='hold_ind' else cross[i]['parent'])
            continue
        if 'free_F' not in v['work']:
            continue
        if kind=='T2G':
            controls=Counter(CONTROL.findall(norm(r['prompt']['question'])))-Counter(
                CONTROL.findall(norm(source[idx]['question'])))
            for k in controls:
                markers['if_word' if k=='if' else 'count_word' if k in ('count','how many','number of')
                        else 'other_marker']+=1
        for a in 'SCF':
            z=v['arms'][a]
            text=norm(z['raw'])
            emitted[kind+'_'+a].append(dict(
                token_count=len(z['ids']),empty=not text,
                with_bar='|' in text,with_na='n/a' in text,with_digit=any(c.isdigit() for c in text),
                with_format='answer:' in text,ends_with_period=text.endswith('.'),
                with_example=bool(re.search(r'\b(?:cup|pen|green book|white table)\b',text)),
                with_sections=any(x in text for x in ('request:','evidence:','response:')),
                repeats_selected=text==norm(source[idx]['reference'])))
    out={}
    for k,rows in emitted.items():
        out[k]=dict(n=len(rows),median_tokens_including_eos=median(r['token_count'] for r in rows),
                    **{name:sum(r[name] for r in rows) for name in rows[0] if name!='token_count'})
    return dict(explicit_markers_on_original_T2G=markers,local_violations=len(new_violations),
                local_violating_parent_count=len(set(new_violations)),admitted_operation_inputs=out)


def check(root):
    from transformers import AutoTokenizer
    sys.path[:0]=[str(root.parent/'medtrace-curriculum146-v1-20261017/run/private/source'),
                  os.environ['M3BENCH_LLAVA_SOURCE']]
    from m3bench_repro.inference.llava_med import LlavaMedAdapter
    from llava.mm_utils import tokenizer_image_token
    from llava.constants import IMAGE_TOKEN_INDEX
    data,lock=roster(root)
    receipt=read(root/'sealed.json')
    assert receipt['reg']==REG and receipt['lock']==lock
    path=Path(os.environ['M3BENCH_MODEL_PATH'])
    config=read(path/'config.json')
    assert not config['mm_use_im_start_end'] and not config['mm_use_im_patch_token']
    ctx=SimpleNamespace(conversation_mode=LlavaMedAdapter.conversation_mode,
                        model=SimpleNamespace(config=SimpleNamespace(mm_use_im_start_end=False)))
    tokenizer=AutoTokenizer.from_pretrained(path,use_fast=False,local_files_only=True)
    pack,summary=check_fit(root)
    evidence=read(root/'evidence.json')
    assert digest(evidence)==summary['evidence']
    lengths=[]
    counts=Counter()
    for j,r in enumerate(data['rows'],1):
        out=read(root/'decode'/f'{j}.json')
        assert digest(out)==receipt['receipts'][j-1]
        for sid,v in out['outcomes'].items():
            conditions=set(v['work'])
            if 'free_F' in conditions:
                assert 'free_C' in conditions
                q=r['prompt']
                native=pack['records'][int(sid)]['native']
                for fact in (None,evidence[sid]):
                    s=new_prompt(q,native,fact)['question']
                    assert s.endswith('Request: '+q['question']+'\nResponse:')
                    prompt=LlavaMedAdapter._prompt(ctx,s)
                    assert s in prompt
                    tokens=tokenizer_image_token(prompt,tokenizer,IMAGE_TOKEN_INDEX)
                    assert tokens.count(IMAGE_TOKEN_INDEX)==1
                    lengths.append(len(tokens)+575)
            cache={}
            for k,a in v['arms'].items():
                seq=tuple(a['ids'])
                if seq not in cache:
                    cache[seq]=tokenizer.decode(list(seq),skip_special_tokens=True).strip()
                assert cache[seq]==a['raw'] and a['eos']==(seq[-1]==tokenizer.eos_token_id)
                counts[k]+=1
    assert len(lengths)==2*receipt['report']['free_F']
    assert max(lengths)+1024<config['max_position_embeddings']
    return dict(arm_records=dict(counts),rebuilt_contexts=len(lengths),longest=max(lengths),
                position_limit=config['max_position_embeddings'],patterns=output_form(root,data,receipt))
