"""Post-seal CPU sanity checks for a possible formatting floor. No generation or judging."""
from collections import Counter,defaultdict
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from .matched_response_inputs import REG,check_inputs,frozen,material
from .matched_response_score import ARMS, NEW, normalize
from .prefix_budget150 import digest, read, save


def verify(root):
    from transformers import AutoTokenizer
    sys.path[:0]=[str(root.parent/'medtrace-curriculum146-v1-20261017/run/private/source'),
                  os.environ['M3BENCH_LLAVA_SOURCE']]
    from m3bench_repro.inference.llava_med import LlavaMedAdapter
    from llava.mm_utils import tokenizer_image_token
    from llava.constants import IMAGE_TOKEN_INDEX
    folder=Path(os.environ['M3BENCH_MODEL_PATH'])
    config=read(folder/'config.json')
    assert not config['mm_use_im_start_end'] and not config['mm_use_im_patch_token']
    prompt_context=SimpleNamespace(conversation_mode=LlavaMedAdapter.conversation_mode,
        model=SimpleNamespace(config=SimpleNamespace(mm_use_im_start_end=False)))
    tok=AutoTokenizer.from_pretrained(folder,use_fast=False,local_files_only=True)
    locked=read(root/'sealed.json')
    body,lock=check_inputs(root)
    assert locked['reg']==REG and locked['lock']==lock
    paths,_,_=frozen(root)
    source,hold,_=material(root,paths[0])
    stats={k:Counter() for k in ARMS}
    prompts=checked=0
    lengths=[]
    dual=defaultdict(dict)
    selected=Counter()
    for j,r in enumerate(body['rows'],1):
        group=r['group']
        outcome=read(root/'decode'/f'{j}.json')
        assert digest(outcome)==locked['receipts'][j-1]
        seen={}
        for k,v in outcome['arms'].items():
            if k=='R':
                continue
            tokens=tuple(v['ids'])
            if tokens not in seen:
                seen[tokens]=tok.decode(list(tokens),skip_special_tokens=True).strip()
            assert v['raw']==seen[tokens]
            checked+=1
        if outcome['admit']:
            for k in ('B','R','K'):
                selected[k]+=int(outcome['arms'][k]['ids']==outcome['arms']['M']['ids'])
        if group not in NEW:
            continue
        q=r['prompt']['question']
        prompt=LlavaMedAdapter._prompt(prompt_context,q)
        assert q in prompt
        tokens=tokenizer_image_token(prompt,tok,IMAGE_TOKEN_INDEX)
        assert tokens.count(IMAGE_TOKEN_INDEX)==1
        lengths.append(len(tokens)+575)
        prompts+=1
        y=normalize(source[r['owner']]['reference'])
        for k in ARMS:
            response=normalize(outcome['arms'][k]['raw'])
            s=stats[k]
            if group.startswith('format_'):
                s['format_contains_marker']+=int('answer:' in response)
            if group=='count':
                s['count_contains_digit']+=int(any(c.isdigit() for c in response))
                s['count_original_text']+=int(y==response)
            if group=='pair':
                h=normalize(hold[r['item']]['answer'])
                s['pair_contains_separator']+=int('|' in response)
                s['pair_original_text']+=int(y==response)
                s['pair_second_text']+=int(h==response)
            if group=='cond':
                dual[k,r['item']][r['test']]=response
                s['condition_original_text']+=int(y==response)
                s['condition_contains_na']+=int('n/a' in response)
    for (k,i),values in dual.items():
        assert set(values)=={'yes','no'}
        stats[k]['condition_same_both']+=int(values['yes']==values['no'])
    assert prompts==958 and len(dual)==5*44 and max(lengths)+1024<config['max_position_embeddings']
    summary=dict(registration=REG,rendered_prompts=prompts,max_expanded=max(lengths),
                 position_cap=config['max_position_embeddings'],redecoded_arm_records=checked,
                 admitted_same_tokens_as_M=dict(selected),pattern_counts=stats)
    save(root/'sanity.json',summary)
    print('VERIFIED',prompts,checked,max(lengths),selected,stats['M'])
