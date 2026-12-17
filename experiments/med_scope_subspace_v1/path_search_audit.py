"""Post-seal interpretation of the P-only paths. Public records have no vocabulary IDs."""
import os

from .amplitude_calibration_inputs import validated
from .path_search_core import INTRO,KINDS,opportunity
from .prefix_budget150 import read,digest
from .response_certificate_train import origin
from .scope_free_fit import folders


def explain(root):
    from transformers import AutoTokenizer
    decisions=read(root/'decisions.json')
    screen=read(root/'indicators.json')
    prev=origin(root)
    old=origin(prev)
    first,_,_=folders(origin(origin(origin(old))))
    bank,_=validated(first)
    history=read(prev/'sealed.json')
    tok=AutoTokenizer.from_pretrained(os.environ['M3BENCH_MODEL_PATH'],use_fast=False,local_files_only=True)
    result=[]
    for n,t in enumerate(screen['screen'],1):
        x=opportunity(t['paths'])
        if not x['extra']:
            continue
        item=read(root/'policy'/f'{n}.json')
        assert digest(item)==decisions['receipts'][n-1] and item['index']==t['index']
        previous=read(prev/'decode'/f"{t['index']}.json")
        saved=read(prev/'policy'/f"{t['index']}.json")
        assert digest(previous)==history['receipts'][t['index']-1] and digest(saved)==previous['action']
        i=saved['routes']['r0']
        a=previous['outcomes'][str(i)]['arms']['A']['ids']
        if a[-1]==tok.eos_token_id:
            a=a[:-1]
        y=bank[i]['y']
        for ix in x['extra']:
            p=item['paths'][ix]
            tokens=p['prefix']
            assert t['paths'][ix]==dict(tag=p['tag'],steps=p['steps'])
            head=dict(zip(KINDS[2:6],INTRO))[p['tag']] if p['tag'] in KINDS[2:6] else ''
            template=tok.encode(head.strip(),add_special_tokens=False) if head else []
            result.append(dict(query=t['query'],path=ix,only_intro=tokens==template[:len(tokens)],
                               proper_prefix=bool(a) and len(a)<len(y) and y[:len(a)]==a))
    return result
