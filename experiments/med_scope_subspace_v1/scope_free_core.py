"""Question-only scope. No answer data, test labels or generation are arguments here."""
from collections import Counter,defaultdict
import math
import re
import unicodedata

import torch

REG='e0e3324af5ec14e7ef65b2e26687293ab95488c8'
BLOCK=12
CONTROL=re.compile(
    r'\b(?:prefix|suffix|format|delimiter|separat(?:e|ed|ing|or)|both\s+questions|'
    r'in\s+order|how\s+many|number\s+of|count|(?:one|single)\s+digit|if|unless|otherwise)\b'
    r'|\b(?:start|begin)\b[^.?!\n]{0,80}?\bwith\b'
    r'|前缀|后缀|格式|分隔|分别回答|按顺序|有多少|数量|计数|数字|如果|若是|除非|否则|以.{0,30}开头')
WORDS=re.compile(r'[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+',re.UNICODE)


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())


def operation(original,question):
    # This flag is computed only after admission, and never changes the threshold.
    return bool(Counter(CONTROL.findall(norm(question)))-Counter(CONTROL.findall(norm(original))))


def words(s):
    return WORDS.findall(norm(s))


def grams(word):
    w='^'+word+'$'
    return {w[i:i+k] for k in (2,3) for i in range(len(w)-k+1)}


def contains(x,y):
    return bool(x) and any(y[i:i+len(x)]==x for i in range(len(y)-len(x)+1))


@torch.no_grad()
def encode(rt,questions):
    """Batch unedited text only. Padding is on the right and never pooled."""
    rt.budget()
    tokenizer=rt.runtime.adapter.tokenizer
    sequences=[tokenizer.encode(norm(q),add_special_tokens=True) for q in questions]
    size=max(map(len,sequences))
    assert 0<size<2048
    ids=torch.full((len(sequences),size),rt.eos,dtype=torch.long,device=rt.device)
    mask=torch.zeros_like(ids)
    for i,x in enumerate(sequences):
        ids[i,:len(x)]=torch.as_tensor(x,device=rt.device)
        mask[i,:len(x)]=1
    rt.forwards+=1
    rt.budget()
    h=rt.model.get_model()(input_ids=ids,attention_mask=mask,output_hidden_states=True,
                           return_dict=True,use_cache=False).hidden_states[BLOCK]
    assert h.dtype==torch.float32 and torch.isfinite(h).all()
    special=set(tokenizer.all_special_ids)
    views=[]
    for i,(q,tokens) in enumerate(zip(questions,sequences,strict=True)):
        ts=tokenizer.convert_ids_to_tokens(tokens)
        keep=[j for j,t in enumerate(ts) if tokens[j] not in special and any(c.isalnum() for c in t)]
        views.append(dict(words=words(q),pieces=[tokens[j] for j in keep],vectors=h[i,keep].cpu().clone()))
    return views


def statistics(rows):
    docs=[v for t in rows.values() for v in (t['views'][0],*t['views'][5::2])]
    assert len(docs)==413
    moments=torch.cat([t['views'][0]['vectors'] for t in rows.values()]).double()
    center=moments.mean(dim=0)
    idfs={}
    for field in ('words','pieces'):
        df=Counter(unit for d in docs for unit in set(d[field]))
        idfs[field]={unit:1.+math.log((1+len(docs))/(1+n)) for unit,n in df.items()}
    return dict(center=center,idfs=idfs)


def representation(x,stats):
    z=x['vectors'].double()-stats['center']
    size=z.norm(dim=1)
    assert torch.isfinite(size).all() and (size>0).all()
    return z/size[:,None]


def similarity(anchor,q,stats):
    if any(not x[k] for x in (anchor,q) for k in ('words','pieces')):
        return dict(score=0.,literal=False,lex=0.,context=0.,valid=False)
    wa,wb=anchor['words'],q['words']
    literal=contains(wa,wb)
    x,y=map(lambda z:representation(z,stats),(anchor,q))
    corr=(x@y.T).amax(1).clamp(0.,1.).square()
    weights=torch.tensor([stats['idfs']['pieces'][i] for i in anchor['pieces']],dtype=torch.float64)
    contextual=float(corr@weights/weights.sum())
    candidates=list(map(grams,wb))
    projected=[]
    for w in wa:
        a=grams(w)
        projected.append(max(len(a&b)**2/(len(a)*len(b)) for b in candidates))
    weights=[stats['idfs']['words'][i] for i in wa]
    lexical=sum(t*w for t,w in zip(projected,weights))/sum(weights)
    score=1. if literal else (lexical+contextual)/2
    assert 0<=score<=1. and math.isfinite(score)
    return dict(score=score,literal=literal,lex=lexical,context=contextual,valid=True)


def thresholds(values):
    pooled=sorted(n for v in values.values() for n in v['negative'])
    assert len(pooled)==526
    # Higher order statistic, zero-based index ceil((n-1)*q).
    floor=pooled[math.ceil((len(pooled)-1)*.99)]
    peers=defaultdict(list)
    for v in values.values():
        peers[v['class']].extend(v['negative'])
    cut={i:max([floor,*peers[v['class']]]) for i,v in values.items()}
    return floor,cut


def admissible(geometry,match,threshold):
    if not geometry:
        return 'image'
    if not match['valid']:
        return 'empty'
    return 'accept' if match['score']>threshold else 'question'
