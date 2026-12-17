"""Estimate training support and freeze model-generated evidence before binding queries."""
from collections import Counter
import time

import torch

from .amplitude_calibration_core import expert_for, fit_setup
from .amplitude_calibration_inputs import prompt, validated
from .amplitude_calibration_queue import size
from .prefix_budget150 import digest,read,save
from .response_certificate_train import origin,training
from .runtime import load
from .scope_free_core import REG,encode,norm,statistics,similarity,thresholds


def folders(root):
    matched=origin(root)
    margin=origin(matched)
    grid=origin(margin)
    first=origin(grid)
    return first,grid,matched


def support(root):
    first,grid,_=folders(root)
    data,a=validated(first)
    parts,b=training(grid)
    assert b['prior']==a and len(data)==len(parts)==150
    return data,parts,[a,b['lock']]


def fit_context(root):
    first,_,_=folders(root)
    data,_,binding=support(root)
    return data,binding,fit_setup(first)


@torch.no_grad()
def fit_one(rt,ctx,i):
    data,binding,negatives=ctx
    t=rt.by_order[i]
    rt.seed(t['seed'])
    assert rt.cal_bank.lookup[i][1]==data[i]['state']
    native=prompt(t['native'],digest([REG,'native',i]))
    assert native['image_sha256']==data[i]['source']
    q=native['question']
    fit=t['fit_questions']
    assert len(fit)==4 and fit[0].count(q)==1
    left,right=fit[0].split(q)
    neg=negatives.get(i,[])
    questions=[q,*fit]
    for text,key in neg:
        assert key==native['image_sha256']
        questions.extend([text,left+text+right])
    assert [digest([native['image_sha256'],norm(s)]) for s in questions[:5]+questions[5::2]]==data[i]['seen']
    views=encode(rt,questions)
    assert all(v['words'] and v['pieces'] for v in views)
    # Unprompted greedy evidence using only the training image and question.
    fact=rt.generate(native,expert_for(rt,i))
    assert fact['eos'] and not fact['at_cap'] and fact['answer'].strip()
    return dict(reg=REG,binding=binding,order=i,state=data[i]['state'],native=q,views=views,
                seen=[digest([native['image_sha256'],norm(s)]) for s in questions],
                evidence=fact['answer'])


def train_signature(pack):
    # Only the tensors used by the analytic gate are bound here.
    from hashlib import sha256
    def array(x):
        return sha256(x.contiguous().numpy().tobytes()).hexdigest()
    records={}
    for i,v in pack['records'].items():
        x=v['anchor']
        records[i]=[x['words'],x['pieces'],array(x['vectors']),v['state'],v['threshold'],v['native']]
    return digest([array(pack['statistics']['center']),pack['statistics']['idfs'],records,
                   pack['binding'],pack['reg']])


def seal_fit(root):
    status=read(root/'train.exit.json')
    assert status['code']=={'5':0,'6':0} and status['done']==status['all']==150
    assert time.time()<read(root/'clock.json')['deadline']-90
    size(root)
    raw={i:load(root/'train'/f'{i}.pt') for i in range(1,151)}
    stats=statistics(raw)
    archive,_,binding=support(root)
    values={}
    evidence={}
    for i,r in raw.items():
        assert r['order']==i and r['binding']==binding and r['reg']==REG
        assert r['state']==archive[i]['state']
        scores=[similarity(r['views'][0],x,stats)['score'] for x in r['views']]
        assert len(scores)==5+2*len(archive[i]['negative'])
        values[i]={'class':norm(r['native']),'positive':scores[:5],'negative':scores[5:]}
        evidence[str(i)]=r['evidence']
    floor,cut=thresholds(values)
    hits=Counter()
    records={}
    for i,v in values.items():
        hits['native']+=int(v['positive'][0]>cut[i])
        hits['fit']+=sum(x>cut[i] for x in v['positive'][1:])
        hits['negative']+=sum(x>cut[i] for x in v['negative'])
        hits['without_local']+=int(not v['negative'])
        hits['blocked']+=int(cut[i]>=1.)
        records[i]=dict(anchor=raw[i]['views'][0],state=raw[i]['state'],
                        threshold=cut[i],native=raw[i]['native'])
    assert hits['negative']==0 and hits['without_local']==8
    pack=dict(records=records,statistics=stats,binding=binding,reg=REG)
    lock=train_signature(pack)
    torch.save(pack,root/'frozen.tmp')
    (root/'frozen.tmp').replace(root/'frozen.pt')
    save(root/'evidence.json',evidence)
    save(root/'exposure.json',sorted({h for row in raw.values() for h in row['seen']}))
    report=dict(reg=REG,lock=lock,evidence=digest(evidence),floor=floor,hits=dict(hits),
                samples=dict(native=150,fit=600,negative=526),distinct=len({v['class'] for v in values.values()}),
                thresholds=sorted(cut.values()),binding=binding)
    save(root/'trained.json',report)
    print('FROZEN',hits,floor,'bytes',size(root),flush=True)


def check_fit(root):
    summary=read(root/'trained.json')
    pack=load(root/'frozen.pt')
    assert summary['reg']==pack['reg']==REG and train_signature(pack)==summary['lock']
    return pack,summary
