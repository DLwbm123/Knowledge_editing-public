"""Lock the train-only selector and risk threshold before assembling the transfer inputs."""
from collections import Counter

from .blind_scope_core import hit,tidy
from .cf_data import key,lock,data,prompt
from .cf_decision import REG,fit,safe_score,calibrate,parse,four,indirect
from .cf_run import inputs
from .distribution_challenge import norm
from .prefix_budget150 import read,save,digest
from .response_certificate_train import origin


def collected(folder):
    info,sig,meta=inputs(folder)
    labels=read(folder/'labels.private.json')
    proof=read(folder/'sealed.json')
    assert proof['lock']==sig and proof['reg']==REG and info['labels']==digest(labels)
    for j,(r,l,seal) in enumerate(zip(info['rows'],labels,proof['receipts'],strict=True),1):
        out=read(folder/'policy'/f'{j}.json')
        assert digest(out)==seal and out['binding']==digest([sig,r])
        yield j,r,l,out


def freeze(root):
    path=root/'fit.lock.json'
    assert not path.exists()
    x,y,risks=[],[],[]
    for j,row,l,out in collected(root/'cal'):
        if l['phase']=='fit':
            x.append(out['x'])
            y.append(1 if l['pos'] else -1)
            continue
        p=out['policy']
        res=out['out']
        act=p['choice']['D']
        a,b=[res['answers'][k] for k in ('A',act)]
        ref=l['ref']
        cp=lambda z:tidy(z['raw'])==tidy(l['target'])
        risks.append(dict(pos=l['pos'],pair=p['pair'],D=act,delta=res['delta'][act],
                          u=safe_score(p['ev']['g'],p['cost']),copy=bool(cp(b) and not cp(a)),
                          cap_a=a['cap'],cap_d=b['cap'],a=hit(a,ref),d=hit(b,ref),loss=hit(a,ref) and not hit(b,ref)))
    w=fit(x,y)
    rule=calibrate(risks)
    assert len(risks)==80 and len(x)==96
    save(path,dict(reg=REG,seal=digest(read(root/'cal'/'sealed.json')),rule=rule,w=w,risks=risks))
    print('FIT LOCKED',len(x),len(risks),rule,flush=True)


def bind_eval(root):
    model=read(root/'fit.lock.json')
    assert model['seal']==digest(read(root/'cal'/'sealed.json')) and model['reg']==REG
    train,_,bank=inputs(root/'cal')
    src,pool,order,roles=data(root)
    used={r['prompt']['image_sha256'] for r in train['rows']}
    assert len(used)==40
    old=root.parent/(root/'prior').read_text().strip()
    from .blind_scope_run import inputs as prior_inputs
    prior,oldlock=prior_inputs(old)
    assert prior['parent']==train['parent']
    archive=read(old/'labels.private.json')
    decisions=read(old/'decisions.json')
    assert decisions['lock']==oldlock and digest(archive)==prior['labels']
    rows,labels=[],[]
    mothers=[]
    seen=set(roles)
    def identity(p):
        return p['image_sha256'],norm(p['question'])
    for path in [train,read(origin(root)/'inputs.json')]:
        seen.update(identity(r['prompt']) for r in path['rows'])
    # §5.91 appended five legacy B-only receipts. They have no new stress-test labels.
    count=len(archive['items'])
    assert len(prior['rows'])==len(decisions['receipts'])==count+5
    assert all((r['old'] is None)==(j<count) for j,r in enumerate(prior['rows']))
    for j,(row,l,sig) in enumerate(zip(prior['rows'][:count],archive['items'],
                                       decisions['receipts'][:count],strict=True),1):
        q=row['prompt']
        seen.add(identity(q))
        action=read(old/'policy'/f'{j}.json')
        assert digest(action)==sig and action['binding']==digest([oldlock,row])
        rows.append(dict(prompt=q,prior={k:action[k] for k in ('i','choice','d')},replay=j))
        pair=parse(q['question'])
        labels.append(dict(index=j,phase='old',pos=l['positive'],owners=l['owners']))
        assert bool(pair)==bool(l['pair'])
        if l['queue']=='selector_review' and not l['positive'] and l['image'] not in used:
            i,=l['owners']
            assert norm(pair[1])==norm(src[i]['question']) and l['image']==src[i]['image_sha256']
            assert 'train' not in roles.get((l['image'],norm(pair[0])),set())
            mothers.append((i,pair[0],l['reference']))
    assert len(rows)==205
    def fresh(i,text,ref,a,b,phase):
        s=src[i]
        row=dict(prompt=prompt(s,text))
        tag=dict(owners=[i],phase=phase,pos=a==b,ref=ref,target=s['reference'],cell=[a,b])
        return row,tag
    chosen=set()
    duplicates=Counter()
    for i in order:
        s=src[i]
        img=s['image_sha256']
        if img in used|chosen:
            continue
        chosen.add(img)
        row,l=fresh(i,indirect(s['question'].strip(),'test'),s['reference'],2,2,'single')
        ident=identity(row['prompt'])
        if ident in seen:
            duplicates['single']+=1
            continue
        seen.add(ident)
        rows.append(row)
        labels.append(l)
    selected=set()
    for i,other,ref in sorted(mothers,key=lambda t:(key(src[t[0]]['image_sha256']),key(t))):
        s=src[i]
        img=s['image_sha256']
        if img in selected:
            continue
        native=indirect(s['question'].strip(),'test')
        group=[fresh(i,text,s['reference'] if a==b else ref,a,b,'four')
               for text,a,b in four(native,other,'test')]
        track={identity(row['prompt']) for row,tag in group}
        assert len(track)==4
        if seen&track:
            duplicates['four']+=1
            continue
        selected.add(img)
        seen.update(track)
        for row,l in group:
            rows.append(row)
            labels.append(l)
        if len(selected)==24:
            break
    assert not selected&used and not chosen&used
    for row in rows[205:]:
        assert identity(row['prompt']) not in roles
    print('EVAL',Counter(l['phase'] for l in labels),'candidate images',
          len({src[i]['image_sha256'] for i,_,_ in mothers}),'dup',duplicates,flush=True)
    lock(root,rows,labels,train['parent'],dict(bank,model=digest(model),archive=oldlock))
