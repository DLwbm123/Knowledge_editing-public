"""Private review queue. No model scores, no image decoding and no threshold tuning."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
import csv
import json
import re
import unicodedata

REG = 'b25049d9db0cdad405831d9d243b2ccc4cb15536'


def key(*parts):
    # Anonymous row and group bindings, not content verification of medical files.
    return sha256(json.dumps([REG,*parts], ensure_ascii=False).encode()).hexdigest()


def norm(s):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',str(s)).casefold()))


def zh(s):
    return bool(re.search(r'[\u4e00-\u9fff]',s))


def discloses(text,answer):
    value = norm(answer)
    return bool(value and (value in norm(text) if zh(value) else
                           ' '+value+' ' in ' '+norm(text)+' '))


def close(x,y):
    return SequenceMatcher(None,norm(x),norm(y),autojunk=False).ratio()


def read(path):
    return json.loads(Path(path).read_text())


def original(p):
    q = (p/'origin').read_text().strip()
    assert Path(q).name==q and q not in ('','.','..')
    return p.parent/q


def proposals(q):
    pairs = [('side','left','right'),('level','upper','lower'),('level','anterior','posterior'),
             ('attribute','shape','size'),('attribute','shape','location'),
             ('attribute','color','shape'),('attribute','size','location'),
             ('quantity','one','two'),('side','左','右'),('attribute','形状','大小'),
             ('attribute','颜色','形状'),('attribute','大小','位置')]
    for family,a,b in pairs:
        for old,new in ((a,b),(b,a)):
            pat = old if zh(old) else r'\b'+old+r'\b'
            if len(re.findall(pat,q,re.I))!=1 or new in norm(q):
                continue
            def swap(m):
                return new.title() if m[0][0].isupper() else new
            yield family,re.sub(pat,swap,q,flags=re.I)


def twins(q1,q2,reverse,numbered=False):
    """Same text in the two arms apart from the first/second selector."""
    assert zh(q1)==zh(q2)
    a,b = (q2,q1) if reverse else (q1,q2)
    if zh(q1):
        stem = f'问题一「{a}」\n问题二「{b}」\n只回答第'
        parts = [stem+t+'个问题。' for t in '一二']
    else:
        # Audit the original numbered form separately. Digits can match a reference.
        stem = (f'Question 1: {a}\nQuestion 2: {b}\n' if numbered else
                f'“{a}”\n“{b}”\n')+'Answer only the '
        parts = [stem+t+' question.' for t in ('first','second')]
    return parts[::-1] if reverse else parts


def catalog(folder, allowed):
    """Only materialize QA labels for previously authorized source or N3 images."""
    table = defaultdict(lambda:defaultdict(dict))
    subjects = {}
    for dataset, filename, sub in [('SLAKE',s+'.json','imgs') for s in ('train','validation','test')]+[
                  ('VQA-RAD','VQA_RAD Dataset Public.json','images')]:
        for r in read(folder/dataset/filename):
            name = r['img_name'] if dataset=='SLAKE' else r['image_name']
            path = str((folder/dataset/sub/name).resolve())
            if path not in allowed:
                continue
            img = allowed[path]
            who = r['img_id'] if dataset=='SLAKE' else r.get('image_case_url') or name
            subjects[img] = (dataset,str(who))
            ans = r.get('answer')
            if ans is not None and norm(ans) and norm(r['question']):
                table[img][norm(r['question'])][norm(ans)] = (r['question'].strip(), str(ans).strip())
    return table,subjects


def material(root):
    from .runtime import load
    from .amplitude_calibration_core import local_path
    parent = original(root)
    first = parent
    for _ in range(16):
        if (first/'paths.json').exists():
            break
        first = original(first)
    paths = read(first/'paths.json')
    training = Path(paths['training'])
    manifest = read(training)
    extra = read(training.parent/'expansion.private.json')
    reviews = read(training.parent/'llm_review/results.private.json')['negative']['decisions']
    tasks = load(root.parent/'med150-v1-20261027/run/retained/MED150.pt')['tasks']
    native = {t['order']:t['native'] for t in tasks}
    assert len(native)==150
    known = read(paths['cross'])
    n3 = [r for r in known if r['role'].startswith('n3_')]
    blocked = set(manifest['protected_image_sha256'])
    images, alien = {}, set()
    for r in [*native.values(),*n3]:
        img = r['image_sha256']
        assert img not in blocked
        path = Path(local_path(r['image_path'])).resolve()
        assert path.is_file() and images.setdefault(str(path),img)==img
    alien.update(r['image_sha256'] for r in n3)
    assert not alien & {r['image_sha256'] for r in native.values()}
    roles = defaultdict(set)
    role = lambda img,q,s:roles[img,norm(q)].add(s)
    relations = {}
    for t in tasks:
        v = t['native']
        for q in [v['question'],*t['fit_questions']]:
            role(v['image_sha256'],q,'train')
    for r in manifest['rows']:
        tag = r['role']
        k = r['image_sha256']
        if tag=='train_ind':
            owner = r['owner']
            assert native[owner]['image_sha256']==k
            t = next(t for t in tasks if t['order']==owner)
            x,y = t['fit_questions'][0].split(native[owner]['question'])
            role(k,x+r['question']+y,'train')
        if tag in ('train_ind','native','fit','bg','train_eq','train_vis'):
            use = 'train'
        elif tag.startswith(('cal_','val_')):
            use = 'cal'
        else:
            use = 'probe'
        role(k,r['question'],use)
        if tag in ('train_ind','hold_ind','cal_ind'):
            relations[r['owner'],k,norm(r['question'])]='independent'
    for r in extra['negatives']:
        k = r['owner'],r['image_sha256'],norm(r['question'])
        rel = reviews.get(r['review_id'],'unresolved')
        old = relations.get(k)
        relations[k] = 'unresolved' if old and old!=rel else rel
        role(k[1],r['question'],'review')
    for r in extra['views']:
        role(native[int(r['owner'])]['image_sha256'],r['question'],
             'train' if r['role']=='train' else 'probe')
    for r in known:
        a = 'cal' if r['role']=='n3_cal' else ('train' if r['role'].startswith('fm_train') else 'probe')
        role(r['image_sha256'],r['question'],a)
    for r in read(parent/'inputs.json')['rows']:
        role(r['prompt']['image_sha256'],r['prompt']['question'],'probe')
    bank = read(root.parent/'med-mdu150-v1-20261105/run/MDU/BANK_INPUTS_PRIVATE.json')
    for r in bank['records']:
        q = r['query']
        role(q['image_sha256'],q['question'],'probe')
    return native,images,alien,roles,relations,n3


def prepare(root,folder):
    src,images,alien,roles,relations,n3 = material(root)
    qa,subjects = catalog(folder,images)
    assert {r['image_sha256'] for r in src.values()} <= set(qa)
    raw, counts, paired = {}, Counter(), []
    def exposure(img,q):
        tags = roles.get((img,norm(q)),set())
        return next((tag for tag in ('train','cal','probe','review') if tag in tags),'unused')
    def record(i,img,q,answer,family,relation,parent=None,group=None):
        s = src[i]
        q = q.strip()
        uid = key(i,img,norm(q))
        if uid in raw:
            counts['duplicate']+=1
            return raw[uid]
        a = dict(id=uid,owner=i,source=s['image_sha256'],image=img,
                 source_question=s['question'],source_answer=s['reference'],question=q,
                 reference=answer,relation=relation,kind=family,exposure=exposure(img,q),
                 lexical=close(q,s['question']),parent=parent,pair=group,
                 parent_exposure=raw[parent]['exposure'] if parent else None,
                 annotation_differs=answer is not None and norm(answer)!=norm(s['reference']),
                 same_text_as_train=norm(q) in train_text,
                 review='pending',eligible_for_scoring=False)
        raw[uid]=a
        return a
    train_text={q for (img,q),v in roles.items() if 'train' in v}
    for i,s in sorted(src.items()):
        img,q,target = s['image_sha256'],s['question'],s['reference']
        nearby = []
        for n,answers in sorted(qa[img].items()):
            if n==norm(q) or zh(n)!=zh(q):
                continue
            if len(answers)!=1:
                counts['ambiguous_same']+=1
                continue
            other,gold = next(iter(answers.values()))
            rel = relations.get((i,img,n),'unresolved')
            sim = close(q,other)
            if sim>=.60 or rel=='independent':
                v = record(i,img,other,gold,'near' if sim>=.60 else 'sibling',rel)
                if (rel=='independent' and v['exposure'] not in ('train','cal')
                        and v['annotation_differs']
                        and not any(discloses(prompt,a) for prompt in (q,other) for a in (target,gold))):
                    nearby.append(v)
        for family,other in proposals(q):
            gold = qa[img].get(norm(other),{})
            if len(gold)>1:
                counts['ambiguous_change']+=1
                continue
            ref = next(iter(gold.values()))[1] if gold else None
            record(i,img,other,ref,'change_'+family,relations.get((i,img,norm(other)),'unresolved'))
        # Prefer a previously untested parent and then the closest vetted sibling.
        if nearby:
            parent = min(nearby,key=lambda v:(v['exposure']=='probe',-v['lexical'],v['id']))
            paired.append(parent)
        for dest in sorted(alien):
            if dest not in subjects or subjects[dest][0]!=s['dataset'] or subjects[dest]==subjects[img]:
                continue
            answers = qa[dest].get(norm(q),{})
            if len(answers)!=1 or norm(target) in answers:
                continue
            gold = next(iter(answers.values()))[1]
            record(i,dest,q,gold,'cross','different_image_pending')
    # Counterbalance within language; no answer or prediction used to choose the order.
    ordinal = Counter()
    original_hits = final_hits = 0
    for v in sorted(paired,key=lambda x:x['id']):
        i,img,q = v['owner'],v['image'],v['source_question']
        lang = zh(q)
        rev = bool(ordinal[lang]%2)
        ordinal[lang]+=1
        pos,neg = twins(q,v['question'],rev)
        def echoes(two):
            return any(discloses(text,a) for text in two for a in (src[i]['reference'],v['reference']))
        original_hits += echoes(twins(q,v['question'],rev,numbered=True))
        final_hits += echoes((pos,neg))
        tid = key('twins',v['id'])
        assert not roles.get((img,norm(pos))) and not roles.get((img,norm(neg)))
        record(i,img,pos,src[i]['reference'],'selector_positive','same_proposition',v['id'],tid)
        record(i,img,neg,v['reference'],'selector_negative','independent',v['id'],tid)
    assert final_hits==0, 'Selector includes a normalized answer, keep out of review set'
    rows = sorted(raw.values(),key=lambda x:x['id'])
    # Keep prior exposure, pending review and unverified labels distinct.
    groups = defaultdict(list)
    for r in rows:
        groups[r['kind']].append(r)
    def profile(items):
        return dict(n=len(items),sources=len({r['source'] for r in items}),
            inputs=len({(r['image'],norm(r['question'])) for r in items}),
            edits=len({r['owner'] for r in items}),gold=sum(r['reference'] is not None for r in items),
            annotation_differs=sum(r['annotation_differs'] for r in items),
            status=dict(Counter(r['exposure'] for r in items)),
            relation=dict(Counter(r['relation'] for r in items)),
            parent_status=dict(Counter(r['parent_exposure'] for r in items if r['parent'])),
            global_train_text=sum(r['same_text_as_train'] for r in items))
    near = [r for r in rows if r['kind']=='near' and r['exposure'] in ('review','unused')
            and r['annotation_differs'] and r['relation']=='independent']
    summary = dict(registration=REG,scope=dict(owners=len(src),source_images=len({s['image_sha256'] for s in src.values()}),
                   external_images=len(alien),with_qa=len(qa),prior_n3_conflicts=sum(r['cross_label']=='cross_conflict' for r in n3)),
                   selector_audit=dict(numbered_hits=original_hits,final_hits=final_hits),
                   overall=profile(rows),families={k:profile(v) for k,v in groups.items()},counts=dict(counts),
                   priority_near=profile(near),order=dict(first=sum('only the first question.' in r['question'] or '只回答第一个问题' in r['question']
                        for r in groups['selector_positive']),pairs=len(paired)),scored=0)
    assert len(groups['selector_negative'])==len(groups['selector_positive'])==len(paired)
    assert all(not r['eligible_for_scoring'] for r in rows)
    assert all(r['source']==r['image'] or r['kind']=='cross' for r in rows)
    return rows, summary


def write(root,folder,subdir='review_clean'):
    rows,summary=prepare(root,folder)
    dest = root/subdir
    dest.mkdir(mode=0o700,exist_ok=True)
    # Private binding table. No raw text or identifiers are included in the public counts.
    with (dest/'candidates.private.json').open('x') as f:
        json.dump(rows,f,ensure_ascii=False)
    with (dest/'blind.private.csv').open('x',newline='') as f:
        fields = ['id','source_group','target_group','source_question','source_answer','question',
                  'reference','valid','relation','answer_compatible','note']
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(dict({k:r[k] for k in fields[:7] if k in r},
                            source_group=key(r['source']),target_group=key(r['image'])))
    (dest/'counts.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print('REVIEW_QUEUE',len(rows),len({r['pair'] for r in rows if r['pair']}),flush=True)


def review_groups(rows):
    """R0 only sees an input once. Preserve all source bindings separately for forced routing."""
    assert all(not r['eligible_for_scoring'] for r in rows)
    by_id = {r['id']:r for r in rows}
    assert len(by_id)==len(rows)
    bins = defaultdict(list)
    policies = {}
    def add(name,r):
        token = key(r['image'],norm(r['question']))
        bins[name,token].append(r)
        assert policies.setdefault(token,name)==name
    pairs = defaultdict(list)
    for r in rows:
        if r['pair']:
            pairs[r['pair']].append(r)
        elif r['kind']=='cross' and r['exposure']=='unused':
            assert r['image']!=r['source'] and r['annotation_differs']
            add('cross_review',r)
        elif (r['kind']=='near' and r['exposure'] in ('unused','review')
              and r['annotation_differs'] and r['relation']=='independent'):
            add('near_review',r)
        elif r['kind'].startswith('change_') and r['reference'] is None and r['exposure']=='unused':
            add('no_reference',r)
    for pair,both in pairs.items():
        pos,neg = sorted(both,key=lambda r:r['kind'],reverse=True)
        assert (pos['kind'],neg['kind'])==('selector_positive','selector_negative')
        assert pos['parent']==neg['parent'] and pos['image']==neg['image']==pos['source']==neg['source']
        parent = by_id[pos['parent']]
        assert parent['relation']=='independent' and parent['exposure'] not in ('train','cal')
        assert pos['exposure']==neg['exposure']=='unused'
        assert pos['reference']==pos['source_answer'] and neg['reference']==parent['reference']
        assert norm(neg['reference'])!=norm(pos['reference'])
        assert any(twins(pos['source_question'],parent['question'],x)==[pos['question'],neg['question']]
                   for x in (True,False))
        family = 'selector_repeat' if parent['exposure']=='probe' else 'selector_review'
        for r in both:
            add(family,r)
    result,summary = [],{}
    for (family,token),items in sorted(bins.items()):
        assert len({norm(r['reference']) for r in items})==1
        head=items[0]
        result.append(dict(queue=family,input_id=token,image_group=key(head['image']),
            source_groups=sorted({key(r['source']) for r in items}),pair=head['pair'],
            bindings=sorted(r['id'] for r in items),status='pending'))
    for name in sorted({r['queue'] for r in result}):
        sub=[r for r in result if r['queue']==name]
        summary[name]=dict(inputs=len(sub),bindings=sum(len(r['bindings']) for r in sub),
            source_images=len(set().union(*(r['source_groups'] for r in sub))),
            query_images=len({r['image_group'] for r in sub}),
            pairs=len({r['pair'] for r in sub if r['pair']}))
    return result,summary


def bind_review(root,subdir='review_clean'):
    dest = root/subdir
    rows=read(dest/'candidates.private.json')
    full=read(dest/'counts.json')
    assert full['registration']==REG and len(rows)==full['overall']['n']
    assert sum(x['n'] for x in full['families'].values())==len(rows)
    assert sum(x['gold'] for x in full['families'].values())==full['overall']['gold']
    assert len({(r['image'],norm(r['question'])) for r in rows})==full['overall']['inputs']
    with (dest/'blind.private.csv').open() as f:
        ids=[row['id'] for row in csv.DictReader(f)]
    assert sorted(ids)==sorted(r['id'] for r in rows)
    pending,summary=review_groups(rows)
    # Provide a separate shuffled sheet for the priority queue. Do not reveal the group labels.
    include = {uid for r in pending for uid in r['bindings']}
    with (dest/'blind.private.csv').open() as src, (dest/'priority.private.csv').open('x',newline='') as dst:
        table = csv.DictReader(src)
        writer = csv.DictWriter(dst,fieldnames=table.fieldnames)
        writer.writeheader()
        for row in table:
            if row['id'] in include:
                writer.writerow(row)
                include.remove(row['id'])
    assert not include
    with (dest/'groups.private.json').open('x') as f:
        json.dump(pending,f)
    with (dest/'summary.json').open('x') as f:
        json.dump(dict(full,review=summary),f,indent=2,sort_keys=True)
    print(json.dumps(summary,sort_keys=True),flush=True)
