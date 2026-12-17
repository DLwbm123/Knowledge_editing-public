"""Post-seal private join. Release arm indicators and anonymous codes only."""
from collections import Counter

from .amplitude_calibration_collect import check_output
from .matched_response_inputs import REG, LOCAL, check_inputs, frozen, material, previous
from .matched_response_score import ARMS, normalize, score
from .prefix_budget150 import read, digest, save


def identifiers(old,public,source,topo):
    # 17 historical R0 choices were other edits of the same image. Recover the
    # requested owner separately, never assign the selected expert as its label.
    ids,images={},{}
    for row in old:
        if row['kind']!='T2G':
            continue
        owner,selected,image=topo[str(public[row['key']])]
        uid=row['index']
        assert ids.setdefault(uid,selected)==selected
        key=source[uid]['image_sha256']
        assert images.setdefault(key,image)==image
    all_owners={owner for owner,_,_ in topo.values()}
    assert len(all_owners)==150 and len(ids)==len(set(ids.values()))==149
    missing,=set(source)-set(ids)
    ids[missing],=all_owners-set(ids.values())
    assert len(images)==len(set(images.values()))==129
    return ids,images


def profile(root):
    stats={}
    for stage in ('policy','decode'):
        done=read(root/f'{stage}.exit.json')
        assert done['code']=={'5':0,'6':0}
        cards={}
        work=[]
        for slot in (5,6):
            end=read(root/f'{stage}.{slot}.end.json')
            assert end['reg']==REG
            work+=end['completed']
            cards[str(slot)]=dict(done=len(end['completed']),peak=end['peak'],
                 seconds=end['elapsed'],requests=end['gen'])
        assert sorted(work)==list(range(1,done['all']+1))
        stats[stage]=dict(cards=cards,seconds=done['seconds'],inputs=done['all'])
    return dict(stages=stats,elapsed=done['elapsed'],storage_before_join=done['used'])


def references(row,t,hold,prior,reference):
    tag=row['group']
    y=t['reference']
    if tag in ('format_t2g','replay'):
        item=reference[prior['key']]
        assert item['question']==prior['prompt']['question']
        return item['reference'],None,None
    if tag=='count':
        items=list(map(normalize,y.split(',')))
        assert len(items) in (2,3) and all(items) and len(items)==len(set(items))
        return str(len(items)),None,None
    if tag in ('pair','cond'):
        h=hold[row['item']]
        assert h['owner']==row['owner'] and h['question'] in row['prompt']['question']
        if tag=='pair':
            return y,h['answer'],None
        assert normalize(h['answer']) in ('yes','no')
        positive=row['test']==normalize(h['answer'])
        return (y if positive else 'N/A'),None,positive
    return y,None,None


def historical(paths,ages,j,r,admission,outcome):
    """Validate replay against locked decisions, greedy continuations and EOS."""
    first,_,last=paths
    sid=str(r['index'])
    assert admission['admit'] and admission['route']==int(sid)
    old_action=read(last/'policy'/f'{j}.json')
    assert digest(old_action)==ages[2]['receipts'][j-1]
    mult=old_action['actions'][sid]['scales']['M']
    assert abs(admission['scales']['M']-mult)<1.e-7
    old=read(first/'decode'/f'{j}.json')
    assert digest(old)==read(first/'sealed.json')['receipts'][j-1]
    latest=read(last/'decode'/f'{j}.json')
    assert digest(latest)==read(last/'sealed.json')['receipts'][j-1]
    earlier=old['experts'][sid]['arms']
    actual=outcome['arms']
    for a in 'AB':
        assert actual[a]==earlier[a]
    assert actual['M']==latest['checks'][sid].get('new',earlier['P'])
    return {a:[tag for tag,y in earlier.items() if y['raw']==actual[a]['raw']] for a in ARMS}


def collect(root):
    body,lock=check_inputs(root)
    actions,outputs=[read(root/name) for name in ('decisions.json','sealed.json')]
    for proof in (actions,outputs):
        assert proof['lock']==lock and proof['reg']==REG
        assert len(proof['receipts'])==len(body['rows'])
    paths,_,training=frozen(root)
    assert digest(training)==body['training']
    old,admitted,public,ages=previous(paths)
    assert body['prior']==list(map(digest,ages))
    first=paths[0]
    source,hold,cross=material(root,first)
    archive=read(first/'joined.private.json')
    assert archive['lock']==digest(read(first/'sealed.json'))
    references_old=archive['scoring']
    ids,images=identifiers(old,public,source,read(root/'topology.json'))
    inverse={v:k for k,v in ids.items()}
    targets={k:normalize(r['reference']) for k,r in source.items()}
    topo=read(root/'topology.json')
    records=[]
    stats=profile(root)
    clusters={}
    for j,r in enumerate(body['rows'],1):
        a=read(root/'policy'/f'{j}.json')
        b=read(root/'decode'/f'{j}.json')
        assert digest(b)==outputs['receipts'][j-1]
        assert digest(a)==actions['receipts'][j-1]==b['action']
        assert b['binding']==a['binding']==digest([lock,r]) and b['admit']==a['admit']
        assert set(b['arms'])==set(ARMS)
        group,idx,p=r['group'],r['owner'],r['prompt']
        prior=None
        if 'prior' in r:
            prior=old[r['prior']-1]
            assert prior['kind']=='T2G' and r['original_open']==(r['prior'] in admitted)
            assert r['query']==public[prior['key']]
            requested,selected,image=topo[str(r['query'])]
            assert selected==ids[idx] and image==images[p['image_sha256']]
            idx=inverse[requested]
        t=source[idx]
        if group!='n5b':
            assert p['image_sha256']==t['image_sha256']
        if group in ('n5a','n5b','hold_ind'):
            original=(hold if group=='hold_ind' else cross)[r['item']]
            assert original['image_sha256']==p['image_sha256'] and original['question']==p['question']
        ref,other,positive=references(r,t,hold,prior,references_old)
        route=a['route']
        key=(p['image_sha256'],normalize(p['question']))
        item=dict(group=group,image=images[t['image_sha256']],edit=ids[idx],selected=ids.get(route),
                  input=clusters.setdefault(key,len(clusters)+1),reason=a['reason'],admit=a['admit'])
        if 'prior' in r:
            item.update(query=r['query'],original_open=r['original_open'])
        if group not in LOCAL:
            item['requires_change']=not score(group,t['reference'],ref,other)['ok']
        if group in ('hold_ind','n5a') and a['admit']:
            # Descriptive audit, after observing admissions but before joining outputs.
            # Keep answers private. The same input can be listed under several edits.
            # g0_prepare.frame stores the edit target in the N5a answer field.
            # Use the original independent question for this diagnostic.
            local=original
            if group=='n5a':
                local,=[x for x in hold if x['id']==original['parent']]
                assert local['owner']==original['owner'] and local['question'].strip() in p['question']
            gold=normalize(local['answer'])
            assert gold
            item['local_audit']=dict(negatives=a['choice']['count'],
                below_limit=a['geometry']['limit']-a['geometry']['score'],
                selected_matches_reference=targets[route]==gold,
                source_matches_reference=targets[idx]==gold,
                matches_reference={k:normalize(v['raw'])==gold for k,v in b['arms'].items()},
                base_matches_reference=normalize(b['base']['raw'])==gold)
        if group=='cond':
            item.update(pair=r['item']+1,positive=positive)
        if group=='replay':
            item['reuse']=historical(paths,ages,r['prior'],prior,a,b)
        if a['admit']:
            item.update(scales=a['scales'],z=a['z'],margin=a['choice']['margin'],
                        projected=a['geometry']['scale'])
        if 'geometry' in a:
            g=a['geometry']
            item['within_image']=g['distance']<g['radius']
            item['projection_above_one']=g['proposed']>1.
        arms=b['arms']
        codes={}
        for k in ARMS:
            v=arms[k]
            check_output(v)
            text=normalize(v['raw'])
            codes[k]=dict(cap=v['cap'],eos=v['eos'],source_hit=text==targets[idx],
                          copied=route is not None and text==targets[route],
                          same_a=v['ids']==arms['A']['ids'],same_m=v['ids']==arms['M']['ids'],
                          raw_m=v['raw']==arms['M']['raw'],norm_m=text==normalize(arms['M']['raw']))
            if group in LOCAL:
                base=b['base']
                check_output(base)
                codes[k].update(same_base=v['ids']==base['ids'],same_base_text=v['raw']==base['raw'],
                                kl=b['kl'][k])
                item['base_cap']=base['cap']
            else:
                codes[k].update(score(group,v['raw'],ref,other))
        # Store only exceptions to identical A outcomes. The reader expands them.
        item['arms']={k:v for k,v in codes.items() if k=='A' or v!=codes['A']}
        records.append(item)
    assert Counter(t['group'] for t in records)==Counter(r['group'] for r in body['rows'])
    assert len(clusters)==body['stats']['overall_unique']
    if not (root/'sanity.json').exists():
        from .matched_response_verify import verify
        verify(root)
    save(root/'indicators.json',dict(registration=REG,stats=stats,inputs=body['stats'],
         verification=read(root/'sanity.json'),records=records))
    print('EXPORTED',len(records),len(clusters))
