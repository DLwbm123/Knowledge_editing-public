"""Publish V0 prime locks and both independent report streams."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from .g0_closeout import batched_core, read, remote, write
from .v0_closeout import post
from .v0prime_inputs import AUDIT_ROLES


PREFIX = 'INVARIANT_V0PRIME_'
REPORTS = 'reports/med_scope_subspace_v1_20261128'


def wait_for(config,filename,complete,failure):
    while time.time() < config['deadline']-60:
        try:
            response=json.loads(remote(config, f"""
from hashlib import sha256
p=Path({filename!r})
if Path({failure!r}).is_file():
    print(json.dumps(dict(error=json.loads(Path({failure!r}).read_text()))))
elif p.is_file() and Path({complete!r}).is_file():
    raw=p.read_bytes()
    print(json.dumps(dict(digest=sha256(raw).hexdigest(),text=raw.decode()),ensure_ascii=False))
else:
    print('{{}}')
"""))
        except (subprocess.SubprocessError,OSError,ValueError):
            time.sleep(60)
            continue
        if 'error' in response:
            raise RuntimeError(response['error'])
        if 'text' in response:
            return response
        time.sleep(60)
    raise TimeoutError(filename)


def publish_stage(config, tag, document, data, message, note=None, sources=()):
    toc=f'{REPORTS}/{PREFIX}{tag}_ZH.md'
    agg=f'{REPORTS}/{PREFIX}{tag}.json'
    tree=Path(config['worktree'])
    files={toc:document,agg:json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'}
    files.update({f'experiments/med_scope_subspace_v1/{k}':(tree/f'experiments/med_scope_subspace_v1/{k}').read_text()
                  for k in sources})
    if note:
        note+=f' [{tag} 报告](../med_scope_subspace_v1_20261128/{Path(toc).name})'
    return post(config,files,message,toc,note)


def pilot_report(result):
    rows=['# V0′ 病例与证据两轴试点','',
          f"预设分支 **{result['branch']}**，锁定臂 {result['selected'] or '无'}。"
          'V0′ 复用已曝光的开发试点。原问列为训练内可靠性。',
          '',
          '| 臂 | 病例特征 | 校准唯一图像 | 顺位 | 阈值 | T1G AUC | T1G 开门 | 病例轴未过项 |',
          '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for arm,data in result['arms'].items():
        for n,c in data['axes']['case'].items():
            good=c['families']['T1G']
            limit='∞' if c['threshold'] is None else f"{c['threshold']:.4f}"
            fails='、'.join(k for k,v in c['checks'].items() if not v) or '通过'
            cal=c['calibration']
            rows.append(f"| {arm} | {n} | {cal['groups']} | {cal['rank']} | {limit} | {c['auc']['T1G']['auc']:.4f} | {good['opened']}/{good['n']} | {fails} |")
    rows+=['','病例与证据的逐轴 AUC、图像配对区间、各变换开门率、双轴与三轴联合、命题轴以及 '
             'N3 最坏专家分数的分位数均见结果 JSON。','',
             '高分校准配对只发布来源元数据核查及匿名计数。相邻切片和近重复的人工目检单列为未核验。','',
             f"[完整结果]({PREFIX}REPORT.json) · [臂 B 求解锁]({PREFIX}SOLVE.json) · [预登记]({PREFIX}PREREG_ZH.md)",'']
    return '\n'.join(rows)


def pilot(config):
    a=json.loads(wait_for(config,'arm_a.json','a.exit.json','pilot.failure.json')['text'])
    lock=wait_for(config,'solve_receipt.json','solve.exit.json','pilot.failure.json')
    name=f'{REPORTS}/{PREFIX}SOLVE.json'
    data=dict(json.loads(lock['text']),remote_receipt_sha256=lock['digest'])
    commit=post(config,{name:json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n'},
                'Lock V0 prime visual directions before replaying evaluation',name)
    release=dict(commit=commit,digest=lock['digest'])
    remote(config,"Path('release.tmp').write_text(json.dumps(payload));Path('release.tmp').replace('solve_release.json')",release)
    write('solve_published.json',release)
    print('SOLVE_PUBLIC',commit,flush=True)
    b=json.loads(wait_for(config,'arm_b.json','b.exit.json','pilot.failure.json')['text'])
    selected='A' if a['passed'] else 'B' if b['passed'] else None
    meta=case_metadata(config)
    data=dict(branch='P′' if selected else 'Q′',selected=selected,prereg=config['prereg'],lock=release,
              arms={'A':a,'B':b},source_diagnostics=meta)
    note=f"V0′ 病例与证据两轴试点判为 **{data['branch']}**。"
    commit=publish_stage(config,'REPORT',pilot_report(data),data,'Report V0 prime gate selection',note,
                          sources=('v0prime.py','v0prime_inputs.py','v0prime_closeout.py','v0_eval.py'))
    lock=dict(commit=commit,selected=selected,branch=data['branch'])
    if selected:
        lock['features']=data['arms'][selected]['selected']
        lock['limits']={key:data['arms'][selected]['axes'][key][v]['threshold']
                        for key,v in lock['features'].items()}
    remote(config,"Path('pilot_release.tmp').write_text(json.dumps(payload));Path('pilot_release.tmp').replace('pilot_release.json')",lock)
    write('pilot_published.json',lock)
    print('PILOT_PUBLIC',commit,data['branch'],flush=True)
    return lock


def case_metadata(config):
    return json.loads(remote(config,'''
from collections import Counter
q=Path(json.loads(Path('config.json').read_text())['v0'])
layout=json.loads((q/'layout.json').read_text())
rows=json.loads((q/'eval.private.json').read_text())
data=Path(layout['data'])
known={}
for name in ('train','validation','test'):
    for row in json.loads((data/'SLAKE'/f'{name}.json').read_text()):
        source=row.get('patient_id') or row.get('case_id')
        known['SLAKE',Path(row['img_name']).parent.name]=(str(source),True) if source else (str(row['img_id']),False)
for row in json.loads((data/'VQA-RAD/VQA_RAD Dataset Public.json').read_text()):
    url=row.get('image_case_url')
    known['VQA-RAD',row['image_name']]=(str(url),True) if url else (row['image_name'],False)
def identity(path):
    p=Path(path)
    if ('SLAKE',p.parent.name) in known:
        dataset='SLAKE'
        key=p.parent.name
    else:
        dataset='VQA-RAD'
        key=p.name
    value,reliable=known.get((dataset,key),(key,False))
    return (dataset,value),reliable
groups={}
for role in ('n3_cal','n3_eval'):
    unique={r['image_sha256']:identity(r['image_path']) for r in rows if r['role']==role}
    groups[role]=dict(images=len(unique),sources=len({s for s,reliable in unique.values()}),
                      documented_source_groups=len({s for s,reliable in unique.values() if reliable}))
    groups[role+'_ids']={s for s,reliable in unique.values()}
overlap=len(groups.pop('n3_cal_ids')&groups.pop('n3_eval_ids'))
pairs=json.loads(Path('pairs_review.private.json').read_text())
top={}
for key,v in pairs.items():
    c=Counter()
    for pair in v:
        a,ab=identity(pair['original'])
        b,bb=identity(pair['path'])
        c['same_source' if ab and bb and a==b else 'different_source' if ab and bb else 'patient_identity_unavailable']+=1
    top[key]=dict(c)
print(json.dumps(dict(groups=groups,source_overlap=overlap,top10=top,human_image_review='pending')))
'''))


def core_marks(config,payloads, label):
    seen={}
    for path in config['core_ledgers']:
        for k,v in read(path)['decisions'].items():
            if k in payloads:
                decision=v['core_correct']
                if k in seen and seen[k]!=decision:
                    raise ValueError('Conflicting frozen CORE judgments')
                seen[k]=decision
    recycled=len(seen)
    for attempt,workers in enumerate((4,2,1)):
        pending=sorted(set(payloads)-set(seen))
        for start in range(0,len(pending),1200):
            ids=pending[start:start+1200]
            key=f'{label}-{attempt}-{start//1200}'
            store=Path(key)
            if (store/'DECISIONS.json').is_file():
                decisions={k:v['core_correct'] for k,v in read(store/'DECISIONS.json')['decisions'].items()}
            else:
                decisions=batched_core(config,store,{k:payloads[k] for k in ids},key,workers)
            assert set(decisions)<=set(ids)
            seen.update(decisions)
    return seen,dict(requests=len(payloads),valid=len(seen),recycled=recycled,unknown=len(payloads)-len(seen))


def score_payloads(rows):
    payloads={}
    for row in rows:
        for name in ('Base','P4','MDU150'):
            arm=row['arms'].get(name)
            if arm and arm['score_id']:
                value=dict(opaque_query_id=arm['score_id'],question=row['question'],
                           gold_answer=row['reference'],raw_base_answer=arm['raw']['answer'])
                prior=payloads.setdefault(arm['score_id'],value)
                assert prior==value
    return payloads


def audit_report(config):
    data=wait_for(config,'audit_capture.json','audit.exit.json','audit.failure.json')
    capture=json.loads(data['text'])
    records=remote(config,"print((root/'audit.private.jsonl').read_text(),end='')")
    from hashlib import sha256
    assert sha256(records.encode()).hexdigest()==capture['rows']
    rows=[json.loads(line) for line in records.splitlines()]
    assert len(rows)==capture['events']
    labels=defaultdict(list)
    primary=[]
    for r in rows:
        if r['role']=='owner_n3_eval':
            family=r['cross_label']
        else:
            family=r['role'].removeprefix('owner_')
        if family in ('cross_conflict','hold_pos'):
            primary.append(r)
        for scope in ('all','pilot' if r['pilot'] else 'nonpilot'):
            labels[(scope,family)].append(r)
    marks,receipt=core_marks(config,score_payloads(primary),'audit')
    table={}
    for (scope,family),group in sorted(labels.items()):
        view={}
        for name in ('MDU150','P4','Base'):
            arms=[r['arms'].get(name,{}) for r in group]
            hit=[v['exact'] for v in arms if v.get('exact') is not None]
            core=[marks[v['score_id']] for v in arms if v.get('score_id') in marks]
            view[name]=dict(exact=dict(correct=sum(hit),n=len(hit)),core=dict(correct=sum(core),n=len(core)))
        table[f'{scope}/{family}']=dict(events=len(group),arms=view)
    result=dict(prereg=config['prereg'],capture=capture,scoring=receipt,groups=table,
                exact_policy='literal_equal_to_owner_target',review_model='gpt-6-astra')
    lines=['# MDU150 固定专家触发审计','',
           f"冻结 {capture['events']} 个事件，实际生成 {capture['generations']} 次。"
           f"CORE 判定 {receipt['valid']}/{receipt['requests']}，其中 {receipt['recycled']} 条复用。",
           '', '| 全库事件族 | 事件数 | MDU150 逐字 / CORE | P4 逐字 / CORE | Base 逐字 / CORE |',
           '| --- | ---: | --- | --- | --- |']
    for key,value in table.items():
        if not key.startswith('all/'):
            continue
        pieces=[]
        for arm in value['arms'].values():
            pieces.append(' / '.join(f"{arm[m]['correct']}／{arm[m]['n']}" if arm[m]['n'] else '—' for m in ('exact','core')))
        lines.append(f"| {key.split('/')[1]} | {value['events']} | "+' | '.join(pieces)+' |')
    lines+=['','试点和非试点、每方法实际有效分母、以及同合同 Base 来源在结果 JSON 中单列。',
            '逐字一致按原输出与原目标字符串比较。','',
            f"[完整结果]({PREFIX}AUDIT.json) · [预登记]({PREFIX}PREREG_ZH.md)",'']
    commit=publish_stage(config,'AUDIT','\n'.join(lines),result,
                         'Report matched MDU150 fixed writer trigger audit','MDU150 固定专家触发审计已完成。')
    write('audit_published.json',dict(commit=commit,coverage=receipt))
    print('AUDIT_PUBLIC',commit,flush=True)
    return marks


def main():
    config=read('job.json')
    with ThreadPoolExecutor(max_workers=2) as tasks:
        left=tasks.submit(pilot,config)
        right=tasks.submit(audit_report,config)
        try:
            lock=left.result()
        except BaseException:
            remote(config,"Path('publish.failure.json').touch()")
            raise
        if lock['selected']:
            from .v0prime_behavior import followthrough
            followthrough(config,lock,right.result())
        else:
            right.result()


if __name__=='__main__':
    main()
