"""Score FE and L2 once their pinned GPU receipts are complete."""
from collections import defaultdict
import json
import fcntl
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time

from .g0_closeout import batched_core, behavior, read, remote, write


def contract(config):
    scripts = Path(config['historical'])/'experiments/medical_proposition_v133'
    sys.path.insert(0,str(scripts))
    from med133_score_contract import PROTOCOL, digest
    return PROTOCOL,digest


def score(config, stage, records):
    decisions = {k:v['core_correct'] for source in config['core_ledgers']
                 for k,v in read(source)['decisions'].items() if k in records}
    for ix, workers in enumerate((4,2,1)):
        keys = sorted(set(records)-set(decisions))
        for j in range(0,len(keys),1400):
            payload={k:records[k] for k in keys[j:j+1400]}
            key=f'{stage}-{ix}-{j//1400}'
            decisions.update(batched_core(config,Path(key),payload,key,workers))
    return decisions


def fe(config, records):
    payloads={}
    for row in records:
        for method, value in row['arms'].items():
            raw=value['raw']['answer']
            sid=value['score_id']
            if sid and (row.get('eligible') or row['role'].startswith('owner_')):
                payload=dict(opaque_query_id=sid,question=row['question'],gold_answer=row['gold'],raw_base_answer=raw)
                if sid in payloads and payloads[sid]!=payload:
                    raise ValueError('Frozen CORE identity collision')
                payloads[sid]=payload
    marks=score(config,'fe',payloads)
    groups=defaultdict(list)
    for row in records:
        if row['role'].startswith('owner_'):
            kind=row['cross_label'] if row['role']=='owner_n3_eval' else row['role']
            groups[kind].append(row)
            continue
        for owner,role in row['memberships']:
            entry=dict(row,owner=owner)
            groups[role].append(entry)
            if role=='T2G':
                groups['T2G/'+(row['variant'] or 'unclassified')].append(entry)
    table={}
    for role,rows in groups.items():
        new=[(r, r['arms'].get('P4')) for r in rows]
        values = [(r,marks.get(v['score_id'])) for r,v in new if v is not None]
        def core(anchor):
            if anchor=='Base':
                return [(r,p,marks.get(r['arms']['Base']['score_id'])) for r,p in values]
            return [(r,p,r.get('historical_core',{}).get(anchor)) for r,p in values]
        metrics={}
        for anchor in ('Base','BE','MDU150'):
            pairs=[(r,p,b) for r,p,b in core(anchor) if p is not None and b is not None]
            per_edit=defaultdict(list)
            clusters=defaultdict(list)
            for r,p,b in pairs:
                per_edit[r['owner']].append((p,b))
                clusters[r['source_sha256']].append((r['owner'],p,b))
            if not pairs:
                continue
            def effect(items):
                return statistics.mean(statistics.mean(int(a)-int(b) for a,b in group) for group in items)
            draws=[]
            rng=random.Random(20261129)
            images=list(clusters.values())
            for _ in range(2000):
                reshaped=defaultdict(list)
                for group in rng.choices(images,k=len(images)):
                    for owner,p,b in group:
                        reshaped[owner].append((p,b))
                draws.append(effect(reshaped.values()))
            interval=statistics.quantiles(draws,n=40,method='inclusive')
            metrics[anchor]=dict(n=len(pairs),owners=len(per_edit),
                gain=sum(p and not b for _,p,b in pairs),loss=sum(b and not p for _,p,b in pairs),
                p4=statistics.mean(statistics.mean(p for p,_ in v) for v in per_edit.values()),
                anchor=statistics.mean(statistics.mean(b for _,b in v) for v in per_edit.values()),
                delta=effect(per_edit.values()),ci95=[interval[0],interval[-1]] if len(images)>1 else None)
        exact={arm:[r['arms'][arm]['exact'] for r in rows if arm in r['arms'] and r['arms'][arm]['exact'] is not None]
               for arm in ('P4','Base')}
        kl=[v['kl'] for _,v in new if v is not None and v['kl'] is not None]
        table[role]=dict(events=len(rows),p4_covered=len(values),known=sum(v is not None for _,v in values),
                         correct=sum(v is True for _,v in values),paired=metrics,
                         exact={k:dict(n=len(v),count=sum(v)) for k,v in exact.items()},
                         p4_kl=statistics.median(kl) if kl else None)
    return dict(stage='FE',groups=table,core_payloads=len(payloads),core_valid=len(marks),
                editor_parameters=7168,execution=read('receipt.json'))


def fe_text(result):
    rows=['# P4 全库评测','','历史主表沿用 R0。共同支持按编辑等权报告，缺少 P4 权重的查询计入覆盖统计。',
          '', '| 事件 | 总数 | 有 P4 | CORE 已知 | CORE 正确 |',
          '|---|---:|---:|---:|---:|']
    counts=result['groups']
    for role,s in counts.items():
        if not role.startswith('owner_') or role in ('owner_hold_vis','owner_visual_all','owner_hold_ind'):
            rows.append(f"| {role} | {s['events']} | {s['p4_covered']} | {s['known']} | {s['correct']} |")
    if 'T2G' in counts:
        rows+=['', '| T2G 共同支持 | 配对数 | P4 | 对照 | 修复 / 损失 | 差值和 95% 区间（百分点） |',
               '|---|---:|---:|---:|---:|---:|']
        for arm,v in counts['T2G']['paired'].items():
            ci = '' if v['ci95'] is None else f" [{100*v['ci95'][0]:+.2f}, {100*v['ci95'][1]:+.2f}]"
            rows.append(f"| {arm} | {v['n']} | {100*v['p4']:.2f}% | {100*v['anchor']:.2f}% | {v['gain']} / {v['loss']} | {100*v['delta']:+.2f}{ci} |")
    rows += ['',f"评分载荷有效 {result['core_valid']}/{result['core_payloads']}，每专家 7,168 个参数。"
              '视觉零输入、N3、KL、全部配对得失和图像组区间见聚合结果。','']
    return rows


def l2(config, data, owners):
    protocol,digest=contract(config)
    payloads, cohorts={},{}
    for model, collection in data.items():
        cohort=[]
        for row in collection:
            support = row['measurements']
            fits = [r['projection'] for r in support if r['role']=='fit']
            assert len(fits)==4 and statistics.median(fits)>0
            for v in support:
                score_id=None
                answer=v.get('answer')
                if answer and answer['eos'] and answer['answer'].strip() and not answer['at_cap']:
                    score_id=digest([protocol,v['question'],v['reference'],answer['answer']])
                    payloads[score_id]=dict(opaque_query_id=score_id,question=v['question'],
                                           gold_answer=v['reference'],raw_base_answer=answer['answer'])
                cohort.append(dict(v,owner=row['owner'],ratio=v['projection']/statistics.median(fits),
                                   score_id=score_id))
        cohorts[model]=cohort
    marks=score(config,'l2',payloads)
    wrong={k:payloads[k] for k,v in marks.items() if not v}
    labels={}
    for trial in range(2):
        keys=sorted(set(wrong)-set(labels))
        for j in range(0,len(keys),120):
            small={k:wrong[k] for k in keys[j:j+120]}
            labels.update(behavior(config,Path(f'b{trial}-{j//120}'),small))
    aggregate={}
    mechanism={}
    for model,cohort in cohorts.items():
        groups=defaultdict(list)
        mechanism[model]=[]
        for r in cohort:
            core=marks.get(r['score_id'])
            avoid=False if core else labels.get(r['score_id'])
            split=owners[str(r['owner'])]['split']
            groups[r['role']].append((r,core,avoid))
            groups[r['role']+'/'+split].append((r,core,avoid))
            if r['role'].startswith('official_') or r['role']=='independent':
                mechanism[model].append(dict(role=r['role'],ratio=r['ratio'],kl=r['kl'],core=core,
                    avoid=avoid,cluster=owners[str(r['owner'])]['image']))
        aggregate[model]={k:dict(events=len(g),core=sum(c is True for _,c,_ in g),
                          scored=sum(c is not None for _,c,_ in g),avoidance=sum(a is True for _,_,a in g),
                          avoidance_support=sum(a is not None for _,_,a in g),
                          **{f:statistics.median(r[f] for r,_,_ in g) for f in ('ratio','projection','kl','nll')})
                          for k,g in groups.items()}
    result=json.loads(remote(config,'''
import subprocess
context=json.loads((root/'context.json').read_text())
os.environ.update(context)
os.environ['CUDA_VISIBLE_DEVICES']=''
code=payload.pop('code')
panel=payload.pop('mechanism')
subprocess.run(['python3','-'],input=code+'\\ninputs='+repr(panel)+'\\nsummarize(inputs)\\n',
               text=True,check=True)
''',dict(mechanism=mechanism,code=config['regression_code'])))
    return dict(stage='L2',editors=116,core_payloads=len(payloads),core_valid=len(marks),
                avoidance_payloads=len(wrong),avoidance_valid=len(labels),groups=aggregate,
                mechanism=result,execution=read('receipt.json'))


def l2_text(result):
    rows=['# Lingshu L2 跨骨干机制复现','',
          '三个骨干各在同一 116 条 Lingshu L1 合格原问上训练普通 CE 专家。',
          '读入比以各骨干自身四条 FIT 为分母，读取最后提示位置。KL 使用参考答案前缀。',
          '', '| 骨干 | 事件 | CORE 正确 / 已评分 | 读入比中位数 | KL 中位数 |',
          '|---|---|---:|---:|---:|']
    for index,(model,groups) in enumerate(result['groups'].items()):
        labels=('Lingshu','Qwen2.5-VL','LLaVA-Med')
        for role,s in groups.items():
            if '/' not in role:
                rows.append(f"| {labels[index]} | {role} | {s['core']}/{s['scored']} | {s['ratio']:.4f} | {s['kl']:.4g} |")
    return rows+['','模型分层、回避和图像聚类回归见结果 JSON。读入与问法系数的关联属于机制证据。','']


def regression_code(tree):
    base=(tree/'experiments/med_mdu_family_diagnostic_v1/readout_associations.py').read_text()
    return base.split('\ndef describe(',1)[0]+'''
from scipy.stats import spearmanr

def summarize(inputs):
    result={}
    for model,rows in inputs.items():
        models={}
        for outcome in ('core','avoid'):
            data=[r for r in rows if r['role'].startswith('official_') and r['ratio']>0 and r[outcome] is not None]
            cats=sorted({r['role'] for r in data})
            reference='official_paraphrase'
            if reference not in cats:
                models[outcome]=dict(events=len(data),status='missing_reference_family')
                continue
            cats.remove(reference)
            indicator=[[r['role']==c for c in cats] for r in data]
            basic=np.asarray([[1,*v] for v in indicator],dtype=float)
            extended=np.asarray([[1,math.log(r['ratio']),*v] for r,v in zip(data,indicator)],dtype=float)
            response=np.asarray([r[outcome] for r in data],dtype=float)
            groups=np.asarray([r['cluster'] for r in data])
            try:
                coefficients=[logistic(design,response)[0].tolist() for design in (basic,extended)]
                boots=bootstrap([basic,extended],[response,response],groups)
                models[outcome]=dict(events=len(data),images=len(set(groups)),reference=reference,families=cats,
                    baseline=coefficients[0],conditioned=coefficients[1],
                    ci95=[interval(draw) if len(draw)>=100 else None for draw in boots],
                    valid_replicates=[len(draw) for draw in boots])
            except (ValueError, np.linalg.LinAlgError):
                models[outcome]=dict(events=len(data),status='fit_unavailable')
        independent=[r for r in rows if r['role']=='independent']
        images=defaultdict(list)
        for r in independent:
            images[r['cluster']].append(r)
        def rho(items):
            if len(items)<3: return None
            result=float(spearmanr([r['ratio'] for r in items],[r['kl'] for r in items]).statistic)
            return result if math.isfinite(result) else None
        groups=list(images.values())
        rng=np.random.default_rng(SEED)
        sample=[]
        for _ in range(REPLICATES):
            rows=[v for i in rng.integers(0,len(groups),len(groups)) for v in groups[i]] if groups else []
            v=rho(rows)
            if v is not None: sample.append(v)
        models['independent_kl']=dict(events=len(independent),images=len(groups),rho=rho(independent),
            ci95=interval(sample) if len(sample)>=100 else None)
        result[model]=models
    print(json.dumps(result,allow_nan=False))
'''


def deliver(config,result,lines):
    tree=Path(config['worktree'])
    folder=Path('reports/med_scope_subspace_v1_20261128')
    stage=result['stage']
    stem='P4_FULLBANK' if stage=='FE' else 'LINGSHU_L2'
    raw,report=folder/f'{stem}_RESULTS.json',folder/f'{stem}_ZH.md'
    summary=Path('reports/med_mdu150_t2g_supplement_v1_20261106/PROJECT_SUMMARY_ZH.md')
    env=dict(os.environ,GIT_TERMINAL_PROMPT='0')
    env.pop('NO_PROXY',None)
    env.pop('no_proxy',None)
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=tree,env=env,text=True).strip()
    with Path(config['git_lock']).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        previous = read(tree/raw) if (tree/raw).exists() else None
        if previous is not None and (previous.get('scoring_status')!='PROVISIONAL'
                or previous['core_valid']>=result['core_valid']):
            raise ValueError('A new report must improve on the provisional coverage')
        write(tree/raw,result)
        (tree/report).write_text('\n'.join([*lines,f'[聚合结果]({raw.name})','']))
        text=(tree/summary).read_text()
        header='### 5.19 P4 全库评测' if stage=='FE' else '### 5.20 Lingshu L2'
        marker='### 5.20 Lingshu L2' if stage=='FE' and '### 5.20 Lingshu L2' in text else '## 6. GitHub 和复现入口'
        if stage=='L2' and '### 5.21 不变判别范围子空间 V0' in text:
            marker='### 5.21 不变判别范围子空间 V0'
        note=(f'{header}\n\nGPU 执行完成，CORE 判定覆盖 {result["core_valid"]}/{result["core_payloads"]}。'
              f'[阶段报告](../med_scope_subspace_v1_20261128/{report.name})\n\n')
        if previous is not None:
            before, after = text.split(header+'\n',1)
            match = re.search(r'^#{2,3} ',after,re.MULTILINE)
            if match is None:
                raise ValueError('Missing section after the provisional report')
            text=before+note+after[match.start():]
        else:
            assert header not in text and text.count(marker)==1
            text=text.replace(marker,note+marker)
        (tree/summary).write_text(text)
        sources = ('experiments/med_scope_subspace_v1/followup_closeout.py',) if stage=='L2' else ()
        git('add','--',str(raw),str(report),str(summary),*sources)
        git('diff','--cached','--check')
        git('commit','-m',f'Report {stage} follow-up and verified scoring coverage')
        git('-c','http.proxy=http://127.0.0.1:7897','-c','http.version=HTTP/1.1','push','origin',
            'HEAD:refs/heads/experiment/med150-20261027')
        commit=git('rev-parse','HEAD')
        url=f'https://raw.githubusercontent.com/DLwbm123/Knowledge_editing-public/{commit}/{raw}'
        received=subprocess.check_output(['curl','--proxy','http://127.0.0.1:7897','--retry','3',
                                           '--retry-all-errors','--max-time','20','-fsS',url],env=env)
        assert json.loads(received)['stage']==stage
        write('published.json',dict(commit=commit,stage=stage,core_valid=result['core_valid']))


def main():
    config=read('job.json')
    mode=config['stage']
    while time.time()<config['deadline']-1800:
        try:
            info=json.loads(remote(config,'''
done=root/'complete.json'
log=root/payload['log']
exit=root/'work.exit.json'
started=root/'started.json'
print(json.dumps(dict(complete=json.loads(done.read_text()) if done.is_file() else None,
                      failure=log.is_file() and 'Traceback' in log.read_text(),
                      exit=json.loads(exit.read_text()) if exit.is_file() else None,
                      started=json.loads(started.read_text())['started'] if started.is_file() else None)))
''',dict(log=config.get('remote_log','log'))))
        except (OSError,subprocess.SubprocessError):
            time.sleep(60)
            continue
        if info['complete'] and (mode=='l2' or info['exit'] and info['exit']['codes']==[0]):
            write('receipt.json',info['complete'])
            config['deadline']=min(config['deadline'],info['started']+86400)
            break
        if info['failure']:
            raise RuntimeError('Follow-up GPU pipeline reported a failure')
        time.sleep(60)
    else:
        raise TimeoutError('Follow-up result not ready before the closeout budget')
    if mode=='fe':
        outputs=remote(config,"print((root/'outputs.private.jsonl').read_text(),end='')")
        rows=[json.loads(line) for line in outputs.removesuffix('\n').split('\n')]
        if len(rows)!=info['complete']['generated_events']:
            raise ValueError('Frozen output count differs from the completion receipt')
        result=fe(config,rows)
        lines=fe_text(result)
    else:
        data=json.loads(remote(config,'''
print(json.dumps(dict(runs={d:[json.loads(line) for line in (root/d/'metrics0.jsonl').open()]
                          for d in ('m0','m1','m2')},
                 owners={item['owner']:dict(split=item['split'],image=item['source']['source_rows'][0]['image_sha256'])
                         for item in json.loads((root/'panel.json').read_text())})))
'''))
        assert all(len(r)==116 for r in data['runs'].values()) and len(data['owners'])==116
        config['regression_code']=regression_code(Path(config['worktree']))
        result=l2(config,data['runs'],data['owners'])
        lines=l2_text(result)
    write('result.json',result)
    deliver(config,result,lines)


if __name__=='__main__':
    main()
