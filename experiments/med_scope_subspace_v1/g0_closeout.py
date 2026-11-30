"""Finite local G0 completion, scoring, reporting and public delivery."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def remote(config, body, path_data=None):
    preamble = 'from pathlib import Path\nimport json,os\n'
    preamble += 'root=Path('+repr(config['remote'])+')\n'
    preamble += 'os.chdir(root)\n'
    if path_data:
        preamble += 'payload='+repr(path_data)+'\n'
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','pro5000','python3','-'],
                          input=preamble+body,text=True,check=True,capture_output=True,timeout=600).stdout


def batched_core(config, root, pending, epoch, workers):
    root = root.resolve()
    root.mkdir()
    order = sorted(pending)
    random.Random(20261129).shuffle(order)
    write(root/'SUPPLEMENT_INPUT.private.json',dict(status='SUPPLEMENT_IDENTITIES_FROZEN',payloads=pending,
          categories=dict(history_unverified=order,conflict_unknown=[],known_unknown=[])))
    env = dict(os.environ,FIXED_SCORE_ROOT=str(root),FIXED_WORKTREE=config['historical'],
               FIXED_JUDGE_SOURCE=config['judge_source'],FIXED_CLI='/opt/homebrew/bin/codex',
               FIXED_ITEM_COUNT=str(len(pending)),FIXED_SCORING_EPOCH=epoch,
               EXPERIMENT_DEADLINE=str(config['deadline']))
    code = (Path(config['worktree'])/'experiments/med_mdu150_t2g_supplement_v1/score.py').read_text()
    code = code.replace('ThreadPoolExecutor(max_workers=4)',f'ThreadPoolExecutor(max_workers={workers})')
    with (root/'log').open('x') as log:
        subprocess.run(['python3','-'],input=code,text=True,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,
                       timeout=max(1,config['deadline']-time.time()),check=True)
    result = read(root/'DECISIONS.json')
    if not read(root/'COMPLETE.json')['new_attempt_items']:
        raise RuntimeError('No CORE requests passed the isolated preflight')
    return {k:r['core_correct'] for k,r in result['decisions'].items()}


def behavior(config, root, todo):
    root.mkdir()
    write(root/'view_input.private.json',list(todo.values()))
    code = '''from experiments.med_scope_subspace_v1 import review_expansion as r
from pathlib import Path
import json
cfg=json.loads(Path('job.json').read_text())
r.LABELS={"view":("A","P","O")}
r.PROMPT=cfg["prompt"]
r.main(Path.cwd(),Path(cfg["source"]),cfg["deadline"])
'''
    write(root/'job.json',dict(prompt=config['behavior_prompt'],source=config['judge_source'],deadline=config['deadline']))
    with (root/'log').open('x') as log:
        subprocess.run(['python3','-'],input=code,text=True,cwd=root,env=dict(os.environ,PYTHONPATH=config['worktree']),
                       stdout=log,stderr=subprocess.STDOUT,timeout=max(1,config['deadline']-time.time()),check=False)
    path = root/'llm_review/results.private.json'
    return {k:v=='A' for k,v in read(path)['view']['decisions'].items()} if path.is_file() else {}


def deliver(config, result):
    tree = Path(config['worktree'])
    folder = Path('reports/med_scope_subspace_v1_20261128')
    summary = Path('reports/med_mdu150_t2g_supplement_v1_20261106/PROJECT_SUMMARY_ZH.md')
    raw = folder/'G0_RESULTS.json'
    report = folder/'G0_REPORT_ZH.md'
    write(tree/raw,result)
    lines = ['# G0 试点门控结果','',
             f"探索性判定 **{result['branch']}**。锁定用于全库确证的门控为 {result['selected'] or '无'}。",
             f"N3 金标冲突组是否满足 P4 的信息量要求：{'是' if result['n3_informative'] else '否'}。",
             '', '| 门控 | 原问 CORE | 情态 CORE | 情境 CORE | 视觉目标一致 | N5b 开门 | 官方间接 CORE |',
             '|---|---:|---:|---:|---:|---:|---:|']
    table = [('native','core'),('modal_record_holdout','core'),('context_record_holdout','core'),
             ('hold_vis','exact'),('n5b','active'),('official_ind','core')]
    for arm, groups in result['primary'].items():
        fields=[]
        for role,key in table:
            group = groups[role]
            item = group[key]
            fields.append(f"{item['count']}/{group['events']}" +
                          (f"（{group['events']-item['support']} 未知）" if item['support']!=group['events'] else ''))
        lines.append('| '+' | '.join([arm,*fields])+' |')
    lines += ['', '| 门控 | 原问 | 情态 | 情境 | 视觉 | N3 | 同图独立 | N5b | 错路由 |',
              '|---|---|---|---|---|---|---|---|---|']
    for arm, checks in result['checks'].items():
        fields = ['通过' if v is True else '失败' if v is False else '无信息量' for v in checks.values()]
        lines.append('| '+' | '.join([arm,*fields])+' |')
    lines += ['', '冻结写出按每事件门控选用同合同的 P4 或 Base。配对差、分数分布、AUC、图像聚类区间、'
              '回避、KL、主角度和阈值敏感性均见聚合 JSON。无金标的 N3 单列。',
              f"新增框架负例有效 {result['execution']['frames_admitted']}/{result['execution']['frames']}。"
              f"CORE 已知 {result['scoring']['core_valid']}/{result['scoring']['core_total']}，"
              f"回避分类已知 {result['scoring']['behavior_valid']}/{result['scoring']['behavior_total']}。"
              '使用冻结方法盲评分合同，服务方未提供不可变评分模型快照。','',
              '[聚合结果与配对区间](G0_RESULTS.json) · [预登记](G0_PREREG_ZH.md)','']
    (tree/report).write_text('\n'.join(lines))
    text = (tree/summary).read_text()
    marker = '## 6. GitHub 和复现入口'
    assert '### 5.18' not in text and text.count(marker)==1
    addon = f"### 5.18 G0 门控诊断\n\n探索性判定为 **{result['branch']}**。"
    addon += f"选定确证门控为 {result['selected'] or '无'}。"
    addon += '逐项准入、留出事件配对统计及误路由结果见报告。[G0 报告](../med_scope_subspace_v1_20261128/G0_REPORT_ZH.md)\n\n'
    (tree/summary).write_text(text.replace(marker,addon+marker))
    env = dict(os.environ,GIT_TERMINAL_PROMPT='0')
    for name in ('NO_PROXY','no_proxy'):
        env.pop(name,None)
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=tree,env=env,text=True).strip()
    git('add','--',str(raw),str(report),str(summary))
    git('diff','--cached','--check')
    git('commit','-m','Report G0 frozen pilot gating results')
    git('-c','http.proxy=http://127.0.0.1:7897','-c','http.version=HTTP/1.1',
        'push','origin','HEAD:refs/heads/experiment/med150-20261027')
    commit = git('rev-parse','HEAD')
    url = f'https://raw.githubusercontent.com/DLwbm123/Knowledge_editing-public/{commit}/{raw}'
    published = subprocess.check_output(['curl','--proxy','http://127.0.0.1:7897','--retry','3',
                                          '--retry-all-errors','--max-time','20','-fsS',url],env=env)
    assert json.loads(published)['branch']==result['branch']
    write('published.json',dict(commit=commit,branch=result['branch'],selected=result['selected']))


def main():
    config = read('job.json')
    while time.time()<config['deadline']-1800:
        try:
            state = json.loads(remote(config,"""
exit_file=root/'work.exit.json'
log=root/'log'
print(json.dumps(dict(done=json.loads(exit_file.read_text()) if exit_file.exists() else {},
                      failed=log.exists() and 'Traceback' in log.read_text())))
"""))
        except (OSError,subprocess.SubprocessError):
            state = dict(done={},failed=False)
        done = state['done']
        if done:
            if done['codes']!=[0]:
                raise RuntimeError('GPU worker did not exit cleanly')
            break
        if state['failed']:
            raise RuntimeError('GPU controller reported a failure')
        time.sleep(60)
    else:
        raise TimeoutError('No G0 completion receipt within the closeout budget')
    outputs = json.loads(remote(config,"print((root/'outputs.private.json').read_text())"))
    records = {}
    for r in outputs:
        key = r['score_id']
        if key and r['role']!='hold_ind':
            records[key] = dict(opaque_query_id=key,question=r['question'],gold_answer=r['gold'],
                                raw_base_answer=r['answer'])
    core = {key:v['core_correct'] for file in config['core_ledgers']
            for key,v in read(file)['decisions'].items() if key in records}
    for retry, workers in enumerate((4,2,1)):
        pending = {k:v for k,v in records.items() if k not in core}
        if not pending:
            break
        core.update(batched_core(config,Path(f'c{retry}'),pending,f'G0_FROZEN_CORE_{retry}',workers))
    positives = {r['score_id'] for r in outputs if r['role'] not in ('n3_eval','hold_ind','hold_vis')}
    wrong = {k:v for k,v in records.items() if k in positives and core.get(k) is False}
    labels = {key:value=='A' for file in config['behavior_ledgers']
              for key,value in read(file)['view']['decisions'].items() if key in wrong}
    for retry in range(2):
        pending = {k:v for k,v in wrong.items() if k not in labels}
        if pending:
            labels.update(behavior(config,Path(f'b{retry}'),pending))
    payload = {'core.private.json':core,'behavior.private.json':labels}
    data = remote(config,'''
for file,value in payload.items():
    with (root/file).open('x') as out:
        json.dump(value,out)
os.environ.update(json.loads((root/'context.json').read_text()))
os.environ['CUDA_VISIBLE_DEVICES']=''
os.execvp('python3',['python3','-c','import runpy,sys;sys.argv=["w","core.private.json","behavior.private.json","result.json"];runpy.run_module("experiments.med_scope_subspace_v1.g0_report",run_name="__main__");print(open("result.json").read())'])
''',payload)
    result = json.loads(data)
    result['scoring'] = dict(core_total=len(records),core_valid=len(core),behavior_total=len(wrong),behavior_valid=len(labels))
    if any(result['primary'][arm][role]['core']['support']!=n for arm in result['primary']
           for role,n in (('native',30),('modal_record_holdout',30),('context_record_holdout',30))):
        result.update(branch='INCOMPLETE_CORE',selected=None)
    write('result.json',result)
    deliver(config,result)


if __name__=='__main__':
    main()
