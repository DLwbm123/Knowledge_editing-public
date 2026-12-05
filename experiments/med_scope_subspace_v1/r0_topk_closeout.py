"""Publish top-k analytic reranking results and append the frozen comparison."""
import json
import os
from pathlib import Path
import subprocess

from .g0_closeout import read, write
from .v0_closeout import post, remote_result


FOLDER='reports/med_scope_subspace_v1_20261128'
PREFIX='INVARIANT_R0_TOPK_'
SUMMARY='reports/med_mdu150_t2g_supplement_v1_20261106/PROJECT_SUMMARY_ZH.md'
NEG=('hold_vis','n5b','n3_eval/cross_conflict')


def tables(result):
    focus=['| 原错选模糊事件 | 所属专家原始名次 | 通过原半径 | Top-3 可用 | Top-5 可用 |',
           '| --- | ---: | --- | --- | --- |']
    def yn(x):
        return '是' if x else '否'
    for i,r in enumerate(result['focus'],1):
        focus.append(f"| {i} | {r['rank']} | {yn(r['owner_in_radius'])} | "
                     f"{yn(r['eligible']['3'])} | {yn(r['eligible']['5'])} |")
    gate=['| 策略 | 病例阈值 | 模糊候选覆盖 | T1G 候选覆盖 | 模糊正确放行 | T1G 正确放行 | 错误专家放行 | 三个主负例放行 |',
          '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    prior=result['baseline']
    gate.append(f"| 上轮 R0 Top-1 | {result['shared_threshold']:.4f} | — | — | "
                f"{prior['T1G/blur']['correct']}/19 | {prior['T1G']['correct']}/99 | "
                f"{prior['positive']['wrong']}/219 | 0/15、0/15、0/16 |")
    for k,m in result['methods'].items():
        for arm,key in (('shared','共用'),('calibrated','各自校准')):
            x=m['metrics'][arm]
            tv=result['shared_threshold'] if arm=='shared' else m['calibration']['threshold']
            limit='−∞' if tv is None else f'{tv:.4f}'
            neg='、'.join(f"{x[f]['open']}/{x[f]['n']}" for f in NEG)
            gate.append(f"| Top-{k} {key} | {limit} | {m['coverage']['T1G/blur']['eligible']}/19 | "
                         f"{m['coverage']['T1G']['eligible']}/99 | {x['T1G/blur']['correct']}/19 | "
                         f"{x['T1G']['correct']}/99 | {x['positive']['wrong']}/219 | {neg} |")
    return focus,gate


def main():
    config=read('job.json')
    result=remote_result(config,'result.json','complete.json')['value']
    receipt=remote_result(config,'complete.json')['value']
    result['execution']=receipt
    selected=result['selected']
    outcome=f'达到预设通过标准，锁定 Top-{selected}' if selected else 'Top-3、Top-5 均未通过'
    focus,table=tables(result)
    p=result['capture']
    agree=sum(v['equal'] for v in p['parity'].values())
    n=p['events']
    lines=['# R0 Top-k 候选与 C2＋VC 解析重排','',
           f'**{outcome}**。本轮保留冻结 MDU150、低通 3.0 的 C2、VC 和原 R0 半径。','',
           *focus,'',
           '可用候选同时满足原 R0 未拒绝、库内身份及自身半径约束。下表候选覆盖在 VC 筛除前测量，'
           '正确放行只统计实际放行到所属专家的事件。主负例按强模糊、N5b、N3 冲突顺序列出。','',
           *table,'',
           f"重算 Top-1 与上一轮归档相符 {agree}/{n}。共做 {p['forwards']} 次提示前向，"
           f"服务器新增数据 {receipt['allocated']/1e9:.4f} GB，总耗时 {receipt['elapsed']/60:.1f} 分钟。"
           '无模型训练、答案生成或新增评分。','',
           '分图像扰动、候选半径与 VC 筛选、配对召回区间及开门负例的冻结输出核对见结果 JSON。'
           '缺少同专家、图像和问句的负例冻结输出时标为未知。','',
           f'[预登记]({PREFIX}PREREG_ZH.md) · [结果 JSON]({PREFIX}RESULTS.json)','']
    headline='### 5.24 R0 Top-k 候选与解析重排'
    note='\n'.join([headline,'',f"预设判定 **{outcome}**。原错选的 3 条模糊题，所属专家原始名次为 "
             '、'.join(str(r['rank']) for r in result['focus'])+'。','',*table,'',
             f'[详细报告](../med_scope_subspace_v1_20261128/{PREFIX}REPORT_ZH.md) · '
             f'[结果 JSON](../med_scope_subspace_v1_20261128/{PREFIX}RESULTS.json)'])
    report=f'{FOLDER}/{PREFIX}REPORT_ZH.md'
    aggregate=f'{FOLDER}/{PREFIX}RESULTS.json'
    bundle={report:'\n'.join(lines),aggregate:json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'}
    tree=Path(config['worktree'])
    for name in ('r0_topk.py','r0_topk_closeout.py'):
        rel=f'experiments/med_scope_subspace_v1/{name}'
        bundle[rel]=(tree/rel).read_text()
    commit=post(config,bundle,'Report R0 top-k analytic reranking and update project summary',report,note)
    env=dict(os.environ)
    env.pop('NO_PROXY',None)
    env.pop('no_proxy',None)
    root=f'https://raw.githubusercontent.com/DLwbm123/Knowledge_editing-public/{commit}/'
    for path in (aggregate,SUMMARY):
        observed=subprocess.check_output(['curl','--proxy','http://127.0.0.1:7897','--retry','3','--retry-all-errors',
                         '--max-time','20','-fsS',root+path],env=env).decode()
        assert (json.loads(observed)==result if path==aggregate else note in observed)
    write('published.json',dict(commit=commit,selected=selected,passed=selected is not None))
    print('RESULT_PUBLIC',commit,outcome,flush=True)


if __name__=='__main__':
    main()
