"""Publish the frozen C2/R0 decomposition and insert the comparison in the main summary."""
import json
import os
from pathlib import Path
import subprocess

from .g0_closeout import read, write
from .v0_closeout import post, remote_result


FOLDER='reports/med_scope_subspace_v1_20261128'
PREFIX='INVARIANT_R0_C2_'
SUMMARY='reports/med_mdu150_t2g_supplement_v1_20261106/PROJECT_SUMMARY_ZH.md'


def result_tables(result):
    d=result['decomposition']
    lines=['| 阈值来源 | 参与竞争的库 | T1G 所属专家过两轴 | T1G 正确放行 | 模糊正确放行 | 219 正例的竞争事件 |',
           '| --- | --- | ---: | ---: | ---: | ---: |']
    for limit,scopes in d['factorial'].items():
        for size,data in scopes.items():
            tg=data['T1G']
            blur=data['T1G/blur']
            lines.append(f"| {limit} | {size} | {tg['own_open']}/{tg['n']} | {tg['correct_open']}/{tg['n']} | "
                         f"{blur['correct_open']}/{blur['n']} | {data['positive']['competing']}/219 |")
    lines.extend(['', '| 策略 | 模糊放行 | 模糊正确放行 | T1G 正确放行 | 错误专家放行 | 强模糊门开 | N5b 门开 | N3 冲突门开 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for k,label in (('R0','R0 单独'),('shared','R0＋共用阈值'),('assigned','R0＋按所选专家校准')):
        m=result['evaluation'][k]
        b=m['T1G/blur'];t=m['T1G']
        neg=' | '.join(f"{m[f]['open']}/{m[f]['n']}" for f in ('hold_vis','n5b','n3_eval/cross_conflict'))
        lines.append(f"| {label} | {b['open']}/{b['n']} | {b['correct']}/{b['n']} | {t['correct']}/{t['n']} | "
                     f"{m['positive']['wrong']}/219 | {neg} |")
    return lines


def main():
    cfg=read('job.json')
    outcome=remote_result(cfg,'result.json','complete.json')['value']
    receipt=remote_result(cfg,'complete.json')['value']
    outcome['execution']=receipt
    triage=outcome['decomposition']['loss']['T1G']
    thresholds=outcome['decomposition']['thresholds']
    parity=outcome['capture']['r0']['parity']
    fp=outcome['capture']['r0']
    vc=outcome['capture']['vc']
    arms=outcome['evaluation']
    main=arms['assigned']
    mark='通过' if outcome['passed'] else '未通过'
    label={'blur':'模糊正确放行','T1G':'T1G 正确放行','wrong':'错误专家放行','negative':'三个主负例零放行'}
    failed='、'.join(label[k] for k,s in outcome['criteria'].items() if not s) or '无'
    cap=outcome['calibration']
    lines=['# C2 扩库误路由分解与 R0 两阶段门控','',
           f'预设开发判据 **{mark}**。未通过项为 {failed}。C2 病例方向、MDU150 写入器、R0 权重保持冻结。','',
           f"阈值随病例候选库从 30 扩至 142，由 {thresholds['30']:.4f} 升至 {thresholds['142']:.4f}。"
           f"T1G 的配对损失中，只受阈值影响 {triage['threshold_only']}，只受新增专家竞争影响 "
           f"{triage['competition_only']}，两因素重叠 {triage['both']}。"
           '这里的正确放行要求所属专家过两轴且没有更高分、过病例阈值的竞争者。','',
           *result_tables(outcome),'',
           f"按 R0 所选专家校准的病例阈值为 {outcome['thresholds']['assigned']:.4f}。"
           f"校准每图聚合，支持 {cap['available_images']}/{cap['groups']} 张图，取第 {cap['rank']} 顺位。"
           'VC 阈值沿用 V0″。新入库方向只使用各自冻结的训练图。','',
           '负例门开计入零放行判据。开门时仅在同图、同问、同专家有冻结 MDU150 输出的情况下复核逐字命中。'
           '输出未知仍保留。其他负例、分变换、匹配数、图像聚类配对区间和逐项通过情况见聚合 JSON。','',
           f"历史路由复用 {fp['history']}/{fp['events']} 条，新增或用于核对的路由前向 {fp['forwards']} 次。"
           f"复算原问一致 {parity['native']['match']}/{parity['native']['n']}，"
           f"T1G 一致 {parity['T1G']['match']}/{parity['T1G']['n']}。"
           f"为扩库 VC 补采 {vc['forwards']} 次训练图前向。"
           f"执行用时 {receipt['elapsed']/60:.1f} 分钟，服务器新增占用 {receipt['allocated']/1e9:.4f} GB。"
           '本轮没有新生成、训练或重评。','',
           f"[预登记]({PREFIX}PREREG_ZH.md) · [聚合结果]({PREFIX}RESULTS.json)",'']
    he='### 5.23 C2 扩库误路由分解与 R0 两阶段门控'
    note='\n'.join([he,'',f"主臂预设开发判据 **{mark}**。30 到 142 库的 T1G 正确放行损失分解为"
           f"阈值独有 {triage['threshold_only']} 条、竞争独有 {triage['competition_only']} 条、"
           f"两者重叠 {triage['both']} 条。",'',*result_tables(outcome),'',
           f"[详细报告](../med_scope_subspace_v1_20261128/{PREFIX}REPORT_ZH.md) · "
           f"[聚合结果](../med_scope_subspace_v1_20261128/{PREFIX}RESULTS.json)"])
    report=f'{FOLDER}/{PREFIX}REPORT_ZH.md'
    result=f'{FOLDER}/{PREFIX}RESULTS.json'
    files={report:'\n'.join(lines),result:json.dumps(outcome,ensure_ascii=False,indent=2,allow_nan=False)+'\n'}
    tree=Path(cfg['worktree'])
    for n in ('r0_c2.py','r0_c2_closeout.py','v0dprime_data.py'):
        path=f'experiments/med_scope_subspace_v1/{n}'
        files[path]=(tree/path).read_text()
    commit=post(cfg,files,'Report R0 analytic gate and frozen bank decomposition',report,note)
    env=dict(os.environ)
    env.pop('NO_PROXY',None)
    env.pop('no_proxy',None)
    url=f'https://raw.githubusercontent.com/DLwbm123/Knowledge_editing-public/{commit}/'
    for path in (result,SUMMARY):
        fetched=subprocess.check_output(['curl','--proxy','http://127.0.0.1:7897','--retry','3','--retry-all-errors',
                   '--max-time','20','-fsS',url+path],env=env).decode()
        assert (json.loads(fetched)==outcome if path==result else note in fetched)
    write('published.json',dict(commit=commit,passed=outcome['passed']))
    print('RESULT_PUBLIC',commit,mark,flush=True)


if __name__=='__main__':
    main()
