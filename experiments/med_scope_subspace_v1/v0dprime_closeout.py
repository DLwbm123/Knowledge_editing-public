"""Publicly lock the V0 double prime solver, then deliver reports and verified results."""
import json
import os
from pathlib import Path
import subprocess

from .g0_closeout import read, remote, write
from .v0_closeout import post, remote_result


FOLDER='reports/med_scope_subspace_v1_20261128'
PREFIX='INVARIANT_V0DPRIME_'


def report(result):
    experiment=result['execution']
    scope=result['scope']
    lines=['# V0″ 解析门控压力测试','',
           f"按预登记判定为 **{result['branch']}**。入选候选 {result['chosen'] or '无'}。"
           '本轮固定 MDU150 写入器，测作用范围与跨专家竞争。','',
           f"使用 {scope['background_images']} 张唯一背景图，原成像配对 {scope['base_pairs']} 对、"
           f"新增 {scope['added_pairs']} 对。拟合 112 条非试点编辑的病例方向。"
           f"可复用的冻结对比池为 {scope['contrast_images']} 张图。"
           f"评测低通特征共 {result['eval']['forwards']} 次视觉前向，"
           f"新增服务器占用 {experiment['allocated']/1e9:.3f} GB，总用时 {experiment['elapsed']/60:.1f} 分钟。"
           '全程没有模型训练、答案生成或重评。'
           '低通采集首次在配置加载时退出，修复预处理配置读取后续跑，保留 643 次已完成的原始特征前向。','',
           '| 库规模 | 候选 | 病例阈值 | T1G AUC | T1G 病例开门 | 模糊病例开门 | 模糊联合开门 | 正例误路由 | 未通过项 |',
           '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for size,methods in result['gate'].items():
        for label,method in methods.items():
            fam=method['families']
            a,b=fam['T1G'],fam['T1G/blur']
            failures='、'.join(k for k,v in method['checks'].items() if not v) or '全部通过'
            lines.append(f"| {size} | {label} | {method['threshold']:.4f} | {method['auc']['T1G']['auc']:.4f} | "
                         f"{a['opened']}/{a['n']} | {b['opened']}/{b['n']} | {b['joint_open']}/{b['n']} | "
                         f"{method['wrong_routes']}/{method['wrong_routes_n']} | {failures} |")
    lines+=['','D 为无低通的匹配对照，参与所有报告统计。判定只看 C0–C3。'
            '分数分位数、AUC 配对区间、逐事件族开门率、各库设定下的跨专家竞争见聚合 JSON。'
            '证据轴和证据阈值沿用 V0′。相邻切片的人工图像核查尚未补齐。','',
            '## 低通相对无低通匹配对照的模糊配对变化','',
            '| 库规模 | 候选 | 病例修复／损失 | 联合修复／损失 | 配对病例分数中位变化 |',
            '| ---: | --- | ---: | ---: | ---: |']
    for size,comparisons in result['matched_blur'].items():
        for key,r in comparisons.items():
            a,b=r['case'],r['joint']
            lines.append(f"| {size} | {key} | {a['recovered']}／{a['lost']} | "
                         f"{b['recovered']}／{b['lost']} | {r['paired_score_change']['median']:+.4f} |")
    lines.extend(['',f"[完整结果]({PREFIX}RESULTS.json) · [预登记]({PREFIX}PREREG_ZH.md) · "
                  f"[先于评测公开的求解锁]({PREFIX}SOLVE.json)",''])
    return '\n'.join(lines)


def main():
    c=read('job.json')
    locked=remote_result(c,'solve_receipt.json','solve.exit.json')
    file=f'{FOLDER}/{PREFIX}SOLVE.json'
    content=json.dumps(dict(locked['value'],remote_receipt_sha256=locked['digest']),
                       ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if not Path('solve_published.json').is_file():
        commit=post(c,{file:content},'Lock V0 double prime analytic directions before evaluation',file)
        write('solve_published.json',dict(commit=commit,digest=locked['digest']))
    published=read('solve_published.json')
    assert published['digest']==locked['digest']
    remote(c,"Path('release.tmp').write_text(json.dumps(payload)); Path('release.tmp').replace('solve_release.json')",published)
    print('SOLVE_PUBLIC',published['commit'],flush=True)
    result=remote_result(c,'result.json','complete.json')['value']
    result['execution']=remote_result(c,'complete.json')['value']
    tree=Path(c['worktree'])
    toc=f'{FOLDER}/{PREFIX}REPORT_ZH.md'
    agg=f'{FOLDER}/{PREFIX}RESULTS.json'
    code={}
    for name in ('v0dprime.py','v0dprime_data.py','v0dprime_closeout.py'):
        path=f'experiments/med_scope_subspace_v1/{name}'
        code[path]=(tree/path).read_text()
    methods=result['gate']['142']
    best=max(('C0','C1','C2','C3'),key=lambda k:methods[k]['families']['T1G/blur']['opened'])
    m=methods[best]
    blur=m['families']['T1G/blur']
    note=('### 5.22 V0″ 解析门控的模糊与专家库压力测试\n\n'
          f"冻结 MDU150 写入器，在 30 与 142 专家库上对照低通及同配对的无低通。"
          f"本轮判定 **{result['branch']}**。142 库中最高模糊病例轴放行为 "
          f"{blur['opened']}/{blur['n']}（{best}），该候选正例误路由 "
          f"{m['wrong_routes']}/{m['wrong_routes_n']}。"
          f"[V0″ 报告](../med_scope_subspace_v1_20261128/{PREFIX}REPORT_ZH.md) · "
          f"[聚合结果](../med_scope_subspace_v1_20261128/{PREFIX}RESULTS.json)")
    files=dict(code,**{toc:report(result),agg:json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n'})
    commit=post(c,files,'Report analytic V0 double prime gate and update project summary',toc,note)
    env=dict(os.environ)
    env.pop('NO_PROXY',None)
    env.pop('no_proxy',None)
    root=f'https://raw.githubusercontent.com/DLwbm123/Knowledge_editing-public/{commit}/'
    summary='reports/med_mdu150_t2g_supplement_v1_20261106/PROJECT_SUMMARY_ZH.md'
    for file in (agg,summary):
        fetched=subprocess.check_output(['curl','--proxy','http://127.0.0.1:7897','--retry','3',
                  '--retry-all-errors','--max-time','20','-fsS',root+file],env=env).decode()
        if file==agg:
            assert json.loads(fetched)['branch']==result['branch']
        else:
            assert note in fetched
    write('published.json',dict(commit=commit,branch=result['branch'],chosen=result['chosen']))
    print('RESULT_PUBLIC',commit,result['branch'],flush=True)


if __name__=='__main__':
    main()
