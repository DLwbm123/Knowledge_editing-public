"""Publish the pairwise fit and thresholds before the next data phase, then report."""
import json
import os
from pathlib import Path
import subprocess

from .g0_closeout import read, remote, write
from .v0_closeout import post, remote_result


FOLDER='reports/med_scope_subspace_v1_20261128'
PREFIX='INVARIANT_PAIR_RERANK_'
SUMMARY='reports/med_mdu150_t2g_supplement_v1_20261106/PROJECT_SUMMARY_ZH.md'
LABELS={'top1':'Top-1＋C2','top5':'Top-5＋C2','pair':'Top-5＋成对闭式重排'}


def unlock(config,source,exit_file,marker,stem,message):
    locked=remote_result(config,source,exit_file)
    name=f'{FOLDER}/{PREFIX}{stem}.json'
    receipt=dict(locked['value'],remote_receipt_sha256=locked['digest'])
    commit=post(config,{name:json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+'\n'},message,name)
    data=dict(commit=commit,digest=locked['digest'])
    remote(config,f"Path('release.tmp').write_text(json.dumps(payload));Path('release.tmp').replace({marker!r})",data)
    write(f'{stem.lower()}_published.json',data)
    print(stem+'_PUBLIC',commit,flush=True)


def tables(result):
    lines=['| 策略 | 模糊正确放行 | T1G 候选覆盖 | T1G 排序正确 | T1G 正确放行 | T1G 误路由放行 | 强模糊 | N5b | N3 冲突 |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key,m in result['metrics'].items():
        f=m['families']
        t,b=f['T1G'],f['T1G/blur']
        a,c,d=(f[g] for g in ('hold_vis','n5b','n3_eval/cross_conflict'))
        lines.append(f"| {LABELS[key]} | {b['correct']}/{b['n']} | {t['covered']}/{t['n']} | "
                     f"{t['winner']}/{t['n']} | {t['correct']}/{t['n']} | {t['other']}/{t['n']} | "
                     f"{a['opened']}/{a['n']} | {c['opened']}/{c['n']} | {d['opened']}/{d['n']} |")
    return lines


def paired(result):
    line=[]
    comp=result['metrics']['pair']['paired_vs_top5']
    for key in ('T1G/blur','T1G'):
        x=comp[key]
        ci=x['ci95']
        text=f"{key} 修复 {x['recovered']}、损失 {x['lost']}，变化 {x['effect']*100:+.2f} 个百分点"
        if ci:
            text+=f"，95% 区间 [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}]"
        line.append(text)
    return '；'.join(line)+'。'


def main():
    c=read('job.json')
    unlock(c,'fit_receipt.json','prepare.exit.json','fit_release.json','FIT',
           'Lock pairwise reranker and disjoint image roster before calibration')
    unlock(c,'calibration.json','calibrate.exit.json','cal_release.json','CALIBRATION',
           'Lock pairwise gate thresholds before held-out image evaluation')
    result=remote_result(c,'result.json','complete.json')['value']
    receipt=remote_result(c,'complete.json')['value']
    result['execution']=receipt
    m=result['metrics']['pair']['families']
    mark='通过' if result['passed'] else '未通过'
    failing='、'.join(k for k,v in result['checks'].items() if not v) or '无'
    coefficients=result['fit']['fit']
    data=result['fit']['data']
    ls=['# 成对闭式重排的非试点图像验证','',
        f'主臂预设开发判据 **{mark}**。未过项为 {failing}。MDU150、低通 3.0、C2、VC 和 R0 候选半径保持冻结。','',
        f"用旧试点 {coefficients['images']} 个图像组中的 {coefficients['events']} 条有竞争事件、"
        f"{coefficients['pairs']} 个难负例对拟合。标准化权重按 C2、VC、R0 距离余量分别为 "
        + '、'.join(f'{v:+.4f}' for v in coefficients['w']) + '。','',
        f"独立校准 {data['cal']['events']} 条，来自 {data['cal']['owner_groups']} 个编辑图像组。"
        f"新评测 {data['test']['events']} 条，来自 {data['test']['owner_groups']} 个编辑图像组。"
        '核对后本轮三侧图像和可核实来源组无重叠。部分数据在旧开发实验中已曝光。'
        'SLAKE 以发布的源图身份分组。','',*tables(result),'',
        '成对重排相对 Top-5 原 C2 的配对差。'+paired(result),'',
        '| 策略 | 校准阈值 | 强模糊有效图 | N5b 有效图 | N3 冲突有效图 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for key,x in result['calibration']['methods'].items():
        v=x['limit']
        tau='−∞' if v is None else f'{v:.4f}'
        nums=' | '.join(str(x['families'][n]['eligible_images']) for n in ('hold_vis','n5b','n3_eval/cross_conflict'))
        ls.append(f'| {LABELS[key]} | {tau} | {nums} |')
    pa=result['prior_r0_parity']
    audited=result['metrics']['pair']['negative_audit']
    lit=sum(x['literal_target'] for x in audited.values())
    unc=sum(x['open_output_unknown'] for x in audited.values())
    ls+=['','阈值按校准组最大 C2 分数锁定，评测只报告实际分母。'
         f'主臂开门负例与冻结输出匹配后，逐字复述目标 {lit} 条，输出未知 {unc} 条。'
         '完整分变换读数与各对照的负例核查见聚合 JSON。','',
         f"非试点 T1G 的在线 R0 与历史选择一致 {pa['agree']}/{pa['n']}。"
         f"服务器占用新增 {receipt['allocated']/1e9:.4f} GB，耗时 {receipt['elapsed']/60:.1f} 分钟。"
         '无模型训练、生成或重评。','',
         f'[预登记]({PREFIX}PREREG_ZH.md) · [拟合锁]({PREFIX}FIT.json) · '
         f'[校准锁]({PREFIX}CALIBRATION.json) · [完整结果]({PREFIX}RESULTS.json)','']
    header='### 5.25 成对闭式重排与非试点图像验证'
    inline='\n'.join([header,'',f"旧试点拟合 {coefficients['pairs']} 对真实竞争者，独立负例校准，"
           f"其余非试点图像评测。主臂预设判据 **{mark}**。",'',*tables(result),'',
           '相对原 C2 Top-5 的配对变化。'+paired(result),'',
           f'[报告](../med_scope_subspace_v1_20261128/{PREFIX}REPORT_ZH.md) · '
           f'[聚合结果](../med_scope_subspace_v1_20261128/{PREFIX}RESULTS.json)'])
    report=f'{FOLDER}/{PREFIX}REPORT_ZH.md'
    aggregate=f'{FOLDER}/{PREFIX}RESULTS.json'
    files={report:'\n'.join(ls),aggregate:json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'}
    tree=Path(c['worktree'])
    for name in ('pair_rerank.py','pair_rerank_closeout.py','r0_topk.py','v0dprime_data.py'):
        rel=f'experiments/med_scope_subspace_v1/{name}'
        files[rel]=(tree/rel).read_text()
    commit=post(c,files,'Report pairwise analytic reranking on disjoint image groups',report,inline)
    env=dict(os.environ)
    env.pop('NO_PROXY',None)
    env.pop('no_proxy',None)
    url=f'https://raw.githubusercontent.com/DLwbm123/Knowledge_editing-public/{commit}/'
    for path in (aggregate,SUMMARY):
        observed=subprocess.check_output(['curl','--proxy','http://127.0.0.1:7897','--retry','3','--retry-all-errors',
                         '--max-time','20','-fsS',url+path],env=env).decode()
        assert (json.loads(observed)==result if path==aggregate else inline in observed)
    write('published.json',dict(commit=commit,passed=result['passed']))
    print('RESULT_PUBLIC',commit,mark,flush=True)


if __name__=='__main__':
    main()
