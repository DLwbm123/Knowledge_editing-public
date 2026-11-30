"""Publish the V0 freeze before unlocking evaluation, then publish the finished report."""
import json
from pathlib import Path
import subprocess
import time

from .g0_closeout import read, remote, write
from .g0_t1g_closeout import publish


REPORT = 'reports/med_scope_subspace_v1_20261128'
PREFIX = 'INVARIANT_V0_'


def remote_result(config, filename, finished=None):
    for attempt in range(1,10000):
        if time.time() >= config['deadline'] - 30:
            raise TimeoutError(f'V0 exceeded the common deadline waiting for {filename}')
        try:
            result = json.loads(remote(config, f"""
from hashlib import sha256
p = Path({filename!r})
finish = {finished!r}
if Path('failed.json').is_file():
    print(json.dumps(dict(failed=json.loads(Path('failed.json').read_text()))))
elif p.is_file() and (finish is None or Path(finish).is_file()):
    raw = p.read_bytes()
    print(json.dumps(dict(value=json.loads(raw), digest=sha256(raw).hexdigest())))
else:
    print('{{}}')
"""))
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            if attempt % 10 == 1:
                print('CHECK_RETRY',filename,type(error).__name__,flush=True)
        else:
            if result.get('failed'):
                raise RuntimeError(result['failed'])
            if 'value' in result:
                return result
        time.sleep(60)


def post(config, files, message, verify, note=None):
    for pause in (0,15,45,90):
        if time.time()+pause >= config['deadline']-30:
            break
        time.sleep(pause)
        try:
            return publish(config, files, message, verify, note, summary_marker='## 6. GitHub 和复现入口')
        except (subprocess.SubprocessError,OSError,AssertionError) as error:
            print('PUBLISH_RETRY',type(error).__name__,pause,flush=True)
    raise RuntimeError('Could not verify GitHub publication before the deadline')


def report(result, delivery):
    d = result['decision']
    data = result['data']
    r = data['review']
    lines = [
        '# V0 不变判别范围子空间',
        '',
        f"V0 判定为 **{d['branch']}**。试点共 30 条编辑、{data['evaluation_rows']} 个事件。"
        '原问作为训练内可靠性，其余泛化事件单独报告。',
        '',
        f"训练侧捕获 {data['train_rows']} 次前向，评测侧 {result['features']['forwards']} 次。"
        f"两侧共享 {data['shared_editor_images']} 张编辑原图，其他图像交集 "
        f"{data['unapproved_image_overlap']}，原图上的评测专用问题与训练问题规范化交集 "
        f"{data['normalized_question_overlap']}。GPU 前向不解码，不更新参数。",
        '',
        f"背景改写保留 {r['admitted']}/{r['attempted_wordings']}，"
        f"提交语义复核 {r['proposed_to_reviewer']} 条，拒绝 {r['rejected']}、"
        f"语义未决 {r['unresolved']}、格式或请求未决 {r['review_unknown']}。"
        f"迁入问题保留 {r['migration_kept']}/{r['migration_proposed']}，"
        f"等价剔除 {r['migration_equivalent']}、语义未决 {r['migration_unresolved']}、"
        f"未取得判定 {r['migration_unknown']}。"
        f"背景有 {data['pairs']['image']} 对成像扰动、{data['pairs']['language']} 对问法；"
        f"对比图在 240 次配对中有 {data['contrast_same_dataset']} 次与编辑图同数据集。"
        '问法生成与复核使用隔离的 GPT‑6‑Astra 流程，评分服务无固定权重快照。',
        '',
        f"训练侧求解在评测前锁定于 `{result['solve']['commit']}`。"
        f"服务器新增占用 {delivery['allocated_bytes']/1e9:.3f} GB，"
        f"从改写启动到计算结束共 {delivery['elapsed_seconds']/3600:.2f} 小时。",
        '',
        '## 逐轴判据',
        '',
        '| 判别轴 | 特征 | 最低 AUC | 保形阈值 | 未过项 |',
        '| --- | --- | ---: | ---: | --- |',
    ]
    for axis, candidates in result['trials']['main'].items():
        for feature,m in candidates.items():
            failed = '、'.join(k for k,v in m['checks'].items() if not v) or '全部通过'
            lines.append(f"| {axis} | {feature} | {m['minimum_auc']:.4f} | {m['threshold']:.4f} | {failed} |")
    lines.extend(['', '每条轴校准取 15 个组各自跨专家的最高分，第 15 顺位为阈值。'
        'JSON 列出每个事件族的分母、中位数、四分位、开门率和 2,000 次按图像分组的 AUC 区间。',
        'N3 对齐组按病例边界视作范围外；回落 Base 的冻结 CORE 是 0/17。',
        '', '## 选择与联合门控', '',
        ' · '.join(f'{axis} {feature}' for axis,feature in d['selected'].items()) or '三条轴均无通过特征。'])
    if d['joint']:
        lines.extend(['','| 事件 | 开门／总数 | 联合判据 |','| --- | ---: | --- |'])
        for key,ok in d['joint']['checks'].items():
            f=d['joint']['families'][key]
            lines.append(f"| {key} | {f['opened']}/{f['n']} | {'通过' if ok else '未通过'} |")
    lines.extend(['','## 敏感性分析与消融','',
        '扰动图拟合、余弦、单类干扰协方差、替换分子与 K-U 的完整报告在结果 JSON。'
        '仅扰动图版本替换编辑均值，其余项沿用主分析。',
        '', f"[执行预登记]({PREFIX}PREREG_ZH.md) · [训练侧求解摘要]({PREFIX}SOLVE.json) · [完整结果]({PREFIX}RESULTS.json)",''])
    return '\n'.join(lines)


def main():
    config = read('job.json')
    tree = Path(config['worktree'])
    config['git_lock'] = str(tree.parent/'delivery.lock')
    solve_file = f'{REPORT}/{PREFIX}SOLVE.json'
    solve = remote_result(config,'solve_receipt.json','solve.exit.json')
    if not Path('solve_publish.json').is_file():
        receipt = dict(registration=config['prereg'], remote_receipt_sha256=solve['digest'], **solve['value'])
        commit = post(config,{solve_file:json.dumps(receipt,ensure_ascii=False,indent=2)+'\n'},
                      'Lock V0 Fisher directions before evaluation',solve_file)
        write('solve_publish.json',dict(commit=commit,digest=solve['digest']))
    release = read('solve_publish.json')
    assert release['digest'] == solve['digest']
    remote(config,"""
with Path('solve_release.tmp').open('w') as out:
    json.dump(payload,out)
Path('solve_release.tmp').replace('solve_release.json')
""",release)
    print('SOLVE_PUBLIC',release['commit'],flush=True)
    result = remote_result(config,'v0_result.json','complete.json')['value']
    finish = remote_result(config,'complete.json')['value']
    result['execution'] = finish
    report_file = f'{REPORT}/{PREFIX}REPORT_ZH.md'
    result_file = f'{REPORT}/{PREFIX}RESULTS.json'
    code = {f'experiments/med_scope_subspace_v1/{name}':(tree/f'experiments/med_scope_subspace_v1/{name}').read_text()
            for name in ('v0_data.py','v0_wording.py','v0_features.py','v0_fisher.py','v0_eval.py','v0_run.py',
                         'v0_closeout.py','g0_t1g_closeout.py')}
    note = ('V0 已完成，分支为 **'+result['decision']['branch']+'**。'
            f'[V0 报告](../med_scope_subspace_v1_20261128/{PREFIX}REPORT_ZH.md) · '
            f'[冻结结果](../med_scope_subspace_v1_20261128/{PREFIX}RESULTS.json)')
    commit = post(config,dict(code,**{report_file:report(result,finish),
                      result_file:json.dumps(result,ensure_ascii=False,indent=2)+'\n'}),
                  'Report frozen V0 invariance experiments',report_file,note)
    write('published.json',dict(commit=commit,branch=result['decision']['branch']))
    print('V0_PUBLIC',commit,flush=True)


if __name__ == '__main__':
    main()
