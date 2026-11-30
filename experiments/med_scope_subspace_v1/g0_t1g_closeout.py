"""Publish the pilot lock before running the held-out image-gate comparison."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from .g0_closeout import read, remote, write


def publish(config, files, message, verify, summary_note=None, *, summary_marker=None):
    tree=Path(config['worktree'])
    env=dict(os.environ,GIT_TERMINAL_PROMPT='0')
    env.pop('NO_PROXY',None)
    env.pop('no_proxy',None)

    def git(*args):
        return subprocess.check_output(['git',*args],cwd=tree,env=env,text=True).strip()

    with Path(config['git_lock']).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if summary_note:
            summary='reports/med_mdu150_t2g_supplement_v1_20261106/PROJECT_SUMMARY_ZH.md'
            text=(tree/summary).read_text()
            marker=summary_marker or '### 5.19 P4 全库评测'
            assert text.count(marker)==1
            files=dict(files)
            files[summary]=text if summary_note in text else text.replace(marker,summary_note+'\n\n'+marker)
        for path,content in files.items():
            (tree/path).write_text(content)
        git('add','--',*files)
        git('diff','--cached','--check')
        if git('diff','--cached','--name-only'):
            git('commit','-m',message)
        git('-c','http.proxy=http://127.0.0.1:7897','-c','http.version=HTTP/1.1','push','origin',
            'HEAD:refs/heads/experiment/med150-20261027')
        commit=git('rev-parse','HEAD')
        url=f'https://raw.githubusercontent.com/DLwbm123/Knowledge_editing-public/{commit}/{verify}'
        observed=subprocess.check_output(['curl','--proxy','http://127.0.0.1:7897','--retry','3',
            '--retry-all-errors','--max-time','20','-fsS',url],env=env).decode()
        assert observed==files[verify]
        return commit


def wait(config, body, until):
    while time.time()<config['deadline']:
        try:
            state=json.loads(remote(config,body))
        except (OSError,subprocess.SubprocessError):
            time.sleep(60)
            continue
        if state.get('failed'):
            raise RuntimeError('Background image gate acquisition failed')
        if until(state):
            return state
        time.sleep(60)
    raise TimeoutError('Image gate deadline exceeded')


def report(result):
    lines=['# G0-T1G 全库确证','',
           f"试点冻结的图像键为 **{result['readout']}**，19 个图像校准组。"
           f"五项联合确证判据{'全部通过' if result['confirmed'] else '未全部通过'}。"
           '正例比较门控与 R0 的 CORE，负例比较门控与 Base 的目标匹配。','',
           '| 事件族 | 事件 | 开门 | 固定专家有缓存 | 配对差 | 95% 区间 | 判据 |',
           '|---|---:|---:|---:|---:|---:|---|']
    def d(x):
        return '未知' if x is None else f'{100*x:+.2f}'
    for role in ('T0','T2G','T1G','visual','conflict'):
        r=result['panels'][role]
        c=r['contrast']
        interval=c['conservative_ci95']
        ci='未知' if interval is None else f'[{d(interval[0])}, {d(interval[1])}]'
        status='通过' if c['passed'] else '未通过'
        lines.append(f"| {role} | {r['events']} | {r['accepted']} | {r['fixed_cached']} | {d(c['delta'])} | {ci} | {status} |")
    lines+=['','差值及区间以百分点为单位。判据用图像配对 bootstrap 的保守区间，'
               '未知配对按对该项判据最不利的结果处理。固定专家只使用精确匹配图像、问句和专家的原有输出。'
               '共同支持的三路并列表和全部事件覆盖见聚合 JSON。','',
             '| 确证正例 | Base CORE | P4 固定专家 | P4-R0 | P4-R0+门控 | MDU150 | BE |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for role in ('T0','T2G','T1G'):
        p=result['panels'][role]['policies']
        values=[p[arm]['core'] for arm in ('Base','FIXED','R0','GATE','MDU150','BE')]
        lines.append('| '+role+' | '+' | '.join(f"{r['count']}/{r['n']}" for r in values)+' |')
    lines+=['','各栏列出实际 CORE 支持。不同栏分母不等时，用聚合 JSON 中共同支持和配对对照条目判断差异。','',
             '| 非试点 T2G | 对照 | 配对支持 | 修复 / 损失 | 差值 | 95% 区间 |',
             '|---|---|---:|---:|---:|---:|']
    for role,v in result['nonpilot_t2g'].items():
        for arm in ('MDU150','BE','Base'):
            q=v[arm]
            interval=q['ci95']
            ci='未知' if interval is None else f'[{d(interval[0])}, {d(interval[1])}]'
            lines.append(f"| {role} | {arm} | {q['n']}/{v['events']} | {q['gain']} / {q['loss']} | {d(q['delta'])} | {ci} |")
    lines+=['','此表比较 P4-R0 与冻结对照的 CORE，覆盖所有有 P4-R0 输出的非试点事件。'
               '上表的门控确证另排除了校准图像及试点或校准专家的 R0 路由。'
               '全库无门控的逐字匹配率在登记前已曝光。','',
             '[聚合结果](G0_T1G_RESULTS.json) · [预登记](G0_T1G_PREREG_ZH.md)','']
    return '\n'.join(lines)


def main():
    config=read('job.json')
    info=wait(config,'''
result=root/'selection.json'
error=root/'log'
print(json.dumps(dict(lock=json.loads(result.read_text()) if result.is_file() else None,
    digest=__import__('hashlib').sha256(result.read_bytes()).hexdigest() if result.is_file() else None,
    failed=error.is_file() and 'Traceback' in error.read_text())))
''',lambda x:x['lock'] is not None)
    stem='reports/med_scope_subspace_v1_20261128/'
    name=stem+'G0_T1G_SELECTION.json'
    content=json.dumps(dict(info['lock'],lock_digest=info['digest']),ensure_ascii=False,indent=2)+'\n'
    commit=publish(config,{name:content},'Freeze the G0 T1G image key selected on the pilot',name)
    remote(config,'''
with (root/'selection_release.json').open('x') as f: json.dump(payload,f)
''',dict(commit=commit,digest=info['digest']))
    fe=Path(config['fe_score'])
    while time.time()<config['deadline'] and not (fe/'published.json').exists():
        time.sleep(60)
    result=read(fe/'result.json')
    published=read(fe/'published.json')
    assert published['core_valid']==result['core_valid']
    assert result['core_valid']>481
    marks={k:v['core_correct'] for k,v in read(config['references'])['decisions'].items()}
    for path in sorted(fe.glob('fe-*-*/DECISIONS.json')):
        for k,v in read(path)['decisions'].items():
            if k in marks and marks[k]!=v['core_correct']:
                raise ValueError('Frozen CORE decisions conflict')
            marks[k]=v['core_correct']
    output=json.loads(remote(config,'''
with (root/'marks.private.json').open('x') as f: json.dump(payload,f)
os.environ.update(json.loads((root/'context.json').read_text()))
os.environ['CUDA_VISIBLE_DEVICES']=''
program='import sys,runpy;sys.argv=["w","confirm","marks.private.json","confirm.json"];runpy.run_module("experiments.med_scope_subspace_v1.g0_t1g",run_name="__main__");print(open("confirm.json").read())'
os.execvp('python3',['python3','-c',program])
''',marks))
    output['reference_core_commit']=published['commit']
    output['core_coverage_all']=dict(valid=result['core_valid'],total=result['core_payloads'])
    write('result.json',output)
    agg=stem+'G0_T1G_RESULTS.json'
    verdict='通过全部预设判据' if output['confirmed'] else '未通过全部预设判据'
    note=f'G0-T1G 的图像门控{verdict}。[全库确证报告](../med_scope_subspace_v1_20261128/G0_T1G_REPORT_ZH.md)'
    rev=publish(config,{agg:json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n',
                stem+'G0_T1G_REPORT_ZH.md':report(output)},
                'Report holdout G0 T1G and nonpilot P4 comparisons',agg,note)
    write('published.json',dict(commit=rev,confirmed=output['confirmed']))


if __name__=='__main__':
    main()
