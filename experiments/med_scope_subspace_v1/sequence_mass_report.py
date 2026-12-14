"""Render the locked comparison without private text, images, model states or host details."""
from collections import Counter
from statistics import mean
from .sequence_mass_summary import FULL, MATCHED, report, read, HELD
from .sequence_mass_release import schema

NAMES={'med':'MED','mdu':'原 MDU','BV':'整体缩步 BV','U':'投影 U','same':'同答回退',
       'vote':'再要求 MDU 同意','target':'目标开关','limited':'匹配开关','mass':'整答解析投影',
       'alt_target':'MDU 目标开关','alt_limited':'MDU 匹配开关','alt_mass':'MDU 整答解析投影'}
NAMES_AUX={'all':'压力合计','fresh_same':'训练母题新问法','fresh_other':'独立母题新问法',
           'cross_conflict':'异图同问冲突','cross_nogold':'异图同问无金标',
           'cross_aligned':'异图同问兼容','owner_hold_vis':'强模糊','owner_n5b':'N5b'}


def table(head,rows):
    def line(v):
        assert len(v)==len(head)
        return '| '+' | '.join(map(str,v))+' |'
    return '\n'.join([line(head),line(['---']+['---:']*(len(head)-1)),*map(line,rows)])


def fmt(x):
    return '—' if x is None else f'{x:.7f}'


def ci(vals,scale=100,n=3):
    return '—' if vals is None else '{:+.{n}f} [{:+.{n}f}, {:+.{n}f}]'.format(
        *(x*scale for x in vals),n=n)


def grid(t,methods):
    def row(a):
        x=t['totals'][a]
        h=x['hits']
        b=x['neg']
        d=x['negative_vs_bv']
        r=x['positive_vs_bv']['all']
        return [NAMES[a],h['probe'],h['official'],h['all'],f"{r['gain']}/{r['loss']}",
                f"{b['over']}/{b['valid']}", f"{d['new_over']}/{d['fixed']}",
                f"{b['good']}/{b['n']}",x['joint'],fmt(x['kl']),fmt(x['increase'])]
    return table(['分支','新问法','官方','全留出','修/损','超限','新增/消除','严格通过',
                  '联合通过图','绝对 KL','增量'],map(row,methods))


def support(p):
    if not p['accepted']:
        return '未接受任何负例，无法检验解析分布的局部性增益。'
    if p['vs_switch']['added']:
        return '解析分布相对匹配开关出现新增超限，未达到要求。'
    if p['vs_switch']['fixed']:
        return '压力组有额外消除的超限，只能作开发诊断。'
    if not p['stats']['limited']['over']:
        return '匹配开关没有超限，缺少比较支持。'
    return '解析分布没有额外消除超限。'


def render(old,audit,out):
    schema(out)
    r=report(old,audit,out)
    main,matched=r['main'],r['subset']
    t=main['totals']['mass']
    b=main['totals']['BV']
    pp=t['positive_vs_bv']
    neg=t['negative_vs_bv']
    assert not r['advance'] and not audit['audits'][2]['active']
    assert r['vs_switch']['fixed']==r['vs_switch']['added']==0
    assert t['neg']==b['neg'] and t['hits']==main['totals']['limited']['hits']
    assert t['hits']['probe']-b['hits']['probe']==pp['probe']['gain'] and t['hits']['probe']<=120
    pressure=r['pressure']['all']
    paired=pressure['vs_switch']
    rt=out['runtime']
    n=len(out['indices'])
    assert n==7 and rt['reconstructed']==14
    eligible='、'.join(str(i+1) for i in r['qualified']) or '无'
    triggered=[]
    codes={k:v for k,v in enumerate(['原问','FIT','训练难题','固定留出','官方','新问法','独立','同题','跨题'])}
    roles=dict(zip(('native','fit','practice','held','official','probe','hold','new_same','new_cross'),codes.values()))
    diagnosed=[]
    for e,(i,j,u,m) in zip(old['events'],audit['switches'],strict=True):
        if i in out['indices'] and (u or m):
            z=out['main'][f'{i}-{j}']
            diagnosed.append(z)
            if u:
                x=z['values']['U']
                status=('通过' if x['accepted'] else '超过候选概率' if x['valid'] else '路径异常')
                triggered.append((i+1,roles[e['role']],e['number']+1,x['length'],x['fork']+1,
                                  x['critical']+1,fmt(x['anchor']),fmt(x['required']),fmt(x['candidate']),status))
    assert len(triggered)==7
    exposures=sum(e['role'] in HELD and e['index'] in out['indices'] for e in old['events'])
    title='整答投影开发验证'
    intro=(f"**在原 20 图中，整答解析投影保住了投影 U 相对整体缩步 BV 的 {pp['probe']['gain']}/5 次新问法修复。** "
           f"新问法 {t['hits']['probe']}/160，全留出 {t['hits']['all']}/278，"
           f"相对 BV 修复 {pp['all']['gain']}、损失 {pp['all']['loss']}。"
           f"负例仍有 {t['neg']['over']}/199 条超限，{t['neg']['good']}/200 严格通过，"
           f"联合通过 {t['joint']}/20 图。同时修复且联合通过的图号为 {eligible}。")
    explanation=(f"主面板没有负例触发目标开关，匹配开关与解析分布在主负例上的差值必为零。"
                 f"压力组 {pressure['stats']['mass']['n']} 道输入中接受 {pressure['accepted']} 道，"
                 f"解析分布相对同一接受集合的匹配开关消除 {paired['fixed']} 条、"
                 f"新增 {paired['added']} 条超限。{support(pressure)}"
                 "保留原停止条件，不启动 150。")
    s=[f'# {title}',intro,explanation,
       '[预登记](MDU_SEQUENCE_MASS_PREREG_ZH.md) · [冻结重放](MDU_SEQUENCE_MASS_AUDIT_ZH.md) · '
       '[整答概率和匿名对照](MDU_SEQUENCE_MASS_RESULTS.json) · [原 20 图结果](MDU_TASK_CONE20_RESULTS.json)',
       '## 1. 主面板',
       '按图顺序复用 §5.67 的 598 个事件。计数分母为新问法 160、官方同答案 78、固定留出 40、'
       '所有留出 278、同图负例 200。原始 Base 前缀有 1 条封顶，严格通过记失败，KL 保持 199 个有效观测。'
       '修复和损失用规范化贪心整答精确匹配。新增和消除均相对 BV。'
       '原始分支与推理系统分列，所有面板均固定所属专家。',grid(main,FULL),
       '同答回退在候选与 BV 相同或候选封顶时使用 BV。目标开关只接受 U 独立逐 token 生成编辑请求指定的目标且 BV 未生成该目标的输入。'
       '匹配开关再检查所需整答概率没有超过 U，接受后直接使用 U。整答解析投影在相同接受集合上用 BV 及最小附加概率质量。'
       '其余题从头到尾都用 BV。该概率上限与局部性 KL 上限是两个不同的条件。',
       f"整答解析投影的原问 {t['hits']['native']}/20、FIT {t['hits']['fit']}/80、困难训练题 {t['hits']['practice']}/20、"
       f"固定留出 {t['hits']['held']}/40。相对 BV 的主终点差为 {ci(t['paired_probe'])} 个百分点，"
       f"平均增量差为 {ci(t['paired_kl'],1,7)}。括号为按图等权配对 20,000 次的 95% 区间，种子 20261214。"
       '这些题已曝光，重采样不能消除选择偏差。',
       f"原有 {t['neg']['caps']} 条主负例封顶。相对 BV，负例改答 {neg['changed']}，新增超限 {neg['new_over']}，"
       f"丢失 Base、MED 序列及原始独立题参考命中分别为 {neg['lost_base']}、{neg['lost_med']}、{neg['lost_gold']}。"
       '保留双方已共同复述目标的 4 条负例。未将目标复述直接判成医学错误。',
       '### 哪些回答被整答概率上限拦住',
       '长度含 EOS。分叉和约束最紧位置从 1 开始。后三列概率取自然对数，所需值为最小附加量归一化后的目标整答概率。'
       '若整答上限拒绝，输出和分布均回到 BV。没有通过改变阈值保留命中。',
       table(['图','类','题号','长度','首次分叉','最紧位置','BV','所需','U','结论'],triggered),
       '### 逐图结果',
       table(['图','新问法 /8','全留出修/损','超限','严格通过 /10','损失原 MDU 命中','联合通过'],
             [(c['index']+1,x['hits']['probe'],str(d['gain'])+'/'+str(d['loss']),x['neg']['all']['over'],
               x['neg']['all']['good'],x['legacy_loss'],'是' if x['joint'] else '否')
              for c in main['cases'] for x in [c['sc']['mass']] for d in [c['pairs']['mass']['positive']['all']]]),
       '## 2. 相同重建图上的补充候选对照',
       f"前五图和触发来源的并集共 {n} 图，图号为 "+'、'.join(str(i+1) for i in out['indices'])+
       f"。新问法 {8*n} 道，固定 {2*n} 道，官方 {exposures-10*n} 道，总留出 {exposures} 道。"
       'MDU 分支以原 MDU 替代 U，均用同一 BV 参考。MDU 训练预算不同，重建图也由 U 的触发情况决定，'
       '不能把该对照解释为解析写入的独立因果效应。',grid(matched,MATCHED),
       '## 3. 七图压力诊断',
       '压力组仅作额外诊断，与主负例分开。跨图无金标和兼容组的复述不作正确性判定。'
       '增量为同一锁定 Base 历史上相对 MED 的 KL 差，按非 EOS 位置平均。'
       '表中目标复述、超限及严格通过变化都不使用外部评委。',
       table(['分支','目标复述','新增复述','超限/有效','新增/消除','改答','丢 Base','丢 MED','封顶','绝对 KL','增量'],
              [(NAMES[k],z['copies'],z['new_copy'],str(z['over'])+'/'+str(z['valid']),
                str(z['new_over'])+'/'+str(z['fixed']),z['changed'],z['lost_base'],z['lost_med'],z['caps'],
                fmt(z['kl']),fmt(z['delta'])) for k,z in pressure['stats'].items()]),
       table(['类型','n','目标开关触发','接受','BV 超限','匹配开关超限','解析超限','相对匹配新增/消除','解析复述','KL 均差'],
             [(NAMES_AUX[k],z['stats']['BV']['n'],z['stats']['target']['new_copy'],z['accepted'],
               z['stats']['BV']['over'],z['stats']['limited']['over'],z['stats']['mass']['over'],
               str(z['vs_switch']['added'])+'/'+str(z['vs_switch']['fixed']),z['stats']['mass']['copies'],
               fmt(z['vs_switch']['mean'])) for k,z in r['pressure'].items()]),
       '### 计算与一致性检查']
    pressure_info=[e['info'] for e in out['extra']]
    decisions=diagnosed+pressure_info
    records=[v for rec in decisions for v in rec['values'].values()]
    errors=[x['cost']['error'] for x in records if 'cost' in x]
    assert all(x['verified'] for x in records if x['accepted'])
    s.extend([f"14 个专家按原日程重建，初态、Fisher 及终态内容指纹都已核对，全部锁定后才开始本轮评测。"
              f"主面板需重算概率的 U 或 MDU 触发题 {len(diagnosed)} 道，压力输入 {len(pressure_info)} 道，"
              f"已有 Base 前缀 {rt['existing']} 条，新建 {rt['additional']} 条，去重 {sum(rt['removed'].values())} 条。"
              f"压力组有 {sum(x.get('errors',0)>0 for x in pressure_info)} 道完整 Base 历史与教师强制首选不完全一致，保留原路径。"
              f"两候选共 {len(records)} 次触发，其中 {sum(not z['valid'] for z in records)} 次路径或并列异常，"
              f"接受的 {sum(z['accepted'] for z in records)} 次均复核实际贪心生成。"
              f"非 EOS 完整路径上有 {len(errors)} 次直接 KL 与前缀解析式交叉核对，"
              + (f"最大绝对误差 {max(errors):.3g}。" if errors else '无可比误差值。'),
              f"物理 GPU 6，重建 {rt['train_seconds']/60:.1f} 分钟，新评测 {rt['eval_seconds']/60:.1f} 分钟，"
              f"单次总时长 {rt['elapsed']/3600:.2f} 小时。重建和评测分别计数 {rt['train_forwards']}、{rt['eval_forwards']} 次前向，"
              f"新生成 {rt['generations']} 次。峰值预留显存 {rt['peak']/2**30:.2f} GiB，退出时目录占用 {rt['storage']/1e6:.2f} MB。"
              '缓存重放时间不能代表部署延迟。未使用新评分。公开结果不含原始回答、token、图像和权重。',
              '从仓库根目录运行以下标准库复算命令。',
              '    python3 -m experiments.med_scope_subspace_v1.sequence_mass_summary reports/med_scope_subspace_v1_20261128'])
    return '\n\n'.join(s)+'\n',intro+'\n\n'+explanation+'\n'
