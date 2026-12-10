# MDU150 解析逐题投影审阅摘要

更新于 2026-12-10。项目目标是在冻结的医学视觉语言模型中修正一条图像问答，使编辑迁移到未见问法，同时保持同一张图上与编辑命题独立的问题。当前可复现的全库参考是 **MED 初始化 + MDU 续训 + R0 路由**。在已曝光的 146+4 开发队列上，MDU150 的 T2G、T2L CORE 分别为 **85.61%、96.77%**。下面的投影试验是对写入器的开发验证，主要指标为固定所属专家下的归一化整答精确一致。[原项目总结][project] · [MDU150 全库结果][main]

**最新结论。** 每 40 步做一次真实 KL 验收，解决了测试中反复前向的主要成本。逐题投影比逐步验收快 **13.4–19.3 倍**，用时为同卡原 MDU 的 **1.10–2.11 倍**。两条压力来源上，三组整答均为 **7/11**；投影相对分段标量的修复／损失为 **0/0**，两条独立留出的 KL 增量均略高于标量组。**目前没有足够证据把投影并入主方法或启动 150 条验证。** [分段验收报告][window] · [脱敏统计][window-json]

## 方法与匹配口径

原 MDU 在冻结的 LLaVA-Med v1.5 Mistral-7B 第 21 层（零起计数）`mlp.down_proj` 写入 7,168 参数的四核 TT 残差。它从 MED 终态开始做 160 步 Adam。每步使用原问和轮换的一条 FIT，计算整答 CE 与不含 EOS 的片段稳健项，随后直接更新。无约束重放是两次前向计算视图权重、两次带梯度前向，合计每条 **640 次前向、320 次反向**。[原 MDU 训练代码][train]

逐题投影把 Adam 提议改成在 Fisher 度量下与其最接近、又能满足各题线性化 KL 不等式的方向。以 MED 初态的各核范数归一，记累计位移为 $z$、Adam 提议为 $d$、第 $i$ 条问题的 KL 代理为 $\widehat R_i$，求
$$
\min_u\;\tfrac12(u-d)^\top H(u-d)
\quad\text{s.t.}\quad
\nabla \widehat R_i(z)^\top u\le s_i\quad\forall i .
$$
$H$ 是分组后的低秩 Fisher 加阻尼，$s_i$ 来自该题剩余预算。训练期的七条保护题是原问、四条 FIT 与两条同图独立问法。原问和 FIT 以冻结 MED 分布为锚。独立题在冻结 Base 的答案前缀上计算相对 Base 的 KL，再扣除 MED 初态的同项 KL。每题增量预算为 **0.001**。历史 MED 终态修正采用已登记的 G3/G4 更新与相同保护集；训练期间嵌入原 MDU 时，两个匹配臂都使用四个核。[逐步验收预登记][step-pre] · [封存迁移协议与结果][transfer]

分段版的逐题代理为 $g_i^\top z+\tfrac12\lVert J_i z\rVert_2^2$，其中 $J_i$ 是 MED 初态的八探针 Fisher 因子。同图独立题的 $g_i$ 取初始真实 KL 梯度，原问与 FIT 为零。每段起点用真实 KL 校正代理的常数项。标量臂沿原方向解二次不等式的最大可行步长，投影臂在代理超预算时先修正方向，再解同样的标量问题。每 40 步逐题实测 KL，失败时回滚权重和 Adam，按剩余预算的 90%、50%、25% 三档重试。保留段及终态都经过真实验收，段内候选用代理控制。留出题在全部终态锁定后一次性评测。[分段预登记][window-pre] · [实现][window-code]

## 从 MED 终态到 MDU 训练期的证据

| 试验 | 对照结果 | 支持的结论 |
| --- | --- | --- |
| MED 终态保护集 2×2 | 扩充集下，细回溯整答及联合均 1/4，投影整答 4/4，联合 3/4 | 方向修正和保护覆盖在这个小面板上有作用。旧两例加等价保护仍联合 1/2，新两例加入独立命题后联合 2/2。 |
| MED 终态封存句型 | 冻结 MED／回溯／投影为 0/11、0/11、1/11，投影联合通过 1/2。既有输出盲复核的辅助语义口径为 0/11、0/11、2/11 | 两个语义修复来自同一条编辑，精确主结果仍为一个修复。 |
| MDU 终态 12 来源 | 两修正臂均零步，三组均为 59/70 | 训练改写已通过路径停止条件。试验未触发修正。 |
| MDU 终态 5 个确认错答来源 | 原 MDU 24/28，两修正均 26/28。相对彼此 0 修复、0 损失，局部性均 4/5，联合均 1/5 | 两臂有真实参数更新。投影更常达到训练路径阈值（5/5 对 3/5），留出结果打平。 |
| MED→MDU 逐步验收 | 6 小时内 3/4 个来源完成两臂。两条频繁超限的来源共 273 次提议方向改变，其中 77 次获真实 KL 接受 | 第 4 条未完成，留出集未打开。逐步验收在压力来源上每臂可超过 20,000 次前向。 |
| MED→MDU 分段验收 | 复用上轮第 2、3 个高触发来源，两条都完成。三组均 7/11，投影相对标量无净修复 | 提速明显。两种分段约束均降低了相对原 MDU 的留出 KL，本轮没有体现投影的增量。 |

前四行的终态修正与最后两行的训练期约束取不同起点或参数范围。封存 MED 失败句型结果、训练侧拟合成绩、已曝光开发队列的 CORE 各按自身分母解释。[保护覆盖 2×2][coverage] · [封存句型][transfer] · [盲复核][blind] · [MDU 终态零步试点][zero] · [五来源对照][nonzero] · [逐步验收收尾][step]

## 最新两条压力来源的逐编辑结果

| 来源 | 原 MDU、标量、投影训练时间 | 三组留出整答 | 相对 MED 的独立留出 KL 增量（原 MDU／标量／投影） |
| --- | --- | --- | --- |
| 2，GPU 0 | 5.91、9.23、12.44 分钟 | 各 4/6 | +0.0032994／+0.0004690／+0.0005581 |
| 3，GPU 5 | 5.28、5.70、5.79 分钟 | 各 3/5 | +0.0045969／+0.0011676／+0.0012728 |

两路无约束重放与归档原 MDU 权重逐位一致。固定句型族各 **4/4**、官方同答案 T2G 各 **3/7**、原问各 **2/2**、FIT 各 **8/8**。两个分段臂的独立留出局部性均 **1/2**，原 MDU **0/2**，联合通过均 **0/2**。独立留出每个来源只有一题。原 R0 对两来源留出正例的所属专家命中分别为 **0/6**、**5/5**，因此不能把表里的写入器结果当作全库路由成绩。[完整逐题数据][window-json]

慢来源的标量与投影分别回滚 2 次和 4 次，实际执行 240 和 320 次提议；最终保留轨迹中真正改变 FP32 权重的步数分别为 **47、9**。另一来源不回滚，分别为 **96、55**。所以投影修改了很多提议方向，实际写入仍受后续二次预算缩放及回滚影响。训练末态四个约束臂都过 0.001 的预算，留出侧仍有一个来源超预算。投影相对标量的留出 KL 差值分别为 **+0.0000891、+0.0001052**。[训练开销与验收轨迹][window-json]

## 12 月 10 日复核与下一步

MED 起点也是 **7/11**，与原 MDU、分段标量和分段投影的逐题精确一致判定相同。对保留的训练轨迹再统计，来源 2 和 3 的投影分别有 **151/157、105/117** 次方向改变后，二次可行域给出的最终缩放系数小于 $10^{-5}$，真正同时改变方向与 FP32 权重的只有 **6、12** 次。现有记录支持写入量受到最终缩放压制，具体是哪条约束拦掉了有益方向仍需诊断。[详细轨迹复核][audit-new] · [逐题结果][window-json]

继续以解析机制作为论文方法候选。训练数据侧已有 **5 个可绑定的开发来源**，每个具备原 MDU 训练视图、一条已复核的困难训练问法和两条同图独立保护题。先验证困难视图能否给无约束续训提供留出修复，再在相同训练信息、逐题 **0.001 KL** 预算下，检验直接在二次可行域中选方向是否优于解析标量和现有线性投影。报告原问、FIT、留出修复和损失、独立留出局部性。这个改法处于待验证阶段，扩库条件沿用原预登记。[扩库判据][window-pre]

[audit-new]: MDU_WINDOWED_PROJECTION_REPORT_ZH.md#2026-12-10-已保存轨迹复核

[project]: https://github.com/DLwbm123/Knowledge_editing-public/blob/84e2022d20f1432efbf761316639e213f49a9416/reports/med_mdu150_t2g_supplement_v1_20261106/PROJECT_SUMMARY_ZH.md
[main]: https://github.com/DLwbm123/Knowledge_editing-public/blob/7c1ac2150754ac75a7745389d6d237a71d6520ea/reports/med_mdu150_t2g_supplement_v1_20261106/RESULTS.json
[train]: https://github.com/DLwbm123/Knowledge_editing-public/blob/84e2022d20f1432efbf761316639e213f49a9416/experiments/med_mdu150_v1/matched_train.py
[window-code]: https://github.com/DLwbm123/Knowledge_editing-public/blob/0654f0c8acf9869ccc77599e025c9ef18402f578/experiments/med_scope_subspace_v1/analytic_mdu_window.py
[window-pre]: https://github.com/DLwbm123/Knowledge_editing-public/blob/0654f0c8acf9869ccc77599e025c9ef18402f578/reports/med_scope_subspace_v1_20261128/MDU_WINDOWED_PROJECTION_PREREG_ZH.md
[window]: https://github.com/DLwbm123/Knowledge_editing-public/blob/84e2022d20f1432efbf761316639e213f49a9416/reports/med_scope_subspace_v1_20261128/MDU_WINDOWED_PROJECTION_REPORT_ZH.md
[window-json]: https://github.com/DLwbm123/Knowledge_editing-public/blob/84e2022d20f1432efbf761316639e213f49a9416/reports/med_scope_subspace_v1_20261128/MDU_WINDOWED_PROJECTION_RESULTS.json
[step-pre]: https://github.com/DLwbm123/Knowledge_editing-public/blob/f3432a408373cdfca03d745c6afbf62a5a2fe7bb/reports/med_scope_subspace_v1_20261128/MDU_TRAINING_PROJECTION_PREREG_ZH.md
[step]: https://github.com/DLwbm123/Knowledge_editing-public/blob/4a5dc9b45a09648eaa95058ce511bc4e8c530931/reports/med_scope_subspace_v1_20261128/MDU_TRAINING_PROJECTION_CLOSEOUT_ZH.md
[coverage]: https://github.com/DLwbm123/Knowledge_editing-public/blob/84e2022d20f1432efbf761316639e213f49a9416/reports/med_scope_subspace_v1_20261128/ANALYTIC_PROTECTION_COVERAGE_REPORT_ZH.md
[transfer]: https://github.com/DLwbm123/Knowledge_editing-public/blob/84e2022d20f1432efbf761316639e213f49a9416/reports/med_scope_subspace_v1_20261128/ANALYTIC_SEALED_TRANSFER_REPORT_ZH.md
[blind]: https://github.com/DLwbm123/Knowledge_editing-public/blob/84e2022d20f1432efbf761316639e213f49a9416/reports/med_scope_subspace_v1_20261128/ANALYTIC_SEALED_TRANSFER_BLIND_REVIEW_ZH.md
[zero]: https://github.com/DLwbm123/Knowledge_editing-public/blob/84e2022d20f1432efbf761316639e213f49a9416/reports/med_scope_subspace_v1_20261128/ANALYTIC_MDU_PILOT_REPORT_ZH.md
[nonzero]: https://github.com/DLwbm123/Knowledge_editing-public/blob/78e8bb1fb95aa78244e81186520de9d5f7e592e3/reports/med_scope_subspace_v1_20261128/ANALYTIC_MDU_REVIEWED_REPORT_ZH.md
