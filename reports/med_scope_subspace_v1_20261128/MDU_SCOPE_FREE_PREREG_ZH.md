# 解析判定编辑的作用范围，放行后自由生成

2026-12-17，起点 [bf013620](https://github.com/DLwbm123/Knowledge_editing-public/commit/bf01362074c1871df8010d876262d81a5749db7f)。先推送本登记，再构建训练统计和运行。已知 [§5.81](MDU_RESPONSE_MARGIN_REPORT_ZH.md) 的 30 个 T2G 修复，以及 [§5.82](MDU_MATCHED_RESPONSE_REPORT_ZH.md) 的格式和组合任务零分、8 次同图超限。已看过题型、模板和旧结果。本轮只对这些已曝光开发样本检验新机制，无独立确认含义。

## 1. 一个不看候选答案的判定

冻结实际产生 MDU150 结果的 25、76、49 批专家和 R0。配置、分词器、视觉编码器、基座参数不动。门控只接收当前图文、实际选中的专家和训练侧统计。禁止使用目标答案、评测参考、题号、组别、问法标签、旧分数、旧触发、预生成的评测回答、问句答案似然或预测的答案首词决定放行。训练材料只用 150 个原问、600 个 FIT、263 个训练独立题及其结构化包装，图像支持沿用 §5.79 和 §5.80 的训练中心、半径和四象限。训练问题和负例不得由测试题反查或补充。R0 未激活则保持 Base。R0 激活但新门控不通过，保留原 A。

假设长问句可以包含编辑命题和额外要求。按原问到查询的方向计算覆盖，附加问题不会像整句余弦那样直接稀释原问。对每个原问单元 $u_i$ 和当前查询单元 $v_j$，在单位化后取最好的非负单射线投影

$$
c_i=1-\min_{j,\lambda\ge0}\lVert u_i-\lambda v_j\rVert^2
=\max_j[\langle u_i,v_j\rangle]_+^2.
$$

- 词面通道对 NFKC、大小写与空白规范化的单词及汉字做匹配，用加边界的字符二、三元组集合的单位向量。上下文通道只给冻结语言模型分词后的问题文本，取第 12 个解码块后的词元状态，用训练原问所有有效词元的均值中心化，去掉纯标点及特殊符号后单位化。以训练原问及原始训练独立题在各通道的文档频率加权，$w_i=1+\log((1+N)/(1+\mathrm{df}_i))$。各自求 $\sum_i w_i c_i/\sum_i w_i$，两个通道等权平均为 $s$。完整原问的词序列在查询内连续出现时取精确上界 1。缺失有效单元则拒绝。
- 每个训练独立题另加一条该编辑首个 FIT 的外框，构成 526 条负对。全局底线为所有负分数第 99 百分位，取向上顺序统计量。把同一规范化原问的编辑当一类，求满足全局底线且拒绝类内所有训练负例的最小阈值，即底线与该类负分最高值的最大值。类内无负例用底线。图像均值和四象限均在训练支持内且 $s$ **严格大于**阈值才放行。阈值达到 1 时该类拒绝，不做特判。报告原问、FIT、训练负例与无本地负例的覆盖。全体训练量先锁定。不用开发集调参。

## 2. 同一放行表下的执行对照

A 为原 MDU150，M 为 §5.81 的原主方案，保留 §5.82 既有比较。新方案、消融的放行表完全相同，R0 不重排。输入门控始终用原始请求。放行之后才辨别额外操作。

- **S** 对所有通过的请求，只把第 21 层最后一个提示位置的专家残差沿原方向调至原问范数，倍数下限 1，随后用原专家在自己的生成历史上解码。没有强制首词、割线或目标路径复核。
- **F 主方案** 普通问题与 S 相同。若请求比原问多出显式格式、计数、并列作答或条件指令，用两步读取。先由选中专家在其训练原图和原问自由生成一份证据，每位专家只生成一次，在训练阶段锁定。再将原问和这份模型回答放在证据区，当前图像和原始请求交给同一个冻结基座自由生成。第二步关闭专家残差，避免让原答案覆盖新的指令。不拼接答案，不用标准答案当证据，不设置答案前缀或词表约束。
- **C** 普通问题与 S 相同。额外指令走与 F 完全相同的第二步，证据区标为未提供，保留图像、通用说明和例子。F 减 C 识别专家证据的贡献，F 减 S 识别整个生成步骤的贡献。若只有第二个比较为正，不把改善归给编辑知识。
- 操作识别只分析输入文本，多于原问的标记包括 prefix、suffix、format、start/begin … with、delimiter、separate、both questions、in order、how many、number of、count、one/single digit、if、unless、otherwise 或对应中文表达。全体共用下面同一份非医学示例。不得靠面板分支、手工返回串、拆解测试参考或从多个已生成答案里挑选。数值测量沿用 FP16 预处理与 FP32 解码，贪心至 EOS 或 1,024 个新 token。

```text
Use the image and the supplied evidence to answer the current request. Evidence may answer only part of the request. Do not repeat the evidence unless asked. Follow the requested output format exactly. Return only the final answer.

Examples for a different picture:
Evidence: Objects are a red cup, a green book and a pen. The table is white.
Request: Prefix the table color with "Result: ".
Response: Result: white
Request: Give the number of objects as one digit.
Response: 3
Request: Give the cup color and the table color, separated by a slash.
Response: red / white
Request: If the pen is present, give the table color. Otherwise return SKIP.
Response: white
Request: If the cup is blue, give the table color. Otherwise return SKIP.
Response: SKIP

Current picture:
Evidence: {expert question and generated answer, or not supplied}
Request: {unaltered user question}
Response:
```

## 3. 评测、判据和预算

原 986 条输入及 §5.82 去掉 45 条重复回放后的 1,473 条，共 2,459 条记录，保留重复事件、R0 和 N3 来源强制口径。先冻结门控和动作，再解码，封存后联结参考、原 M 的 30 道修复和评分。对相同路由、图文、权重、首位置操作和解码合约复用有锁收据的 A 或 B 结果，改变的动作在 GPU 独立执行。旧评分仅在同一事件回答原文完全相同时复用，未知取上下界，不调用新评委。额外报告规范化精确匹配。原始评分、旧方法的所有局限保留。

1. **泛化** 原 M 相对 A 的 30 道修复必须全部保住，A 原正确题无新增损失，T0 150/150。逐题核对原事件去向。报告编辑等权 T2G、T2L 及 H，配对修复、损失、未知和封顶。
2. **保护** T2L 原正确不丢失。T2L 54，训练以外的同图独立题 123 及 N5a 121，强模糊 N5b 121，N3 冲突 101、无金标 198、相容 64，各组相对 A 的逐题平均 KL 增量不超过 0.001。固定原始请求的 Base 贪心前缀，含 EOS，比较 $\mathrm{KL}(p_{\rm Base}\Vert p_{\rm arm})$。若加入上下文，仍按相同答案 token 序号对齐。同一动作差为 0。原有 Base 序列和文本一致均无损，独立、强模糊及异病人冲突和无金标题不得新增所选或来源目标复述。单列原 8 个超限事件及去重输入，不据此选择规则。
3. **表达和组合** 不改 §5.82 五层严格评分。原问改格式 150、T2G 改格式 571、清单计数 26、同图双问 123、反转条件 44 对共 88 条。主看后三层组合的等权正确率，另报全部五层、每层和条件分支。要求 F 在后三层的点估计高于 A、S、C，至少一对条件反转或一条双问完整正确。区间下界也为正才称有统计支持。额外报告只看内容、只看结构、每组放行率和放行后表现。对原任务和新任务按来源图像配对重采样 10,000 次，种子 20261218。
4. F 满足前三条才算联合通过，不根据结果替换主方案。仅 GPU 5 和 6，每卡一进程，张量上限 46 GiB。共用一个 12 小时时钟，含重试。预计新增低于 1 GB，采用 2 GB 守卫并保留至少 8 GiB，单机严格小于 50 GB。绑定、资源或数值异常先排查，不变更口径。保留既有权重和收据，不公开原始问答、token、病例、设备路径。完成后发布实现、匿名事件、报告并补入原总结。
