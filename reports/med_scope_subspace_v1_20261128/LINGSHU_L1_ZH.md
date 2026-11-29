# Lingshu L1 Base 资格筛查

GPU 6 和 7 各处理 145 条，复用 L0 的固定模型、BF16/SDPA 与贪心解码。150 道锁定原问和 140 道官方同义改写全部自然结束。对完全一致的问句、参考及生成文本去重后，284 个载荷中 CORE 有效 284 个，未知 0 个。使用冻结方法盲合同与 gpt-6-astra medium，供应方未提供不可变评分快照。

| 事件 | CORE 正确 | CORE 错误且生成有效 | 未知 | 无效生成 |
|---|---:|---:|---:|---:|
| 原问 | 34/150 | 116 | 0 | 0 |
| 官方同义改写 | 30/140 | 110 | 0 | 0 |

表中 CORE 正确一栏使用冻结事件总数作为分母，未知单列。

原问有 **116 条**符合 Base 错误且生成有效的资格。按预设至少 40 条的门槛，L2 机制实验获得数据准入。

| 数据集 | 图像来源划分 | 问法 | CORE 正确 | CORE 错误且生成有效 | 未知 |
|---|---|---|---:|---:|---:|
| SLAKE | test | native | 0/3 | 3 | 0 |
| SLAKE | test | paraphrase | 0/3 | 3 | 0 |
| SLAKE | test+train | native | 3/25 | 22 | 0 |
| SLAKE | test+train | paraphrase | 4/25 | 21 | 0 |
| SLAKE | test+validation | native | 2/5 | 3 | 0 |
| SLAKE | test+validation | paraphrase | 0/5 | 5 | 0 |
| SLAKE | train | native | 13/48 | 35 | 0 |
| SLAKE | train | paraphrase | 10/47 | 37 | 0 |
| SLAKE | train+validation | native | 2/13 | 11 | 0 |
| SLAKE | train+validation | paraphrase | 4/12 | 8 | 0 |
| SLAKE | validation | native | 0/3 | 3 | 0 |
| SLAKE | validation | paraphrase | 1/3 | 2 | 0 |
| VQA-RAD | public_no_split | native | 14/53 | 39 | 0 |
| VQA-RAD | public_no_split | paraphrase | 11/45 | 34 | 0 |

官方同义改写相对原问的配对正确率差为 +0.00 个百分点，95% 区间[-7.97, +7.63]。纳入 140 对、121 张图，区间按图像分组重采样 2,000 次。

数据划分来自图像在上游发布数据中的归属。多划分共同归属单列，VQA-RAD 的发布 JSON 无独立 split 字段。该分层用于报告来源正确率，具体预训练暴露要由训练数据证据核实。

[L1 聚合结果](lingshu_l0/L1_RESULTS.json) · [L0 锁定与预检](LINGSHU_L0_ZH.md)
