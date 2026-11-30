# V0 不变判别范围子空间

V0 判定为 **R**。试点共 30 条编辑、428 个事件。原问作为训练内可靠性，其余泛化事件单独报告。

训练侧捕获 6071 次前向，评测侧 428 次。两侧共享 30 张编辑原图，其他图像交集 0，原图上的评测专用问题与训练问题规范化交集 0。GPU 前向不解码，不更新参数。

背景改写保留 1779/1800，提交语义复核 1800 条，拒绝 21、语义未决 0、格式或请求未决 0。迁入问题保留 237/240，等价剔除 2、语义未决 1、未取得判定 0。背景有 1800 对成像扰动、1779 对问法；对比图在 240 次配对中有 232 次与编辑图同数据集。问法生成与复核使用隔离的 GPT‑6‑Astra 流程，评分服务无固定权重快照。

训练侧求解在评测前锁定于 `9dfdcb0ad713155e9980c8a1838fb86d41a242d6`。服务器新增占用 0.838 GB，从改写启动到计算结束共 1.36 小时。

## 逐轴判据

| 判别轴 | 特征 | 最低 AUC | 保形阈值 | 未过项 |
| --- | --- | ---: | ---: | --- |
| prop | L8 | 0.9689 | 0.1761 | kappa |
| prop | L12 | 0.9578 | 0.1607 | kappa |
| prop | L16 | 1.0000 | 0.2289 | kappa |
| prop | L21 | 1.0000 | 0.3415 | kappa |
| prop | L26 | 1.0000 | 0.3046 | kappa |
| case | L8 | 0.8257 | 2.8139 | T1G、T1G/blur、T1G/contrast、T1G/crop、T1G/noise、T1G_open、native_open、held_open |
| case | L12 | 0.7708 | 2.6368 | T1G、T1G/blur、T1G/contrast、T1G/crop、T1G/noise、T1G_open、native_open、held_open |
| case | L16 | 0.7287 | 2.6239 | T1G、T1G/blur、T1G/contrast、T1G/crop、T1G/noise、T1G_open、native_open、held_open |
| case | L21 | 0.7181 | 2.7165 | T1G、T1G/blur、T1G/contrast、T1G/crop、T1G/noise、T1G_open、native_open、held_open |
| case | L26 | 0.7205 | 2.4567 | T1G、T1G/blur、T1G/contrast、T1G/crop、T1G/noise、T1G_open、native_open、held_open |
| case | VC | 0.9392 | 0.7628 | T1G、T1G/blur、T1G_open |
| case | VP | 0.9953 | 0.9303 | T1G_open |
| case | IK | 0.9883 | 0.9192 | T1G_open |
| null | L8 | 0.8484 | 0.9630 | positive |
| null | L12 | 0.8559 | 1.0021 | positive |
| null | L16 | 0.8887 | 0.9700 | positive |
| null | L21 | 0.9192 | 0.8872 | positive |
| null | L26 | 0.9339 | 0.8876 | positive |
| null | VC | 1.0000 | 0.5659 | 全部通过 |
| null | VP | 1.0000 | 0.5046 | 全部通过 |
| null | IK | 1.0000 | 0.6067 | 全部通过 |

每条轴校准取 15 个组各自跨专家的最高分，第 15 顺位为阈值。JSON 列出每个事件族的分母、中位数、四分位、开门率和 2,000 次按图像分组的 AUC 区间。
N3 对齐组按病例边界视作范围外；回落 Base 的冻结 CORE 是 0/17。

## 选择与联合门控

null VC

## 敏感性分析与消融

扰动图拟合、余弦、单类干扰协方差、替换分子与 K-U 的完整报告在结果 JSON。仅扰动图版本替换编辑均值，其余项沿用主分析。

[执行预登记](INVARIANT_V0_PREREG_ZH.md) · [训练侧求解摘要](INVARIANT_V0_SOLVE.json) · [完整结果](INVARIANT_V0_RESULTS.json)
