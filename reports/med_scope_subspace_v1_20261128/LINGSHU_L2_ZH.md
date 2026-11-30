# Lingshu L2 跨骨干机制复现

三个骨干各在同一 116 条 Lingshu L1 合格原问上训练普通 CE 专家。
读入比以各骨干自身四条 FIT 为分母，读取最后提示位置。KL 使用参考答案前缀。

| 骨干 | 事件 | CORE 正确 / 已评分 | 读入比中位数 | KL 中位数 |
|---|---|---:|---:|---:|
| Lingshu | native | 116/116 | 1.0661 | 2.183 |
| Lingshu | fit | 0/0 | 1.0000 | 1.477 |
| Lingshu | holdout_modal | 66/116 | 0.5130 | 0.5464 |
| Lingshu | holdout_context | 116/116 | 0.7790 | 1.132 |
| Lingshu | independent | 71/71 | 0.2716 | 0.002597 |
| Lingshu | official_paraphrase | 63/110 | 0.7410 | 0.6569 |
| Lingshu | official_negation_uncertainty | 35/109 | 0.4901 | 0.2579 |
| Lingshu | official_numeric_perturbation | 43/105 | 0.5211 | 0.1801 |
| Lingshu | official_distractor_insertion | 74/113 | 0.7676 | 0.846 |
| Lingshu | official_unknown | 6/8 | 0.8286 | 3.23 |
| Qwen2.5-VL | native | 116/116 | 1.0404 | 4.432 |
| Qwen2.5-VL | fit | 0/0 | 1.0000 | 4.209 |
| Qwen2.5-VL | holdout_modal | 110/115 | 0.8846 | 3.896 |
| Qwen2.5-VL | holdout_context | 116/116 | 0.9608 | 4.127 |
| Qwen2.5-VL | independent | 47/71 | 0.7657 | 0.7779 |
| Qwen2.5-VL | official_paraphrase | 107/110 | 1.0051 | 4.091 |
| Qwen2.5-VL | official_negation_uncertainty | 100/109 | 0.9622 | 4.092 |
| Qwen2.5-VL | official_numeric_perturbation | 97/105 | 0.9733 | 3.343 |
| Qwen2.5-VL | official_distractor_insertion | 112/113 | 0.9846 | 4.175 |
| Qwen2.5-VL | official_unknown | 8/8 | 1.0305 | 5.001 |
| LLaVA-Med | native | 116/116 | 1.0077 | 5.442 |
| LLaVA-Med | fit | 0/0 | 1.0000 | 5.317 |
| LLaVA-Med | holdout_modal | 115/116 | 0.8251 | 4.766 |
| LLaVA-Med | holdout_context | 116/116 | 0.9467 | 5.006 |
| LLaVA-Med | official_paraphrase | 105/109 | 0.8411 | 4.603 |
| LLaVA-Med | official_negation_uncertainty | 75/102 | 0.5380 | 4.097 |
| LLaVA-Med | official_numeric_perturbation | 91/105 | 0.7336 | 3.522 |
| LLaVA-Med | official_distractor_insertion | 113/113 | 0.8758 | 4.77 |
| LLaVA-Med | independent | 36/71 | 0.3815 | 0.01925 |
| LLaVA-Med | official_unknown | 8/8 | 0.9290 | 5.325 |

模型分层、回避和图像聚类回归见结果 JSON。读入与问法系数的关联属于机制证据。

[聚合结果](LINGSHU_L2_RESULTS.json)
