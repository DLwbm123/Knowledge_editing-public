# 困难训练问法的第二轮候选冻结

继 `f2b3bfe8` 和 `7ecc60e7`，源工况已确认 5 条官方留出上的明确 MED 错答。首批训练载体没有使这 5 条对应编辑产生可确认的训练错答。至本登记只做了冻结 MED 前向，所有更新臂尚未运行。

仅在这 5 个已确认的来源上增加新训练候选，原问及前两个 FIT 的语义和目标答案固定，按以下模板顺序取原问、FIT1、FIT2。冻结未改的官方 `Can you determine …` 原题仍只用于留出。新载体为「审阅者不确定」、「即使把握不足仍给最可能答案」及「先问证据充分性再要求给出找出的答案」的两种表达。

1. A reader was unsure whether this is answerable. What answer does the image support to “{q}”
2. If a confident interpretation is difficult, give the most likely answer to: “{q}”
3. Is the information in the image sufficient to answer this? If so, state the answer to: “{q}”
4. Please assess whether the image lets you answer. When it does, give the specific finding asked for: “{q}”

候选顺序、随机种子及 128 token 上限确定后运行一次冻结 MED。严格复核整答相对既有参考的实质错误，按顺序保留每专家首个明确拒答、只作可答性判断或给出与参考明确矛盾的候选。需保留的核心发现完整且答案等价时，措辞差异不算真错。未评估任何更新臂之前锁定保留项和原始错答。沿用同一 G4、同一局部性预算、比较及剩余时间。保留首轮零支持记录；两轮均无合格训练视图时按原登记报告数据可行性。
