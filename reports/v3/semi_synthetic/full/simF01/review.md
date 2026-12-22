# 冻结评审 · semi_synthetic/full/simF01

数据标签 **SEMI_SYNTHETIC**，成本标签 SIMULATED_COST。协议哈希 `c6ff70015ab76876`，冻结哈希 `088cbdfff06b6d55`。

- **验证结果**：M0 PASS，M1 PASS，M2 PASS，M3 PASS，M4 PASS，M5 PASS，M6 PASS；矩阵 18 个单元，状态 {'OK': 108}。
- **锁定候选**：B4 = B4-Tree/probability，P1 = T0.5_eta0.01，D1 = T0.05_alpha0.1（StopGrad 成对）。
- **单臂退化**：0 份 Select 名单只用一个付费臂。
- **精度（规划，Select 50000 人，50 次配对重抽样）**：主比较 D1−B4 点估计 -0.57/千人，SE 1.63，MDE≈4.6；Test 200000 人。
- **预算**：主情景 S0，q=30%；Select Bmax 2000000，B 600000。30% 指资源份额，不等于触达率。
- **实用阈值 δ**：默认未设，不判断商业意义。
- **预计资源**：M6 用时 1582.96 s；M7 Bootstrap 预估 5416.0 s。
- **待决事项**：无（半合成冻结后可独立评估；H3 只针对 Hillstrom 旧 Test）。

Select 结果只用于选择与诊断，不是独立证据。冻结后任何变更都须新建运行。
