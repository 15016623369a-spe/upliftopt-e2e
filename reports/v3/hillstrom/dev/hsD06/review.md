# 冻结评审 · hillstrom/dev/hsD06

数据标签 **RETROSPECTIVE**，成本标签 SIMULATED_COST。协议哈希 `399df3d270e324fb`，冻结哈希 `b6b0d25a9d0248f6`。

- **验证结果**：M0 PASS，M1 PASS，M2 PASS，M3 PASS，M4 PASS，M5 PASS，M6 PASS；矩阵 1 个单元，状态 {'OK': 6}。
- **锁定候选**：B4 = B4-Tree/dr_regression，P1 = T1_eta0.01，D1 = T0.05_alpha1（StopGrad 成对）。
- **单臂退化**：1 份 Select 名单只用一个付费臂（P1）。
- **精度（规划，Select 3200 人，50 次配对重抽样）**：主比较 D1−B4 点估计 +0.07/千人，SE 7.35，MDE≈20.6；Test 12800 人。
- **预算**：主情景 S0，q=30%；Select Bmax 38400，B 11520。30% 指资源份额，不等于触达率。
- **实用阈值 δ**：默认未设，不判断商业意义。
- **预计资源**：M6 用时 2.46 s；M7 Bootstrap 预估 244.8 s。
- **待决事项**：**H3**：Hillstrom 旧 Test 本轮首次回放前，需负责人确认本冻结单（确认记录绑定协议哈希与运行 ID）。

Select 结果只用于选择与诊断，不是独立证据。冻结后任何变更都须新建运行。
