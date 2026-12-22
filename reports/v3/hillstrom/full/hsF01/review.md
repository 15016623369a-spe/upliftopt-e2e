# 冻结评审 · hillstrom/full/hsF01

数据标签 **RETROSPECTIVE**，成本标签 SIMULATED_COST。协议哈希 `44eb5700e0223186`，冻结哈希 `b236716f3f02a119`。

- **验证结果**：M0 PASS，M1 PASS，M2 PASS，M3 PASS，M4 PASS，M5 PASS，M6 PASS；矩阵 16 个单元，状态 {'OK': 90, 'EVAL_ONLY': 6}。
- **锁定候选**：B4 = B4-Neural，P1 = T1_eta0.01，D1 = T0.2_alpha0.1（StopGrad 成对）。
- **单臂退化**：9 份 Select 名单只用一个付费臂（B4, B4-Neural, D1-Implicit, D1-StopGrad, P1）。
- **精度（规划，Select 3200 人，50 次配对重抽样）**：主比较 D1−B4 点估计 +1.85/千人，SE 3.54，MDE≈9.9；Test 12800 人。
- **预算**：主情景 S0，q=30%；Select Bmax 38400，B 11520。30% 指资源份额，不等于触达率。
- **实用阈值 δ**：默认未设，不判断商业意义。
- **预计资源**：M6 用时 111.8 s；M7 Bootstrap 预估 341.4 s。
- **待决事项**：**H3**：Hillstrom 旧 Test 本轮首次回放前，需负责人确认本冻结单（确认记录绑定协议哈希与运行 ID）。

Select 结果只用于选择与诊断，不是独立证据。冻结后任何变更都须新建运行。
