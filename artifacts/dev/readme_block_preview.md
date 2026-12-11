## 核心结论（自动生成自 `artifacts/*.json`）

- **拼接实验的隐性偏差**：Criteo v2.1 由处理比例不同的子实验拼接。按交叉拟合 e(X) 校正后，visit 的 ITT = 0.709 pp、LATE = 20.11 pp；朴素组间差口径分别是 1.034 pp 与 28.75 pp，高出约 46%。
- **模型**：Valid 选出的冠军 **DragonNet** 的 Test Qini = 0.0780，500 次配对 Bootstrap + Holm 校正下显著优于 0 / 7 个对照模型（含 Response 基线，ΔQini = -0.0101）。
- **深度因果网络**：PyTorch DragonNet 与 X-Learner 的 ΔQini = -0.0051（p = 0.567）——没有显著差异；在 12 维稠密表格上，深度表征没有带来显著收益。
- **预算**：只触达 10% 用户时，冠军带来 1,265 次增量访问，Response 基线 1,047 次（+21%，e(X) 加权）。
- **百万级预算分配**：200,000 用户的拉格朗日对偶 10.2 ms 求解、预算贴合误差 8.1e-04%；流量超预期 25% 的 24 时段仿真里，静态阈值在第 20 时花光预算，在线对偶梯度拿到全知上界的 99.5%（静态 88.2%）。
- **上线**：10% 预算下冠军策略比响应模型策略的人群访问率高 +1.55%（CI 含 0），CUPAC 把所需样本量降低 33.4%（每组 913,048 人，约 37 天）。

![Qini 与 Uplift 曲线](artifacts/dev/qini_auuc_curves_test.png)

![预算效率前沿](artifacts/dev/budget_frontier_criteo.png)

![24 时段在线 Pacing](artifacts/dev/online_pacing_simulation.png)

