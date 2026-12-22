# UpliftOpt：预算有限时，补贴该发给谁、发哪种

预算有限，每人最多收到一种优惠，发出去就收不回来。这个项目把整件事从头做到尾：
**先从随机实验里估计每个人的增量，再在总预算内给每个人确定一个动作，最后保证花钱不出错。**

| 做成了什么 | 结果 | 用的数据 |
|---|---|---|
| 少发七成，效果基本不变 | 只触达 30% 的人，就拿到全量投放 97% 的增量（95% 区间 94%–102%），是随机触达的 3.2 倍 | 1,398 万行真实广告随机实验 |
| 预算很紧时更会挑人 | 只能触达 10% 时，增量模型拿到全量投放 81% 的增量，按响应率排序只有 66%；整体排序显著更好，ΔQini +0.0112 | 同上，10% 一档是探索性结果 |
| 在总预算内分配多种优惠 | 增量比分群规则多约 21%，20 次独立重复全部更好 | 五种动作的半合成数据 |
| 算得快 | 一百万人从约 4 秒降到约 0.4 秒，名单逐人一致 | 合成输入，单机实测 |
| 花钱不出错 | 1,850 份正式名单零超支；并发、崩溃、重复请求都不会重复扣费 | 半合成与合成输入 |

**边界**：成本都是模拟值，没有上线，不推断真实利润。触达 30% 时，按响应率排序也能拿到约 97%，两者差值的区间跨 0，所以这一档的效果来自“挑人发”，不能归功于增量模型（[数据表](reports/v4/real_data/coverage.csv)）。

**从哪里看起**：[多种优惠怎么分配](#多种优惠的预算分配v4) · [求解器怎么提速 10 倍](docs/v4/solver_speed.md) · [真实数据完整报告](reports/causal_uplift_report.md) · [怎么运行](#快速开始)

## 整体流程

真实数据主线用 **Criteo Uplift v2.1**（1,398 万行广告随机实验，处理组 85%、对照组 15%）和 **Hillstrom**（6.4 万行三臂邮件随机实验）：
检查随机化并校正 → 拦截会泄漏答案的特征 → 比较八种模型（响应率基线、元学习器、因果森林、DragonNet）→ 在验证集上选定并冻结 →
手写 Qini 与配对 Bootstrap 评价 → 预算分配与 24 时段投放仿真 → 设计线上实验。

```mermaid
flowchart LR
    A["RCT 审计<br/>SRM · SMD/KS<br/>ITT vs IV-LATE<br/>e(X) 加权校正"] --> B["causal_guard<br/>拦截 exposure / 结果列 / ID<br/>联合分层切分"]
    B --> C["建模<br/>Response 基线 · S/T/X/DR/IPW-TO<br/>Causal Forest · DragonNet"]
    C --> Z["验证集决策并冻结<br/>模型 · 预算 · 基线 · 协变量<br/>决策哈希 + 输入指纹"]
    Z --> D["评估<br/>手写 Qini / AUUC / Uplift@K<br/>2,000 次配对 Bootstrap + Holm<br/>e(X) 加权效应量"]
    D --> E["人群画像<br/>高/中/低/负增益<br/>代理决策树"]
    D --> F["预算决策<br/>效率前沿 · Hillstrom 多臂 LP<br/>百万级对偶 · 24h 在线 Pacing"]
    F --> G["上线验证<br/>e(X) 加权策略价值<br/>CUPAC 样本量 · 灰度门禁"]
```

<!-- RESULTS:START -->
## 核心结论（自动生成自 `artifacts/*.json`）

> 在已观察过的 Criteo 测试样本中，X-Learner 相对 Response 的 Qini 差为 +0.0112（Holm 校正后显著）。冻结触达人数比例为 30% 时，两种策略的全体访问率差经 Hájek 估计为 +0.0047 个百分点，95% 置信区间 [-0.0228, +0.0322]，区间跨 0；DR 估计为 +0.0030 个百分点，95% 置信区间 [-0.0187, +0.0247]，区间跨 0。当前证据不足以确认该预算下的策略提升。10% 触达的结果是探索性的，需要独立样本复验。

- **效应量对调整方法敏感**：公开样本上 visit 的朴素组间差为 1.034 pp，用交叉拟合 e(X) 加权后为 0.749 pp（由朴素改为加权下降 27.6%；反过来朴素值比加权值高 38.0%），LATE 分别为 28.70 pp 与 21.24 pp。结论对协变量调整敏感，偏差来源与原始业务效果仍不确定：Criteo 说明公开数据经过非均匀子抽样，原始增量水平无法从中推出（[数据卡](https://huggingface.co/datasets/criteo/criteo-uplift)）。
- **模型**：Model Valid 上冻结的冠军 **X-Learner** 的 Test Qini = 0.0965（未加权口径），2000 次配对 Bootstrap + Holm 校正下显著优于 6 / 7 个对照模型（含 Response 基线，ΔQini = +0.0112）。
- **深度因果网络**：PyTorch DragonNet 与 X-Learner 的 ΔQini = -0.0008（p = 0.724）——没有显著差异；本次数据、模型和训练配置下未观察到显著的 Qini 优势。
- **预算**：在冻结的 30% 触达预算下，冠军带来 20,973 次增量访问，Response 基线 20,892 次（e(X) 加权，相对不投放的增量；与开头的全体访问率差是两种自归一化估计，有限样本中不严格相等）。
- **百万级离散分配**：2,795,919 用户的对偶阈值分配函数耗时 248.5 ms（不含训练与预测），可行解与对偶上界的相对差距 1.2e-05%；24 时段仿真中在线对偶梯度的预测价值为事后离线基准的 98.7%（静态 88.0%），这是特定仿真场景下的相对表现，理论最优性与真实投放收益需分别验证。
- **证据边界**：探索性扫描（10%、20%、30%、50%）中相对差最大的是 10% 预算（+0.095 pp，相对 +2.09%，CI 不含 0）；它是在 Test 上从多个预算里挑出的最大值，幅度存在选择偏差，只能作为冻结策略后独立复验的候选。以上均为离线估计；这份 Test 在 V1 中已被看过，本次结果只说明隔离后能复现，确认性结论需要新数据或预先设计的线上实验。
- **排序优势为什么没有体现为可确认的收益**（分析 `fabac3b7161f1c71`）：冻结的 30% 触达人数预算下，两种策略各自换掉约 16.1 万人（选中名单重合 80.8%）。换入人群的估计增益约 172 次访问，放弃人群原本约 88 次，净 +84 次，人均增益差 +0.052 pp（95% CI [-0.337, +0.429]，跨 0）。
- **同一资金上限的回顾性对照**（分析 `fd62d15143dc5869`）：成本与单位访问价值都是模拟假设（V = 3 / 次访问）。预先写定的参考对照是独立随机成本、资金上限为全员触达总成本的 30%（不是触达人数比例），按 增益/成本 与按 响应/成本 选人的离线净收益差为每千名候选人 +0.12（批次级配对 Bootstrap 95% CI [-0.50, +0.76]，区间跨 0）。它不替换上面的冻结主结果。

![Qini 与 Uplift 曲线](artifacts/qini_auuc_curves_test.png)

![预算效率前沿](artifacts/budget_frontier_criteo.png)

![24 时段在线 Pacing](artifacts/online_pacing_simulation.png)

<!-- RESULTS:END -->

## 多种优惠的预算分配（V4）

主线回答“该触达谁”。这一部分回答下一个问题：有多种互斥的优惠，预算和价格还会变，怎样用同一个模型给出总花费不超预算的逐人名单。

**方案**：神经网络预测每种动作的效果，整数求解器在总预算内给每人确定一个动作。预算变了只重算名单，不用重新训练。

![各预算档相对不发的增量](reports/v4/full/v4f01-r1/figures/budget_value.png)

- **效果**：8% / 22% / 40% 三档预算平均，每千人比按两个特征分四组的规则多 6.5 个事件（[对照表](reports/v4/full/v4f01-supplement/baseline_vs_rules.csv)），已达到理论最优的约 96%–98%。
- **速度**：预算有约束时，旧求解器每试一个价格都要把所有人重算一遍。改成只重算还可能改变选择的人后，一百万人约 0.4 秒，正式名单与旧求解器逐人一致（[做法与证据](docs/v4/solver_speed.md)）。
- **不超支**：花费用独立的整数运算复核。本地账本支持预览、承诺、取消和重排，已承诺的不会重复扣费。
- **评价可信**：先冻结规则，再封存名单，最后由独立进程读取真值；签收、名单、权重、成本表或用户 ID 有一项对不上就拒绝（[篡改测试](tests/v4/test_m6_tamper.py)）。v4f01 运行时，成本表的核对晚于读取真值，哈希全部一致，事后已修正顺序。

数据是 Criteo 特征的五臂半合成，效应由公式生成。与规则的比较是评价之后补做的，没有预先登记。

### 试过但没有采用的做法

把预算直接放进训练目标，理论上更贴近最终决策。正式评价（20 个独立重复，每千人）显示它没有带来提升，所以保留了更简单的方案。表中最后一行另外说明，多种优惠确实比只发一种好：

| 比较 | 差值 | 95% 区间 | 判定 |
|---|---|---|---|
| **主比较**：MB-Gap（多预算 + 一致性项）− B4-Neural（采用的方案） | -0.0121 | [-0.0334, +0.0093] | 证据不足 |
| MB − D1-30 | -0.1415 | [-0.2174, -0.0656] | 显著为负；两者的 α 不同，不能归因于多预算训练 |
| MB-Gap − MB | -0.0103 | [-0.0223, +0.0017] | 证据不足；一致性项几乎没有触发，机制没有真正被检验 |
| MB-Gap − 只用一个付费动作 | +17.9983 | [+17.8732, +18.1234] | 支持；对照在较高档位花不完预算 |

之后还做过两次小规模探索，都没有达到事先写定的标准，已停止：[自动调整训练温度](reports/v4/explore/fidelity_dev/report.md)、[用真实网约车订单估计加价影响](reports/v4/ridehail/retry.md)。

**继续阅读**：[正式报告](reports/v4/full/v4f01-r1/report.md)（修订 r1，只改表述、数字不变；[原版](reports/v4/full/v4f01/report.md)保留）· [负结果清单](reports/v4/full/v4f01-r1/negative_results.md) · [模型卡](reports/v4/full/v4f01-r1/model_card.md) · [协议](docs/v4/protocol.md) · [与 DFCL、Bi-DFCL、多臂 Qini 的差异](docs/v4/related_work.md) · [上一版 V3.1](reports/v3/)

```bash
bash scripts/v4_ci.sh                                                  # 不需要数据：V4 测试、烟测全链、篡改反例
python scripts/run_v4.py --mode smoke --run-id s01 --through M9        # 只跑烟测全链（纯合成，数字不得引用）
python scripts/v4_solver_ab.py                                         # 新旧求解器对比
```

正式运行的目录（权重、逐人名单、访问日志）只留在本地，仓库里只有源码、协议和汇总报告。完整重跑命令见报告第 11 节，正式评价必须先由负责人签收。

## 快速开始

```bash
conda env create -f environment.yml
conda activate uplift
pytest -v
bash scripts/run_all.sh --smoke
```

数据获取见 [scripts/download_instructions.md](scripts/download_instructions.md)（含 sha256 校验）。Criteo Uplift v2.1 按 CC BY-NC-SA 4.0 发布（仅限非商业用途），引用：Diemert et al., *A Large Scale Benchmark for Uplift Modeling*, AdKDD @ KDD 2018；数据说明与勘误见 [Criteo AI Lab](https://ailab.criteo.com/criteo-uplift-prediction-dataset/)，非均匀抽样说明见 [数据卡](https://huggingface.co/datasets/criteo/criteo-uplift)。放好后：

```bash
bash scripts/run_all.sh --dev
python experiments/08_robustness.py --dev
bash scripts/run_all.sh --full
bash scripts/run_analyses.sh --full
```

`run_all.sh` 依次运行 01 → 02 → 02b（验证集决策并冻结）→ 03–07 → 报告 → 运行清单 → 产物一致性门禁，任一步失败立即停止。`08_robustness.py` 是稳定性附录，默认只在 `--dev` 上运行。`run_analyses.sh` 在已有父运行上运行 09 与 10，接受两份分析、重建报告，并发布归档快照、核对副本。

不想重新训练时：只核验已提交的产物，或复用冻结预测重算 09 与 10，命令见[报告第 9 节](reports/causal_uplift_report.md)的三条复现路径。其中的快照核验（`--verify-snapshot`）会比对 README，请先切到 V2 发布时的提交：`git checkout cbefca2`。

每个脚本自行定位项目根目录，无需设置 `PYTHONPATH`。依赖的实际版本见 [requirements.txt](requirements.txt)。
只想补训练 DragonNet、复用其余模型已落盘的预测分时：`python experiments/02_baseline_vs_uplift.py --full --models dragonnet`。

## 三档运行规模

| 模式 | Criteo 样本 | Bootstrap | 因果森林训练行数 | DragonNet | 产物目录 | 数据要求 |
|---|---|---|---|---|---|---|
| `--smoke` | 5 万（按 treatment×visit×conversion 联合分层） | 100 | 2 万 | 3 轮，批 1,024 | `artifacts/smoke/` | 缺真实数据时自动用合成夹具并打 `SYNTHETIC_DO_NOT_REPORT` 标记 |
| `--dev` | 100 万 | 2,000 | 20 万 | ≤ 20 轮，批 8,192 | `artifacts/dev/` | 仅真实数据 |
| `--full` | 全量 13,979,592 | 2,000 | 100 万（分层子抽样，耗时如实记录） | ≤ 20 轮，批 8,192 | `artifacts/`、`reports/` | 仅真实数据，核对官方行数与可用内存 |

每阶段耗时、峰值内存、硬件与包版本写入 `run_meta.json`；`manifest.json` 记录数据来源、代码版本、环境、冻结策略与全部产物的指纹。正式报告只由 `--full` 的真实数据产物生成；smoke / dev 生成 `artifacts/<mode>/report_preview.md` 预览，合成数据生成的预览开头有明确标注。V1 报告（策略冻结之前）保留在 [reports/archive/](reports/archive/causal_uplift_report_v1.md) 作对照。

## 流程

| 脚本 | 内容 | 主要产物 |
|---|---|---|
| `01_rct_audit_and_split.py` | SRM、12 特征 SMD/KS、朴素与 e(X) 加权的 ITT / Wald LATE（95% CI）、依从者分解；稳定 `row_id`，按 `treatment*2+visit` 联合分层切分 Train / Model Valid / Policy Valid / Test = 60 / 10 / 10 / 20；Hillstrom 三臂审计 | `rct_audit.json`、`splits.json`（各段各臂人数、正例数、成员与顺序哈希）、`rct_balance_smd_ks.png`、`rct_itt_vs_late.png` |
| `02_baseline_vs_uplift.py` | Model Valid 调参与早停的 LightGBM 底座；5 折交叉拟合 μ0/μ1/e（随预测分一起落盘，预测文件不含标签）；Response、S、T、X、DR、IPW-TO、Causal Forest、DragonNet；conversion 消融；Hillstrom 每臂 X-Learner；`--models` 增量训练（按 row_id 与特征指纹校验对齐） | `model_training.json` |
| `02b_select_and_freeze.py` | 只读验证集：Model Valid 选冠军；Policy Valid 定预算（fixed 模式取配置）、CUPAC 协变量、Hillstrom 参照臂、校准与画像阈值；写入决策哈希与 data / splits / config / model / code 指纹 | `policy/<run_id>/frozen_policy.json`、`selection_log.csv` |
| `03_evaluation_and_bootstrap.py` | 校验冻结策略后读取 Test； Qini / AUUC（排序口径）与 e(X) 加权的 Uplift@K、10 分位表；2,000 次配对 Bootstrap + Holm（报告蒙特卡洛误差）；加权 Qini 稳健性；conversion 方差对比 | `evaluation_summary.json`、`model_comparison.csv`、`qini_auuc_curves_test.png`、`uplift_deciles_test.png`、`bootstrap_ci_forest.png` |
| `04_segment_profiling.py` | 高 / 中 / 低 / 负增益分群（预测 vs e(X) 加权实测；切点在 Policy Valid 上冻结）、描述性四类型（自然响应用 μ0(X)，经典名称只作类比）、响应模型补贴浪费（Top-K 按比例分摊并列）、Policy Valid 上拟合的代理决策树 | `segment_profile.json`、`segment_uplift.png`、`segment_feature_heatmap.png` |
| `05_budget_optimization.py` | e(X) 加权预算前沿（增量 / ROI / iCAC）、V×C 敏感性、Hillstrom 多臂 LP vs 贪心 vs 对偶、百万级拉格朗日对偶（含精确 LP 交叉验证）、24 时段在线 Pacing（静态 / 在线对偶梯度 / PID / 全知上界） | `budget_optimization.json`、`budget_frontier_criteo.png`、`online_pacing_simulation.png`、`lp_allocation_hillstrom.png`、`sensitivity_*.png` |
| `06_online_ab_plan.py` | 冻结预算下的主结果（e(X) 加权 Hájek，与 5.1 节交叉断言）、探索性预算扫描（单列，不替换主结果）、MDE 样本量与天数、CUPED（CUPAC）与 2000 次仿真、灰度门禁参数 | `ab_plan.json`、`ab_sample_size_cuped.png` |
| `07_policy_evaluation.py` | 同一对冻结策略上 DM / Hájek / DR（AIPW）并列，两种绝对增量口径对账；重叠性、加权前后 SMD、ESS、决策不一致人群、倾向模型（常数 / 逻辑回归 / LightGBM）× 裁剪敏感性、同一权重下的 ITT / 曝光一阶段 / Wald；线性化区间与配对 Bootstrap（重算切点 / 固定阈值）区间对照 | `policy_evaluation.json`、`policy_value.csv`、`estimator_reconciliation.csv`、`propensity_sensitivity.csv`、`policy_value_bootstrap.csv`、`policy_value_estimators.png` |
| `08_robustness.py` | 稳定性附录（默认 `--dev`）：只换训练种子 / 只换切分种子各 5 次，冠军频次、冻结预算下 Hájek 与 DR 差值范围、Qini 均值与标准差、Top-B% 人群重合度；同一轮内固定 X / T / DR-Learner 与轮次冠军分别对 Response 的对照 | `robustness.json`、`seed_summary.csv`、`robustness_seeds.png` |
| `09_policy_gap.py` | 只读分析：把同人数策略的 DR 差拆成“B 新增用户的增益”减“B 放弃用户的增益”，与 `dr_pair` 和 `policy_value.csv` 对账；换入 / 换出区间用重算切点的配对 Bootstrap | `analysis/<analysis_id>/policy_gap.csv`、`switch_groups.csv`、图 |
| `10_monetary_budget.py` | 只读分析：同一资金上限下 r、τ̂、r/c、V·τ̂/c 四种规则 × 四种成本场景 × 四档预算；共用逐用户整数成本、并列哈希与补齐逻辑；参考对照在 `configs/monetary_analysis.yaml` 预先写定，批次级 Bootstrap 每轮重算资金上限与选择边界 | `analysis/<analysis_id>/monetary_*.csv`、`cost_diagnostics.csv`、`value_sensitivity.csv`、图 |

## 关键工程设计与方法取舍

- **防穿越**：`src/data/causal_guard.py` 在每个特征矩阵入模前拦截 `exposure`、非目标结果列、处理变量（S-Learner 显式放行）、ID 类列，并检查白名单（仅 f0–f11）与“改名穿越”。`exposure` 只在 `01` 的 LATE 估计中出现。
- **不平衡 T/C 的数学口径**：Qini 用比例缩放 `G(k) = Y_T(k) − Y_C(k)·N_T(k)/N_C(k)`；转换结果用 `Y* = Y(T−e)/(e(1−e))`；单测证明零效应下未缩放公式会给出约 0.7·k 的虚假增量、朴素 50/50 标签在 e=0.85 时有偏。
- **子实验拼接与加权口径**：Criteo 的 12 个特征 |SMD| 均 < 0.05，但都在超大样本下统计显著，交叉拟合倾向模型也显示处理概率随 X 有微弱变化。Criteo 官方说明数据由多个增量实验拼接而成，一种可能的解释是各实验的处理比例不同（官方未公布，无法直接核实）。全报告的效应量（ITT/LATE 校正值、Uplift@K、分位表、人群画像、预算前沿、策略价值）以交叉拟合 e(X) 加权、各臂自归一化的 Hájek 估计为主口径并列出朴素值；排序指标 Qini / AUUC 沿用标准未加权定义，另给加权版作稳健性。加权值同样不是已知真值：公开数据经过非均匀子抽样，原始增量水平无法从中推出。
- **交叉拟合**：X / DR / IPW 的伪结果全部来自 5 折 OOF 的 μ0、μ1、e；用纯噪声 + 极易过拟合的树验证 OOF 预测与自身标签无关。
- **隔离与冻结**：调参、早停（DragonNet 也按损失而非 Qini 早停，避免与冠军选择共用同一指标）与冠军选择只用 Model Valid；预算、基线、CUPAC 协变量、Hillstrom 参照臂、校准、成本档与画像阈值只用 Policy Valid。`02b` 把这些决策连同输入指纹写进 `frozen_policy.json`，03–06 启动时重算指纹并校验决策哈希，不匹配即中止；冻结前读取 Test 标签会被拒绝，同一 run_id 不允许写入不同决策。预测文件不含标签，评估时按 `row_id` 一对一合并。
- **并列得分**：所有分位 / Top-K 计算都把跨越切点的并列组按比例分摊（等价于随机打散的期望），结果与数据行序无关；按行序打破并列会在 IPW-TO 这类大面积并列的预测上“制造”虚假的 Sleeping Dogs（有专门单测）。
- **Bootstrap 加速**：指标在预排序上用重抽样计数作权重，O(n) 完成一次重抽样，与按下标重抽样逐位一致（有单测）；全量 Test（约 280 万行）× 8 模型 × 2,000 次，并报告 p 值与 CI 端点的蒙特卡洛误差；策略价值另有重算切点的配对 Bootstrap。
- **DragonNet**：共享表征 + Q0/Q1/倾向三头 + 靶向正则；预处理只在 Train 拟合；MPS / CUDA / CPU 自动选择；`--models dragonnet` 增量训练前校验已存预测分与当前切分逐行对齐。PyTorch 取自 conda-forge，与 LightGBM 共用同一个 OpenMP 运行时（pip 版 torch 自带的 libomp 会与之冲突）。
- **离散分配与最优性证书**：按 v/c 装满预算不保证净收益最优（两用户反例见 `tests/test_optimality.py`）。二分 λ 后按 (v/c, 原始得分) 补齐，放不下的用户跳过、后面更便宜的仍会考虑；再在阈值附近做只会变好的单点替换。每次分配都报告可行解下界、拉格朗日对偶上界 U(λ) = λB + Σmax(0, v − (1+λ)c) 与差距，并在子样本上用 HiGHS 混合整数规划求精确最优作基准；成本以整数最小货币单位计。
- **Pacing 与压力测试**：在线配速的目标曲线取参考日的历史花费占比而非流量占比；对照基准是“事后离线可行解”而非理论最优。另做 12 个场景 × 30 次的压力矩阵（流量 ±、质量峰值移动、成本突增、预测噪声、空时段、并列、无正收益），所有轮次硬预算不破。流量 / 质量 / 成本构造全部在 `config.yaml` 中声明，是方法层面的仿真。
- **数据来源与缓存**：首次读取原始文件时计算 SHA256 并与配置核对；Parquet 缓存旁写来源清单（原始文件哈希、预处理版本、列顺序与类型、缓存自身哈希），清单缺失或来源变化时停止复用并重建。
- **实验规划**：样本量从业务最低值得上线的提升（`ab.min_worthwhile_rel`，需业务方确认）倒推，基准率取 Policy Valid；无降方差 / 保守 / 验证集估计三种方差情景；天数向上取整；预定 O'Brien-Fleming 中期分析并放大最大样本量；灰度比例、组内触达比例与全局留出分开记录。离线点估计只作敏感性场景。
- **归档与分析身份**：`parent_run_id` 沿用冻结策略编号；新增分析的 `analysis_id` 由父运行、决策哈希、独立配置、分析代码与输入文件共同决定，写入 `analysis/<analysis_id>/`，同一编号内容不同即报错。报告只读取显式接受的分析，登记按父运行隔离（`analysis/accepted/<run_id>/<decision_sha256>.json`）：换父运行后从空登记开始，旧登记保留，损坏的条目直接报错。`scripts/archive_run.py` 重算全部产物哈希、核对冻结策略与报告图片后原子发布快照，并逐个核对归档目录里的实际副本，通过后才更新指针。仓库只提交清单 `snapshot.json`，副本留在生成归档的机器上：`--verify-snapshot` 用清单核对工作区，`--verify-copy` 核对副本。
- **模拟成本跟着用户走**：独立随机成本按 `row_id` 排序确定接收位置、按 `row_id` 与种子的稳定哈希确定来源，同一用户在任意输入行序下得到相同成本与投放决定（V2.1 按行位置分发，换序会改变结果；冻结的 Test 已按 `row_id` 排序，所以历史数值不受影响）。
- **持续集成**：`.github/workflows/ci.yml` 在 PR 上安装环境、跑单测、跑无原始数据的合成 smoke 全流程（01–07、09、10、接受分析、重建报告、两次发布并核对副本），并用 `scripts/check_artifacts.py` 核对 run_id 一致与合成数据标注。
- **因果森林**：全量下按 (T, Y) 分层子抽样 100 万行（约 12% 的训练集）训练，并在 25 万 / 50 万行上计时给出缩放曲线；conversion 消融不训练因果森林（`modes.*.secondary_cf`）。
- **多臂 LP 用 Hillstrom**（真实三臂数据），成本与毛利率为 `config.yaml` 中的显式假设。
- **响应模型**只在处理组上拟合 P(Y=1 | X, T=1)，模拟“按历史已触达用户转化率打分”的常见业务基线。
- **econml 并行**：所有入口统一设 `OMP_WAIT_POLICY=PASSIVE`，避免 LightGBM 的 OpenMP 自旋等待抢占 econml 的 joblib 并行（受控对照见 `artifacts/engineering_benchmark.json`）。
- **Criteo 下载源**：官方 `go.criteo.net` 重定向到的 Azure Blob 可能 SSL 握手失败，可改用 Criteo 官方 HuggingFace 账号发布的同一文件，sha256 一致（见下载说明）。

## 测试

```bash
pytest -v
```

| 文件 | 覆盖 |
|---|---|
| `test_causal_guard.py` | exposure / 交叉结果列 / treatment / ID 列拦截，白名单、改名穿越，联合分层切分零重叠且比例一致 |
| `test_uplift_metrics.py` | 手算小例、端点恒等式、85/15 下随机 Qini≈0、未缩放公式的偏差、完美排序 = 1、并列得分与行序无关、Uplift@K、分位表与 Spearman（对照 scipy）、e(X) 加权口径（常数 e 退化、子实验拼接下无偏）、加权快速路径 = 下标重抽样、配对检验、Holm |
| `test_rct_audit.py` | Wald LATE 恢复已知依从者效应、ITT = 依从率 × LATE、朴素曝光比较的偏差、依从者分解恒等式、加权 ITT / LATE 校正子实验拼接、交叉拟合 e(X)、SRM、分层抽样 |
| `test_meta_learners.py` | IPW 转换结果无偏且朴素标签有偏、DR 双稳健、分层折、交叉拟合不记忆自身、X / DR 能恢复异质性 |
| `test_deep_uplift.py` | DragonNet 输出维度与数值有效、靶向正则的梯度流（ε 与倾向头）、预处理只用 Train 统计量、合成数据上恢复异质性排序 |
| `test_ab_design.py` | 常数 p 的 HT 有偏、e(X) 加权 Hájek 无偏；无负效应时策略价值不高于全部触达；增量分解一致；线性化 SE；并列得分按比例分摊；无收益 / 负收益不给出预计天数、整天向上取整、分流变化、O'Brien-Fleming 常数与放量计划 |
| `test_policy_isolation.py` | 删除 Test 文件后仍能完成选择；反转 Test 标签、调换 Hillstrom 两臂结果后决策哈希、冠军、预算、协变量、参照臂不变；冻结前读取 Test 被拒绝 |
| `test_policy_registry.py` | 篡改决策、解锁、版本不符、同一 run_id 写入不同决策、冻结后改配置或替换模型输出，均明确报错 |
| `test_prediction_alignment.py` | 调换两位 T / visit / conversion 相同的用户：旧的三列标签检查放行，row_id 与特征指纹检查拦截；标签按 row_id 合并 |
| `test_policy_ties.py`、`test_report_consistency.py` | 并列分摊与行序无关、Hillstrom 参照臂只看验证集；主预算 30%、扫描最佳 10%、主效果为负时报告仍以 30% 为主 |
| `test_dr_policy.py` | 方案中的微型手算例；自比为 0、交换变号、全投 − 全不投 = AIPW；仅倾向正确 / 仅结果正确 / 两者正确时平均偏差≈0 且覆盖率达标，两者都错时显著有偏；非法输入与无观测支持时拒绝估计；加权 SMD 与一阶段 |
| `test_optimality.py` | 两用户反例（阈值法选 A、替换后得 B、MILP = 0.039）；40 个随机小问题上 可行解 ≤ 枚举最优 ≤ 对偶上界；零预算、无正收益、同成本最优、极端成本比、跳过补齐与逐个判断一致、非法输入 |
| `test_policy_gap.py` | 四组权重和为 1、换入 = 换出质量、与 `dr_pair` 对账、自比为零、交换变号、并列与换序、Bootstrap = 展开副本、缺少逐行预测时列清单并拒绝产出 |
| `test_monetary_policy.py` | 分配器与逐个判断的参考实现一致、重抽样计数 = 连续副本、成本场景档位与总额相同、固定成本不改变排序、预算边界与非法输入、严格配置校验、反转并打乱 Test 标签后名单逐行不变；换序后每个用户的成本与入选在 8 个成本向量 × 4 规则 × 4 预算下完全一致；行标识为空、重复或长度不符即拒绝；缺预测、切分或输入被改时中止复算且原结果不变 |
| `test_archive_run.py` | 改一个字节或删图即失败且旧快照与指针不变、重复归档幂等、新内容得到新快照；仅有清单的目录补齐副本，副本缺失、损坏或复制中断时报出路径并保留现场；先后两个父运行的登记互不混用，外来或被改动的分析被拒绝且登记、指针、快照逐字节不变 |
| `test_data_provenance.py` | 缓存来源清单写入与复用；清单缺失、原始文件变化、预处理版本变化、缓存被改动时停止复用；原始文件哈希不符时拒绝 |
| `test_budget_allocator.py` | LP 满足预算与单客约束且 ≥ 贪心、LP 严格优于贪心的反例、对偶与 LP 一致、只发正收益、IPW 策略价值无偏、加权前沿无偏、PAVA、样本量公式与 CUPED |
| `test_pacing.py` | 对偶解预算贴合 < 0.1%（含大面积并列）、不劣于等成本排序、Pacing 预算硬约束永不突破、流量超预期时静态阈值提前耗尽而在线对偶 / PID 撑到晚高峰；零预算、空时段、低流量、成本突增、全部并列、无正收益、目标曲线全零时不超预算且无 NaN |
