# 数据获取说明

两个数据集都放在 `data/raw/`（已在 `.gitignore` 中，禁止提交）。

```text
data/raw/
├── criteo-research-uplift-v2.1.csv.gz   # 311,422,618 字节，13,979,592 行
└── Hillstrom.csv                        # 约 3.9 MB，64,000 行
```

## 1. Criteo Uplift Prediction Dataset v2.1（主数据集）

来源：Criteo AI Lab，论文 *A Large Scale Benchmark for Uplift Modeling*（Diemert et al., AdKDD 2018）。许可证 CC BY-NC-SA 4.0。

官方链接（重定向到 Criteo 的 Azure Blob）：

```bash
curl -fL -o data/raw/criteo-research-uplift-v2.1.csv.gz http://go.criteo.net/criteo-research-uplift-v2.1.csv.gz
```

如果 Blob 握手失败（本项目构建时就遇到过 `SSL_ERROR_SYSCALL`），改用 Criteo 官方 HuggingFace 账号发布的同一文件：

```bash
curl -fL -o data/raw/criteo-research-uplift-v2.1.csv.gz https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz
```

下载后校验（与 `configs/config.yaml` 中的 `data.criteo.sha256` 一致）：

```bash
shasum -a 256 data/raw/criteo-research-uplift-v2.1.csv.gz
# 2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc
```

列：`f0`–`f11`（处理前匿名特征）、`treatment`（85% / 15%）、`exposure`（处理后变量，仅用于 LATE）、`visit`、`conversion`。
首次运行 `01` 时会把 csv.gz 缓存为 `data/processed/criteo_full.parquet`（约 124 MB，约 30 秒）。

## 2. Kevin Hillstrom MineThatData E-Mail Analytics（多臂补充）

```bash
curl -fL -o data/raw/Hillstrom.csv "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
```

三臂 RCT：`segment` ∈ {`Mens E-Mail`, `Womens E-Mail`, `No E-Mail`}，各约 1/3；结果 `visit`、`conversion`、`spend`。

## 3. 没有数据时

`--smoke` 会自动改用 `src/data/synthetic.py` 生成的合成 RCT 夹具，所有产物的 `_meta.warning` 会标记
`SYNTHETIC_DO_NOT_REPORT`，`scripts/build_report.py` 拒绝用合成数据生成正式报告。`--dev` / `--full` 缺数据时直接报错。
