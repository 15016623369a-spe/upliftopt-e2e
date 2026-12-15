"""缓存复算前的输入核对：只读，任何一项不符都以非零码退出，不写任何产物。

require_inputs 检查逐行预测与切分文件是否齐全；require_frozen 重算选择阶段的数据 / 切分 / 配置 / 模型 / 代码指纹；
Test 切分文件按设计不进入冻结指纹（选择阶段不得读取它），因此另外用既有分析登记的 inputs_sha256 核对，
防止仅靠行号一致就接受内容已变的 Test 数据。

用法：python scripts/check_replay_inputs.py --full --against <既有分析编号>
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.policy.accepted import AcceptedError, Identity, validate_analysis  # noqa: E402
from src.policy.analysis import AnalysisError, require_inputs  # noqa: E402
from src.policy.registry import PolicyError, require_frozen  # noqa: E402
from src.utils.config import RunContext, context_from_cli  # noqa: E402
from src.utils.fingerprint import files_sha256  # noqa: E402


def check_replay_inputs(ctx: RunContext, analysis_id: str) -> dict:
    """通过则返回既有分析的清单；缺文件、指纹不符或既有分析本身已损坏时抛出对应异常。"""
    require_inputs(ctx)
    pol = require_frozen(ctx)
    _, m = validate_analysis(ctx.artifacts, Identity(ctx.mode, pol["run_id"], pol["decision_sha256"]), analysis_id)
    files = [next((d / n for d in (ctx.processed, ctx.artifacts) if (d / n).is_file()), None) for n in m["input_files"]]
    if None in files:
        raise AnalysisError(f"找不到分析 {analysis_id} 登记的输入文件：{[n for n, f in zip(m['input_files'], files) if f is None]}")
    now = files_sha256(files)
    if now != m["inputs_sha256"]:
        raise AnalysisError(f"输入与分析 {analysis_id} 不同（{now[:12]} ≠ {m['inputs_sha256'][:12]}）：{m['input_files']}；"
                            "先查明哪份文件变了，不能按同一基线比较")
    return m


def main() -> None:
    ctx = context_from_cli("check_replay_inputs", add_args=lambda p: p.add_argument("--against", required=True, metavar="ANALYSIS_ID"))
    try:
        m = check_replay_inputs(ctx, ctx.args["against"])
    except (AnalysisError, PolicyError, AcceptedError) as exc:
        print("FAIL:", exc)
        sys.exit(1)
    print(f"输入核对通过：父运行 {m['parent_run_id']}，{m['analysis']} 的输入 {m['inputs_sha256'][:12]} 与 {m['analysis_id']} 相同")


if __name__ == "__main__":
    main()
