"""V4 M0 · 配置：基础 + 模式严格覆盖、拒绝未知 / 重复键、NaN、路径穿越、类型不符与语义矛盾。"""
from __future__ import annotations

import pytest

from src.v3.errors import ConfigError
from src.v4.config import MODES, load_config


def _edit(d, name, old, new):
    p = d / f"{name}.yaml"
    t = p.read_text(encoding="utf-8")
    assert old in t, f"夹具失效：{old!r}"
    p.write_text(t.replace(old, new, 1), encoding="utf-8")


def _bad(d, mode, pat):
    with pytest.raises(ConfigError, match=pat):
        load_config(mode, d)


@pytest.mark.parametrize("mode", MODES)
def test_all_modes_resolve(mode):
    c = load_config(mode)
    assert c.mode == mode and c.raw["mode"] == mode
    assert len(c.canonical_sha256) == 64 and set(c.file_sha256) == {"base", mode}
    assert c.raw["labels"]["cost"] == "SIMULATED_COST"


def test_overrides_apply_and_lists_replace():
    s, d = load_config("smoke"), load_config("dev")
    assert s.raw["data"]["source"] == "synthetic" and d.raw["data"]["source"] == "real"
    assert s.raw["training"]["neural"]["finetune_epochs"] == 1 and d.raw["training"]["neural"]["finetune_epochs"] == 15
    assert s.raw["training"]["neural"]["hidden"] == [64, 32]          # 未覆盖的键继承
    assert s.raw["diagnostics"]["seeds"] == [123]                      # 列表整体替换
    assert s.data_label == "SYNTHETIC_DO_NOT_REPORT" and d.data_label == "SEMI_SYNTHETIC"


def test_unknown_override_key(cfgdir):
    _edit(cfgdir, "smoke", "data: {source: synthetic}", "data: {source: synthetic, sauce: x}")
    _bad(cfgdir, "smoke", "未知")


def test_override_type_mismatch(cfgdir):
    _edit(cfgdir, "smoke", "lgbm_max_rounds: 30", "lgbm_max_rounds: thirty")
    _bad(cfgdir, "smoke", "类型")


def test_override_cannot_replace_mapping_with_scalar(cfgdir):
    _edit(cfgdir, "smoke", "data: {source: synthetic}", "data: synthetic")
    _bad(cfgdir, "smoke", "类型")


def test_duplicate_key(cfgdir):
    _edit(cfgdir, "base", "seeds: {primary: 42}", "seeds: {primary: 42, primary: 7}")
    _bad(cfgdir, "dev", "重复键")


def test_nan_rejected(cfgdir):
    _edit(cfgdir, "base", "mde_factor: 2.802", "mde_factor: .nan")
    _bad(cfgdir, "dev", "非有限")


def test_path_traversal(cfgdir):
    _edit(cfgdir, "base", "baseline: artifacts/v3/baseline.json", "baseline: ../../etc/passwd")
    _bad(cfgdir, "dev", "路径")


def test_mode_name_must_match_file(cfgdir):
    _edit(cfgdir, "pilot", "mode: pilot", "mode: dev")
    _bad(cfgdir, "pilot", "mode")


def test_unknown_mode():
    with pytest.raises(ConfigError):
        load_config("prod")


def test_synthetic_modes_must_not_use_real_data(cfgdir):
    _edit(cfgdir, "smoke", "data: {source: synthetic}", "data: {source: real}")
    _bad(cfgdir, "smoke", "合成")


def test_budget_sets_disjoint(cfgdir):
    _edit(cfgdir, "base", "formal_q: [8, 22, 40]", "formal_q: [8, 22, 35]")
    _bad(cfgdir, "dev", "预算")


def test_fixed_train_q_in_train_q(cfgdir):
    _edit(cfgdir, "base", "fixed_train_q: 30", "fixed_train_q: 25")
    _bad(cfgdir, "dev", "fixed_train_q")


def test_search_grid_cap(cfgdir):
    _edit(cfgdir, "base", "beta: [0.25, 1.0, 4.0, 16.0]", "beta: [0.25, 1.0, 4.0, 16.0, 64.0]")
    _bad(cfgdir, "dev", "四组")


def test_contrast_method_known(cfgdir):
    _edit(cfgdir, "base", "[MB, MB-Stop]", "[MB, MB-Magic]")
    _bad(cfgdir, "dev", "MB-Magic")


def test_world_propensity_sum(cfgdir):
    _edit(cfgdir, "base", 'propensity: ["3/5", "1/5", "3/25", "3/50", "1/50"]',
          'propensity: ["3/5", "1/5", "3/25", "3/50", "1/25"]')
    _bad(cfgdir, "dev", "概率")


def test_block_capacity_and_disjoint(cfgdir):
    _edit(cfgdir, "base", "full_first: 7", "full_first: 6")
    _bad(cfgdir, "dev", "块")


def test_selection_q_equals_valid_q(cfgdir):
    _edit(cfgdir, "base", "selection: {split: select, q: [12, 35]", "selection: {split: select, q: [12, 30]")
    _bad(cfgdir, "dev", "验证档")


def test_stage_list_must_start_with_m0(cfgdir):
    _edit(cfgdir, "base", "bench: [M0, M3, M7, M8]", "bench: [M3, M7, M8]")
    _bad(cfgdir, "dev", "M0")
