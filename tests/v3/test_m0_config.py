"""M0 · 配置严格校验：重复键、未知字段、非有限值、路径穿越、ID 冲突与语义约束。"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.v3.config import load_config, validate_run_id
from src.v3.errors import ConfigError

REPO = Path(__file__).resolve().parents[2]
DATASETS = ("hillstrom", "semi_synthetic", "synthetic")


def _edit(cfgdir: Path, dataset: str, old: str, new: str, count: int = 1) -> None:
    p = cfgdir / f"{dataset}.yaml"
    text = p.read_text(encoding="utf-8")
    assert text.count(old) >= 1, f"夹具失效：{old!r} 不在 {dataset}.yaml"
    p.write_text(text.replace(old, new, count), encoding="utf-8")


def _rejects(cfgdir: Path, dataset: str, pattern: str) -> None:
    with pytest.raises(ConfigError, match=pattern):
        load_config(dataset, cfgdir)


@pytest.mark.parametrize("dataset", DATASETS)
def test_shipped_configs_load(dataset):
    cfg = load_config(dataset)
    assert cfg.dataset == dataset
    assert re.fullmatch(r"[0-9a-f]{64}", cfg.file_sha256)
    assert re.fullmatch(r"[0-9a-f]{64}", cfg.canonical_sha256)
    assert cfg.n_actions == len(cfg.raw["actions"])
    assert cfg.raw["labels"]["cost"] == "SIMULATED_COST"


def test_action_counts_and_labels():
    hs, sim, toy = (load_config(d) for d in DATASETS)
    assert (hs.n_actions, sim.n_actions, toy.n_actions) == (3, 5, 3)
    assert hs.data_label("full") == "RETROSPECTIVE"
    assert sim.data_label("dev") == "SEMI_SYNTHETIC"
    for c in (hs, sim, toy):
        assert c.data_label("smoke") == "SYNTHETIC_DO_NOT_REPORT"


def test_canonical_hash_ignores_comments_but_file_hash_does_not(cfgdir):
    a = load_config("hillstrom", cfgdir)
    p = cfgdir / "hillstrom.yaml"
    p.write_text(p.read_text(encoding="utf-8") + "\n# 仅注释\n", encoding="utf-8")
    b = load_config("hillstrom", cfgdir)
    assert a.canonical_sha256 == b.canonical_sha256
    assert a.file_sha256 != b.file_sha256


def test_duplicate_top_level_key(cfgdir):
    p = cfgdir / "hillstrom.yaml"
    p.write_text(p.read_text(encoding="utf-8") + "\nseeds: {primary: 42, stability: [1]}\n", encoding="utf-8")
    _rejects(cfgdir, "hillstrom", "重复键")


def test_duplicate_nested_key(cfgdir):
    _edit(cfgdir, "hillstrom", "q_primary_pct: 30", "q_primary_pct: 30\n  q_primary_pct: 20")
    _rejects(cfgdir, "hillstrom", "重复键")


def test_yaml_merge_key_rejected(cfgdir):
    _edit(cfgdir, "hillstrom", "seeds: {primary: 42", "seeds: {<<: {x: 1}, primary: 42")
    _rejects(cfgdir, "hillstrom", "合并键")


def test_unknown_top_level_field(cfgdir):
    p = cfgdir / "hillstrom.yaml"
    p.write_text(p.read_text(encoding="utf-8") + "\nextra_knob: 1\n", encoding="utf-8")
    _rejects(cfgdir, "hillstrom", "未知字段")


def test_unknown_nested_field(cfgdir):
    _edit(cfgdir, "semi_synthetic", "z_clip: 3", "z_clip: 3\n  clip_twice: true")
    _rejects(cfgdir, "semi_synthetic", "未知字段")


def test_missing_required_field(cfgdir):
    _edit(cfgdir, "hillstrom", ", max_configs_per_route: 4}", "}")
    _rejects(cfgdir, "hillstrom", "缺少字段")


@pytest.mark.parametrize("bad", [".nan", ".inf", "-.inf", ".NaN"])
def test_non_finite_rejected(cfgdir, bad):
    _edit(cfgdir, "hillstrom", "mde_factor: 2.802", f"mde_factor: {bad}")
    _rejects(cfgdir, "hillstrom", "非有限")


def test_bool_is_not_an_int(cfgdir):
    _edit(cfgdir, "hillstrom", "n_folds: 5", "n_folds: true")
    _rejects(cfgdir, "hillstrom", "整数")


@pytest.mark.parametrize("bad", ["../raw/Hillstrom.csv", "/etc/passwd", "~/x.csv", "raw/../../x.csv",
                                 "raw\\\\Hillstrom.csv", "raw//Hillstrom.csv", "./raw/Hillstrom.csv"])
def test_path_traversal_rejected(cfgdir, bad):
    _edit(cfgdir, "hillstrom", "raw_file: raw/Hillstrom.csv", f'raw_file: "{bad}"')
    _rejects(cfgdir, "hillstrom", "路径")


def test_dataset_must_match_file(cfgdir):
    (cfgdir / "hillstrom.yaml").write_text((cfgdir / "synthetic.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    _rejects(cfgdir, "hillstrom", "dataset")


def test_wrong_data_label(cfgdir):
    _edit(cfgdir, "hillstrom", "data: RETROSPECTIVE", "data: SEMI_SYNTHETIC")
    _rejects(cfgdir, "hillstrom", "标签")


def test_duplicate_action_id(cfgdir):
    _edit(cfgdir, "hillstrom", "{id: 2, name: A2", "{id: 1, name: A2")
    _rejects(cfgdir, "hillstrom", "动作")


def test_duplicate_action_name(cfgdir):
    _edit(cfgdir, "hillstrom", "{id: 2, name: A2", "{id: 2, name: A1")
    _rejects(cfgdir, "hillstrom", "动作")


def test_reference_cost_must_be_zero(cfgdir):
    _edit(cfgdir, "hillstrom", "S0: [0, 12, 6]", "S0: [1, 12, 6]")
    _rejects(cfgdir, "hillstrom", "参照")


def test_cost_vector_length(cfgdir):
    _edit(cfgdir, "hillstrom", "EQ: [0, 12, 12]", "EQ: [0, 12]")
    _rejects(cfgdir, "hillstrom", "长度")


def test_negative_cost(cfgdir):
    _edit(cfgdir, "hillstrom", "REV: [0, 6, 12]", "REV: [0, -6, 12]")
    _rejects(cfgdir, "hillstrom", "下限")


def test_tiered_costs_must_stay_integer(cfgdir):
    _edit(cfgdir, "semi_synthetic", 'S1: {base: S0, order: hash, multipliers: ["1/2", "1", "3/2"]}',
          'S1: {base: S0, order: hash, multipliers: ["1/7", "1", "3/2"]}')
    _rejects(cfgdir, "semi_synthetic", "整数")


def test_tiered_base_must_exist(cfgdir):
    _edit(cfgdir, "hillstrom", "S2: {base: S0", "S2: {base: S9")
    _rejects(cfgdir, "hillstrom", "S9")


def test_scenario_name_collision(cfgdir):
    _edit(cfgdir, "hillstrom", "S3: {base: S0", "EQ: {base: S0")
    _rejects(cfgdir, "hillstrom", "情景")


def test_propensity_must_sum_to_one(cfgdir):
    _edit(cfgdir, "semi_synthetic", 'propensity: ["3/5", "1/5", "3/25", "3/50", "1/50"]',
          'propensity: ["3/5", "1/5", "3/25", "3/50", "1/25"]')
    _rejects(cfgdir, "semi_synthetic", "概率")


def test_propensity_must_be_positive(cfgdir):
    _edit(cfgdir, "semi_synthetic", 'propensity: ["3/5", "1/5", "3/25", "3/50", "1/50"]',
          'propensity: ["3/5", "1/5", "3/25", "2/25", "0"]')
    _rejects(cfgdir, "semi_synthetic", "概率")


def test_feature_forbidden_overlap(cfgdir):
    _edit(cfgdir, "hillstrom", "features: [recency,", "features: [visit, recency,")
    _rejects(cfgdir, "hillstrom", "禁用")


def test_duplicate_seed(cfgdir):
    _edit(cfgdir, "hillstrom", "stability: [123, 2026, 3407, 9527]", "stability: [123, 42, 3407, 9527]")
    _rejects(cfgdir, "hillstrom", "种子")


def test_search_grid_capped_at_four(cfgdir):
    _edit(cfgdir, "hillstrom", "p1: {temperature: [0.5, 1.0], eta: [0.01, 0.05]}",
          "p1: {temperature: [0.5, 1.0, 2.0], eta: [0.01, 0.05]}")
    _rejects(cfgdir, "hillstrom", "四组")


def test_matrix_unknown_scenario(cfgdir):
    _edit(cfgdir, "hillstrom", "price: {scenarios: [EQ, REV,", "price: {scenarios: [EQ, RAND,")
    _rejects(cfgdir, "hillstrom", "RAND")


def test_matrix_unknown_world(cfgdir):
    _edit(cfgdir, "semi_synthetic", "worlds: [G0, G2, G3]", "worlds: [G0, G2, G7]")
    _rejects(cfgdir, "semi_synthetic", "G7")


def test_hillstrom_split_sizes_sum(cfgdir):
    _edit(cfgdir, "hillstrom", "test: 12800}", "test: 12801}")
    _rejects(cfgdir, "hillstrom", "切分")


def test_cal_select_sum(cfgdir):
    _edit(cfgdir, "hillstrom", "cal: 3200, select: 3200", "cal: 3200, select: 3199")
    _rejects(cfgdir, "hillstrom", "Cal")


def test_q_out_of_range(cfgdir):
    _edit(cfgdir, "hillstrom", "q_primary_pct: 30", "q_primary_pct: 130")
    _rejects(cfgdir, "hillstrom", "上限")


def test_primary_contrast_must_be_d1_vs_b4(cfgdir):
    _edit(cfgdir, "hillstrom", "contrast: [D1-Implicit, B4]", "contrast: [P1, B4]")
    _rejects(cfgdir, "hillstrom", "主比较")


def test_synthetic_has_only_smoke_mode():
    cfg = load_config("synthetic")
    with pytest.raises(ConfigError, match="模式"):
        cfg.mode_cfg("dev")


@pytest.mark.parametrize("bad", ["", "../x", "a/b", "a b", ".hidden", "x" * 65, "latest", "LATEST"])
def test_bad_run_ids(bad):
    with pytest.raises(ConfigError):
        validate_run_id(bad)


def test_good_run_ids():
    for ok in ("hsD01", "simF01", "tiny01", "a", "run_2-x"):
        assert validate_run_id(ok) == ok
