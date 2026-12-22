"""V3 测试夹具：运行目录与配置目录都放在临时目录，绝不触碰真实数据与仓库产物。"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def v3home(tmp_path, monkeypatch) -> Path:
    """V3 输出根改到临时目录；清掉真实数据根，确保 smoke 不依赖真实路径。"""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("UPLIFT_V3_HOME", str(home))
    monkeypatch.delenv("UPLIFT_DATA_ROOT", raising=False)
    return home


@pytest.fixture
def cfgdir(tmp_path) -> Path:
    """可改写的 configs/v3 副本。"""
    d = tmp_path / "cfg"
    shutil.copytree(REPO / "configs" / "v3", d)
    return d


def run_dir(home: Path, dataset: str, mode: str, run_id: str) -> Path:
    return home / "artifacts" / "v3" / dataset / mode / run_id


def tree_digest(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}
