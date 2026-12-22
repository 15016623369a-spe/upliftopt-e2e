"""V4 测试夹具：输出根与配置目录都在临时目录；清掉真实数据根，保证无数据启动。"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def v4home(tmp_path, monkeypatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("UPLIFT_V4_HOME", str(home))
    monkeypatch.delenv("UPLIFT_DATA_ROOT", raising=False)
    return home


@pytest.fixture
def cfgdir(tmp_path) -> Path:
    d = tmp_path / "cfg4"
    shutil.copytree(REPO / "configs" / "v4", d)
    return d


def run_dir(home: Path, mode: str, run_id: str) -> Path:
    return home / "artifacts" / "v4" / mode / run_id


def tree_digest(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}
