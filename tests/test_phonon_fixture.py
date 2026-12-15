"""真实算例回归：Si 64 原子超胞（test-host，VASP 6.5.0 / PBE，Γ 点）。

样本来自 2026-11-23 的真实计算（`tests/fixtures/phonon/README.md` 有出处与复现步骤）：
参考构型 + 原子 0 沿 ±x 各 0.015 Å 的三次静态 SCF，其余靠 192 个空间群操作展开。
断言的是**物理数值**，不是"能跑通"：

* Γ 点光学支 15.8 THz（实验 15.6、PBE ≈15.6）；
* X 点 TA 3.6 THz（实验 4.5，10.9 Å 超胞的有限尺寸误差）；
* 300 K 热容 ≈19.8 J/(mol-atom·K)（实验 20.0）；
* 无虚频（这是 P3-04 的验收判据）。

这些数字对超胞尺寸极敏感：16 原子（7.7 Å）超胞会给出 17.5 THz 与 −4.1 THz 的虚频 TA。
所以这条测试同时钉住了"超胞尺寸"这个物理前提。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from rich.console import Console

from assayer.cli.commands.phonon import run_phonon
from assayer.cli.context import build_context

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "phonon"


@pytest.fixture()
def context(tmp_path):
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    return build_context(project_dir=project, home=home)


@pytest.fixture()
def dataset(tmp_path) -> Path:
    root = tmp_path / "si64"
    for index, name in enumerate(("disp_000", "disp_001", "disp_002")):
        directory = root / f"disp_{index:03d}"
        directory.mkdir(parents=True)
        shutil.copy2(FIXTURE / f"{name}.OUTCAR", directory / "OUTCAR")
    shutil.copy2(FIXTURE / "POSCAR", root / "POSCAR")
    return root


def test_silicon_64_atom_supercell_matches_reference_values(context, dataset, tmp_path) -> None:
    out = tmp_path / "phonon.json"
    code = run_phonon(
        context,
        console=Console(record=True, width=140),
        spec=f"dataset:{dataset}",
        mesh=12,
        out=str(out),
    )
    assert code == 0, "64 原子超胞应当给出无虚频的声子谱"
    payload = json.loads(out.read_text(encoding="utf-8"))

    assert payload["input"]["n_atoms_supercell"] == 64
    assert payload["input"]["n_atoms_primitive"] == 2
    assert payload["force_constants"]["complete"] is True
    assert payload["force_constants"]["rank"] == 192

    markers = payload["dispersion"]["frequencies_at_markers"]
    gamma = sorted(markers["Γ"], reverse=True)
    assert gamma[0] == pytest.approx(15.8, abs=0.3), "Γ 光学支应接近 15.6 THz（实验值）"
    assert abs(gamma[-1]) < 0.05, "Γ 点三支声学模必须严格为 0"

    x_point = sorted(markers["X"], reverse=True)
    assert x_point[-1] == pytest.approx(3.6, abs=0.5), "X 点 TA 应接近 4.5 THz（有限尺寸偏差）"

    stability = payload["stability"]
    assert stability["stable"] is True
    assert stability["n_imaginary_modes"] == 0

    thermal = {point["temperature_k"]: point for point in payload["thermal"]["points"]}
    assert thermal[300.0]["cv_j_per_mol_atom_k"] == pytest.approx(19.8, abs=0.6)
    # 高温必须回到 Dulong-Petit（3R = 24.94）
    assert thermal[1000.0]["cv_j_per_mol_atom_k"] == pytest.approx(24.94, abs=0.8)

    dos_integral = payload["dos"]["integral"]
    assert dos_integral == pytest.approx(6.0, abs=0.2), "DOS 积分应等于 3N"
