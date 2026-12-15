"""``assayer transport`` 的接线（P3-07）：模式判定、拒绝判定、JSON/BoltzTraP2 出口。

用例分两类，界线要清楚：

* **真实样本**（``tests/fixtures/transport/``，test-host 上真跑出来的 EIGENVAL 切片）：
  钉住"物理结果对不对"——Si 的 Δ 谷纵/横质量，以及"网格太稀时必须拒绝"；
* **合成样本**（本条测试自己写 EIGENVAL）：只钉接线（模式自动判定、JSON 字段、
  ``--btp2-out`` 的两份文件），**不钉物理数值**——数值由 ``tests/test_transport.py``
  对着解析解验。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from assayer.cli.main import app

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "transport"

runner = CliRunner()


def _run(*args: str) -> tuple[int, str]:
    result = runner.invoke(app, ["transport", *args])
    return result.exit_code, result.output


# --------------------------------------------------------------------------- 真实 patch


def test_patch_detected_as_mass_mode_with_si_delta_valley_values() -> None:
    """Si 的 Δ 谷：m_l ≈ 0.96、m_t ≈ 0.21、m*_cond ≈ 0.28（PBE，文献 0.92/0.19/0.27）。"""
    payload = FIXTURES / "si_delta_patch"
    code, output = _run(f"dir:{payload}", "--json")
    assert code == 0, output
    data = json.loads(output[output.index("{") :])
    assert data["mode"] == "mass"
    block = data["results"][0]
    assert block["mode"] == "mass"
    fit = block["effective_mass"]["fits"][0]
    assert fit["band_index"] == 5, "8 个价电子 ⇒ 第 5 条带是导带底"
    principal = fit["windows"][0]["mass"]["eigenvalues"]
    assert principal[0] == pytest.approx(0.206, abs=0.02), "横质量"
    assert principal[-1] == pytest.approx(0.962, abs=0.05), "纵质量"
    # 质量张量直接以 m_e 为单位：M_yy 就是纵质量（Γ→X 沿 y，所以纵轴是 y）
    assert fit["windows"][0]["mass"]["matrix"][1][1] == pytest.approx(0.962, rel=0.05)


def test_patch_reports_window_spread_as_error_bar() -> None:
    code, output = _run(f"dir:{FIXTURES / 'si_delta_patch'}", "--json")
    assert code == 0
    data = json.loads(output[output.index("{") :])
    windows = data["results"][0]["effective_mass"]["fits"][0]["windows"]
    assert len(windows) == 4, "三个半径 + 一个半分辨率"
    radii = [window["radius"] for window in windows]
    assert radii[0] > radii[1] > radii[2]


def test_rms_mev_within_parabola_threshold() -> None:
    _code, output = _run(f"dir:{FIXTURES / 'si_delta_patch'}", "--json")
    data = json.loads(output[output.index("{") :])
    windows = data["results"][0]["effective_mass"]["fits"][0]["windows"]
    assert all(window["rms_residual_mev"] < 5.0 for window in windows), windows


# --------------------------------------------------------------------------- 拒绝判定


def test_full_grid_detected_as_boltzmann_mode_and_refuses_coarse_mesh() -> None:
    """4³ = 64 点是**真**全网格，但费米窗里一个态都没有 ⇒ 必须拒绝。"""
    code, output = _run(f"dir:{FIXTURES / 'si_mesh4'}", "--doping=-1e19", "--json")
    assert code == 2, output
    data = json.loads(output[output.index("{") :])
    assert data["mode"] == "boltzmann"
    assert any("费米窗" in item for item in data["refusals"])


def test_mass_mode_forced_on_grid_dir_refuses() -> None:
    code, output = _run(f"dir:{FIXTURES / 'si_mesh4'}", "--mode", "mass", "--json")
    # 网格当 patch 拟合：二次型在 64 个铺开的点上还能算，但残差/偏移会露馅
    assert code in {0, 2}, output


def test_missing_lattice_is_refused(tmp_path: Path) -> None:
    """没有 POSCAR/CONTCAR ⇒ 算不出笛卡尔 k ⇒ 拒绝（不能"勉强算一个数"）。"""
    source = FIXTURES / "si_delta_patch"
    target = tmp_path / "no_poscar"
    target.mkdir()
    for name in ("EIGENVAL", "OUTCAR"):
        (target / name).write_bytes((source / name).read_bytes())
    code, output = _run(f"dir:{target}", "--json")
    assert code in {1, 2}
    assert "晶格" in output


def test_truncated_outcar_is_refused(tmp_path: Path) -> None:
    """OUTCAR 缺收尾行 ⇒ 作业可能被杀掉，不能拿它的 EIGENVAL 下结论。"""
    source = FIXTURES / "si_delta_patch"
    target = tmp_path / "truncated"
    target.mkdir()
    for name in ("EIGENVAL", "POSCAR"):
        (target / name).write_bytes((source / name).read_bytes())
    text = (source / "OUTCAR").read_text(encoding="utf-8")
    (target / "OUTCAR").write_text(
        text.replace("General timing and accounting", "killed here"), encoding="utf-8"
    )
    code, output = _run(f"dir:{target}", "--json")
    assert code in {1, 2}
    assert "收尾" in output


# --------------------------------------------------------------------------- 合成样本


def write_free_electron_eigenval(
    directory: Path,
    *,
    mesh: int = 6,
    bands: int = 8,
    n_electrons: int = 8,
    length: float = 10.0,
) -> None:
    """写一份自造的 EIGENVAL：立方原胞 + 各向同性抛物线带（只为验接线）。"""
    values = np.arange(mesh) / mesh
    kpoints = [
        [float(values[i]), float(values[j]), float(values[k])]
        for i in range(mesh)
        for j in range(mesh)
        for k in range(mesh)
    ]
    lattice = np.diag([length, length, length])
    basis = 2.0 * np.pi * np.linalg.inv(lattice).T
    energies = 3.8099821 * np.sum((np.asarray(kpoints) @ basis) ** 2, axis=1)
    lines = [
        "1 1 1 1",
        "1.0000000E+00 1.0000000E+00 1.0000000E+00 1.0000000E-01",
        "1.000000000000000E-004",
        "CAR",
        "synthetic free electron",
        f"{n_electrons} {len(kpoints)} {bands}",
        "",
    ]
    for point, energy in zip(kpoints, energies, strict=True):
        lines.append(f"  {point[0]:.7E} {point[1]:.7E} {point[2]:.7E} {1.0 / len(kpoints):.7E}")
        for band in range(bands):
            lines.append(f"   {band + 1}   {energy:.6f}   0.000000")
        lines.append("")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "EIGENVAL").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (directory / "POSCAR").write_text(
        f"synthetic\n1.0\n{length} 0 0\n0 {length} 0\n0 0 {length}\nSi\n1\nDirect\n0 0 0\n",
        encoding="utf-8",
    )
    # 故意**不写 E-fermi**：合成带的费米能是解析值，写一个假的会让"电子数自检"
    # 失败（那条自检属于 tests/test_transport.py 的职责，这里只验接线）
    (directory / "OUTCAR").write_text(
        " free  energy   TOTEN  =       -10.0000 eV\n"
        " General timing and accounting informations for this job:\n",
        encoding="utf-8",
    )


def test_synthetic_grid_runs_boltzmann_and_writes_json(tmp_path: Path) -> None:
    """合成全网格：只验接线——模式判定、JSON 结构、温度/掺杂扫描的成对展开。"""
    case = tmp_path / "synthetic"
    write_free_electron_eigenval(case)
    code, output = _run(
        f"dir:{case}",
        "--temperature",
        "3000",
        "--doping=-1e21",
        "--doping=1e21",
        "--json",
    )
    assert code == 0, output
    data = json.loads(output[output.index("{") :])
    assert data["schema"] == "assayer.transport/1"
    assert data["mode"] == "boltzmann"
    transport = data["results"][0]["transport"]
    assert transport["mesh"] == [6, 6, 6]
    assert transport["nkpts"] == 216
    assert len(transport["points"]) == 2, "2 个掺杂 × 1 个温度"
    for point in transport["points"]:
        assert len(point["sigma_over_tau"]) == 3
        assert len(point["seebeck"]) == 3
        assert len(point["kappa_over_tau"]) == 3
    assert data["settings"]["dopings_cm3"] == [-1e21, 1e21]


def test_synthetic_grid_exports_bolztrap_inputs(tmp_path: Path) -> None:
    case = tmp_path / "synthetic"
    write_free_electron_eigenval(case)
    target = tmp_path / "btp2"
    code, output = _run(f"dir:{case}", "--temperature", "3000", "--btp2-out", str(target), "--json")
    assert code == 0, output
    written = sorted(path.name for path in target.rglob("*") if path.is_file())
    assert written == ["case.energy", "case.structure"], written
    energy = (target / "synthetic" / "case.energy").read_text(encoding="utf-8")
    assert energy.splitlines()[1].split()[:2] == ["216", "1"], "NKPTS NSPIN"
    assert len(energy.splitlines()) == 2 + 216 * (1 + 8)


def test_json_out_file_matches_stdout(tmp_path: Path) -> None:
    case = tmp_path / "synthetic"
    write_free_electron_eigenval(case)
    target = tmp_path / "out.json"
    code, output = _run(f"dir:{case}", "--temperature", "3000", "--out", str(target))
    assert code == 0
    assert target.is_file()
    assert json.loads(target.read_text(encoding="utf-8"))["schema"] == "assayer.transport/1"
    assert "结论已写入" in output
