"""``assayer workfunction`` / ``charge-difference`` / ``cohp`` 的接线（P3-09）。

样本全是**合成**的最小 VASP 目录（见 ``tests/surface_builders.py``）：真实
35 MB 的 LOCPOT/CHGCAR 不适合进仓库，回归值留在本地验收留档（不随仓库分发）。
这里钉的是判据与退出码，不是具体数字。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from tests import surface_builders as build
from typer.testing import CliRunner

from assayer.cli.main import app

CELL = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 20.0))
FRACS = ((0.0, 0.0, 0.5),)

runner = CliRunner()


def _payload(output: str) -> dict:
    return json.loads(output[output.index("{") :])


def _workfunction_dir(
    root: Path,
    *,
    fermi: float = 1.1,
    lvhar: bool = False,
    slope: float = 0.0,
    base: float = 4.3,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "POSCAR").write_text(build.poscar(CELL, ["Al"], FRACS), encoding="utf-8")
    incar = ["SYSTEM = synthetic", "ENCUT = 400", "ISMEAR = -5", "LVTOT = .TRUE."]
    if lvhar:
        incar.append("LVHAR = .TRUE.")
    (root / "INCAR").write_text("\n".join(incar) + "\n", encoding="utf-8")
    (root / "OUTCAR").write_text(build.outcar(fermi, lvhar=lvhar), encoding="utf-8")
    (root / "LOCPOT").write_text(
        build.locpot(
            CELL,
            ["Al"],
            FRACS,
            lambda z: base + slope * z,
            grid=(4, 4, 100),
            title="synthetic total potential",
        ),
        encoding="utf-8",
    )
    return root


def _charge_dir(root: Path, *, nelect: float, encut: str = "400", bump: int = 0) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    grid = (4, 4, 20)
    values = np.full(grid, nelect / float(np.prod(grid)))
    if bump:
        # 电子从低 z 搬到高 z（吸附质那侧）：偶极必须为正、且积分仍守恒
        values[0, 0, bump] += 0.25
        values[0, 1, 1] -= 0.25
    (root / "POSCAR").write_text(build.poscar(CELL, ["Al"], FRACS), encoding="utf-8")
    (root / "INCAR").write_text(
        f"SYSTEM = synthetic\nENCUT = {encut}\nISMEAR = -5\nLCHARG = .TRUE.\n",
        encoding="utf-8",
    )
    (root / "CHGCAR").write_text(
        build.chgcar(CELL, ["Al"], FRACS, values, grid=grid), encoding="utf-8"
    )
    return root


# --------------------------------------------------------------------------- 功函数


def test_workfunction_reports_vacuum_minus_fermi(tmp_path) -> None:
    directory = _workfunction_dir(tmp_path / "wf")
    code, output = runner.invoke(app, ["workfunction", str(directory), "--json"]).exit_code, None
    result = runner.invoke(app, ["workfunction", str(directory), "--json"])
    assert result.exit_code == 0, result.output
    payload = _payload(result.output)
    assert payload["schema"] == "assayer.workfunction/1"
    assert payload["work_functions"][0]["value_ev"] == pytest.approx(4.3 - 1.1, abs=0.02)
    assert payload["vacuum"]["width_ang"] == pytest.approx(20.0)
    assert not payload["refusals"]
    _ = code, output


def test_workfunction_refuses_hartree_only_locpot(tmp_path) -> None:
    """LVHAR=.TRUE. 时 LOCPOT 只剩 Hartree 项：E_F 与它不同源，必须拒绝。"""
    directory = _workfunction_dir(tmp_path / "wf_hartree", lvhar=True)
    result = runner.invoke(app, ["workfunction", str(directory)])
    assert result.exit_code == 2
    assert "LVHAR" in result.output


def test_workfunction_refuses_a_sloped_vacuum(tmp_path) -> None:
    directory = _workfunction_dir(tmp_path / "wf_sloped", slope=0.020)
    result = runner.invoke(app, ["workfunction", str(directory)])
    assert result.exit_code == 2
    assert "宏观台阶" in result.output


def test_workfunction_needs_locpot(tmp_path) -> None:
    directory = _workfunction_dir(tmp_path / "wf_missing")
    (directory / "LOCPOT").unlink()
    result = runner.invoke(app, ["workfunction", str(directory)])
    assert result.exit_code == 2  # 与"拒绝判定"同一个码：缺证据也是拒绝
    assert "LOCPOT" in result.output


# --------------------------------------------------------------------------- 差分电荷


def test_charge_difference_conserves_and_reports_layers(tmp_path) -> None:
    total = _charge_dir(tmp_path / "cd_total", nelect=9.0, bump=19)
    slab = _charge_dir(tmp_path / "cd_slab", nelect=8.0)
    fragment = _charge_dir(tmp_path / "cd_fragment", nelect=1.0)
    result = runner.invoke(
        app,
        [
            "charge-difference",
            "--total",
            str(total),
            "--slab",
            str(slab),
            "--fragment",
            str(fragment),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = _payload(result.output)
    assert payload["schema"] == "assayer.charge_difference/1"
    assert payload["conserved"] is True
    assert payload["total_electrons"] == pytest.approx(0.0, abs=1e-6)
    assert payload["layers"]
    assert payload["dipole_debye"] > 0


def test_charge_difference_refuses_a_grid_mismatch(tmp_path) -> None:
    total = _charge_dir(tmp_path / "cd_total2", nelect=9.0)
    slab = _charge_dir(tmp_path / "cd_slab2", nelect=8.0, encut="500")
    fragment = _charge_dir(tmp_path / "cd_fragment2", nelect=1.0)
    result = runner.invoke(
        app,
        [
            "charge-difference",
            "--total",
            str(total),
            "--slab",
            str(slab),
            "--fragment",
            str(fragment),
        ],
    )
    assert result.exit_code == 2
    assert "ENCUT" in result.output


def test_charge_difference_needs_chgcar(tmp_path) -> None:
    total = _charge_dir(tmp_path / "cd_total3", nelect=9.0)
    slab = _charge_dir(tmp_path / "cd_slab3", nelect=8.0)
    fragment = _charge_dir(tmp_path / "cd_fragment3", nelect=1.0)
    (fragment / "CHGCAR").unlink()
    result = runner.invoke(
        app,
        [
            "charge-difference",
            "--total",
            str(total),
            "--slab",
            str(slab),
            "--fragment",
            str(fragment),
        ],
    )
    assert result.exit_code == 2
    assert "CHGCAR" in result.output


# --------------------------------------------------------------------------- COHP


def _cohp_dir(root: Path, *, with_file: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "POSCAR").write_text(
        build.poscar(CELL, ["Al", "O"], ((0.0, 0.0, 0.45), (0.0, 0.0, 0.55))),
        encoding="utf-8",
    )
    if not with_file:
        return root
    energies = np.linspace(-6.0, 4.0, 51)
    bonding = 2.0 * np.exp(-((energies + 2.0) ** 2))
    icohp = np.concatenate(
        [[0.0], np.cumsum(0.5 * (bonding[1:] + bonding[:-1]) * np.diff(energies))]
    )
    (root / "COHPCAR.lobster").write_text(
        build.cohpcar([("Al1->O2", 1.85, bonding[None, :], icohp[None, :])], energies, efermi=0.0),
        encoding="utf-8",
    )
    (root / "ICOHPLIST.lobster").write_text(
        build.icohplist([("Al1", "O2", 1.85, float(np.interp(0.0, energies, icohp)))]),
        encoding="utf-8",
    )
    return root


def test_cohp_reads_a_real_looking_cohpcar(tmp_path) -> None:
    directory = _cohp_dir(tmp_path / "cohp")
    result = runner.invoke(app, ["cohp", str(directory), "--json"])
    assert result.exit_code == 0, result.output
    payload = _payload(result.output)
    assert payload["schema"] == "assayer.cohp/1"
    assert payload["bonds"][0]["label"] == "Al1-O2"
    # −COHP 的积分：正 = 费米能级以下净成键（LOBSTER 的符号约定）
    assert payload["bonds"][0]["icohp_at_fermi"] > 0
    assert payload["bonds"][0]["bonding"] > 0
    assert payload["mismatches"] == []
    assert "−COHP" in payload["sign_convention"]


def test_cohp_refuses_when_the_file_is_missing(tmp_path) -> None:
    """没有 COHPCAR.lobster 时不许"用别的东西凑"：说明 VASP 没有 COHP、要 LOBSTER。"""
    directory = _cohp_dir(tmp_path / "cohp_missing", with_file=False)
    result = runner.invoke(app, ["cohp", str(directory)])
    assert result.exit_code == 2
    assert "LOBSTER" in result.output


def test_cohp_write_inputs_emits_lobsterin(tmp_path) -> None:
    directory = _cohp_dir(tmp_path / "cohp_inputs", with_file=False)
    result = runner.invoke(app, ["cohp", str(directory), "--write-inputs"])
    assert result.exit_code == 0, result.output
    lobsterin = (directory / "lobsterin").read_text(encoding="utf-8")
    assert "cohpGenerator" in lobsterin
    assert "between element Al element O" in lobsterin
    assert (directory / "README.lobster").is_file()


def test_cohp_bonds_filter(tmp_path) -> None:
    directory = _cohp_dir(tmp_path / "cohp_filter")
    result = runner.invoke(app, ["cohp", str(directory), "--bonds", "O2", "--json"])
    assert result.exit_code == 0, result.output
    assert len(_payload(result.output)["bonds"]) == 1
    missing = runner.invoke(app, ["cohp", str(directory), "--bonds", "zzz"])
    assert missing.exit_code == 2
    assert "没有匹配到" in missing.output
