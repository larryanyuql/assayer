"""``assayer interlayer`` / ``vdw-scan`` / ``vdw-check`` / ``heterostructure`` 的接线（P3-10）。

样本全是**合成**的最小 VASP 目录（见 ``tests/vdw_builders.py``）：真实 OUTCAR 一份
0.5–1 MB，回归值留在本地验收留档（不随仓库分发）。这里钉的是判据与退出码。

四个命令里有两个专门用来"拒绝"：``vdw-check`` 拒绝不自洽的色散设置（双计 / D3 配
不支持的 GGA / D4 没编译），``vdw-scan`` 拒绝在扫描范围里没有极小点的曲线。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from tests import vdw_builders as build
from tests.cli_text import plain
from typer.testing import CliRunner

from assayer.cli.main import app

runner = CliRunner()


def _payload(output: str) -> dict:
    return json.loads(output[output.index("{") :])


def _graphite_dir(root: Path, *, c: float = 6.708, energy: float = -37.0) -> Path:
    cell, symbols, fracs = build.graphite(c=c)
    return build.run_directory(
        root,
        cell=cell,
        symbols=symbols,
        fracs=fracs,
        incar={"ENCUT": 520, "IVDW": 12, "GGA": "PE"},
        outcar=build.outcar_text(energy=energy, ivdw=12, gga="PE"),
    )


def _bilayer_dir(root: Path, *, gap: float = 3.35, energy: float = -37.0, n: int = 4) -> Path:
    cell, symbols, fracs = build.bilayer(gap=gap, vacuum=20.0)
    return build.run_directory(
        root,
        cell=cell,
        symbols=symbols,
        fracs=fracs,
        incar={"ENCUT": 400, "IVDW": 12},
        outcar=build.outcar_text(energy=energy, ivdw=12),
    )


# --------------------------------------------------------------------------- interlayer


def test_interlayer_reports_both_spacings(tmp_path: Path) -> None:
    directory = _graphite_dir(tmp_path / "graphite")
    result = runner.invoke(app, ["interlayer", str(directory), "--json"])
    assert result.exit_code == 0, result.output
    payload = _payload(result.stdout)
    assert payload["schema"] == "assayer.interlayer/1"
    entry = payload["runs"][0]
    assert entry["n_layers"] == 2
    assert entry["spacings"][0]["center_distance_ang"] == pytest.approx(3.354, abs=1e-3)
    assert entry["spacings"][0]["gap_ang"] == pytest.approx(3.354, abs=1e-3)
    assert entry["setting"]["scheme"]["key"] == "d3_bj"
    assert payload["refusals"] == []


def test_interlayer_splits_mos2_planes_into_one_layer(tmp_path: Path) -> None:
    cell, symbols, fracs = build.mos2()
    directory = build.run_directory(
        tmp_path / "mos2",
        cell=cell,
        symbols=symbols,
        fracs=fracs,
        incar={"ENCUT": 400},
        outcar=build.outcar_text(energy=-45.0),
    )
    result = runner.invoke(app, ["interlayer", str(directory), "--json"])
    assert result.exit_code == 0, result.output
    entry = _payload(result.stdout)["runs"][0]
    assert entry["n_layers"] == 2
    assert entry["spacings"][0]["center_distance_ang"] == pytest.approx(6.147, abs=0.02)
    assert entry["spacings"][0]["gap_ang"] == pytest.approx(2.985, abs=0.02)


def test_interlayer_computes_binding_energy_against_a_reference(tmp_path: Path) -> None:
    bilayer = _bilayer_dir(tmp_path / "bilayer", energy=-36.8)
    cell, symbols, fracs = build.graphene_monolayer()
    reference = build.run_directory(
        tmp_path / "mono",
        cell=cell,
        symbols=symbols,
        fracs=fracs,
        incar={"ENCUT": 400},
        outcar=build.outcar_text(energy=-18.3),
    )
    result = runner.invoke(
        app, ["interlayer", str(bilayer), "--reference", str(reference), "--json"]
    )
    assert result.exit_code == 0, result.output
    binding = _payload(result.stdout)["runs"][0]["binding"]
    # 4 个原子的双层 vs 2 个原子的单层：参照按原子数放大到 -36.6
    assert binding["total_ev"] == pytest.approx(-0.2, abs=1e-6)
    assert binding["per_atom_ev"] == pytest.approx(-0.05, abs=1e-6)


def test_interlayer_refuses_double_counting(tmp_path: Path) -> None:
    """LUSE_VDW 与 IVDW 同时开：层间距没有可比性，拒绝判定。"""
    cell, symbols, fracs = build.graphite()
    directory = build.run_directory(
        tmp_path / "double",
        cell=cell,
        symbols=symbols,
        fracs=fracs,
        incar={"ENCUT": 520, "LUSE_VDW": True, "IVDW": 11, "GGA": "PE"},
        outcar=None,
    )
    result = runner.invoke(app, ["interlayer", str(directory)])
    assert result.exit_code == 2
    assert "双计" in result.stdout or "同时生效" in result.stdout


def test_interlayer_needs_a_structure(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    result = runner.invoke(app, ["interlayer", str(empty)])
    assert result.exit_code == 2


def test_interlayer_plot_writes_a_png(tmp_path: Path) -> None:
    first = _graphite_dir(tmp_path / "a", energy=-37.0)
    cell, symbols, fracs = build.graphite(c=6.882)
    second = build.run_directory(
        tmp_path / "b",
        cell=cell,
        symbols=symbols,
        fracs=fracs,
        incar={"IVDW": 11},
        outcar=build.outcar_text(energy=-37.4, ivdw=11),
    )
    target = tmp_path / "spacing.png"
    result = runner.invoke(app, ["interlayer", str(first), str(second), "--plot", str(target)])
    assert result.exit_code == 0, result.output
    assert target.is_file() and target.stat().st_size > 1000


# --------------------------------------------------------------------------- vdw-scan


def _scan_dirs(root: Path, *, depth: float = 0.05, d0: float = 3.35) -> list[str]:
    """六个固定 c 的单点：层间距 = c/2，能量来自一条 Morse 曲线。"""
    paths: list[str] = []
    for index in range(6):
        separation = d0 - 0.25 + 0.1 * index
        c = 2.0 * separation
        basis = math.exp(-1.6 * (separation - d0))
        per_atom = -9.0 + depth * (basis**2 - 2.0 * basis)
        cell, symbols, fracs = build.graphite(c=c)
        directory = build.run_directory(
            root / f"scan{index}",
            cell=cell,
            symbols=symbols,
            fracs=fracs,
            incar={"IVDW": 12},
            outcar=build.outcar_text(energy=per_atom * 4, ivdw=12),
        )
        paths.append(str(directory))
    return paths


def test_vdw_scan_fits_the_minimum(tmp_path: Path) -> None:
    paths = _scan_dirs(tmp_path)
    result = runner.invoke(app, ["vdw-scan", *paths, "--json"])
    assert result.exit_code == 0, result.output
    payload = _payload(result.stdout)
    assert payload["schema"] == "assayer.vdw_scan/1"
    fit = payload["fit"]
    assert fit["method"] == "morse"
    assert fit["d0_ang"] == pytest.approx(3.35, abs=0.02)
    assert fit["depth_ev_per_atom"] == pytest.approx(0.05, abs=0.005)
    assert len(payload["points"]) == 6


def test_vdw_scan_cross_checks_with_a_relaxed_run(tmp_path: Path) -> None:
    paths = _scan_dirs(tmp_path)
    relaxed = _graphite_dir(tmp_path / "relaxed")
    result = runner.invoke(app, ["vdw-scan", *paths, "--relaxed", str(relaxed), "--json"])
    assert result.exit_code == 0, result.output
    payload = _payload(result.stdout)
    assert payload["relaxed"]["spacing_ang"] == pytest.approx(3.354, abs=1e-3)
    assert any("一致" in note for note in payload["notes"])


def test_vdw_scan_refuses_a_curve_without_a_minimum(tmp_path: Path) -> None:
    paths: list[str] = []
    for index in range(6):
        c = 6.1 + 0.2 * index
        cell, symbols, fracs = build.graphite(c=c)
        directory = build.run_directory(
            tmp_path / f"mono{index}",
            cell=cell,
            symbols=symbols,
            fracs=fracs,
            incar={"IVDW": 0},
            outcar=build.outcar_text(energy=-36.8 - 0.02 * math.exp(-1.2 * index), ivdw=0),
        )
        paths.append(str(directory))
    result = runner.invoke(app, ["vdw-scan", *paths])
    assert result.exit_code == 2
    assert "极小点" in result.stdout


def test_vdw_scan_refuses_missing_energy(tmp_path: Path) -> None:
    cell, symbols, fracs = build.graphite()
    directory = build.run_directory(
        tmp_path / "no_energy",
        cell=cell,
        symbols=symbols,
        fracs=fracs,
        incar={"IVDW": 12},
        outcar=build.outcar_text(energy=None),
    )
    result = runner.invoke(app, ["vdw-scan", str(directory)])
    assert result.exit_code == 2
    assert "free  energy" in result.stdout


# --------------------------------------------------------------------------- vdw-check


def test_vdw_check_accepts_pbe_d3(tmp_path: Path) -> None:
    directory = _graphite_dir(tmp_path / "clean")
    result = runner.invoke(app, ["vdw-check", str(directory), "--json"])
    assert result.exit_code == 0, result.output
    payload = _payload(result.stdout)
    assert payload["consistent"] is True
    assert payload["setting"]["source"] == "outcar"


def test_vdw_check_flags_an_unsupported_gga(tmp_path: Path) -> None:
    cell, symbols, fracs = build.graphite()
    directory = build.run_directory(
        tmp_path / "mk",
        cell=cell,
        symbols=symbols,
        fracs=fracs,
        incar={"IVDW": 12, "GGA": "MK"},
        outcar=None,
    )
    result = runner.invoke(app, ["vdw-check", str(directory)])
    assert result.exit_code == 2
    assert "d3_unsupported_functional" in result.stdout


def test_vdw_check_reads_the_dftd4_fatal_line(tmp_path: Path) -> None:
    cell, symbols, fracs = build.graphite()
    directory = build.run_directory(
        tmp_path / "d4",
        cell=cell,
        symbols=symbols,
        fracs=fracs,
        incar={"IVDW": 13},
        outcar=build.outcar_text(ivdw=13, dftd4_missing=True, energy=None),
    )
    result = runner.invoke(app, ["vdw-check", str(directory), "--json"])
    assert result.exit_code == 2
    payload = _payload(result.stdout)
    assert payload["dftd4"] == "missing"
    assert any(item["code"] == "dftd4_not_compiled" for item in payload["issues"])


def test_vdw_check_accepts_an_incar_path(tmp_path: Path) -> None:
    incar = tmp_path / "INCAR"
    incar.write_text(build.incar_text({"IVDW": 11, "GGA": "PE"}), encoding="utf-8")
    result = runner.invoke(app, ["vdw-check", "--incar", str(incar), "--json"])
    assert result.exit_code == 0, result.output
    assert _payload(result.stdout)["setting"]["source"] == "incar"


def test_vdw_check_warns_when_dispersion_is_missing_for_vdw_material(
    tmp_path: Path,
) -> None:
    incar = tmp_path / "INCAR"
    incar.write_text(build.incar_text({"ISMEAR": 0}), encoding="utf-8")
    result = runner.invoke(app, ["vdw-check", "--incar", str(incar), "--vdw-dominated", "--json"])
    assert result.exit_code == 0, result.output
    payload = _payload(result.stdout)
    assert any(item["code"] == "vdw_missing" for item in payload["issues"])


# --------------------------------------------------------------------------- heterostructure


def _write_monolayer(path: Path, a: float) -> None:
    cell, symbols, fracs = build.graphene_monolayer(a=a)
    path.write_text(build.poscar(cell, symbols, fracs), encoding="utf-8")


def test_heterostructure_builds_a_poscar(tmp_path: Path) -> None:
    bottom = tmp_path / "graphene.vasp"
    top = tmp_path / "hbn.vasp"
    _write_monolayer(bottom, 2.461)
    _write_monolayer(top, 2.504)
    target = tmp_path / "out" / "POSCAR"
    result = runner.invoke(
        app,
        [
            "heterostructure",
            "--bottom",
            str(bottom),
            "--top",
            str(top),
            "--out",
            str(target),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert target.is_file()
    payload = _payload(result.stdout)
    assert payload["n_atoms"] == 4
    assert payload["match"]["multiple_bottom_a"] == 1
    assert payload["match"]["strain_bottom"] == pytest.approx(0.0087, abs=5e-4)
    assert payload["gap_ang"] == pytest.approx(3.4, abs=1e-6)


def test_heterostructure_refuses_excessive_strain(tmp_path: Path) -> None:
    bottom = tmp_path / "graphene.vasp"
    top = tmp_path / "hbn.vasp"
    _write_monolayer(bottom, 2.461)
    _write_monolayer(top, 2.504)
    result = runner.invoke(
        app,
        [
            "heterostructure",
            "--bottom",
            str(bottom),
            "--top",
            str(top),
            "--max-strain",
            "0.001",
            "--out",
            str(tmp_path / "POSCAR"),
        ],
    )
    assert result.exit_code == 2
    assert "超过门限" in result.stdout


def test_heterostructure_rejects_a_bad_shift(tmp_path: Path) -> None:
    bottom = tmp_path / "graphene.vasp"
    top = tmp_path / "hbn.vasp"
    _write_monolayer(bottom, 2.461)
    _write_monolayer(top, 2.504)
    result = runner.invoke(
        app,
        [
            "heterostructure",
            "--bottom",
            str(bottom),
            "--top",
            str(top),
            "--shift",
            "0.3",
            "--out",
            str(tmp_path / "POSCAR"),
        ],
    )
    assert result.exit_code == 2
    # 选项名可能被 rich 拆成两段样式（见 tests/cli_text.py），先去 ANSI 再断言
    assert "--shift" in plain(result.output)
