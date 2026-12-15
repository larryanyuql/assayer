"""BoltzTraP2 输入导出（P3-07）：GENE 格式、Rydberg/Bohr 换算、拒绝半份数据。

**为什么这些用例值得写**：``.energy`` 用 **Rydberg** 能量和**分数坐标**，``.structure``
用 **Bohr** 晶格。三处单位错一个，``btp2`` 那边的带隙、有效质量、输运系数会整体缩放，
而本机没有 ``btp2``（无外网）——所以只能用手算的期望值把格式钉死在测试里。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from assayer.engines.vasp.boltztrap import (
    BOHR_IN_ANGSTROM,
    RYDBERG_IN_EV,
    BoltztrapFormatError,
    energy_text,
    mesh_shape,
    structure_text,
    write_inputs,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "transport"


# --------------------------------------------------------------------------- .energy


def test_energy_text_converts_to_rydberg_and_keeps_fractional_k() -> None:
    text = energy_text(
        [[0.0, 0.0, 0.0], [0.5, 0.25, 0.75]],
        [[-10.0, 1.0], [-9.0, 2.0]],
        title="demo",
    )
    lines = text.splitlines()
    assert lines[0] == "demo"
    assert lines[1] == "2 1 0", "第二行是 NKPTS NSPIN 0"
    assert lines[2].split()[:3] == ["0.0000000000", "0.0000000000", "0.0000000000"]
    assert lines[2].split()[3] == "2", "每个 k 点行尾是本点的带数"
    # 能量逐条一行、单位 Ry
    assert float(lines[3]) == pytest.approx(-10.0 / RYDBERG_IN_EV, rel=1e-9)
    assert float(lines[4]) == pytest.approx(1.0 / RYDBERG_IN_EV, rel=1e-9)
    assert lines[5].split()[:3] == ["0.5000000000", "0.2500000000", "0.7500000000"]
    assert len(lines) == 2 + 2 * (1 + 2)


def test_energy_text_refuses_spin_polarized_export() -> None:
    """共线极化要把向下通道整份重列；本机无法验证这个约定 ⇒ 拒绝。"""
    with pytest.raises(BoltztrapFormatError, match="NSPIN"):
        energy_text([[0.0, 0.0, 0.0]], [[-1.0, 1.0]], nspin=2)


def test_energy_text_refuses_ragged_bands() -> None:
    with pytest.raises(BoltztrapFormatError, match="条带"):
        energy_text([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], [[-1.0, 1.0], [-1.0]])


def test_energy_text_refuses_empty() -> None:
    with pytest.raises(BoltztrapFormatError, match="k 点"):
        energy_text([], [])


# ------------------------------------------------------------------------ .structure


def test_structure_text_converts_lattice_to_bohr() -> None:
    text = structure_text(
        [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        ["Si", "Si"],
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        title="demo",
    )
    lines = text.splitlines()
    assert lines[0] == "demo"
    assert float(lines[1].split()[0]) == pytest.approx(5.0 / BOHR_IN_ANGSTROM, rel=1e-12)
    assert lines[4] == "2"
    assert lines[5].split()[0] == "Si"
    assert [float(value) for value in lines[5].split()[1:]] == pytest.approx([0.0, 0.0, 0.0])
    assert float(lines[6].split()[1]) == pytest.approx(0.25, abs=1e-9)


def test_structure_text_refuses_degenerate_lattice() -> None:
    with pytest.raises(BoltztrapFormatError, match="体积"):
        structure_text([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]], ["Si"], [[0, 0, 0]])


def test_structure_text_refuses_atom_count_mismatch() -> None:
    with pytest.raises(BoltztrapFormatError, match="原子数"):
        structure_text([[5.0, 0, 0], [0, 5.0, 0], [0, 0, 5.0]], ["Si", "Si"], [[0, 0, 0]])


# --------------------------------------------------------------------------- 写盘


def test_write_inputs_creates_both_files(tmp_path: Path) -> None:
    paths = write_inputs(
        tmp_path,
        kpoints=[[0.0, 0.0, 0.0]],
        eigenvalues=[[-10.0, 1.0]],
        lattice=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional=[[0.0, 0.0, 0.0]],
        prefix="case",
    )
    assert [path.name for path in paths] == ["case.energy", "case.structure"]
    assert all(path.is_file() for path in paths)


# --------------------------------------------------------------------------- 网格判定


def test_mesh_shape_accepts_full_grid_and_rejects_wedge() -> None:
    full = [[i / 4.0, j / 4.0, k / 4.0] for i in range(4) for j in range(4) for k in range(4)]
    assert mesh_shape(full) == (4, 4, 4)
    wedge = [point for point in full if point[0] <= point[1] <= point[2]]
    assert mesh_shape(wedge) is None


def test_mesh_shape_rejects_irreducible_mesh() -> None:
    """真实场景：ISYM=0 的 16\u00b3 只给 2052 点（时间反演约化），凑不出 4096。

    这里用棋盘格（i+j+k 为偶）模拟"少了一半点"：8\u00b3 的 512 个点只留下 256 个，
    各轴的取值仍是 8 个 ⇒ 8\u00b3 \u2260 256，必须判成"不是网格"。
    """
    full = [[i / 8.0, j / 8.0, k / 8.0] for i in range(8) for j in range(8) for k in range(8)]
    checkerboard = [
        point
        for index, point in enumerate(full)
        if (round(point[0] * 8) + round(point[1] * 8) + round(point[2] * 8)) % 2 == 0
    ]
    assert len(checkerboard) == 256
    assert mesh_shape(checkerboard) is None


# --------------------------------------------------------------------------- 真实样本


def test_real_patch_fixture_is_not_a_grid() -> None:
    """Δ 谷的 123 点 patch 不能被当成网格（否则会被送去算玻尔兹曼）。"""
    kpoints = _read_kpoints(FIXTURES / "si_delta_patch" / "EIGENVAL")
    assert len(kpoints) == 123
    assert mesh_shape(kpoints) is None


def test_real_full_grid_fixture_is_a_grid() -> None:
    kpoints = _read_kpoints(FIXTURES / "si_mesh4" / "EIGENVAL")
    assert len(kpoints) == 64
    assert mesh_shape(kpoints) == (4, 4, 4)


def _read_kpoints(path: Path) -> list[list[float]]:
    from assayer.engines.vasp.eigenval import parse_eigenval

    bands = parse_eigenval(path.read_text(encoding="utf-8"))
    return bands.kpoints
