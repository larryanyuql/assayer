"""表面/界面分析层与 COHP 解析（P3-09）。

钉两类东西：

* **判据**：真空段怎么定、功函数什么时候必须拒绝、差分电荷什么时候不守恒、
  COHP 的成键/反键符号怎么读——每条都配一个"故意做错"的样本；
* **格式**：``COHPCAR.lobster`` 的列布局（自旋极化会翻倍、逐轨道分辨会一对原子
  占多行）。这一条用 pymatgen 的 ``Cohpcar`` 当**独立解释器**交叉验证：
  两个实现读同一份文本必须得到同一组数，否则就是我们把列读错了。
"""

from __future__ import annotations

import numpy as np
import pytest
from tests import surface_builders as build

from assayer.analysis.surface import (
    charge_difference,
    cohp_summary,
    conservation_refusal,
    layer_boundaries,
    transfer_highlights,
    vacuum_gap,
    vacuum_level,
    work_function,
)
from assayer.engines.vasp.cohp import (
    lobsterin_text,
    parse_cohpcar,
    parse_icohplist,
    write_cohp_inputs,
)
from assayer.models.surface import (
    CHARGE_CONSERVATION_TOLERANCE,
    CohpBond,
    SurfaceFormatError,
)

CELL = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 20.0))
CENTRE = 0.5  # 板层在晶胞中央：真空跨边界，是同一段


# --------------------------------------------------------------------------- 真空段


def test_vacuum_gap_finds_the_wrapping_interval() -> None:
    """板层在中央时真空跨 z=0 与 z=L，必须被认成**一段** 8 Å 而不是两段 4 Å。"""
    coords = [CENTRE * 20.0]
    start, end, width, crossings = vacuum_gap(coords, axis_length=20.0)
    assert width == pytest.approx(20.0)
    assert start == pytest.approx(10.0)
    assert end == pytest.approx(10.0)
    assert crossings == 1


def test_vacuum_gap_picks_the_thicker_side() -> None:
    """板层贴着底面时，真空是"上表面到胞顶"那一大段。"""
    start, end, width, _ = vacuum_gap([1.0, 2.0, 3.0], axis_length=20.0)
    assert width == pytest.approx(18.0)
    assert start == pytest.approx(3.0)
    assert end == pytest.approx(1.0)


def test_vacuum_level_averages_the_middle_only() -> None:
    """两端各 6 Å 的尾巴必须被让开：E_vac 取中央 4 Å。"""
    positions = [(index + 0.5) * 0.1 for index in range(200)]
    # 两端各有一圈 0.5 eV 的"尾巴"（只贴着表面 3 Å 内），中央是真正的 4.0
    values = [4.0 + 0.5 * np.exp(-((min(z, 20.0 - z)) ** 2) / 2.0) for z in positions]
    gap = vacuum_level(positions, values, start_ang=0.0, end_ang=20.0, axis_length=20.0)
    assert gap.window_width_ang == pytest.approx(4.0)
    assert gap.mean_ev == pytest.approx(4.0, abs=0.02)
    assert gap.slope_ev_per_ang == pytest.approx(0.0, abs=1e-3)


def test_vacuum_level_detects_a_macroscopic_slope() -> None:
    """真空里加一条 20 meV/Å 的斜坡 ⇒ 斜率必须被量出来（偶极没修正的指纹）。"""
    positions = [(index + 0.5) * 0.1 for index in range(200)]
    values = [4.0 + 0.020 * z for z in positions]
    gap = vacuum_level(positions, values, start_ang=0.0, end_ang=20.0, axis_length=20.0)
    assert gap.slope_ev_per_ang == pytest.approx(0.020, rel=1e-3)
    assert gap.step_ev == pytest.approx(0.40, rel=1e-2)


# --------------------------------------------------------------------------- 功函数


def _gap(mean_ev: float = 4.0, *, slope: float = 0.0, width: float = 16.0):
    positions = [(index + 0.5) * 0.05 for index in range(int(width / 0.05))]
    values = [mean_ev + slope * z for z in positions]
    return vacuum_level(positions, values, start_ang=0.0, end_ang=width, axis_length=width)


def test_work_function_is_vacuum_minus_fermi() -> None:
    result = work_function(_gap(4.3), 1.1)
    assert result.work_functions[0].value_ev == pytest.approx(3.2)
    assert not result.refusals


def test_work_function_refuses_a_thin_vacuum() -> None:
    """真空只有 6 Å：平台再平也不可信（周期镜像会污染真空能级）。"""
    result = work_function(_gap(4.0, width=6.0), 1.0)
    assert result.refusals
    assert "真空层只有" in result.refusals[0]


def test_work_function_refuses_a_sloped_vacuum_and_reports_both_sides() -> None:
    """20 meV/Å 的斜坡 ⇒ 拒绝，并给出两侧各一个值（不给"平均出来的"单一数）。"""
    result = work_function(_gap(4.0, slope=0.020), 1.0)
    assert result.refusals
    assert "宏观台阶" in result.refusals[0]
    assert len(result.work_functions) == 2
    assert result.spread_ev == pytest.approx(2 * 0.020 * 2.0, abs=0.05)
    assert any("仅作对照" in note for note in result.notes)


# --------------------------------------------------------------------------- 差分电荷


def _density(grid: tuple[int, int, int], volume: float, electrons: float) -> np.ndarray:
    """均匀密度：每格 ``electrons / N`` 个电子（``ρ·V = electrons·N_cells/N``）。"""
    array = np.full(grid, electrons / float(np.prod(grid)))
    return array


def test_charge_difference_conserves_electrons() -> None:
    grid = (4, 4, 20)
    total = _density(grid, 320.0, 9.0)
    slab = _density(grid, 320.0, 8.0)
    fragment = _density(grid, 320.0, 1.0)
    total[0, 0, 15] += 0.4
    total[0, 1, 15] -= 0.4
    result = charge_difference(total, slab, fragment, cell=CELL)
    assert result.total_electrons == pytest.approx(0.0, abs=1e-9)
    assert result.conserved
    assert conservation_refusal(result) is None


def test_charge_difference_refuses_mismatched_grids() -> None:
    result = None
    with pytest.raises(SurfaceFormatError, match="网格不一致"):
        result = charge_difference(
            _density((4, 4, 20), 320.0, 9.0),
            _density((4, 4, 18), 320.0, 8.0),
            _density((4, 4, 20), 320.0, 1.0),
            cell=CELL,
        )
    assert result is None


def test_charge_difference_refuses_unnormalised_chgcar_values() -> None:
    """CHGCAR 原值（ρ·V）直接相减会给出 1e5 量级的"电子" ⇒ 必须报错而不是给数。"""
    grid = (4, 4, 20)
    size = float(np.prod(grid))
    total = _density(grid, 320.0, 9.0) * size
    slab = _density(grid, 320.0, 8.0) * size
    fragment = _density(grid, 320.0, 1.0) * size
    with pytest.raises(SurfaceFormatError, match="CHGCAR 的原值"):
        charge_difference(total, slab, fragment, cell=CELL)


def test_charge_difference_dipole_points_at_the_added_charge() -> None:
    """把电子搬到高 z（吸附质那侧）⇒ 偶极沿 +z 为正。"""
    grid = (4, 4, 20)
    total = _density(grid, 320.0, 9.0)
    slab = _density(grid, 320.0, 8.0)
    fragment = _density(grid, 320.0, 1.0)
    total[0, 0, 2] -= 0.5
    total[0, 0, 17] += 0.5
    result = charge_difference(total, slab, fragment, cell=CELL)
    assert result.dipole_e_ang > 0
    assert result.max_accumulation > 0
    assert result.max_depletion < 0


def test_charge_difference_layers_integrate_to_the_total() -> None:
    grid = (4, 4, 20)
    total = _density(grid, 320.0, 9.0)
    slab = _density(grid, 320.0, 8.0)
    fragment = _density(grid, 320.0, 1.0)
    total[0, 0, 19] += 0.3
    boundaries = (0.0, 10.0, 20.0)
    result = charge_difference(
        total, slab, fragment, cell=CELL, boundaries=boundaries, labels=["下半", "上半"]
    )
    assert [layer.label for layer in result.layers] == ["下半", "上半"]
    assert sum(layer.delta_electrons for layer in result.layers) == pytest.approx(
        result.total_electrons, abs=1e-9
    )
    gained, lost = transfer_highlights(result)
    assert len(gained) == 1 and not lost


def test_layer_boundaries_split_between_layers() -> None:
    """两层原子（z=8.0、8.4 算一层）⇒ 分界落在层间空隙的中点。"""
    boundaries = layer_boundaries([8.0, 8.2, 10.0, 10.3], axis_length=20.0)
    assert boundaries[0] == 0.0
    assert boundaries[-1] == 20.0
    assert boundaries[1] == pytest.approx(9.15, abs=0.2)


# --------------------------------------------------------------------------- COHP 解析


def _cohp_arrays(n: int = 21, *, peak: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    energy = np.linspace(-5.0, 5.0, n)
    cohp = peak * np.exp(-((energy + 1.0) ** 2))
    icohp = np.cumsum(cohp) * (energy[1] - energy[0])
    return cohp, icohp


def test_parse_cohpcar_single_spin() -> None:
    energies = np.linspace(-5.0, 5.0, 21)
    cohp, icohp = _cohp_arrays()
    text = build.cohpcar([("Al1->O2", 1.85, cohp[None, :], icohp[None, :])], energies, efermi=0.0)
    parsed = parse_cohpcar(text)
    assert parsed.spin_polarized is False
    assert parsed.entries == 2
    assert len(parsed.pairs) == 1
    label, length, sites, parsed_cohp, parsed_icohp = parsed.pairs[0]
    assert label == "Al1-O2"
    assert length == pytest.approx(1.85)
    assert sites == (0, 1)
    assert np.allclose(parsed_cohp[0], cohp, atol=1e-6)
    assert np.allclose(parsed_icohp[0], icohp, atol=1e-6)


def test_parse_cohpcar_spin_polarized_keeps_both_blocks() -> None:
    """自旋极化时列数翻倍：第二块必须被读成自旋向下，而不是被当成另一条键。"""
    energies = np.linspace(-5.0, 5.0, 21)
    up, icohp_up = _cohp_arrays(peak=1.0)
    down, icohp_down = _cohp_arrays(peak=-0.4)
    text = build.cohpcar(
        [("Al1->O2", 1.85, np.stack([up, down]), np.stack([icohp_up, icohp_down]))],
        energies,
        spins=2,
    )
    parsed = parse_cohpcar(text)
    assert parsed.spin_polarized is True
    assert parsed.n_spins == 2
    _label, _length, _sites, cohp, icohp = parsed.pairs[0]
    assert cohp.shape == (2, 21)
    assert np.allclose(cohp[0], up, atol=1e-6)
    assert np.allclose(cohp[1], down, atol=1e-6)
    assert icohp.shape == (2, 21)


def test_parse_cohpcar_sums_orbital_resolved_rows_for_the_same_pair() -> None:
    """同一对原子占两行（逐轨道）⇒ 按列相加，标签只出现一次。"""
    energies = np.linspace(-5.0, 5.0, 21)
    a, ia = _cohp_arrays(peak=1.0)
    b, ib = _cohp_arrays(peak=0.25)
    text = build.cohpcar(
        [
            ("Al1[3p]->O2[2p]", 1.85, a[None, :], ia[None, :]),
            ("Al1[3s]->O2[2s]", 1.85, b[None, :], ib[None, :]),
        ],
        energies,
    )
    parsed = parse_cohpcar(text)
    assert parsed.entries == 3
    assert len(parsed.pairs) == 1
    assert parsed.orbital_resolved is True
    _label, _length, _sites, cohp, _icohp = parsed.pairs[0]
    assert np.allclose(cohp[0], a + b, atol=1e-6)


def test_parse_cohpcar_rejects_column_mismatch() -> None:
    """两行标签却只剩一份数据列（标签被改坏）⇒ 列数与键数对不上，不许猜。"""
    energies = np.linspace(-5.0, 5.0, 11)
    cohp, icohp = _cohp_arrays(n=11)
    text = build.cohpcar(
        [
            ("Al1->O2", 1.85, cohp[None, :], icohp[None, :]),
            ("Al3->O2", 1.92, cohp[None, :], icohp[None, :]),
        ],
        energies,
    )
    broken = text.replace(" No.2:", " ####:")
    with pytest.raises(SurfaceFormatError, match="对不上"):
        parse_cohpcar(broken)


def test_parse_cohpcar_rejects_unsorted_energies() -> None:
    energies = np.linspace(-5.0, 5.0, 11)
    cohp, icohp = _cohp_arrays(n=11)
    text = build.cohpcar([("Al1->O2", 1.85, cohp[None, :], icohp[None, :])], energies)
    lines = text.splitlines()
    header_len = len(lines) - 11
    body = lines[header_len:]
    body[1], body[2] = body[2], body[1]
    broken = "\n".join(lines[:header_len] + body) + "\n"
    with pytest.raises(SurfaceFormatError, match="升序"):
        parse_cohpcar(broken)


def test_pymatgen_reads_the_same_fixture_identically(tmp_path) -> None:
    """交叉验证：pymatgen 的 ``Cohpcar`` 与我们的解析器必须得到同一组数。

    pymatgen 是**独立实现**（列索引按 ``2·(bond + spin·entries) + 3``），两边一致
    才说明这份夹具与我们的列映射都对。
    """
    pymatgen = pytest.importorskip("pymatgen.io.lobster")
    energies = np.linspace(-6.0, 4.0, 31)
    a, ia = _cohp_arrays(peak=1.0)
    energies = np.linspace(-6.0, 4.0, a.size)
    b, ib = _cohp_arrays(peak=0.5)
    text = build.cohpcar(
        [("Al1->O2", 1.85, a[None, :], ia[None, :]), ("Al3->O2", 1.92, b[None, :], ib[None, :])],
        energies,
    )
    path = tmp_path / "COHPCAR.lobster"
    path.write_text(text, encoding="utf-8")
    oracle = pymatgen.Cohpcar(filename=str(path))
    parsed = parse_cohpcar(text)
    from pymatgen.electronic_structure.core import Spin

    assert np.allclose(oracle.energies, parsed.energies)
    assert np.allclose(
        oracle.cohp_data["average"]["COHP"][Spin.up], parsed.average_cohp[0], atol=1e-6
    )
    for index, (_label, _length, _sites, cohp, icohp) in enumerate(parsed.pairs):
        key = str(index + 1)
        assert np.allclose(oracle.cohp_data[key]["COHP"][Spin.up], cohp[0], atol=1e-6)
        assert np.allclose(oracle.cohp_data[key]["ICOHP"][Spin.up], icohp[0], atol=1e-6)


def test_parse_icohplist_reads_lengths_and_values() -> None:
    text = build.icohplist([("Al1", "O2", 1.85, -1.234), ("Al3", "O2", 1.92, -0.456)])
    entries = parse_icohplist(text)
    assert [entry.label for entry in entries] == ["Al1-O2", "Al3-O2"]
    assert entries[0].length == pytest.approx(1.85)
    assert entries[0].total == pytest.approx(-1.234)


def test_lobsterin_lists_one_line_per_element_pair(tmp_path) -> None:
    text = lobsterin_text(elements=["Al", "O"])
    assert "basisSet pbeVaspFit2015" in text
    assert text.count("cohpGenerator") == 1
    assert "between element Al element O" in text
    path = write_cohp_inputs(tmp_path, elements=["Al", "O"])
    assert path.is_file()
    assert (tmp_path / "README.lobster").is_file()
    assert "WAVECAR" in (tmp_path / "README.lobster").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- COHP 判定


def test_cohp_summary_reads_bonding_and_antibonding() -> None:
    energies = np.linspace(-5.0, 5.0, 101)
    # 成键峰在 −2 eV、反键峰在 −0.5 eV（都在 E_F=0 以下）
    cohp = 2.0 * np.exp(-((energies + 2.0) ** 2) / 0.2) - 0.8 * np.exp(
        -((energies + 0.5) ** 2) / 0.1
    )
    icohp = np.concatenate([[0.0], np.cumsum(0.5 * (cohp[1:] + cohp[:-1]) * np.diff(energies))])
    bond = CohpBond(
        label="Al1-O2", length_ang=1.85, sites=(0, 1), cohp=cohp[None, :], icohp=icohp[None, :]
    )
    analysis = cohp_summary([bond], energies, 0.0)
    summary = analysis.summaries[0]
    assert summary.bonding > 0
    assert summary.antibonding < 0
    assert summary.antibonding_below_fermi is True
    assert summary.icohp_at_fermi == pytest.approx(float(np.interp(0.0, energies, icohp)))
    assert any("反键态" in note for note in analysis.notes)


def test_cohp_summary_flags_antibonding_only_below_the_limit() -> None:
    """−COHP 只轻微为负（< 门限）时不算"有反键态"，免得把数值尾巴当结论。"""
    energies = np.linspace(-5.0, 5.0, 101)
    cohp = 1.0 * np.exp(-((energies + 1.0) ** 2)) - 0.002
    icohp = np.concatenate([[0.0], np.cumsum(0.5 * (cohp[1:] + cohp[:-1]) * np.diff(energies))])
    bond = CohpBond(label="x", cohp=cohp[None, :], icohp=icohp[None, :])
    analysis = cohp_summary([bond], energies, 0.0)
    assert analysis.summaries[0].antibonding_below_fermi is False


def test_cohp_summary_rejects_fermi_below_all_energies() -> None:
    energies = np.linspace(0.0, 5.0, 11)
    cohp = np.ones((1, 11))
    icohp = np.cumsum(cohp, axis=1)
    bond = CohpBond(label="x", cohp=cohp, icohp=icohp)
    with pytest.raises(SurfaceFormatError, match="E_F 给错了"):
        cohp_summary([bond], energies, -1.0)


def test_charge_conservation_tolerance_is_the_documented_one() -> None:
    assert pytest.approx(0.02) == CHARGE_CONSERVATION_TOLERANCE
