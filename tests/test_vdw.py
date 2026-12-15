"""vdW 主导体系：分层、层间距、E(d) 拟合、自洽判据、异质结匹配（P3-10）。

钉两类东西：

* **判据**：层怎么分（面间距阈值）、层间距的两个口径、什么组合算"不自洽"
  （双计 / D4 没编译 / D3 配 MK 会 fatal）、异质结什么时候必须拒绝；
* **数据表**：``IVDW=11`` 是零阻尼、``12`` 是 BJ、``13`` 是 D4——这组对应关系
  在 VASP 6.5.0 源码里与"常识"相反，写反了不报错、只让层间距差 0.05–0.1 Å，
  所以用测试钉住。
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from tests import vdw_builders as build

from assayer.analysis.vdw import (
    binding_energy,
    build_heterostructure,
    consistency,
    consistency_issues,
    fit_equilibrium,
    interlayer_offset,
    lattice_match,
    layered_stack,
)
from assayer.engines.vasp.vdw import (
    dftd4_state,
    vdw_setting_from_incar,
    vdw_setting_from_outcar,
)
from assayer.models.vdw import (
    D3_GGA_METHODS,
    DFTD4_IVDW,
    SCHEMES,
    ScanPoint,
    VdwFormatError,
    VdwSetting,
    identify_nonlocal,
    scheme_for_ivdw,
)

# --------------------------------------------------------------------------- 分层


def test_graphite_splits_into_two_layers() -> None:
    cell, symbols, fracs = build.graphite()
    stack = layered_stack(cell, fracs, symbols)
    assert stack.n_layers == 2
    assert stack.spacings[0].center_distance_ang == pytest.approx(3.354, abs=1e-3)
    # 单原子层：层心距与间隙相等
    assert stack.spacings[0].gap_ang == pytest.approx(3.354, abs=1e-3)
    assert stack.uniform


def test_hexagonal_in_plane_shift_uses_full_lattice_vectors() -> None:
    """理想 AB 堆垛的面内位移是 a/√3；按分量独立减 |a_i| 会给出 1.04 Å（P3-12）。

    六方晶胞里 a2 同时改变 x 与 y，"两个笛卡尔分量各自减去 n·|a_i|"会走到晶格上
    不存在的点。这条用例钉住完整晶格矢量平移。
    """
    a, c = 2.46, 6.70
    cell = [[a, 0.0, 0.0], [-a / 2, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, c]]
    fracs = [[0.0, 0.0, 0.0], [1 / 3, 2 / 3, 0.5]]
    shift, distance = interlayer_offset(cell, fracs, [0], [1])
    assert shift == pytest.approx(a / math.sqrt(3), abs=1e-3)
    assert distance == pytest.approx(math.hypot(a / math.sqrt(3), c / 2), abs=1e-3)


def test_mos2_keeps_three_planes_in_one_layer() -> None:
    """S–Mo–S 三个面的间距只有 1.58 Å：必须并成一层，而不是三层。"""
    cell, symbols, fracs = build.mos2()
    stack = layered_stack(cell, fracs, symbols)
    assert stack.n_layers == 2
    layer = stack.layers[0]
    assert len(layer.planes) == 3
    assert layer.thickness_ang == pytest.approx(3.16, abs=1e-2)
    spacing = stack.spacings[0]
    assert spacing.center_distance_ang == pytest.approx(6.147, abs=1e-2)
    assert spacing.gap_ang == pytest.approx(2.985, abs=1e-2)
    # 两个口径差 3 Å：只报一个必然读错
    assert spacing.center_distance_ang - spacing.gap_ang > 3.0


def test_single_layer_has_no_spacing_but_says_so() -> None:
    cell, symbols, fracs = build.graphene_monolayer()
    stack = layered_stack(cell, fracs, symbols)
    assert stack.n_layers == 1
    assert stack.spacings == ()
    assert stack.mean_spacing_ang is None
    assert any("只有一层" in note for note in stack.notes)


def test_bilayer_gap_equals_requested_value() -> None:
    cell, symbols, fracs = build.bilayer(gap=3.35)
    stack = layered_stack(cell, fracs, symbols)
    assert stack.n_layers == 2
    assert stack.spacings[0].gap_ang == pytest.approx(3.35, abs=1e-3)


def test_layer_threshold_ambiguity_is_reported() -> None:
    """面间距正好落在阈值 ±10% 内时不准默默分类。"""
    a, c = 2.461, 6.708
    cell = build.hexagonal(a, c)
    symbols = ["C", "C"]
    fracs = [[0.0, 0.0, 0.0], [0.0, 0.0, 2.05 / c]]  # 面间距 2.05 Å，阈值 2.0
    stack = layered_stack(cell, fracs, symbols, layer_gap=2.0)
    assert stack.ambiguous
    assert any("阈值" in note for note in stack.notes)


def test_layer_gap_below_threshold_merges_planes() -> None:
    a, c = 2.461, 6.708
    cell = build.hexagonal(a, c)
    fracs = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.80 / c]]
    stack = layered_stack(cell, fracs, ["C", "C"], layer_gap=2.0)
    assert stack.n_layers == 1  # 1.8 Å < 2.0 Å → 同一层的两个面
    assert not stack.ambiguous


def test_leftover_periodic_gap_is_noted_for_slab() -> None:
    """双层模型：层间的 1 个间距 + 真空的周期闭合间隙——后者不能当成层间距。"""
    cell, symbols, fracs = build.bilayer(gap=3.35, vacuum=20.0)
    stack = layered_stack(cell, fracs, symbols)
    assert len(stack.spacings) == 1
    assert any("周期闭合间隙" in note for note in stack.notes)


def test_layered_stack_refuses_empty_and_mismatched() -> None:
    cell = build.hexagonal(2.461, 6.708)
    with pytest.raises(VdwFormatError):
        layered_stack(cell, np.empty((0, 3)), [])
    with pytest.raises(VdwFormatError):
        layered_stack(cell, [[0.0, 0.0, 0.0]], ["C", "C"])


# --------------------------------------------------------------------------- 方案登记表


def test_ivdw_numbering_matches_vasp_source() -> None:
    """11 = D3(零阻尼)、12 = D3(BJ)、13 = D4。写反不会报错，所以必须钉住。"""
    assert scheme_for_ivdw(11) is not None and scheme_for_ivdw(11).key == "d3_zero"
    assert scheme_for_ivdw(12) is not None and scheme_for_ivdw(12).key == "d3_bj"
    assert scheme_for_ivdw(DFTD4_IVDW) is not None
    assert scheme_for_ivdw(DFTD4_IVDW).key == "d4"
    assert scheme_for_ivdw(0) is None
    assert scheme_for_ivdw(99) is None


def test_d4_declares_the_dftd4_requirement() -> None:
    assert "dftd4" in SCHEMES["d4"].requires
    assert not SCHEMES["d3_bj"].requires


def test_d3_functional_table_covers_pbe_but_not_optb86b() -> None:
    assert D3_GGA_METHODS["PE"] == "pbe"
    assert "MK" not in D3_GGA_METHODS
    assert "ML" not in D3_GGA_METHODS


def test_identify_optb86b_variant() -> None:
    variant = identify_nonlocal("MK", 0.0, 0.1234, 1.0)
    assert variant is not None and variant.key == "optb86b"


def test_unrecognised_vdw_df_returns_none() -> None:
    assert identify_nonlocal("PE", None, None, None) is None
    assert identify_nonlocal("MK", 0.0, 0.1234, 0.5) is None


# --------------------------------------------------------------------------- 读设置


def test_outcar_setting_reads_echoes() -> None:
    text = build.outcar_text(ivdw=12, gga="PE")
    setting = vdw_setting_from_outcar(text)
    assert setting.ivdw == 12
    assert setting.luse_vdw is False
    assert setting.gga == "PE"
    assert setting.vdw_s8 == pytest.approx(0.7875)
    assert setting.vdw_a1 == pytest.approx(0.4289)
    assert setting.source == "outcar"


def test_outcar_setting_reads_vdw_df_block() -> None:
    text = build.outcar_text(luse_vdw=True, gga="MK", param1=0.1234, param2=1.0, ivdw=0)
    setting = vdw_setting_from_outcar(text)
    assert setting.luse_vdw is True
    assert setting.variant is not None and setting.variant.key == "optb86b"
    assert "optB86b" in setting.label()


def test_incar_setting_parses_text_values() -> None:
    tags = {
        "IVDW": "11",
        "GGA": "PE",
        "LUSE_VDW": ".FALSE.",
        "PARAM1": "0.1234",
    }
    setting = vdw_setting_from_incar(tags)
    assert setting.ivdw == 11
    assert setting.param1 == pytest.approx(0.1234)
    assert setting.source == "incar"


def test_dftd4_state_detects_the_fatal_line() -> None:
    assert dftd4_state(build.outcar_text(dftd4_missing=True)) == "missing"
    assert dftd4_state(build.outcar_text(ivdw=11)) is None


# --------------------------------------------------------------------------- 自洽判据


def _codes(issues: list) -> set[str]:
    return {issue.code for issue in issues}


def test_double_counting_is_an_error() -> None:
    setting = VdwSetting(ivdw=11, luse_vdw=True, gga="PE")
    issues = consistency_issues(setting)
    assert "vdw_double_counting" in _codes(issues)
    assert any(issue.severity == "error" for issue in issues)


def test_d4_without_dftd4_build_is_an_error() -> None:
    setting = VdwSetting(ivdw=13)
    issues = consistency_issues(
        setting, outcar_text=build.outcar_text(dftd4_missing=True, ivdw=13, energy=None)
    )
    assert "dftd4_not_compiled" in _codes(issues)


def test_d4_without_evidence_is_only_a_warning() -> None:
    issues = consistency_issues(VdwSetting(ivdw=13))
    codes = _codes(issues)
    assert "dftd4_build_unverified" in codes
    assert "dftd4_not_compiled" not in codes
    assert all(issue.severity != "error" for issue in issues)


def test_d3_with_optb86b_is_an_error() -> None:
    """GGA=MK 不在 D3 参数表里：VASP 会 'Unsupported xc functional' 直接 fatal。"""
    issues = consistency_issues(VdwSetting(ivdw=12, gga="MK"))
    assert "d3_unsupported_functional" in _codes(issues)


def test_d3_with_pbe_is_clean() -> None:
    issues = consistency_issues(VdwSetting(ivdw=12, gga="PE"))
    assert "d3_unsupported_functional" not in _codes(issues)
    assert all(issue.severity != "error" for issue in issues)


def test_manual_d3_parameters_silence_the_functional_error() -> None:
    """显式给 VDW_S8/VDW_SR 是 VASP 允许的逃生门：此时参数由用户负责。"""
    issues = consistency_issues(VdwSetting(ivdw=12, gga="MK", vdw_s8=0.72, vdw_sr=1.21))
    codes = _codes(issues)
    assert "d3_unsupported_functional" not in codes
    assert "d3_manual_parameters" in codes


def test_vdw_df_identification_notes_missing_aggac() -> None:
    """OUTCAR 不回显 AGGAC：靠 GGA+PARAM 识别时要注明这一项没核对。"""
    text = build.outcar_text(luse_vdw=True, gga="MK", param1=0.1234, param2=1.0, ivdw=0)
    verdict = consistency(vdw_setting_from_outcar(text))
    assert verdict.consistent
    assert "vdw_df_aggac_not_echoed" in _codes(list(verdict.issues))


def test_custom_vdw_df_combination_warns() -> None:
    issues = consistency_issues(VdwSetting(ivdw=0, luse_vdw=True, gga="PE"))
    assert "vdw_df_nonstandard" in _codes(issues)


def test_vdw_df_params_without_luse_vdw_warn() -> None:
    issues = consistency_issues(VdwSetting(ivdw=12, gga="PE", param1=0.1234, param2=1.0))
    assert "vdw_df_params_ignored" in _codes(issues)


def test_missing_dispersion_on_vdw_material_warns() -> None:
    issues = consistency_issues(VdwSetting(ivdw=0), vdw_dominated=True)
    assert "vdw_missing" in _codes(issues)
    plain = consistency_issues(VdwSetting(ivdw=0))
    assert "vdw_none" in _codes(plain)


def test_consistency_wrapper_exposes_errors() -> None:
    verdict = consistency(VdwSetting(ivdw=11, luse_vdw=True, gga="PE"))
    assert not verdict.consistent
    assert verdict.errors and verdict.errors[0].code == "vdw_double_counting"


# --------------------------------------------------------------------------- 结合能


def test_binding_energy_per_atom_and_area() -> None:
    result = binding_energy(-37.0, -37.2, 4, area_ang2=8.6)
    assert result.total_ev == pytest.approx(0.2)
    assert result.per_atom_ev == pytest.approx(0.05)
    assert result.per_area_ev_ang2 == pytest.approx(0.2 / 8.6)


def test_binding_energy_refuses_zero_atoms() -> None:
    with pytest.raises(VdwFormatError):
        binding_energy(-1.0, -1.0, 0)


# --------------------------------------------------------------------------- E(d) 拟合


def _morse_points(
    d0: float, depth: float, a: float, asymptote: float, *, count: int = 7
) -> list[ScanPoint]:
    """合成一条 Morse 曲线；``n_atoms=1`` 让 ``energy_ev`` 就是每原子能量。"""
    points: list[ScanPoint] = []
    for index in range(count):
        separation = d0 - 0.45 + 0.15 * index
        basis = math.exp(-a * (separation - d0))
        energy = asymptote + depth * (basis**2 - 2.0 * basis)
        points.append(ScanPoint(separation_ang=separation, energy_ev=energy, n_atoms=1))
    return points


def test_fit_recovers_morse_parameters() -> None:
    points = _morse_points(d0=3.35, depth=0.055, a=1.7, asymptote=-18.4)
    fit = fit_equilibrium(points)
    assert fit.d0_ang == pytest.approx(3.35, abs=0.01)
    assert fit.depth_ev_per_atom == pytest.approx(0.055, abs=2e-3)
    assert fit.asymptote_ev_per_atom == pytest.approx(-18.4, abs=2e-3)
    assert fit.residual_ev < 1e-3
    assert fit.method == "morse"
    assert fit.d0_quadratic_ang == pytest.approx(3.35, abs=0.03)


def test_fit_ignores_the_energy_zero() -> None:
    """把整条曲线平移 100 eV，拟合出的 d0 与阱深必须不变。"""
    base = _morse_points(d0=3.5, depth=0.04, a=1.5, asymptote=-18.4)
    shifted = [
        ScanPoint(separation_ang=p.separation_ang, energy_ev=p.energy_ev + 100.0, n_atoms=1)
        for p in base
    ]
    assert fit_equilibrium(base).d0_ang == pytest.approx(fit_equilibrium(shifted).d0_ang, abs=1e-6)
    assert fit_equilibrium(base).depth_ev_per_atom == pytest.approx(
        fit_equilibrium(shifted).depth_ev_per_atom, abs=1e-3
    )


def test_fit_refuses_to_invent_a_minimum() -> None:
    """只有下降段的曲线（PBE 那种层间基本不结合）：要么拒绝，要么明说极小点在范围外。"""
    points = [
        ScanPoint(
            separation_ang=3.0 + 0.1 * index,
            energy_ev=-18.4 - 0.03 * math.exp(-1.5 * 0.1 * index),
            n_atoms=1,
        )
        for index in range(7)
    ]
    try:
        fit = fit_equilibrium(points)
    except VdwFormatError as exc:
        assert "极小点" in str(exc)
    else:
        assert any("之外" in note for note in fit.notes)


def test_fit_needs_four_points_and_a_wide_range() -> None:
    with pytest.raises(VdwFormatError):
        fit_equilibrium(_morse_points(3.35, 0.05, 1.6, -18.4, count=3))
    narrow = [
        ScanPoint(separation_ang=value, energy_ev=-18.4, n_atoms=4)
        for value in (3.30, 3.35, 3.40, 3.45)
    ]
    with pytest.raises(VdwFormatError):
        fit_equilibrium(narrow)


def test_quadratic_fit_is_available_for_cross_check() -> None:
    points = _morse_points(d0=3.4, depth=0.05, a=1.6, asymptote=-18.0)
    fit = fit_equilibrium(points, method="quadratic")
    assert fit.method == "quadratic"
    assert fit.d0_ang == pytest.approx(3.4, abs=0.05)


# --------------------------------------------------------------------------- 异质结


def _structure(cell, symbols, fracs):
    from pymatgen.io.vasp import Poscar

    return Poscar.from_str(build.poscar(cell, symbols, fracs)).structure


def test_lattice_match_picks_the_smallest_commensurate_cell() -> None:
    match = lattice_match(2.461, 2.504)
    assert match["multiple_bottom"] == 1 and match["multiple_top"] == 1
    assert match["common_ang"] == pytest.approx(2.4825, abs=1e-6)
    assert abs(match["strain_bottom"]) == pytest.approx(0.0087, abs=5e-4)


def test_build_heterostructure_graphene_on_hbn() -> None:
    bottom = _structure(*build.graphene_monolayer())
    top = _structure(*build.graphene_monolayer(a=2.504))
    result = build_heterostructure(bottom, top, gap=3.35, vacuum=20.0)
    assert result.n_atoms == 4
    assert result.c_ang == pytest.approx(23.35, abs=1e-6)
    stack = layered_stack(
        result.structure.lattice.matrix,
        result.structure.frac_coords,
        [str(site.specie) for site in result.structure],
    )
    assert stack.spacings[0].gap_ang == pytest.approx(3.35, abs=1e-3)


def test_build_heterostructure_refuses_a_bulk_layer() -> None:
    bottom = _structure(*build.graphite())
    top = _structure(*build.graphene_monolayer(a=2.504))
    with pytest.raises(VdwFormatError, match="单层"):
        build_heterostructure(bottom, top)


def test_build_heterostructure_refuses_excessive_strain() -> None:
    bottom = _structure(*build.graphene_monolayer())
    top = _structure(*build.graphene_monolayer(a=2.504))
    with pytest.raises(VdwFormatError, match="超过门限"):
        build_heterostructure(bottom, top, max_strain=0.001)


def test_build_heterostructure_refuses_mismatched_angles() -> None:
    bottom = _structure(*build.graphene_monolayer())
    square = (
        ((2.5, 0.0, 0.0), (0.0, 2.5, 0.0), (0.0, 0.0, 25.0)),
        ["C", "C"],
        [[0.0, 0.0, 0.5], [0.5, 0.5, 0.5]],
    )
    top = _structure(*square)
    with pytest.raises(VdwFormatError, match="夹角"):
        build_heterostructure(bottom, top)
