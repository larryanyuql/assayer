"""P0/B-2 回归：非正交晶胞的倒格矢长度与 k 网格（六方/单斜）。

缺陷（内部审查报告，B-2）：``reciprocal_lengths`` 取
``inv(A).T`` 的**列**范数，而 ``inv(A).T`` 的**行**才是倒格矢 b_i
（``a_i · b_k = δ_ik`` ⇒ 行为 b_k 的矩阵 ``B`` 满足 ``A·Bᵀ = I``，即
``B = inv(A)ᵀ``）。立方/四方/正交晶胞的 ``inv(A)`` 是对角阵、行列范数相同 ⇒
旧用例全用立方 Si/Al，永远发现不了；六方（a=b 等价轴拿到不同网格数）、
单斜、三斜则系统性偏斜，且校验器曾复制同一错公式，错网格复核"自洽"放行。

独立验算口径（不拿被测函数自己验证自己）：pymatgen ``Lattice.d_hkl`` 给出
(hkl) 面间距 d，而 ``1/d_(100) = |b_1|``、``1/d_(010) = |b_2|``、
``1/d_(001) = |b_3|``；等价地 ``lattice.reciprocal_lattice.abc / 2π``。
"""

from __future__ import annotations

import math

import pytest
from pymatgen.core import Lattice, Structure

from assayer.engines.base import ValidationContext
from assayer.engines.kpoints import densify_grid, reciprocal_lengths
from assayer.engines.validators import kpoints as shared_kpoints_validator
from assayer.engines.validators.kpoints import validate_kpoint_density
from assayer.models.material import Dimensionality, MaterialSpec
from assayer.models.plan import Severity

#: 六方测试晶胞：a=b=3.16 Å、c=20 Å（MoS₂ 型板层/hcp 常用尺寸）
HEX_A = 3.16
HEX_C = 20.0
#: 目标 k 点密度（Å⁻¹）
DENSITY = 40.0


def _hexagonal_material() -> MaterialSpec:
    """六方 MoS₂ 型小胞——a、b 是对称等价轴。"""
    structure = Structure(
        Lattice.hexagonal(HEX_A, HEX_C),
        ["Mo", "S"],
        [[0.0, 0.0, 0.0], [1 / 3, 2 / 3, 0.1]],
    )
    return MaterialSpec(structure=structure, dimensionality=Dimensionality.BULK_3D)


def _monoclinic_material() -> MaterialSpec:
    """单斜晶胞（β=104°：a、c 非正交；b 与 a、c 都正交）。"""
    structure = Structure(
        Lattice.from_parameters(5.2, 6.7, 7.1, 90.0, 104.0, 90.0),
        ["Fe", "O"],
        [[0.0, 0.0, 0.0], [0.31, 0.27, 0.42]],
    )
    return MaterialSpec(structure=structure, dimensionality=Dimensionality.BULK_3D)


def _d_hkl_reciprocals(lattice: Lattice) -> tuple[float, float, float]:
    """独立真值：|b_i| = 1 / d_hkl(e_i)（只经过 pymatgen，不经过被测函数）。"""
    return tuple(  # type: ignore[return-value]
        1.0 / float(lattice.d_hkl(index)) for index in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    )


# ---------------------------------------------------------------------------
# 倒格矢长度：与 pymatgen d_hkl 独立验算一致
# ---------------------------------------------------------------------------


def test_hexagonal_reciprocal_lengths_match_d_hkl():
    material = _hexagonal_material()
    lattice = material.structure.lattice
    got = reciprocal_lengths(material.structure)

    assert got == pytest.approx(_d_hkl_reciprocals(lattice), rel=1e-9)
    # pymatgen 的第二个独立视图：reciprocal_lattice.abc / 2π
    assert got == pytest.approx(
        tuple(v / (2.0 * math.pi) for v in lattice.reciprocal_lattice.abc), rel=1e-9
    )
    # a=b 等价轴 ⇒ |b_1| == |b_2|。旧实现给出 (0.3165, 0.4085)，当场暴露。
    assert got[0] == pytest.approx(got[1], rel=1e-12)
    # 数量级指纹（审查报告口径：0.3654，六方 2/(√3·a)）
    assert got == pytest.approx((0.3654, 0.3654, 0.05), abs=5e-4)


def test_monoclinic_reciprocal_lengths_match_d_hkl():
    material = _monoclinic_material()
    lattice = material.structure.lattice
    got = reciprocal_lengths(material.structure)

    assert got == pytest.approx(_d_hkl_reciprocals(lattice), rel=1e-9)
    # 单斜指纹：b 轴与 a、c 正交 ⇒ |b_2| 不受方向错写影响；非正交的 a、c
    # 两轴必须各自对上 d_hkl（旧实现把两轴都算错：0.2013 / 0.1408）。
    assert got[1] == pytest.approx(1.0 / float(lattice.d_hkl((0, 1, 0))), rel=1e-9)
    assert got[0] != pytest.approx(got[2])


# ---------------------------------------------------------------------------
# 网格：等价轴相同计数；逐轴与独立真值重算一致
# ---------------------------------------------------------------------------


def test_hexagonal_grid_gives_equivalent_axes_equal_counts():
    material = _hexagonal_material()
    expected_lengths = _d_hkl_reciprocals(material.structure.lattice)

    grid = densify_grid(material.structure, DENSITY)

    # 正确答案：ceil(40 × 0.36541) = 15，c 轴 ceil(40 × 0.05) = 2
    assert grid.grid == (15, 15, 2)
    assert grid.grid[0] == grid.grid[1], "六方 a=b 等价轴必须拿到相同网格数"
    # 网格依据（随 KpointGrid 落盘、进复核的 reciprocal_lengths）也要是真值，
    # 不是只对 (15, 15, 2) 这个答案。
    assert grid.reciprocal_lengths == pytest.approx(expected_lengths, rel=1e-9)
    # 逐轴核对 N_i = ceil(density × |b_i|)：用独立真值重算公式本身
    for count, length in zip(grid.grid, expected_lengths, strict=True):
        assert count == max(1, math.ceil(DENSITY * length))


def test_monoclinic_grid_recomputed_from_d_hkl():
    material = _monoclinic_material()
    expected_lengths = _d_hkl_reciprocals(material.structure.lattice)

    grid = densify_grid(material.structure, DENSITY)

    assert grid.grid == tuple(max(1, math.ceil(DENSITY * v)) for v in expected_lengths)
    assert grid.reciprocal_lengths == pytest.approx(expected_lengths, rel=1e-9)


# ---------------------------------------------------------------------------
# kpoint_density 校验器：复用同一实现后不再"自洽放行"
# ---------------------------------------------------------------------------


def _validation_context(material: MaterialSpec, grid: tuple[int, int, int]) -> ValidationContext:
    render_doc = {
        "files": [
            {
                "sections": [
                    {
                        "kind": "kpoints",
                        "payload": {
                            "scheme": "auto_density",
                            "density": DENSITY,
                            "grid": list(grid),
                        },
                    }
                ],
            }
        ]
    }
    return ValidationContext(
        material=material,
        render_doc=render_doc,
        kpoint_density_target=DENSITY,
    )


def test_validator_accepts_correct_hexagonal_grid():
    context = _validation_context(_hexagonal_material(), (15, 15, 2))
    diagnostics = validate_kpoint_density(context)
    assert "kpoint_density" not in {d.code for d in diagnostics}


def test_validator_flags_wrongly_sampled_hexagonal_grid():
    """错网格 (13,17,2)：旧公式复核出"有效密度 40.00"自洽放行；正确长度下
    13/0.36541 = 35.6 < 40，必须报 kpoint_density。"""
    material = _hexagonal_material()
    context = _validation_context(material, (13, 17, 2))

    diagnostics = validate_kpoint_density(context)

    flagged = [d for d in diagnostics if d.code == "kpoint_density"]
    assert flagged, "面内欠采样 15→13 的网格必须被 kpoint_density 拦下"
    # 35.6 介于 HARD_TOLERANCE×40=30 与 40 之间 → 告警而非阻断
    assert flagged[0].severity is Severity.WARNING
    # 报告里的有效密度要用独立真值核对：13 × d_(100)
    d100 = float(material.structure.lattice.d_hkl((1, 0, 0)))
    assert flagged[0].context["effective_density"] == pytest.approx(13.0 * d100, rel=1e-3)


def test_validator_reuses_shared_reciprocal_lengths_implementation():
    """B-2 的根因之一是校验器复制了渲染器的公式；修复后必须复用同一实现。"""
    material = _hexagonal_material()
    context = ValidationContext(material=material, kpoint_density_target=DENSITY)

    lengths = shared_kpoints_validator._reciprocal_lengths(context)

    assert lengths is not None
    assert lengths == pytest.approx(reciprocal_lengths(material.structure), rel=1e-12)
    assert lengths == pytest.approx(_d_hkl_reciprocals(material.structure.lattice), rel=1e-9)
