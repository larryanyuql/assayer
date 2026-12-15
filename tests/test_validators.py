"""物理校验器：每条都要有**正例通过 + 反例被拦**（任务 P1-07 的验收标准）。

每条校验器对应至少一起真实的科研事故；测试名里写清"拦的是什么"，
这样将来放宽判据时能立刻看出会重新放进哪类错误。
"""

from __future__ import annotations

import pytest

from assayer.engines.base import ValidationContext
from assayer.engines.vasp.validators.cost import validate_cost_guard
from assayer.engines.vasp.validators.functional import (
    validate_functional_pseudopotential_match,
)
from assayer.engines.vasp.validators.ldau import validate_ldau_sanity
from assayer.engines.vasp.validators.magnetic import (
    validate_magnetic_init_consistency,
)
from assayer.engines.vasp.validators.slab import validate_slab_vacuum
from assayer.models.material import (
    Dimensionality,
    MagneticOrder,
    MaterialSpec,
    Metallicity,
)
from assayer.models.plan import Severity


def _context(material, parameters=None, *, pseudopotentials=None, limits=None, step=None):
    return ValidationContext(
        material=material,
        step=step,
        parameters=dict(parameters or {}),
        pseudopotentials=dict(pseudopotentials or {}),
        platform_limits=dict(limits or {}),
    )


def _errors(diagnostics):
    return [d for d in diagnostics if d.severity is Severity.ERROR]


def _codes(diagnostics):
    return {d.code for d in diagnostics}


# ---------------------------------------------------------------------------
# functional_pseudopotential_match：用普通赝势跑 HSE06/GW
# ---------------------------------------------------------------------------


def test_functional_potcar_positive_pbe_with_paw_pbe(si_material):
    diagnostics = validate_functional_pseudopotential_match(
        _context(
            si_material,
            {"functional": "PBE", "potcar_family": "PAW_PBE"},
            pseudopotentials={"Si": "PAW_PBE/Si/POTCAR"},
        )
    )
    assert not _errors(diagnostics)


def test_functional_potcar_negative_gw_functional_without_gw_potcar(si_material):
    """反例：GW 泛函 + 普通 PAW_PBE 赝势 → 必须阻断（VASP 只打一行 warning）。"""
    diagnostics = validate_functional_pseudopotential_match(
        _context(
            si_material,
            {"functional": "GW", "potcar_family": "PAW_PBE"},
            pseudopotentials={"Si": "PAW_PBE/Si/POTCAR"},
        )
    )
    assert _errors(diagnostics)
    assert "functional_pseudopotential_gw_mismatch" in _codes(diagnostics)


def test_functional_potcar_positive_gw_functional_with_gw_family(si_material):
    diagnostics = validate_functional_pseudopotential_match(
        _context(
            si_material,
            {"functional": "GW", "potcar_family": "PAW_PBE_54_GW", "potcar_gw": True},
            pseudopotentials={"Si": "PAW_PBE_54_GW/Si/POTCAR"},
        )
    )
    assert not _errors(diagnostics)


def test_functional_potcar_negative_lda_functional_with_pbe_potcar(si_material):
    diagnostics = validate_functional_pseudopotential_match(
        _context(
            si_material,
            {"functional": "LDA", "potcar_family": "PAW_PBE"},
            pseudopotentials={"Si": "PAW_PBE/Si/POTCAR"},
        )
    )
    assert _errors(diagnostics)
    assert "functional_pseudopotential_mismatch" in _codes(diagnostics)


def test_functional_potcar_negative_per_element_family_mismatch(si_material):
    diagnostics = validate_functional_pseudopotential_match(
        _context(
            si_material,
            {"functional": "PBE"},
            pseudopotentials={"Si": "PAW_LDA/Si/POTCAR"},
        )
    )
    assert _errors(diagnostics)
    assert "functional_pseudopotential_element_mismatch" in _codes(diagnostics)


def test_functional_potcar_unknown_family_warns_not_blocks(si_material):
    """内置索引里的裸变体名（``Si``）认不出家族：只能告警，不得伪造 mismatch。"""
    diagnostics = validate_functional_pseudopotential_match(
        _context(si_material, {"functional": "PBE"}, pseudopotentials={"Si": "Si"})
    )
    assert not _errors(diagnostics)


def test_functional_potcar_without_information_warns(si_material):
    diagnostics = validate_functional_pseudopotential_match(
        _context(si_material, {"functional": "PBE"})
    )
    assert _codes(diagnostics) == {"functional_potcar_unknown"}
    assert diagnostics[0].severity is Severity.WARNING


def test_functional_potcar_gw_potcar_with_gga_functional_warns(si_material):
    diagnostics = validate_functional_pseudopotential_match(
        _context(
            si_material,
            {"functional": "PBE", "potcar_family": "PAW_PBE_54_GW"},
        )
    )
    assert not _errors(diagnostics)
    assert "functional_pseudopotential_gw_misuse" in _codes(diagnostics)


# ---------------------------------------------------------------------------
# ldau_sanity：U 加错元素 / 给金属加 U / f 通道缺失
# ---------------------------------------------------------------------------


@pytest.fixture
def ce_material():
    from pymatgen.core import Lattice, Structure

    return MaterialSpec(
        structure=Structure(
            Lattice.hexagonal(3.89, 6.05),
            ["Ce", "O"],
            [[1 / 3, 2 / 3, 0.25], [0.0, 0.0, 0.0]],
        ),
        metallicity=Metallicity.INSULATOR,
        magnetic=True,
        magnetic_order=MagneticOrder.FM,
    )


def test_ldau_positive_correct_order_and_f_channel(ce_material):
    diagnostics = validate_ldau_sanity(
        _context(
            ce_material,
            # LDAUL 是 l 量子数：Ce 4f → 3，O 不加 U → -1
            {"lda_u": True, "hubbard_u": {"Ce": 5.0, "O": 0.0}, "ldaul": {"Ce": 3, "O": -1}},
            pseudopotentials={"Ce": "PAW_PBE/Ce/POTCAR", "O": "PAW_PBE/O/POTCAR"},
        )
    )
    assert not _errors(diagnostics)


def test_ldau_negative_wrong_element_order(si_material):
    """反例：+U 表里**少了结构里的元素**（U 会加到错的元素上，VASP 不报错）。"""
    two_species = si_material.model_copy(
        update={
            "structure": _two_species_structure(),
        }
    )
    diagnostics = validate_ldau_sanity(
        _context(
            two_species,
            {"lda_u": True, "hubbard_u": {"Si": 3.0}, "ldaul": {"Si": -1}},
            pseudopotentials={"Si": "PAW_PBE/Si/POTCAR", "O": "PAW_PBE/O/POTCAR"},
        )
    )
    assert _errors(diagnostics)
    assert "ldau_element_missing" in _codes(diagnostics)


def _two_species_structure():
    from pymatgen.core import Lattice, Structure

    return Structure(Lattice.cubic(5.4), ["Si", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def test_ldau_negative_missing_element(ce_material):
    diagnostics = validate_ldau_sanity(
        _context(
            ce_material,
            {"lda_u": True, "hubbard_u": {"Ce": 5.0}, "ldaul": {"Ce": 3}},
            pseudopotentials={"Ce": "PAW_PBE/Ce/POTCAR", "O": "PAW_PBE/O/POTCAR"},
        )
    )
    assert "ldau_element_missing" in _codes(diagnostics)


def test_ldau_negative_on_metal(si_material):
    """反例：给金属加 U（会把金属错算成绝缘体）。"""
    metal = si_material.model_copy(update={"metallicity": Metallicity.METAL, "magnetic": False})
    diagnostics = validate_ldau_sanity(
        _context(
            metal,
            {"lda_u": True, "hubbard_u": {"Si": 3.0}, "ldaul": {"Si": -1}},
            pseudopotentials={"Si": "PAW_PBE/Si/POTCAR"},
        )
    )
    assert "ldau_on_metal" in _codes(diagnostics)
    assert _errors(diagnostics)


def test_ldau_negative_f_electrons_without_f_channel(ce_material):
    diagnostics = validate_ldau_sanity(
        _context(
            ce_material,
            # Ce 有 f 电子却给了 d 通道（2）：应报 ldau_f_channel_missing
            {"lda_u": True, "hubbard_u": {"Ce": 5.0, "O": 0.0}, "ldaul": {"Ce": 2, "O": -1}},
            pseudopotentials={"Ce": "PAW_PBE/Ce/POTCAR", "O": "PAW_PBE/O/POTCAR"},
        )
    )
    assert "ldau_f_channel_missing" in _codes(diagnostics)
    assert _errors(diagnostics)


def test_ldau_negative_f_electrons_without_any_correction(ce_material):
    diagnostics = validate_ldau_sanity(_context(ce_material, {"functional": "PBE"}))
    assert "ldau_required_for_f_electrons" in _codes(diagnostics)


def test_ldau_positive_no_u_requested_for_normal_material(si_material):
    assert validate_ldau_sanity(_context(si_material, {"functional": "PBE"})) == []


def test_ldau_negative_ldaul_length_mismatch(ce_material):
    diagnostics = validate_ldau_sanity(
        _context(
            ce_material,
            {"lda_u": True, "hubbard_u": {"Ce": 5.0, "O": 0.0}, "ldaul": [3]},
            pseudopotentials={"Ce": "PAW_PBE/Ce/POTCAR", "O": "PAW_PBE/O/POTCAR"},
        )
    )
    assert "ldau_channel_length" in _codes(diagnostics)


def test_ldau_negative_all_u_values_zero(ce_material):
    """反例：``LDAU=.TRUE.`` 但 LDAUU 全 0 —— INCAR 看起来对，实际等于没加 +U。"""
    diagnostics = validate_ldau_sanity(
        _context(
            ce_material,
            {
                "lda_u": True,
                "hubbard_u": {"Ce": 0.0, "O": 0.0},
                "ldaul": {"Ce": 3, "O": -1},
                "LDAUU": [0.0, 0.0],
            },
            pseudopotentials={"Ce": "PAW_PBE/Ce/POTCAR", "O": "PAW_PBE/O/POTCAR"},
        )
    )
    assert "ldau_zero_u_values" in _codes(diagnostics)
    assert _errors(diagnostics)


# ---------------------------------------------------------------------------
# magnetic_init_consistency：AFM 却 ISPIN=1 / MAGMOM 全 0 / 数量不符
# ---------------------------------------------------------------------------


def test_magnetic_positive_afm_with_ispin2_and_alternating_moments(si_material):
    afm = si_material.model_copy(update={"magnetic": True, "magnetic_order": MagneticOrder.AFM})
    diagnostics = validate_magnetic_init_consistency(
        _context(afm, {"ISPIN": 2, "MAGMOM": [2.0, -2.0]})
    )
    assert not _errors(diagnostics)


def test_magnetic_negative_afm_with_ispin1(si_material):
    """反例：磁序体系用 ISPIN=1 → 会算出零磁矩的假基态。"""
    afm = si_material.model_copy(update={"magnetic": True, "magnetic_order": MagneticOrder.AFM})
    diagnostics = validate_magnetic_init_consistency(_context(afm, {"ISPIN": 1}))
    assert _errors(diagnostics)
    assert "magnetic_init_ispin" in _codes(diagnostics)


def test_magnetic_negative_all_zero_moments(si_material):
    fm = si_material.model_copy(update={"magnetic": True, "magnetic_order": MagneticOrder.FM})
    diagnostics = validate_magnetic_init_consistency(
        _context(fm, {"ISPIN": 2, "MAGMOM": [0.0, 0.0]})
    )
    assert "magnetic_init_all_zero" in _codes(diagnostics)


def test_magnetic_negative_missing_moments(si_material):
    fm = si_material.model_copy(update={"magnetic": True, "magnetic_order": MagneticOrder.FM})
    diagnostics = validate_magnetic_init_consistency(_context(fm, {"ISPIN": 2}))
    assert "magnetic_init_missing_moments" in _codes(diagnostics)


def test_magnetic_negative_moment_count_mismatch(si_material):
    fm = si_material.model_copy(update={"magnetic": True, "magnetic_order": MagneticOrder.FM})
    diagnostics = validate_magnetic_init_consistency(_context(fm, {"ISPIN": 2, "MAGMOM": [5.0]}))
    assert "magnetic_init_moment_count" in _codes(diagnostics)


def test_magnetic_negative_afm_with_uniform_signs(si_material):
    """反例：声明 AFM 但初值同号 → 会直接收敛到 FM。"""
    afm = si_material.model_copy(update={"magnetic": True, "magnetic_order": MagneticOrder.AFM})
    diagnostics = validate_magnetic_init_consistency(
        _context(afm, {"ISPIN": 2, "MAGMOM": [2.0, 2.0]})
    )
    assert "magnetic_init_afm_signs" in _codes(diagnostics)


def test_magnetic_positive_nonmagnetic_with_ispin1(si_material):
    assert not _errors(validate_magnetic_init_consistency(_context(si_material, {"ISPIN": 1})))


def test_magnetic_warns_when_ispin2_without_declared_magnetism(si_material):
    diagnostics = validate_magnetic_init_consistency(_context(si_material, {"ISPIN": 2}))
    assert "magnetic_init_unnecessary" in _codes(diagnostics)
    assert all(d.severity is not Severity.ERROR for d in diagnostics)


# ---------------------------------------------------------------------------
# slab_vacuum：板层真空不足 / 漏偶极修正
# ---------------------------------------------------------------------------


def _slab(vacuum: float):
    from pymatgen.core import Lattice, Structure

    # 板层沿 c 轴：原子放在 c 方向两端，中间留 vacuum
    c = 2.0 + vacuum
    structure = Structure(
        Lattice.orthorhombic(3.0, 3.0, c),
        ["Si", "Si"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0 / c]],
    )
    return MaterialSpec(structure=structure, dimensionality=Dimensionality.LAYER_2D)


def test_slab_positive_enough_vacuum_with_dipole_correction():
    diagnostics = validate_slab_vacuum(
        _context(_slab(20.0), {"vacuum_thickness": 20.0, "dipole_correction": True})
    )
    assert not _errors(diagnostics)


def test_slab_negative_insufficient_vacuum():
    """反例：真空层不足 → 周期镜像虚假相互作用污染功函数/吸附能。"""
    diagnostics = validate_slab_vacuum(_context(_slab(6.0), {}))
    assert _errors(diagnostics)
    assert "slab_vacuum_insufficient" in _codes(diagnostics)


def test_slab_negative_declared_thickness_too_small():
    diagnostics = validate_slab_vacuum(_context(_slab(20.0), {"vacuum_thickness": 8.0}))
    assert "slab_vacuum_declared_small" in _codes(diagnostics)


def test_slab_warns_when_dipole_correction_missing():
    diagnostics = validate_slab_vacuum(_context(_slab(20.0), {"vacuum_thickness": 20.0}))
    assert "slab_dipole_correction_missing" in _codes(diagnostics)
    assert all(d.severity is not Severity.ERROR for d in diagnostics)


def test_slab_ignores_bulk_structures(si_material):
    assert validate_slab_vacuum(_context(si_material, {"vacuum_thickness": 1.0})) == []


# ---------------------------------------------------------------------------
# cost_guard：单作业机时越界
# ---------------------------------------------------------------------------


def _step_with_hours(hours: float):
    from assayer.models.plan import PlanStep

    return PlanStep(
        id="Si/x",
        recipe_id="structure_optimization",
        recipe_version="1.0.0",
        step_name="relax_ions",
        engine="vasp",
        estimated_core_hours=hours,
    )


def test_cost_guard_positive_within_limit(si_material):
    diagnostics = validate_cost_guard(
        _context(
            si_material, {}, limits={"max_cost_core_hours": 100.0}, step=_step_with_hours(10.0)
        )
    )
    assert diagnostics == []


def test_cost_guard_negative_over_platform_limit(si_material):
    diagnostics = validate_cost_guard(
        _context(si_material, {}, limits={"max_cost_core_hours": 5.0}, step=_step_with_hours(50.0))
    )
    assert _errors(diagnostics)
    assert diagnostics[0].code == "cost_guard"


def test_cost_guard_user_limit_wins_when_tighter(si_material):
    diagnostics = validate_cost_guard(
        _context(
            si_material,
            {"max_cost_core_hours": 1.0},
            limits={"max_cost_core_hours": 1000.0},
            step=_step_with_hours(10.0),
        )
    )
    assert _errors(diagnostics)
    assert diagnostics[0].context["limit_source"] == "用户策略"


def test_cost_guard_warns_near_limit(si_material):
    diagnostics = validate_cost_guard(
        _context(si_material, {}, limits={"max_cost_core_hours": 10.0}, step=_step_with_hours(9.0))
    )
    assert _codes(diagnostics) == {"cost_guard_near_limit"}
    assert all(d.severity is not Severity.ERROR for d in diagnostics)


def test_cost_guard_silent_without_any_limit(si_material):
    assert validate_cost_guard(_context(si_material, {}, step=_step_with_hours(10_000.0))) == []
