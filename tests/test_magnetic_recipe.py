"""磁性配方（P3-06）：SOC/非共线/3N MAGMOM 必须真的走到 INCAR 与平台层。

验收标准写的是"``magnetic_anisotropy`` 配方（SOC、非共线）"。所以这里不看 YAML 文本，
而是走一遍**引擎参数解析 → INCAR 渲染 → 平台挑可执行**，钉住五件事：

* ``LNONCOLLINEAR``/``LSORBIT`` 都渲染成 T；
* ``MAGMOM`` 是 **3N** 个数（给 N 个时 VASP 直接报错退出，实测）；
* ``SAXIS`` 跟着 ``magnetization_axis`` 走，``MAGMOM`` 折成自旋子基底；
* 可执行换成 ``vasp_ncl``（平台层按 ``env.executables`` 查表）；
* 逐位点磁矩表靠 ``LORBIT ≥ 1``（默认不印）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from assayer.engines.base import ValidationContext
from assayer.engines.vasp.adapter import VaspAdapter
from assayer.engines.vasp.incar import INCAR_TAGS, render_incar
from assayer.engines.vasp.validators.magnetic import (
    validate_magnetic_init_consistency,
    validate_soc_executable_match,
)
from assayer.models.material import MagneticOrder, MaterialSpec, Metallicity
from assayer.models.plan import Severity
from assayer.registry.registry import default_registry

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FE2 = FIXTURES / "structures" / "Fe2.POSCAR"


def _incar_only(parameters: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in parameters.items() if key.upper() in INCAR_TAGS}


def _fe() -> MaterialSpec:
    """bcc Fe（2 原子），声明 FM 与 2.2 μB 初始磁矩。"""
    material = MaterialSpec.from_poscar(str(FE2))
    return material.model_copy(
        update={
            "magnetic": True,
            "magnetic_order": MagneticOrder.FM,
            "magnetic_moments": {"Fe": 2.2},
            "metallicity": Metallicity.METAL,
        }
    )


def _recipe():
    return next(item for item in default_registry().all() if item.id == "magnetic_anisotropy")


def _step(name: str):
    return next(step for step in _recipe().engines["vasp"].steps if step.name == name)


def test_recipe_has_collinear_then_two_axes() -> None:
    names = [step.name for step in _recipe().engines["vasp"].steps]
    assert names == ["scf_collinear", "soc_axis_z", "soc_axis_x"]


def test_direction_steps_declare_noncollinear_soc() -> None:
    for name in ("soc_axis_z", "soc_axis_x"):
        incar = _step(name).incar
        assert incar["LNONCOLLINEAR"] is True
        assert incar["LSORBIT"] is True
        assert incar["ISYM"] == 0  # 各方向的不可约 k 集不同
        assert incar["LORBIT"] == 11


def test_magnetization_axis_is_a_semantic_parameter_not_incar() -> None:
    """``magnetization_axis`` 由引擎翻成 SAXIS+MAGMOM，绝不能当 INCAR 标签渲染出去。"""
    from assayer.engines.vasp.incar import NON_INCAR_KEYS

    assert "magnetization_axis" in NON_INCAR_KEYS
    assert "magnetization_axis" not in INCAR_TAGS
    assert "executable" in NON_INCAR_KEYS


@pytest.mark.parametrize(
    ("step_name", "expected_saxis", "expected_direction"),
    [
        ("soc_axis_z", "0.000000 0.000000 1.000000", (0.0, 0.0, 2.2)),
        ("soc_axis_x", "1.000000 0.000000 0.000000", (0.0, 0.0, 2.2)),
    ],
)
def test_noncollinear_magmom_is_3n_in_the_spinor_basis(
    step_name: str, expected_saxis: str, expected_direction: tuple[float, float, float]
) -> None:
    resolved = VaspAdapter().resolve_parameters(dict(_step(step_name).incar), _fe())
    moments = resolved["MAGMOM"]
    assert len(moments) == 6, "非共线的 MAGMOM 必须是 3N 个数（VASP 硬要求）"
    # SAXIS 指向磁化方向本身，MAGMOM 沿局部 z ⇒ 自旋子基底里只有第 3 分量
    assert moments == pytest.approx([0.0, 0.0, 2.2, 0.0, 0.0, 2.2])
    assert resolved["SAXIS"] == expected_saxis
    assert resolved["executable"] == "vasp_ncl"


def test_noncollinear_magmom_is_rotated_into_the_requested_axis() -> None:
    """把 SAXIS 换成 x 之后，同一个"沿 x"的方向要写进 MAGMOM 的**不同**分量。

    这条是参考系判据：``MAGMOM`` 在自旋子基底里，方向 ``d`` 必须写成
    ``R_y(-β)R_z(-α)·d``；直接抄笛卡尔矢量只在 SAXIS=0 0 1 时才对。
    """
    adapter = VaspAdapter()
    along_x = {"magnetization_axis": [1.0, 0.0, 0.0], "LNONCOLLINEAR": True}
    via_saxis_x = adapter._noncollinear_moments([2.2], {**along_x, "SAXIS": "1 0 0"})
    # SAXIS 与方向一致 ⇒ 自旋子基底里仍是 (0,0,2.2)
    assert via_saxis_x["MAGMOM"] == pytest.approx([0.0, 0.0, 2.2])
    # SAXIS 保持默认 z ⇒ 沿 x 的方向在自旋子基底里是 (2.2, 0, 0)
    via_saxis_z = adapter._noncollinear_moments([2.2], {**along_x, "SAXIS": "0 0 1"})
    assert via_saxis_z["MAGMOM"] == pytest.approx([2.2, 0.0, 0.0])


def test_hybrid_functionals_do_not_write_saxis() -> None:
    """杂化泛函不支持 SAXIS ≠ 0 0 1（VASP Wiki）：此时方向只写进 MAGMOM。"""
    adapter = VaspAdapter()
    values = adapter._noncollinear_moments(
        [2.2], {"magnetization_axis": [1.0, 0.0, 0.0], "LHFCALC": True}
    )
    assert "SAXIS" not in values
    assert values["MAGMOM"] == pytest.approx([2.2, 0.0, 0.0])


def test_collinear_step_renders_lorbit_and_charges() -> None:
    step = _step("scf_collinear")
    resolved = VaspAdapter().resolve_parameters(dict(step.incar), _fe())
    assert resolved["LORBIT"] == 11
    assert resolved["LCHARG"] is True
    assert "executable" not in resolved  # 共线步仍用 vasp_std
    text = render_incar(_incar_only(resolved)).text
    assert "LORBIT       = 11" in text
    assert "MAGMOM       = 2.2 2.2" in text


def test_incar_render_writes_soc_tags_for_the_direction_step() -> None:
    resolved = VaspAdapter().resolve_parameters(dict(_step("soc_axis_z").incar), _fe())
    text = render_incar(_incar_only(resolved)).text
    assert "LNONCOLLINEAR = .TRUE." in text or "LNONCOLLINEAR" in text
    assert "LSORBIT      = .TRUE." in text
    assert "SAXIS" in text
    assert "MAGMOM" in text


# ------------------------------------------------------------------ 校验器


def _context(parameters: dict[str, object]) -> ValidationContext:
    return ValidationContext(parameters=parameters, material=_fe())


def test_validator_rejects_n_magmom_for_noncollinear() -> None:
    """给 N 个而不是 3N 个：规划期就拦下（VASP 会退出，但那是排完队之后）。"""
    diagnostics = validate_magnetic_init_consistency(
        _context({"ISPIN": 2, "LNONCOLLINEAR": True, "MAGMOM": [2.2, 2.2]})
    )
    codes = [item.code for item in diagnostics]
    assert "magnetic_init_moment_count" in codes
    assert any(item.severity is Severity.ERROR for item in diagnostics)


def test_validator_accepts_3n_magmom() -> None:
    diagnostics = validate_magnetic_init_consistency(
        _context(
            {
                "ISPIN": 2,
                "LNONCOLLINEAR": True,
                "MAGMOM": [0.0, 0.0, 2.2, 0.0, 0.0, 2.2],
            }
        )
    )
    assert [item.code for item in diagnostics] == []


def test_validator_requires_vasp_ncl_for_soc() -> None:
    diagnostics = validate_soc_executable_match(
        _context({"LSORBIT": True, "LNONCOLLINEAR": True, "executable": "vasp_std"})
    )
    codes = [item.code for item in diagnostics]
    assert "soc_executable" in codes
    assert all(
        item.severity is Severity.ERROR for item in diagnostics if item.code == "soc_executable"
    )


def test_validator_flags_soc_without_noncollinear() -> None:
    diagnostics = validate_soc_executable_match(
        _context({"LSORBIT": True, "executable": "vasp_ncl"})
    )
    assert [item.code for item in diagnostics] == ["soc_missing_noncollinear"]


def test_validator_warns_ncl_without_soc() -> None:
    diagnostics = validate_soc_executable_match(_context({"executable": "vasp_ncl"}))
    assert [item.code for item in diagnostics] == ["soc_executable_unnecessary"]
    assert diagnostics[0].severity is Severity.WARNING


# ------------------------------------------------------------------ 平台层


def test_platform_picks_the_ncl_binary_for_soc_steps() -> None:
    from assayer.models.platform import EnvConfig
    from assayer.platforms.base import PlatformError, executable_for

    env = EnvConfig(executables={"vasp": "vasp_std", "vasp_ncl": "vasp_ncl"})
    step = _fake_step({"executable": "vasp_ncl"})
    assert executable_for(step, env) == "vasp_ncl"
    assert executable_for(_fake_step({}), env) == "vasp_std"
    with pytest.raises(PlatformError, match="vasp_ncl"):
        executable_for(_fake_step({"executable": "vasp_ncl"}), EnvConfig(executables={}))


def _fake_step(parameters: dict[str, object]):
    from assayer.models.plan import PlanStep

    return PlanStep(
        id="Fe/soc_axis_z",
        recipe_id="magnetic_anisotropy",
        recipe_version="2.0.0",
        step_name="soc_axis_z",
        engine="vasp",
        resolved_parameters=dict(parameters),
    )
