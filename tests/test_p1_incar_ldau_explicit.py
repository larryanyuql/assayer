"""P1 回归（审查报告 E-4，测试缺口 T11）：显式 +U 标签不得被丢弃/覆盖。

断言来源是**标准 INCAR 标签语义**（VASP wiki）：

* ``LDAUL`` 是轨道角量子数 l：-1 不加 U、1=p、2=d、3=f（不是 LMAXMIX）；
* ``LDAUTYPE=1`` Liechtenstein（U、J 都生效）、``2`` Dudarev（只用有效 U−J）、
  ``4`` Liechtenstein 变体；
* ``LDAUJ`` 在 Dudarev 下不影响结果，但仍必须原样保留显式值；
* B-1 的元素→通道表：Ce 4f→3、Ni 3d→2、O→-1（独立手算，不 import 实现常量）。
"""

from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

from assayer.engines.base import ValidationContext
from assayer.engines.vasp.adapter import VaspAdapter
from assayer.engines.vasp.incar import IncarValidationError, render_incar
from assayer.engines.vasp.validators.ldau import validate_ldau_sanity
from assayer.models.material import MaterialSpec, Metallicity
from assayer.models.plan import PlanStep, Severity


def _material(species: list[str], lattice=None) -> MaterialSpec:
    lattice = Lattice.hexagonal(3.89, 6.05) if lattice is None else lattice
    coordinates = [[0.0, 0.0, 0.0]] + [[0.5, 0.5, 0.5] for _ in range(len(species) - 1)]
    return MaterialSpec(structure=Structure(lattice, species, coordinates))


@pytest.fixture
def ceria() -> MaterialSpec:
    """CeO₂：Ce 有 4f 电子 → LDAUL=3；O 不加 U → -1。"""
    return MaterialSpec(
        structure=Structure(
            Lattice.hexagonal(3.89, 6.05),
            ["Ce", "O"],
            [[1 / 3, 2 / 3, 0.25], [0.0, 0.0, 0.0]],
        )
    )


@pytest.fixture
def nio() -> MaterialSpec:
    """NiO：Ni 是 3d 元素 → LDAUL=2；O → -1。"""
    return _material(["Ni", "O"])


@pytest.fixture
def engine() -> VaspAdapter:
    return VaspAdapter()


def _render(engine: VaspAdapter, material: MaterialSpec, parameters: dict) -> str:
    document = engine.build_render_document(
        recipe_id="p1-ldau",
        recipe_version="1.0.0",
        step_name="scf",
        parameters=parameters,
        material=material,
    )
    step = PlanStep(
        id="p1-ldau/scf",
        recipe_id="p1-ldau",
        recipe_version="1.0.0",
        step_name="scf",
        engine="vasp",
        resolved_parameters=parameters,
        extra={"render_doc": dict(document)},
    )
    rendered = engine.render(
        step, ValidationContext(material=material, step=step, parameters=parameters)
    )
    incar = rendered.files["INCAR"]
    assert isinstance(incar, str)
    return incar


def _u_group_lines(incar: str) -> list[str]:
    """INCAR 里 +U 组标签的**单行**（标签名 → 值），用于断言没有重复/丢行。"""
    tags = ("LDAU ", "LDAUTYPE ", "LDAUL ", "LDAUU ", "LDAUJ ")
    return [line.strip() for line in incar.splitlines() if line.strip().startswith(tags)]


def _tag_names(incar: str) -> list[str]:
    return [line.split()[0] for line in _u_group_lines(incar)]


def _errors(diagnostics) -> list:
    return [d for d in diagnostics if d.severity is Severity.ERROR]


# ---------------------------------------------------------------------------
# 显式 INCAR 标签：原样保留，且不被语义段覆盖/重复
# ---------------------------------------------------------------------------


def test_explicit_ldau_tags_are_preserved(engine, ceria):
    """LDAU/LDAUL/LDAUU/LDAUTYPE/LDAUJ 显式给出时必须原样进 INCAR。"""
    parameters = {
        "LDAU": True,
        "LDAUL": [3, -1],
        "LDAUU": [4.5, 0.0],
        "LDAUTYPE": 1,  # Liechtenstein：U、J 都生效
        "LDAUJ": [0.5, 0.0],
    }
    resolved = engine.resolve_parameters(dict(parameters), ceria)
    assert resolved["LDAUL"] == [3, -1]
    assert resolved["LDAUU"] == [4.5, 0.0]
    assert resolved["LDAUTYPE"] == 1
    assert resolved["LDAUJ"] == [0.5, 0.0]

    incar = _render(engine, ceria, resolved)
    assert "LDAU         = .TRUE." in incar
    assert "LDAUTYPE     = 1" in incar
    assert "LDAUL        = 3 -1" in incar
    assert "LDAUU        = 4.5 0" in incar
    assert "LDAUJ        = 0.5 0" in incar
    # 一组标签各出现一次（显式标签与语义段不得各写一遍）
    assert _tag_names(incar) == ["LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ"]


def test_default_ldautype_is_dudarev_and_ldauj_zero(engine, ceria):
    """未给 LDAUTYPE/LDAUJ 时才补默认：Dudarev=2、J=0。"""
    parameters = {"LDAU": True, "LDAUL": [3, -1], "LDAUU": [4.5, 0.0]}
    resolved = engine.resolve_parameters(parameters, ceria)
    assert resolved["LDAUTYPE"] == 2
    assert resolved["LDAUJ"] == [0.0, 0.0]
    incar = _render(engine, ceria, resolved)
    assert "LDAUTYPE     = 2" in incar
    assert "LDAUJ        = 0 0" in incar
    # Dudarev 下 J 不影响结果这件事在 INCAR 注释里写清楚
    assert "Dudarev" in incar


def test_explicit_ldautype_four_is_preserved(engine, ceria):
    resolved = engine.resolve_parameters(
        {"LDAU": True, "LDAUL": [3, -1], "LDAUU": [4.5, 0.0], "LDAUTYPE": 4}, ceria
    )
    assert resolved["LDAUTYPE"] == 4
    assert "LDAUTYPE     = 4" in _render(engine, ceria, resolved)


def test_invalid_ldautype_is_rejected_not_silently_defaulted(engine, ceria):
    with pytest.raises(IncarValidationError) as excinfo:
        engine.resolve_parameters(
            {"LDAU": True, "LDAUL": [3, -1], "LDAUU": [4.5, 0.0], "LDAUTYPE": 3},
            ceria,
        )
    assert "LDAUTYPE" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 只给 ldauu：必须补齐完整语义组，并按 B-1 的 l 量子数表推导 LDAUL
# ---------------------------------------------------------------------------


def test_only_ldauu_renders_complete_group_with_b1_channels(engine, ceria):
    """只给 ldauu（元素→U）时，LDAUL 按 B-1 推导：Ce 4f→3、O→-1。"""
    resolved = engine.resolve_parameters({"ldauu": {"Ce": 4.5, "O": 0.0}}, ceria)
    assert resolved["LDAUL"] == [3, -1]  # 独立手算：Ce 有 4f 电子、O 无 d/f U
    assert resolved["LDAUU"] == [4.5, 0.0]
    assert resolved["LDAUTYPE"] == 2
    incar = _render(engine, ceria, resolved)
    assert "LDAUL        = 3 -1" in incar
    assert "LDAUU        = 4.5 0" in incar
    assert "LDAUJ        = 0 0" in incar
    assert _tag_names(incar) == ["LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ"]


def test_only_ldauu_uses_d_channel_for_3d_element(engine, nio):
    """NiO：只给 ldauu 时 Ni 必须走 d 通道（2），不是 f 的 3/LMAXMIX 的 6。"""
    resolved = engine.resolve_parameters({"ldauu": {"Ni": 6.2, "O": 0.0}}, nio)
    assert resolved["LDAUL"] == [2, -1]
    incar = _render(engine, nio, resolved)
    assert "LDAUL        = 2 -1" in incar


def test_render_incar_list_form_still_completes_the_group():
    """直接调渲染器、用列表写法（ldaul+ldauu 等长）也要出完整一组。"""
    result = render_incar({}, semantic={"ldauu": [4.5, 0.0], "ldaul": [3, -1]}, strict=False)
    assert "LDAUL        = 3 -1" in result.text
    assert "LDAUU        = 4.5 0" in result.text
    assert "LDAUTYPE     = 2" in result.text


def test_ambiguous_ldauu_list_without_channels_fails_loudly():
    """只给 U 值列表、连元素顺序都没有时不得渲染出"半组"——必须明确报错。"""
    with pytest.raises(IncarValidationError) as excinfo:
        render_incar({}, semantic={"ldauu": [4.5, 0.0]}, strict=False)
    assert "LDAUL" in str(excinfo.value) or "元素" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 校验器与渲染器口径统一（同一组 l 值、显式标签也能触发校验）
# ---------------------------------------------------------------------------


def _validate(material: MaterialSpec, parameters: dict):
    return validate_ldau_sanity(
        ValidationContext(
            material=material,
            parameters=dict(parameters),
            pseudopotentials={
                element: f"PAW_PBE/{element}/POTCAR" for element in material.elements
            },
        )
    )


def test_validator_sees_the_same_ldaul_as_the_renderer(engine, ceria):
    resolved = engine.resolve_parameters({"ldauu": {"Ce": 4.5, "O": 0.0}}, ceria)
    diagnostics = _validate(ceria, {**resolved, "functional": "PBE"})
    assert not _errors(diagnostics), [d.message for d in _errors(diagnostics)]
    assert not any(d.code == "ldau_channel_invalid" for d in diagnostics)
    assert not any(d.code == "ldau_zero_u_values" for d in diagnostics)


def test_validator_accepts_explicit_incar_tags_without_semantic_keys(ceria):
    """配方直接写标准标签（没有 lda_u/ldaul 小写键）时也要被识别为"已加 +U"。"""
    diagnostics = _validate(
        ceria,
        {"functional": "PBE", "LDAU": True, "LDAUL": [3, -1], "LDAUU": [4.5, 0.0]},
    )
    assert not _errors(diagnostics), [d.message for d in _errors(diagnostics)]


def test_validator_still_rejects_d_channel_for_real_f_electrons(engine, ceria):
    """口径统一的另一面：显式 LDAUL 把 Ce 写成 d 通道（2）仍必须报错。"""
    resolved = engine.resolve_parameters(
        {"LDAU": True, "LDAUL": [2, -1], "LDAUU": [4.5, 0.0]}, ceria
    )
    diagnostics = _validate(ceria, {**resolved, "functional": "PBE"})
    assert "ldau_f_channel_missing" in {d.code for d in diagnostics}
    assert _errors(diagnostics)


# ---------------------------------------------------------------------------
# E-4 修复项：显式 +U 标签长度不符必须报错，绝不回退平台表/推导值
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tag", "parameters"),
    [
        # 显式 LDAUU 少一项：旧实现会静默用平台表（Ni=6.2）+ 0 替换 9.9
        ("LDAUU", {"LDAU": True, "LDAUL": [2, -1], "LDAUU": [9.9]}),
        # Liechtenstein（LDAUTYPE=1）下 J 有物理意义：显式 LDAUJ 少一项必须报错
        (
            "LDAUJ",
            {
                "LDAU": True,
                "LDAUL": [2, -1],
                "LDAUU": [3.0, 0.0],
                "LDAUTYPE": 1,
                "LDAUJ": [3.3],
            },
        ),
        # 显式 LDAUL 少一项：旧实现会静默改用 B-1 推导值（[2] → [2,-1]）
        ("LDAUL", {"LDAU": True, "LDAUL": [2], "LDAUU": [3.0, 0.0]}),
    ],
)
def test_explicit_plus_u_length_mismatch_is_rejected(engine, nio, tag, parameters):
    # 平台 U 表里有 Ni=6.2：旧实现会把短的 LDAUU 换成表值，这里证明绝不会发生
    engine.hubbard_u_table = {"Ni": 6.2, "O": 0.0}
    with pytest.raises(IncarValidationError) as excinfo:
        engine.resolve_parameters(dict(parameters), nio)
    message = str(excinfo.value)
    assert tag in message, message
    assert "2" in message  # 物种数（Ni、O）
    assert "回退" in message, "错误信息必须说明不会回退到平台表/推导值"


def test_explicit_ldau_false_turns_off_u_in_renderer_and_validator(engine):
    """显式 ``LDAU: false`` 优先：渲染写 .FALSE.，校验器不得再报 ldau_on_metal。"""
    aluminium = MaterialSpec(
        structure=Structure(Lattice.cubic(4.05), ["Al"], [[0.0, 0.0, 0.0]]),
        metallicity=Metallicity.METAL,
    )
    resolved = engine.resolve_parameters({"LDAU": False, "LDAUL": [2], "LDAUU": [3.0]}, aluminium)
    assert resolved["LDAU"] is False
    incar = _render(engine, aluminium, resolved)
    lda_u_lines = [line.strip() for line in incar.splitlines() if line.strip().startswith("LDAU ")]
    assert lda_u_lines and ".FALSE." in lda_u_lines[0]
    diagnostics = _validate(aluminium, {**resolved, "functional": "PBE"})
    assert "ldau_on_metal" not in {d.code for d in diagnostics}
    assert not _errors(diagnostics)
