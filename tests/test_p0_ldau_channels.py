"""P0 回归（审查报告 B-1 / 测试缺口 T1）：``LDAUL`` 必须是 l 量子数。

VASP 的 ``LDAUL`` 是**轨道角量子数 l**：-1=不加 U、1=p、2=d、3=f。f 的
``LMAXMIX`` 是 6，但那是另一个标签。本仓库曾把 LDAUL 写成 3(d)/6(f)，
并在 ``tests/test_selector.py`` 把错值钉死——真实 +U 算例（NiO/CeO₂/LaMnO₃）
一走就会把 U 加到不存在的通道上。这里用"元素 → 通道"的独立手算值做断言，
不再引用实现自己的常量当物理事实。
"""

from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

from assayer.cli.context import build_context
from assayer.engines.base import ValidationContext
from assayer.engines.vasp.validators.ldau import (
    D_CHANNEL,
    F_CHANNEL,
    VALID_CHANNELS,
    validate_ldau_sanity,
)
from assayer.models.material import (
    MaterialSpec,
    ldau_channel_for,
)
from assayer.models.plan import Severity


@pytest.fixture
def engine():
    return build_context(platform="local").engine("vasp", platform="local")


def _material(species: list[str], coords: list[list[float]]) -> MaterialSpec:
    return MaterialSpec(structure=Structure(Lattice.cubic(5.0), species, coords))


def _context(material, parameters, *, pseudopotentials):
    return ValidationContext(
        material=material,
        step=None,
        parameters=dict(parameters),
        pseudopotentials=dict(pseudopotentials),
        platform_limits={},
    )


def _errors(diagnostics):
    return [d for d in diagnostics if d.severity is Severity.ERROR]


def _codes(diagnostics):
    return {d.code for d in diagnostics}


# ---------------------------------------------------------------------------
# 常量口径：LDAUL 只能取 l（-1/1/2/3），6 是 LMAXMIX 不是通道
# ---------------------------------------------------------------------------


def test_ldaul_constants_are_l_quantum_numbers_not_lmaxmix():
    assert F_CHANNEL == 3, "f 通道的 l 量子数是 3；6 是 f 的 LMAXMIX"
    assert D_CHANNEL == 2
    assert set(VALID_CHANNELS) == {-1, 1, 2, 3}
    assert 6 not in VALID_CHANNELS


def test_ldau_channel_for_follows_valence_shell():
    # 4f/5f 有部分占据 → f 通道
    assert ldau_channel_for("Ce") == 3
    assert ldau_channel_for("U") == 3
    # 3d/4d/5d → d 通道
    assert ldau_channel_for("Ni") == 2
    assert ldau_channel_for("Fe") == 2
    assert ldau_channel_for("Mo") == 2
    # 主族元素默认不加 U（p 通道只能显式给）
    assert ldau_channel_for("O") == -1
    assert ldau_channel_for("Si") == -1
    # f 区但没有 f 价电子：La 4f⁰、Lu/Yb 4f¹⁴、Th 5f⁰
    assert ldau_channel_for("La") == -1
    assert ldau_channel_for("Lu") == -1
    assert ldau_channel_for("Yb") == -1
    assert ldau_channel_for("Th") == -1


# ---------------------------------------------------------------------------
# 引擎翻译：CeO₂（f）、NiO（d）、LaMnO₃（f 区 + 3d 混合）各自的 LDAUL
# ---------------------------------------------------------------------------


def _resolve(engine, material, hubbard_u):
    return engine.resolve_parameters(
        {
            "lda_u": True,
            "ldaul": "auto",
            "ldauu": "auto",
            "hubbard_u": dict(hubbard_u),
        },
        material,
    )


def test_ceo2_renders_f_channel_three_and_no_u_for_oxygen(engine):
    """CeO₂：Ce 有 4f 电子 → LDAUL=3（f 通道）；O 不加 U → -1。"""
    ceria = _material(["Ce", "O"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    resolved = _resolve(engine, ceria, {"Ce": 4.5, "O": 0.0})
    assert resolved["ldaul"] == {"Ce": 3, "O": -1}
    assert resolved["LDAUL"] == [3, -1]
    assert resolved["LDAUU"] == [4.5, 0.0]


def test_nio_renders_d_channel_two(engine):
    """NiO：Ni 是 3d 元素 → LDAUL=2（d 通道），O → -1。

    旧实现会给 Ni 写 3 —— 那是 f 通道，VASP 里 Ni 的 U 根本落不到 3d 上。
    """
    nio = _material(["Ni", "O"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    resolved = _resolve(engine, nio, {"Ni": 6.2, "O": 0.0})
    assert resolved["ldaul"] == {"Ni": 2, "O": -1}
    assert resolved["LDAUL"] == [2, -1]
    assert resolved["LDAUU"] == [6.2, 0.0]


def test_lamno3_mixes_d_and_f_block_correctly(engine):
    """LaMnO₃：La 在 f 区但 4f⁰（-1），Mn 3d（2），O（-1）。

    旧实现给 La 写 6、Mn 写 3：La 拿到不存在的 l=6，Mn 的 U 落到 f 通道。
    """
    lamno3 = _material(["La", "Mn", "O"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.5]])
    resolved = _resolve(engine, lamno3, {"La": 0.0, "Mn": 3.9, "O": 0.0})
    assert resolved["ldaul"] == {"La": -1, "Mn": 2, "O": -1}
    assert resolved["LDAUL"] == [-1, 2, -1]
    assert resolved["LDAUU"] == [0.0, 3.9, 0.0]


def test_explicit_ldaul_is_respected(engine):
    """配方显式给通道时原样使用（含 p 通道 1，系统不默认开）。"""
    material = _material(["O", "Ti"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    resolved = engine.resolve_parameters(
        {"lda_u": True, "ldaul": {"O": 1, "Ti": 2}, "ldauu": {"O": 5.0, "Ti": 0.0}},
        material,
    )
    assert resolved["ldaul"] == {"O": 1, "Ti": 2}


# ---------------------------------------------------------------------------
# 校验器：非法通道必须拦（T1 的"LDAUL 必须是 l 量子数"）
# ---------------------------------------------------------------------------


def test_validator_rejects_lmaxmix_six_written_as_ldaul():
    ceria = _material(["Ce", "O"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    diagnostics = validate_ldau_sanity(
        _context(
            ceria,
            {"lda_u": True, "hubbard_u": {"Ce": 4.5, "O": 0.0}, "ldaul": {"Ce": 6, "O": 3}},
            pseudopotentials={"Ce": "PAW_PBE/Ce/POTCAR", "O": "PAW_PBE/O/POTCAR"},
        )
    )
    assert "ldau_channel_invalid" in _codes(diagnostics)
    assert _errors(diagnostics)


def test_validator_accepts_lamno3_channels_despite_la_being_f_block():
    """La 在 f 区但没有 f 电子：不能用 contains_f 误报"f 通道缺失"。"""
    lamno3 = MaterialSpec(
        structure=Structure(
            Lattice.cubic(5.0),
            ["La", "Mn", "O"],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.5]],
        )
    )
    assert lamno3.contains_f is True  # 含 f 区元素（触发 +U 通路的材料属性）
    assert lamno3.f_electron_elements == ()  # 但没有 f 价电子（不选 f 通道）
    diagnostics = validate_ldau_sanity(
        _context(
            lamno3,
            {
                "lda_u": True,
                "hubbard_u": {"La": 0.0, "Mn": 3.9, "O": 0.0},
                "ldaul": {"La": -1, "Mn": 2, "O": -1},
            },
            pseudopotentials={
                "La": "PAW_PBE/La/POTCAR",
                "Mn": "PAW_PBE/Mn/POTCAR",
                "O": "PAW_PBE/O/POTCAR",
            },
        )
    )
    assert "ldau_f_channel_missing" not in _codes(diagnostics)
    assert not _errors(diagnostics)


def test_validator_still_requires_f_channel_for_real_f_electrons():
    """Ce 有 f 电子却只给 d 通道（2）→ 必须报 f 通道缺失。"""
    ceria = _material(["Ce", "O"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    diagnostics = validate_ldau_sanity(
        _context(
            ceria,
            {"lda_u": True, "hubbard_u": {"Ce": 4.5, "O": 0.0}, "ldaul": {"Ce": 2, "O": -1}},
            pseudopotentials={"Ce": "PAW_PBE/Ce/POTCAR", "O": "PAW_PBE/O/POTCAR"},
        )
    )
    assert "ldau_f_channel_missing" in _codes(diagnostics)


def test_contains_f_and_f_electron_elements_are_different_facts():
    """容易混的两个材料属性：f 区元素 ≠ 有 f 电子。"""
    lanthanum = _material(["La"], [[0.0, 0.0, 0.0]])
    thoria = _material(["Th", "O"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    ceria = _material(["Ce", "O"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    uranium = _material(["U"], [[0.0, 0.0, 0.0]])
    iron = _material(["Fe"], [[0.0, 0.0, 0.0]])

    assert lanthanum.contains_f is True and lanthanum.f_electron_elements == ()
    assert thoria.contains_f is True and thoria.f_electron_elements == ()
    assert ceria.f_electron_elements == ("Ce",)
    assert uranium.f_electron_elements == ("U",)
    assert iron.contains_f is False and iron.f_electron_elements == ()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
