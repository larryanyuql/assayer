"""光学配方（P3-05）：NBANDS/LOPTICS/NEDOS 必须真的渲染进 INCAR。

验收标准写的是"``optics`` 配方（NBANDS/LOPTICS）"——所以这里不看 YAML 文本，
而是**走一遍引擎的参数解析**，钉住渲染后的三个数：

* ``LOPTICS``：必须是 T（否则根本没有介电函数）；
* ``NBANDS``：``nbands_factor`` 要真的乘上去（默认 1.5× 对 LOPTICS 是下限，
  光学要 2–3×）；
* ``NEDOS``：必须够大。OUTCAR 只印 ``NEDOS/10`` 行，2000 只有 0.4 eV 步长，
  会把 ε₂ 峰削低 11%（实测 Si：40.3 vs 45.5），KK 反演偏差 16%。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from assayer.engines.vasp.adapter import VaspAdapter
from assayer.engines.vasp.incar import INCAR_TAGS, render_incar
from assayer.models.material import MaterialSpec, Metallicity
from assayer.registry.registry import default_registry

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SI2 = FIXTURES / "structures" / "Si2.POSCAR"


def _incar_only(parameters: dict[str, object]) -> dict[str, object]:
    """只留真正的 INCAR 标签（``nbands_factor``/``encut_factor`` 之类由引擎消费）。"""
    return {key: value for key, value in parameters.items() if key.upper() in INCAR_TAGS}


def _si() -> MaterialSpec:
    return MaterialSpec.from_poscar(str(SI2), metallicity=Metallicity.SEMICONDUCTOR)


def _recipe(recipe_id: str):
    return next(item for item in default_registry().all() if item.id == recipe_id)


def _optics_step(recipe_id: str):
    return _recipe(recipe_id).engines["vasp"].steps[-1]


@pytest.mark.parametrize("recipe_id", ["optics_dielectric", "optics_dielectric_gga"])
def test_optics_step_renders_loptics_and_enough_bands(recipe_id: str):
    step = _optics_step(recipe_id)
    resolved = VaspAdapter().resolve_parameters(dict(step.incar), _si())
    assert resolved["LOPTICS"] is True
    assert resolved["NEDOS"] >= 20000
    # Si2：8 个价电子 → 4 条占据带；nbands_factor=2.5 ⇒ 10 条
    assert resolved["NBANDS"] == pytest.approx(10)
    text = render_incar(_incar_only(resolved)).text
    assert "LOPTICS      = .TRUE." in text
    assert "NEDOS        = 20000" in text
    assert "NBANDS       = 10" in text


def test_nbands_factor_is_honoured_and_can_be_overridden():
    adapter = VaspAdapter()
    base = adapter.resolve_parameters({"NBANDS": "auto"}, _si())
    # Si2 有 8 个价电子 ⇒ 4 条占据带；默认 1.5× = 6，但 NBANDS 有 8 的下限
    assert base["NBANDS"] == pytest.approx(8)
    higher = adapter.resolve_parameters({"NBANDS": "auto", "nbands_factor": 5.0}, _si())
    assert higher["NBANDS"] == pytest.approx(20)  # 4 × 5.0


def test_nbands_factor_below_one_is_rejected():
    from assayer.engines.vasp.incar import IncarValidationError

    with pytest.raises(IncarValidationError):
        VaspAdapter().resolve_parameters({"NBANDS": "auto", "nbands_factor": 0.5}, _si())


def test_gga_recipe_has_no_hybrid_parameters():
    """GGA 档不该渲染 LHFCALC/AEXX（那是 HSE06 的），否则等于悄悄换泛函。"""
    step = _optics_step("optics_dielectric_gga")
    resolved = VaspAdapter().resolve_parameters(dict(step.incar), _si())
    text = render_incar(_incar_only(resolved)).text
    assert "LHFCALC" not in text
    assert "AEXX" not in text


def test_hybrid_recipe_keeps_hse_parameters():
    step = _optics_step("optics_dielectric")  # 第二步才是 LOPTICS
    resolved = VaspAdapter().resolve_parameters(dict(step.incar), _si())
    text = render_incar(_incar_only(resolved)).text
    assert "LHFCALC" in text
    assert "AEXX" in text
