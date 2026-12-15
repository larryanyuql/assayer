"""P1 / 审查报告 T9：同一 ``calculation_type`` 的重复计算必须显式报错。

缺陷（P-1）：``planner/plan.py`` 用 ``{calc.calculation_type: calc for calc in ...}``
把请求里的计算映射成字典，同一类型出现两次时**后一条静默覆盖前一条**——用户写
"一快一准两条 relax"只规划后者，第一条的 ``accuracy``/``functional``/
``requested_properties`` 无诊断丢弃。

修法：在 :class:`assayer.models.calc.Request` 上做唯一性校验（构造即报错）。
这里钉的是**模型契约**：不是"规划器恰好取最后一条"，而是"这种请求根本不存在"。
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from assayer.models.calc import CalcPolicy, CalcSpec, Request
from assayer.models.material import MaterialSpec


@pytest.fixture
def material(si_poscar) -> MaterialSpec:
    return MaterialSpec.from_poscar(str(si_poscar))


def _request(material: MaterialSpec, calculations: list[CalcSpec]) -> Request:
    return Request(material=material, calculations=calculations, platform="local")


def test_duplicate_calculation_type_is_rejected(material):
    """两条同类型（不同意图）→ 构造 ``Request`` 即报错，错误的类型名要说出来。"""
    calculations = [
        CalcSpec(calculation_type="structure_optimization", policy=CalcPolicy(accuracy="accurate")),
        CalcSpec(calculation_type="structure_optimization", policy=CalcPolicy(accuracy="fast")),
    ]
    with pytest.raises(ValidationError) as excinfo:
        _request(material, calculations)

    message = str(excinfo.value)
    assert "structure_optimization" in message, "错误信息必须指出重复的类型名"
    assert "多次" in message


def test_duplicate_is_rejected_even_when_specs_are_identical(material):
    """两条完全相同的计算同样非法：请求语义是"每种计算类型一次"。"""
    calc = CalcSpec(calculation_type="structure_optimization")
    with pytest.raises(ValidationError):
        _request(material, [calc, calc.model_copy()])


def test_each_duplicated_type_is_named_once(material):
    """多种类型各自重复时，错误信息要逐一列出（不是只报第一个）。"""
    calculations = [
        CalcSpec(calculation_type="structure_optimization"),
        CalcSpec(calculation_type="electronic_structure"),
        CalcSpec(calculation_type="structure_optimization"),
        CalcSpec(calculation_type="electronic_structure"),
    ]
    with pytest.raises(ValidationError) as excinfo:
        _request(material, calculations)

    message = str(excinfo.value)
    assert "structure_optimization" in message
    assert "electronic_structure" in message


def test_distinct_calculation_types_are_accepted(material):
    """不同类型的多条计算是正常请求（唯一性校验不能误伤）。"""
    request = _request(
        material,
        [
            CalcSpec(calculation_type="structure_optimization"),
            CalcSpec(calculation_type="electronic_structure"),
            CalcSpec(calculation_type="mechanical"),
        ],
    )
    assert request.calculation_types == [
        "structure_optimization",
        "electronic_structure",
        "mechanical",
    ]
