"""校验器：``functional_pseudopotential_match`` —— 泛函与赝势家族不匹配（设计文档 §3.4）。

拦截的科研事故：**用纯 GGA 的 POTCAR 去跑 HSE06/GW**。VASP 只在启动时打一行
warning，之后照常出结果——但 HSE06 需要 GW 版赝势（``PAW_PBE_*_GW``）才自洽，
用普通版算出的带隙/介电常数会系统性偏移，而且**没有任何运行期报错**。

判据来源全部是**数据**（配方声明的 ``potcar_family`` / ``potcar_gw``、渲染前的
``functional``、以及 ``potcar_variants`` 里的家族前缀），本模块不含元素表：

* 泛函要求 GW 赝势但家族不是 ``*_GW`` → ``error``
* 泛函不要求 GW 却用了 GW 赝势 → ``warning``（能算，但与文献不可比）
* 元素变体的家族与「泛函应该用的家族」不一致 → ``error``（列出全部不一致项）
* 缺少家族信息（索引里没有该元素）→ ``warning``，并提示 ``assayer doctor``
"""

from __future__ import annotations

from typing import Any

from assayer.engines.base import ValidationContext
from assayer.models.plan import Diagnostic, Severity

#: 泛函 → 期望的赝势家族前缀（**映射表**，不是物理判断；扩展请加配方/配置而不是改代码）
FUNCTIONAL_POTCAR_FAMILY: dict[str, str] = {
    "PBE": "PAW_PBE",
    "PBESOL": "PAW_PBE",
    "HSE06": "PAW_PBE",
    "HSE": "PAW_PBE",
    "PBE0": "PAW_PBE",
    "SCAN": "PAW_PBE",
    "R2SCAN": "PAW_PBE",
    "LDA": "PAW_LDA",
    "PW91": "PAW_PW91",
    "GWLDA": "PAW_LDA",
}

#: 需要 GW 版赝势的泛函
GW_FUNCTIONALS: frozenset[str] = frozenset({"GW", "GWLDA", "SCGW", "SCGW0", "GW0"})

#: 允许的家族前缀（``potcar_variants`` 的值形如 ``PAW_PBE/Si/POTCAR`` 或 ``PAW_PBE``）
KNOWN_FAMILIES: tuple[str, ...] = (
    "PAW_PBE",
    "PAW_LDA",
    "PAW_PW91",
    "USPP_LDA",
    "USPP_PW91",
    "PAW_PBE_54_GW",
    "PAW_LDA_54_GW",
)


def validate_functional_pseudopotential_match(context: ValidationContext) -> list[Diagnostic]:
    """检查泛函与赝势家族是否匹配（尤其 HSE06/GW 用了非 GW 版赝势）。

    判据全部来自数据（配方声明的 ``potcar_family`` / ``potcar_gw``、渲染前的
    ``functional``、``potcar_variants`` 的家族前缀），本函数不含元素表。
    """
    diagnostics: list[Diagnostic] = []
    parameters = context.parameters
    functional = str(parameters.get("functional") or "").strip().upper()
    variants = dict(context.pseudopotentials or parameters.get("potcar_variants") or {})
    declared_family = _family_of(parameters.get("potcar_family"))
    wants_gw = bool(parameters.get("potcar_gw")) or functional in GW_FUNCTIONALS

    if not variants and not declared_family:
        diagnostics.append(
            Diagnostic(
                code="functional_potcar_unknown",
                severity=Severity.WARNING,
                message=(
                    "拿不到赝势家族信息，无法核对泛函与赝势是否匹配"
                    f"（functional={functional or '未声明'}）"
                ),
                hint="配置 POTCAR_ROOT 并跑 assayer doctor --write-enmax-index，"
                "或在配方里显式写 potcar.family",
                context={"step": context.step.id if context.step else None},
            )
        )
        return diagnostics

    # 真实 plan 的 ``potcar_variants`` 是**裸变体名**（``Si``/``Fe_pv``，没有家族
    # 前缀），``_family_of`` 认不出任何家族 → 旧实现零诊断（审查报告 E-16 端到端
    # 缺口）。这里至少把"逐元素家族不可核对"这件事报出来，GW 泛函 + 普通赝势的
    # 真实请求才不会静默通过。
    if variants and not any(_family_of(variant) is not None for variant in variants.values()):
        diagnostics.append(
            Diagnostic(
                code="functional_potcar_unknown",
                severity=Severity.WARNING,
                message=(
                    "逐元素赝势变体里没有可识别的家族前缀（裸变体名 "
                    f"{sorted(variants.values())}）：无法逐元素核对泛函与赝势家族"
                    + ("（只核对了声明的 potcar_family）" if declared_family else "")
                ),
                hint=(
                    "用 assayer doctor --write-enmax-index 从 POTCAR_ROOT 生成带家族"
                    "前缀的索引，或在配方里显式写 potcar.family / potcar.variants"
                ),
                context={
                    "functional": functional,
                    "variants": sorted(str(value) for value in variants.values()),
                    "declared_family": declared_family,
                },
            )
        )

    # 声明家族与"该泛函应该用的家族"是否一致。
    # GW 版赝势配非 GW 泛函**不是错误**（能算，只是与常规文献值不可比），
    # 由下面那条 gw_misuse 告警表达——所以先判 GW 误用，再判家族不匹配。
    expected_family = _expected_family(functional, wants_gw=wants_gw)
    # GW 赝势可能来自"声明家族"，也可能只出现在逐元素变体里；两种都要识别，
    # 否则逐元素核对会把它报成阻断性 mismatch（审查报告 E-16）。
    variant_families = {element: _family_of(variant) for element, variant in variants.items()}
    variant_gw_elements = sorted(
        element
        for element, family in variant_families.items()
        if family is not None and "_GW" in family.upper()
    )
    declared_gw = declared_family is not None and "_GW" in declared_family.upper()
    gw_misuse = not wants_gw and (declared_gw or bool(variant_gw_elements))
    if (
        declared_family
        and expected_family
        and not gw_misuse
        and not _family_matches(declared_family, expected_family)
    ):
        diagnostics.append(
            Diagnostic(
                code="functional_pseudopotential_mismatch",
                severity=Severity.ERROR,
                message=(
                    f"泛函 {functional or '（未声明）'} 需要 {expected_family} 家族的赝势，"
                    f"但计划用的是 {declared_family}"
                ),
                hint=f"把 potcar.family 改成 {expected_family}，或换用与该赝势匹配的泛函",
                context={
                    "functional": functional,
                    "expected_family": expected_family,
                    "actual_family": declared_family,
                },
            )
        )

    if wants_gw and declared_family and not declared_gw:
        diagnostics.append(
            Diagnostic(
                code="functional_pseudopotential_gw_mismatch",
                severity=Severity.ERROR,
                message=(
                    f"泛函 {functional or '（GW）'} 需要 GW 版赝势（家族名含 _GW），"
                    f"但用的是 {declared_family}：普通赝势跑杂化/GW 会得到不自洽的带隙"
                ),
                hint="换成 PAW_PBE_54_GW 家族的赝势（platform.env.POTCAR_ROOT 下应有该目录）",
                context={"functional": functional, "actual_family": declared_family},
            )
        )
    elif gw_misuse:
        gw_source = (
            f"声明家族 {declared_family}"
            if declared_gw
            else f"逐元素赝势 {', '.join(variant_gw_elements)}"
        )
        diagnostics.append(
            Diagnostic(
                code="functional_pseudopotential_gw_misuse",
                severity=Severity.WARNING,
                message=(
                    f"用的是 GW 版赝势（{gw_source}），但泛函是 {functional or '（GGA）'}："
                    "能算，但结果与常规 PBE 文献值不可直接比较"
                ),
                hint="非杂化/GW 计算建议用 PAW_PBE 家族",
                context={
                    "functional": functional,
                    "declared_family": declared_family,
                    "elements": variant_gw_elements,
                },
            )
        )

    # 逐元素核对变体家族
    mismatched: dict[str, str] = {}
    for element, _variant in sorted(variants.items()):
        variant_family = variant_families[element]
        if variant_family is None:
            continue
        if expected_family and not _family_matches(variant_family, expected_family):
            if gw_misuse and "_GW" in variant_family.upper():
                # GW 赝势 + GGA 泛函：已由上面 WARNING 表达，不能重复阻断（E-16）
                continue
            mismatched[element] = f"{variant_family}（应为 {expected_family}）"
    if mismatched:
        diagnostics.append(
            Diagnostic(
                code="functional_pseudopotential_element_mismatch",
                severity=Severity.ERROR,
                message=(
                    f"泛函 {functional or '（未声明）'} 与这些元素的赝势家族不匹配：{mismatched}"
                ),
                hint="在配方 potcar.variants 里逐元素指定正确家族（+U/杂化计算尤其容易踩）",
                context={"mismatched": mismatched, "expected_family": expected_family},
            )
        )
    return diagnostics


def _expected_family(functional: str, *, wants_gw: bool) -> str | None:
    if wants_gw:
        return "PAW_PBE_54_GW" if "LDA" not in functional else "PAW_LDA_54_GW"
    if not functional:
        return None
    if functional in FUNCTIONAL_POTCAR_FAMILY:
        return FUNCTIONAL_POTCAR_FAMILY[functional]
    for prefix, family in FUNCTIONAL_POTCAR_FAMILY.items():
        if functional.startswith(prefix):
            return family
    return None


def _family_of(value: Any) -> str | None:
    """从 ``PAW_PBE/Si/POTCAR`` / ``PAW_PBE`` / ``PAW_PBE_54_GW`` 里取出家族名。

    **认不出就返回 ``None``**（绝不把变体名当家族）——内置 ENMAX 索引里的变体
    正是裸名 ``Si``/``Fe_pv``，把它当家族会伪造出一堆假 mismatch。
    只有**从真实库生成的索引**（``assayer doctor --write-enmax-index``）才会给出
    带家族前缀的变体名。
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    head = text.replace("\\", "/").split("/")[0]
    for family in sorted(KNOWN_FAMILIES, key=len, reverse=True):
        if head.upper().startswith(family.upper()):
            return family
    return None


def _family_matches(actual: str, expected: str) -> bool:
    actual_upper = actual.upper()
    expected_upper = expected.upper()
    if expected_upper == "PAW_PBE_54_GW":
        return "_GW" in actual_upper
    if expected_upper == "PAW_LDA_54_GW":
        return "_GW" in actual_upper and "LDA" in actual_upper
    return actual_upper.startswith(expected_upper) and "_GW" not in actual_upper


__all__ = [
    "FUNCTIONAL_POTCAR_FAMILY",
    "GW_FUNCTIONALS",
    "KNOWN_FAMILIES",
    "validate_functional_pseudopotential_match",
]
