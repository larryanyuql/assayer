"""校验器：``ldau_sanity`` —— +U 设置自相矛盾（设计文档 §3.4）。

拦截的三类科研事故（都在实际返修稿里出现过）：

1. **按元素给 U、但顺序没跟上 POTCAR 的元素顺序**。VASP 的 ``LDAUU`` 是**按
   POSCAR/POTCAR 里的物种顺序**逐项对应的；顺序错一位，U 值就加到了别的元素上，
   而 VASP 不会报错——结果看着"收敛了"，物理却是错的。（``error``）
2. **给金属加 U**。+U 会人为劈开部分占据的 d/f 带，金属性会被扭曲成绝缘体。
   设计文档 §5 的泛函分层决策第 6 步明确：金属体系不加 +U。（``error``）
3. **``LDAUL`` 的通道号非法或与材料不符**。``LDAUL`` 是**轨道角量子数 l**
   （-1=不加 U、1=p、2=d、3=f），不是 ``LMAXMIX``。写 ``6``（f 的 LMAXMIX）
   这类非法值 VASP 会报错或静默不生效；有 f 电子却用 ``2``（d 通道）得不到任何
   修正，没有 f 电子却开 f 通道等于白付机时。（``error`` / ``warning``）

口径（与渲染器 ``engines/vasp/incar.py`` **同一份**）：``LDAUTYPE`` 的 VASP 语义
是 1=Liechtenstein（U、J 都生效）、2=Dudarev（只用有效 U−J，J 不影响结果）、
4=Liechtenstein 变体；显式 INCAR 标签（``LDAU/LDAUL/LDAUU/LDAUJ/LDAUTYPE``）
与语义参数（``lda_u/ldaul/ldauu``）是同一份事实——校验器不能只看语义键，否则
"配方直接写标准标签"时校验口径与渲染口径会分叉（审查报告 E-4）。
"""

from __future__ import annotations

import re
from typing import Any

from assayer.engines.base import ValidationContext
from assayer.models.plan import Diagnostic, Severity

#: ``LDAUL`` 取值 = 轨道角量子数 l（VASP 约定）：-1 不加 U、1=p、2=d、3=f。
#: ⚠️ f 的 ``LMAXMIX`` 是 6，但 ``LDAUL`` 只能写 l；把 6 写进 LDAUL 是审查报告
#: B-1 的原始缺陷（本项目曾长期这么写），这里显式列出合法集合把它拦下来。
NO_U_CHANNEL = -1
P_CHANNEL = 1
D_CHANNEL = 2
F_CHANNEL = 3
VALID_CHANNELS: frozenset[int] = frozenset({NO_U_CHANNEL, P_CHANNEL, D_CHANNEL, F_CHANNEL})

#: 这些泛函前缀本身就能处理强关联电子（含 f 电子时不算"漏了修正"）
HYBRID_FUNCTIONAL_PREFIXES: tuple[str, ...] = (
    "HSE",
    "PBE0",
    "B3LYP",
    "SCAN",
    "R2SCAN",
    "GW",
    "DFT+U",
    "HF",
)


def _normalize_functional(text: str) -> str:
    """泛函名归一：大小写、连字符、下划线、空格都不敏感。"""
    return re.sub(r"[^A-Z0-9]", "", str(text or "").upper())


def is_hybrid_like(functional: str) -> bool:
    """泛函是否属于"自带强关联修正"的杂化/GW/DFT+U 家族（**前缀**匹配）。

    ``HYBRID_FUNCTIONAL_PREFIXES`` 是前缀语义：``HSE06``、``HSE03``、``PBE0``、
    ``B3LYP``、``SCAN0``、``R2SCAN``、``HSE06-rVV10`` 都要命中。旧实现用精确
    ``in``（名为前缀却按全名比较），于是含 f 电子 + HSE06（``optics_dielectric``
    的默认泛函）被假报 ERROR"既没 +U 也没杂化"并阻断 plan（审查报告 E-15）。
    """
    normalized = _normalize_functional(functional)
    return any(
        normalized.startswith(_normalize_functional(prefix))
        for prefix in HYBRID_FUNCTIONAL_PREFIXES
    )


def validate_ldau_sanity(context: ValidationContext) -> list[Diagnostic]:
    """检查 +U 声明是否自相矛盾：元素顺序、``LDAUL`` 通道、给金属加 U、f 电子漏修正。

    这是"这条为什么没通过"的唯一说明处：每条 ``error`` 都对应一类会让结果**静默
    失真**的设置（顺序错位 → U 加到别的元素；通道非法 → VASP 报错或静默不生效；
    金属加 U → 金属性被扭曲；f 电子缺修正 → 磁矩/带隙/晶格全失真）。
    """
    diagnostics: list[Diagnostic] = []
    parameters = context.parameters
    material = context.material
    functional = str(parameters.get("functional") or "").upper()
    enabled = _u_requested(parameters)

    # 0) 含 f 电子却完全没有 +U / 杂化——最贵的一类错误（算完全部作废）。
    #    **必须放在 enabled 的提前返回之前**，否则"没开 +U"这个最该报的情况反而静默通过。
    # ⚠️ 用"有 f 价电子"而不是"含 f 区元素"：La/Lu/Yb/Th 在 f 区但没有 f 电子，
    # 拿 contains_f 判会误报"f 通道缺失"（审查报告 B-1/M-8）。
    has_f = bool(material.f_electron_elements)
    if has_f and not enabled and not is_hybrid_like(functional):
        diagnostics.append(
            Diagnostic(
                code="ldau_required_for_f_electrons",
                severity=Severity.ERROR,
                message=(
                    "材料含 f 电子但既没有 +U 也没有杂化泛函：4f/5f 的自相互作用误差"
                    "会让磁矩、带隙与晶格常数全部失真"
                ),
                hint="开 +U（f 通道 LDAUL=3）或换杂化泛函（HSE06 + GW 版赝势）",
                context={"functional": functional, "elements": list(material.elements)},
            )
        )

    if not enabled:
        return diagnostics

    variants = dict(context.pseudopotentials or parameters.get("potcar_variants") or {})
    hubbard: dict[str, float] = dict(parameters.get("hubbard_u") or {})
    channels = _as_int_list(_first(parameters, "ldaul", "LDAUL"))
    u_values = _as_float_list(_first(parameters, "LDAUU", "ldauu"))

    # 1) 元素顺序：+U 的元素顺序必须与 POTCAR 顺序一致
    potcar_order = list(variants) or list(material.elements)
    if hubbard:
        u_order = sorted(hubbard)
        if potcar_order and u_order != potcar_order:
            if set(u_order) == set(potcar_order):
                diagnostics.append(
                    Diagnostic(
                        code="ldau_element_order",
                        severity=Severity.ERROR,
                        message=(
                            f"+U 的元素顺序 {u_order} 与 POTCAR/POSCAR 顺序 {potcar_order} 不一致："
                            "LDAUU 是按物种顺序逐项对应的，错位会把 U 加到错误的元素上"
                        ),
                        hint=f"把 hubbard_u 的键按 POTCAR 顺序写成 {potcar_order}",
                        context={"hubbard_u_order": u_order, "potcar_order": potcar_order},
                    )
                )
            else:
                missing = sorted(set(potcar_order) - set(u_order))
                diagnostics.append(
                    Diagnostic(
                        code="ldau_element_missing",
                        severity=Severity.ERROR,
                        message=(
                            f"+U 表 {u_order} 与结构元素 {potcar_order} 不完全对应"
                            f"（缺 {missing}）：VASP 要求 LDAUU 对**每个**物种都给值"
                        ),
                        hint="给每个物种都写 U 值（不需要 +U 的物种写 0）",
                        context={"hubbard_u": hubbard, "potcar_order": potcar_order},
                    )
                )

    # 1b) 长度：显式 INCAR 标签（LDAUL/LDAUU）也要查——旧实现把长度检查嵌在
    #     ``if hubbard:`` 里，只写标准标签的配方永远不做逐项对应校验（E-4）。
    if channels and len(channels) != len(potcar_order):
        diagnostics.append(
            Diagnostic(
                code="ldau_channel_length",
                severity=Severity.ERROR,
                message=(
                    f"LDAUL 有 {len(channels)} 项，而 POTCAR 有 {len(potcar_order)} 个物种："
                    "逐项对应错位会让 +U 生效在错误的通道上"
                ),
                hint="LDAUL/LDAUU/LDAUJ 的长度必须等于物种数",
                context={"ldaul": channels, "potcar_order": potcar_order},
            )
        )
    if u_values and len(u_values) != len(potcar_order):
        diagnostics.append(
            Diagnostic(
                code="ldau_value_length",
                severity=Severity.ERROR,
                message=(f"LDAUU 有 {len(u_values)} 项，而 POTCAR 有 {len(potcar_order)} 个物种"),
                hint="LDAUL/LDAUU/LDAUJ 的长度必须等于物种数",
                context={"ldauu": u_values, "potcar_order": potcar_order},
            )
        )

    # 2) 金属不加 +U（设计文档 §5 泛函分层决策第 6 步）
    metallicity = material.metallicity
    if metallicity is not None and metallicity.value == "metal":
        diagnostics.append(
            Diagnostic(
                code="ldau_on_metal",
                severity=Severity.ERROR,
                message=(
                    "对金属体系启用 +U：U 会人为劈开部分占据的 d/f 带，"
                    "把金属错误地算成绝缘体（+U 只适用于局域化电子体系）"
                ),
                hint="金属体系关闭 +U（lda_u: false），改用 Methfessel-Paxton 展宽处理费米面",
                context={"metallicity": metallicity.value},
            )
        )

    # 2.5) 通道号本身合法吗（l 量子数 -1/1/2/3）——6 是 LMAXMIX 不是通道
    if channels:
        illegal = sorted({channel for channel in channels if channel not in VALID_CHANNELS})
        if illegal:
            diagnostics.append(
                Diagnostic(
                    code="ldau_channel_invalid",
                    severity=Severity.ERROR,
                    message=(
                        f"LDAUL 含非法通道 {illegal}：VASP 的 LDAUL 是**轨道角量子数 l**"
                        "（-1=不加 U、1=p、2=d、3=f），不是 LMAXMIX；f 的 LMAXMIX=6 是另一个标签"
                    ),
                    hint="f 电子写 3、d 电子写 2、不加 U 写 -1；LMAXMIX 单独用 lmaxmix 设置",
                    context={"ldaul": channels, "valid": sorted(VALID_CHANNELS)},
                )
            )

    # 3) d/f 通道与材料是否相符
    if channels:
        uses_f = F_CHANNEL in channels
        if has_f and not uses_f:
            diagnostics.append(
                Diagnostic(
                    code="ldau_f_channel_missing",
                    severity=Severity.ERROR,
                    message=(
                        f"材料含 f 电子（{', '.join(material.elements)}），但 LDAUL={channels} "
                        "没有 f 通道（3）：f 电子得不到任何 +U 修正"
                    ),
                    hint="含 f 电子的物种把 LDAUL 设为 3（d 区元素用 2，不需要 +U 的用 -1）",
                    context={"ldaul": channels, "has_f_electrons": has_f},
                )
            )
        elif not has_f and uses_f:
            diagnostics.append(
                Diagnostic(
                    code="ldau_f_channel_unnecessary",
                    severity=Severity.WARNING,
                    message=f"LDAUL={channels} 含 f 通道（3），但材料不含 f 电子：白付机时",
                    hint="把该物种的 LDAUL 改成 2（d）或 -1（不加 U）",
                    context={"ldaul": channels, "elements": list(material.elements)},
                )
            )

    # 4) "开了 +U 却没加 U"：LDAU=.TRUE. 而 LDAUU 全是 0
    if u_values and all(abs(value) < 1e-8 for value in u_values):
        diagnostics.append(
            Diagnostic(
                code="ldau_zero_u_values",
                severity=Severity.ERROR,
                message=(
                    "LDAU=.TRUE. 但 LDAUU 全是 0：等于根本没加 +U，而 INCAR 看起来是对的"
                    "（结果静默退回纯 GGA）"
                ),
                hint="给这些元素配 U 值：平台 preferences.hubbard_u_table，或用 policy.hubbard_u 显式给出",
                context={"ldauu": u_values, "elements": list(material.elements)},
            )
        )

    return diagnostics


def _first(parameters: dict[str, Any], *names: str) -> Any:
    """按优先级取参数（先精确键名，再大小写不敏感）；都缺返回 ``None``。"""
    for name in names:
        if name in parameters:
            return parameters[name]
    upper = {str(key).upper(): value for key, value in parameters.items()}
    for name in names:
        if name.upper() in upper:
            return upper[name.upper()]
    return None


def _u_requested(parameters: dict[str, Any]) -> bool:
    """是否要求 +U：语义键与**显式 INCAR 标签**任一存在（E-4 口径统一）。

    开关语义与渲染器一致：**显式 ``lda_u``/``LDAU`` 优先**——写了
    ``LDAU: false`` 就是关闭（渲染端输出 ``LDAU=.FALSE.``），此时即使同时列了
    ``LDAUL/LDAUU`` 也不算"已开 +U"；否则会像旧实现那样对
    ``LDAU:false + LDAUL/LDAUU`` 的金属体系假报 ``ldau_on_metal`` ERROR
    （审查报告 E-4 修复项）。
    """
    for name in ("lda_u", "LDAU"):
        value = _first(parameters, name)
        if value is not None:
            return _as_bool(value)
    if isinstance(_first(parameters, "hubbard_u"), dict):
        return True
    for name in ("LDAUL", "ldaul", "LDAUU", "ldauu", "LDAUJ", "ldauj", "LDAUTYPE", "ldautype"):
        value = _first(parameters, name)
        if value is None:
            continue
        if isinstance(value, str) and value.strip().lower() in {"", "auto"}:
            continue
        if isinstance(value, (list, tuple, dict)) and not value:
            continue
        return True
    return False


def _as_bool(value: Any) -> bool:
    """宽松布尔（与渲染器 ``incar._as_bool_lenient`` 同口径）。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"true", "t", ".true.", "1", "yes", "on"}


def _as_int_list(value: Any) -> list[int]:
    """``ldaul`` → 通道号列表。

    支持三种形态（引擎把材料属性翻译成映射，配方可以写列表或字符串）：

    * 映射 ``{"Ce": 3, "O": -1}`` → 按**元素顺序**取值（引擎就是这么给的）；
    * 列表/tuple ``[3, -1]``；
    * 字符串 ``"3 -1"``。
    """
    if value is None:
        return []
    if isinstance(value, dict):
        items = list(value.values())
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = str(value).replace(",", " ").split()
    result: list[int] = []
    for item in items:
        try:
            result.append(int(item))
        except (TypeError, ValueError):
            return []
    return result


def _as_float_list(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, dict):
        items = list(value.values())
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = str(value).replace(",", " ").split()
    result: list[float] = []
    for item in items:
        try:
            result.append(float(item))
        except (TypeError, ValueError):
            return []
    return result


__all__ = [
    "D_CHANNEL",
    "F_CHANNEL",
    "HYBRID_FUNCTIONAL_PREFIXES",
    "NO_U_CHANNEL",
    "P_CHANNEL",
    "VALID_CHANNELS",
    "is_hybrid_like",
    "validate_ldau_sanity",
]
