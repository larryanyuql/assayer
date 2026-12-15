"""校验器：``magnetic_init_consistency`` —— 磁序、``ISPIN`` 与初始磁矩不一致（设计文档 §3.4）。

拦截的科研事故（最典型的"看起来算对了"）：

1. **AFM/FM 体系却用 ``ISPIN=1``**（非自旋极化）：VASP 会给出一个"漂亮的"非磁
   基态，总能比磁态更低或更高都说不准，但**磁矩全是 0**。作业成功、能量收敛、
   物理错了。（``error``）
2. **初始磁矩全 0**：``ISPIN=2`` 但 ``MAGMOM`` 全是 0 时，自旋极化从对称点出发，
   经常收敛到错误的磁态（或干脆退回非磁解）。（``error``）
3. **``MAGMOM`` 个数与原子数不符**：VASP 会静默广播/截断。（``error``）
4. 声明 NM 却开了 ``ISPIN=2``（``warning``，多花一倍机时）；含磁性元素但结构
   未声明磁序（``info``，提示核对）。
"""

from __future__ import annotations

from typing import Any

from assayer.engines.base import ValidationContext
from assayer.models.material import MagneticOrder
from assayer.models.plan import Diagnostic, Severity


def validate_magnetic_init_consistency(context: ValidationContext) -> list[Diagnostic]:
    """检查磁序、``ISPIN`` 与初始 ``MAGMOM`` 是否一致。

    四类事故（物理解释见模块 docstring）：AFM/FM 却 ``ISPIN=1``（零磁矩假基态）、
    ``MAGMOM`` 全 0、``MAGMOM`` 个数与原子数不符、声明 NM 却开 ``ISPIN=2``。
    每条 ``Diagnostic`` 的 ``code`` 就是"这条为什么没通过"的入口。
    """
    diagnostics: list[Diagnostic] = []
    parameters = context.parameters
    material = context.material
    ispin = _as_int(parameters.get("ISPIN"))
    moments = _as_float_list(parameters.get("MAGMOM"))
    num_sites = material.num_sites
    order = material.magnetic_order
    magnetic_declared = bool(material.magnetic) or order is not MagneticOrder.NM
    noncollinear = bool(
        parameters.get("LNONCOLLINEAR") or parameters.get("LSORBIT") or parameters.get("spin_orbit")
    )

    if ispin == 1 and magnetic_declared:
        diagnostics.append(
            Diagnostic(
                code="magnetic_init_ispin",
                severity=Severity.ERROR,
                message=(
                    f"材料声明为 {order.value}"
                    f"{'（magnetic=true）' if material.magnetic else ''}"
                    "，但 INCAR 里 ISPIN=1（非自旋极化）：会算出零磁矩的假基态"
                ),
                hint="磁序体系必须 ISPIN=2，并给出合理的初始 MAGMOM",
                context={"magnetic_order": order.value, "ispin": ispin},
            )
        )
    elif ispin == 2 and order is MagneticOrder.NM and not material.magnetic:
        diagnostics.append(
            Diagnostic(
                code="magnetic_init_unnecessary",
                severity=Severity.WARNING,
                message="材料未声明磁性，但 ISPIN=2：多花约一倍机时",
                hint="确为非磁体系请设 ISPIN=1；不确定则显式声明 magnetic_order",
                context={"ispin": ispin},
            )
        )

    if ispin == 2 and not moments and magnetic_declared:
        diagnostics.append(
            Diagnostic(
                code="magnetic_init_missing_moments",
                severity=Severity.ERROR,
                message=(
                    "ISPIN=2 但没有任何初始 MAGMOM：从对称点出发极易收敛到错误的磁态"
                    "（AFM 尤其明显）"
                ),
                hint="在配方 modifiers 或 material.magnetic_moments 里给出初始磁矩"
                "（如 Fe: 4.0，AFM 相邻位点取反号）",
                context={"magnetic_order": order.value},
            )
        )
    # MAGMOM 的检查只在**真的自旋极化**时才有意义：ISPIN=1 时 VASP 忽略 MAGMOM，
    # 拿"全 0 的 MAGMOM"报错会把正确的非磁计算拦下（P3-02 的 NiAl 请求撞到过）。
    # 非共线（LNONCOLLINEAR / LSORBIT）时 VASP 要求**每原子 3 个分量**：这件事是
    # 硬错误（2026-11-24 实测：给 N 个数直接 ``ERROR ... has to be a list of 3*NIONS``
    # 并退出），所以期望项数按 3N 算，而不是 1N。
    expected = num_sites * 3 if noncollinear else num_sites
    if ispin == 2 and moments:
        if len(moments) != expected:
            shaped = noncollinear and len(moments) == num_sites
            diagnostics.append(
                Diagnostic(
                    code="magnetic_init_moment_count",
                    severity=Severity.ERROR,
                    message=(
                        f"MAGMOM 有 {len(moments)} 项，"
                        + (
                            f"但非共线计算要求每原子 3 个分量（{num_sites} 原子 → {expected} 项）："
                            "VASP 会直接拒绝提交"
                            if noncollinear
                            else f"但结构有 {num_sites} 个原子：VASP 会静默广播/截断，"
                            "磁序不再是你要的那个"
                        )
                    ),
                    hint=(
                        "非共线的 MAGMOM 要按 (m_x m_y m_z) 逐原子给，共 3N 个数"
                        if noncollinear
                        else "MAGMOM 的项数必须等于原子数（逐原子给初值）"
                    ),
                    context={"moments": len(moments), "expected": expected, "num_sites": num_sites},
                )
            )
            if shaped:
                # 3N 里的"每原子 1 个"和最典型的错法（把共线的 MAGMOM 直接搬过来）同形，
                # 这里已经把话说明白了，不再重复报第二遍。
                return diagnostics
        elif all(abs(value) < 1e-8 for value in moments):
            diagnostics.append(
                Diagnostic(
                    code="magnetic_init_all_zero",
                    severity=Severity.ERROR,
                    message="MAGMOM 全是 0：自旋极化从对称点出发，等于没给初始磁矩",
                    hint="给磁性元素一个非零初值（典型 3d 元素 2–5 μB）",
                    context={"num_sites": num_sites},
                )
            )
        elif order is MagneticOrder.AFM and all(value >= 0 for value in moments):
            diagnostics.append(
                Diagnostic(
                    code="magnetic_init_afm_signs",
                    severity=Severity.ERROR,
                    message=(
                        "声明 AFM 但所有初始磁矩同号：会直接收敛到铁磁态"
                        "（结果是 FM 的能量，标签却写着 AFM）"
                    ),
                    hint="AFM 必须让相邻磁性位点的初值反号（+m/−m 交替）",
                    context={"moments": moments},
                )
            )

    if not magnetic_declared and material.has_magnetic_element:
        diagnostics.append(
            Diagnostic(
                code="magnetic_init_undeclared",
                severity=Severity.INFO,
                message=(
                    f"结构含磁性元素 {sorted(e for e in material.elements if e in {'Fe', 'Co', 'Ni', 'Mn', 'Cr', 'V', 'Cu', 'Ce', 'Gd', 'Eu'})} "
                    "但没有声明 magnetic_order：将按非磁处理（可能丢掉磁基态）"
                ),
                hint="在输入 YAML 的 material.properties 里声明 magnetic/magnetic_order",
                context={"elements": list(material.elements)},
            )
        )
    return diagnostics


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float_list(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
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


def validate_soc_executable_match(context: ValidationContext) -> list[Diagnostic]:
    """``soc_executable_match``：非共线/LSORBIT 必须由 ``vasp_ncl`` 执行（P3-06）。

    三条实测依据（测试机 / VASP 6.5.0）：

    1. ``LSORBIT=.TRUE.`` 时 VASP 把 ``ISPIN`` 强制成 2，并去做自旋子（2 分量）展开；
       ``vasp_std`` 二进制**不支持**这条路，它不会"降级成共线"——会直接报错退出。
       但那时作业已经排过队、占过机时，所以要在规划期就拦下来。
    2. 非共线的 ``MAGMOM`` 要 3N 个数（见 ``magnetic_init_consistency``）。
    3. 抄近路把 ``LNONCOLLINEAR`` 打开却不给 ``LSORBIT``，得到的是"非共线但无 SOC"的
       计算：磁矩方向可以自由转、各向异性恒为零，**能量看着完全正常**。这是本任务里
       最安静的一种错，所以这里当作 error 拦下。
    """
    diagnostics: list[Diagnostic] = []
    parameters = context.parameters
    lsorbit = bool(parameters.get("LSORBIT") or parameters.get("spin_orbit"))
    noncollinear = bool(parameters.get("LNONCOLLINEAR"))
    executable = str(parameters.get("executable") or "").strip().lower()
    if lsorbit and not noncollinear:
        diagnostics.append(
            Diagnostic(
                code="soc_missing_noncollinear",
                severity=Severity.ERROR,
                message=(
                    "LSORBIT=.TRUE. 但没有 LNONCOLLINEAR=.TRUE.："
                    "VASP 会做自旋子展开，可磁矩方向的自由度没有显式声明"
                ),
                hint="SOC 计算同时写 LNONCOLLINEAR=.TRUE.（引擎在非共线分支会自动补）",
                context={"LSORBIT": True, "LNONCOLLINEAR": False},
            )
        )
    if (lsorbit or noncollinear) and executable != "vasp_ncl":
        diagnostics.append(
            Diagnostic(
                code="soc_executable",
                severity=Severity.ERROR,
                message=(
                    f"非共线/SOC 计算必须由 vasp_ncl 执行，但解析出来的可执行是 "
                    f"{executable or '（未指定，默认 vasp_std）'}："
                    "vasp_std 会拒绝这类作业（不降级），提交出去只会白排队"
                ),
                hint="配方里打开 SOC 时由引擎写 executable: vasp_ncl，平台层据此挑二进制",
                context={"executable": executable or None},
            )
        )
    if executable == "vasp_ncl" and not (lsorbit or noncollinear):
        diagnostics.append(
            Diagnostic(
                code="soc_executable_unnecessary",
                severity=Severity.WARNING,
                message="可执行选了 vasp_ncl，但没开 LSORBIT/LNONCOLLINEAR：多花约一倍机时",
                hint="只有要 SOC 或非共线磁矩时才用 vasp_ncl",
                context={"executable": executable},
            )
        )
    return diagnostics


__all__ = ["validate_magnetic_init_consistency", "validate_soc_executable_match"]
