"""QE 侧的物理校验器（``engines/plugins/qe/validators.py``）。

与 VASP 侧同构：**纯函数 + 只读上下文**，在提交前拦截"看起来能跑、其实算错"的参数
组合。三条 QE 特有的判据（VASP 侧没有对等物）：

* ``qe_ecutwfc_sufficiency``：``ecutwfc`` 低于赝势推荐截断。QE **不会**拒绝低截断，
  它只是安静地给出偏差的总能与应力——这正是最难发现的一类错误；
* ``qe_pseudo_functional_match``：UPF 文件名里的泛函标签与配方的 ``functional``
  不一致（例如 PBE 配方配了 LDA 赝势）。选错 UPF 只改价电子数与晶格常数，不报错；
* ``qe_occupations_sanity``：金属用 ``occupations='fixed'``（费米面处占据失真），
  或对离子弛豫类计算用四面体法（QE 直接拒绝）。

与引擎无关的三条（k 密度、板层真空、机时配额）直接用共享实现
:mod:`assayer.engines.validators`——两个引擎不该各有一份"真空够不够"的规则。
"""

from __future__ import annotations

from typing import Any

from assayer.engines.base import ValidationContext
from assayer.models.material import Dimensionality, Metallicity
from assayer.models.plan import Diagnostic, Severity

#: 期望截断能比赝势推荐值高出的比例（体积弛豫的 Pulay 应力；与 VASP 的 1.3 同源，
#: 但 QE 的推荐值本身已经含余量，所以这里用 1.1 作为"提醒线"而不是硬门槛）
RELAX_ECUT_MARGIN = 1.1

#: 需要 ``&IONS``/``&CELL`` 的计算类型（四面体法在这些类型上非法）
ION_CALCULATIONS = frozenset({"relax", "vc-relax", "md", "vc-md"})

#: 泛函标签候选（按 UPF 文件名里的关键字识别；顺序无关）
FUNCTIONAL_TAGS: dict[str, tuple[str, ...]] = {
    "PBE": ("pbe",),
    "PBEsol": ("pbesol", "pbe-sol", "perdew-burke-ernzerhof-sol"),
    "LDA": ("lda", "pz", "pw91"),
    "r2SCAN": ("r2scan", "scan"),
    "BEEF": ("beef",),
}

#: QE 侧用**累计色散校正**能表达的方案（其余如 vdW-DF 家族要换 ``input_dft``）
SUPPORTED_DISPERSION = frozenset({"D2", "D3", "D3BJ", "D4"})

#: vdW-DF 家族（在 QE 里是"换整个泛函"而不是加一项校正）
VDW_DF_FAMILY = frozenset({"vdW-DF", "vdW-DF2", "optB86b-vdW", "rev-vdW-DF2"})


def validate_dispersion_supported(context: ValidationContext) -> list[Diagnostic]:
    """色散校正方案在 QE 侧能不能表达（不能就报，别静默少一项）。

    P5-01 只翻译 D2/D3/D3BJ/D4。配方写 ``dispersion: optB86b-vdW`` 时，QE 需要
    ``input_dft='optB86b-vdW'``（换泛函）——本任务没做，所以这里报 ERROR：
    "没加色散"会让层间距/晶格常数明显膨胀，而作业照样跑完。
    """
    diagnostics: list[Diagnostic] = []
    raw = context.parameters.get("dispersion")
    if raw in (None, "", "none"):
        return diagnostics
    key = str(raw)
    if key in SUPPORTED_DISPERSION:
        return diagnostics
    if key in VDW_DF_FAMILY:
        diagnostics.append(
            Diagnostic(
                code="qe_dispersion_requires_input_dft",
                severity=Severity.ERROR,
                message=(
                    f"dispersion={key} 在 QE 里要换泛函（input_dft='{key}'），"
                    "不是加一项累计色散校正；P5-01 的 QE 适配器没有做泛函替换"
                ),
                hint=(
                    "改用 D3/D3BJ（vdw_corr='grimme-d3'）或给配方加 QE 专用的 "
                    "input_dft 与匹配的赝势"
                ),
                context={"dispersion": key},
            )
        )
    else:
        diagnostics.append(
            Diagnostic(
                code="qe_dispersion_unknown",
                severity=Severity.ERROR,
                message=f"未知色散校正方案 {key!r}；QE 侧支持 {sorted(SUPPORTED_DISPERSION)}",
                context={"dispersion": key},
            )
        )
    return diagnostics


def validate_dipole_correction(context: ValidationContext) -> list[Diagnostic]:
    """``dipole_correction`` 只对板层有意义（体相里不该出现）。

    VASP 侧在 ``_resolve_dipole`` 里直接 raise；QE 侧的 resolve 不抛错（保持纯函数
    的契约），由这条校验器把"体相写了 dipole_correction ⇒ 不会生效"说出来。
    """
    diagnostics: list[Diagnostic] = []
    if not _truthy(context.parameters.get("dipole_correction")):
        return diagnostics
    if context.material.dimensionality is Dimensionality.LAYER_2D:
        if not context.parameters.get("assume_isolated"):
            diagnostics.append(
                Diagnostic(
                    code="qe_dipole_correction_unwired",
                    severity=Severity.ERROR,
                    message=(
                        "板层声明了 dipole_correction，但输入里没有 assume_isolated："
                        "QE 不会做任何板层修正（功函数/吸附能会系统性偏移）"
                    ),
                    hint="检查 QE 适配器的 _resolve_isolated（应渲染 assume_isolated='2D'）",
                    context={"dipole_correction": True},
                )
            )
        return diagnostics
    diagnostics.append(
        Diagnostic(
            code="qe_dipole_correction_bulk",
            severity=Severity.WARNING,
            message=(
                "体相体系不需要 dipole_correction（QE 的 assume_isolated 只对板层/分子有意义）："
                "本步不会加该修正"
            ),
            hint="带电体相靠 tot_charge + 背景电荷中和，不需要偶极修正",
            context={"dipole_correction": True},
        )
    )
    return diagnostics


def validate_ecutwfc_sufficiency(context: ValidationContext) -> list[Diagnostic]:
    """``ecutwfc`` 是否够（对照赝势索引里的推荐值，**Ry**）。"""
    diagnostics: list[Diagnostic] = []
    parameters = context.parameters
    ecut = _number(parameters.get("ecutwfc"))
    if ecut is None or isinstance(parameters.get("ecutwfc"), str):
        diagnostics.append(
            Diagnostic(
                code="qe_ecutwfc_unresolved",
                severity=Severity.ERROR,
                message="ecutwfc 未解析成确定值（渲染前必须由引擎把 auto 解析掉）",
                hint="检查 QE 赝势索引是否覆盖了所有元素（推荐截断就写在那里）",
                context={"step": context.step.id if context.step else None},
            )
        )
        return diagnostics

    hint = _number(parameters.get("pseudo_ecutwfc"))
    if hint is None:
        diagnostics.append(
            Diagnostic(
                code="qe_ecutwfc_no_reference",
                severity=Severity.WARNING,
                message=f"没有赝势推荐截断可对照，无法确认 ecutwfc={ecut} Ry 是否充分",
                hint="在 config/qe_pseudo_index.yaml 里给这些元素补 ecutwfc",
                context={"ecutwfc": ecut},
            )
        )
        return diagnostics

    if ecut + 1e-9 < hint:
        diagnostics.append(
            Diagnostic(
                code="qe_ecutwfc_sufficiency",
                severity=Severity.ERROR,
                message=(
                    f"ecutwfc={ecut:.0f} Ry 低于赝势推荐值 {hint:.0f} Ry；"
                    "QE 不会因截断能不足而报错，但总能量与应力会系统性偏差"
                ),
                hint=f"把 ecutwfc 提到 ≥ {hint:.0f} Ry（体积弛豫建议 {hint * 1.2:.0f} Ry）",
                context={"ecutwfc": ecut, "recommended": hint},
            )
        )
        return diagnostics

    calculation = str(parameters.get("calculation") or "scf").lower()
    if calculation in ION_CALCULATIONS and ecut + 1e-9 < hint * RELAX_ECUT_MARGIN:
        diagnostics.append(
            Diagnostic(
                code="qe_ecutwfc_relax_margin",
                severity=Severity.WARNING,
                message=(
                    f"calculation={calculation}（会算应力）而 ecutwfc={ecut:.0f} Ry 只比推荐值"
                    f" {hint:.0f} Ry 高一点：Pulay 应力误差会影响晶格常数"
                ),
                hint=f"体积/位置弛豫建议 ecutwfc ≥ {hint * RELAX_ECUT_MARGIN:.0f} Ry",
                context={"ecutwfc": ecut, "recommended": hint * RELAX_ECUT_MARGIN},
            )
        )
    return diagnostics


def validate_pseudo_functional_match(context: ValidationContext) -> list[Diagnostic]:
    """UPF 文件名里的泛函标签是否与配方 ``functional`` 一致。"""
    diagnostics: list[Diagnostic] = []
    functional = context.parameters.get("functional")
    if not functional:
        return diagnostics
    expected = FUNCTIONAL_TAGS.get(str(functional))
    if expected is None:
        return diagnostics
    pseudopotentials = dict(context.pseudopotentials or {})
    families = [tag for tags in FUNCTIONAL_TAGS.values() for tag in tags]
    for element, name in sorted(pseudopotentials.items()):
        lowered = str(name).lower()
        if any(tag in lowered for tag in expected):
            continue
        other = [tag for tag in families if tag in lowered and tag not in expected]
        if not other:
            # 文件名里没有泛函标签：给不了结论，就不报（例如自定义命名的库内 UPF）
            continue
        diagnostics.append(
            Diagnostic(
                code="qe_pseudo_functional_mismatch",
                severity=Severity.ERROR,
                message=(
                    f"元素 {element} 的赝势 {name} 看起来是 {other} 家族，"
                    f"而配方声明 functional={functional}：泛函与赝势错配会系统性偏移晶格常数"
                ),
                hint="换这个名字里带对应泛函标签的 UPF（例如 Si.pbe-n-rrkjus_psl.1.0.0.UPF）",
                context={"element": element, "pseudopotential": name, "functional": functional},
            )
        )
    return diagnostics


def validate_occupations_sanity(context: ValidationContext) -> list[Diagnostic]:
    """金属的 ``occupations`` 与离子弛豫的四面体法。"""
    diagnostics: list[Diagnostic] = []
    parameters = context.parameters
    material = context.material
    occupations = str(parameters.get("occupations") or "").lower()
    calculation = str(parameters.get("calculation") or "scf").lower()

    if occupations.startswith("tetrahedra") and calculation in ION_CALCULATIONS:
        diagnostics.append(
            Diagnostic(
                code="qe_tetrahedra_with_ionic_relax",
                severity=Severity.ERROR,
                message=(
                    f"occupations={occupations} 不能用于 calculation={calculation}："
                    "pw.x 会以 'tetrahedra are not allowed' 拒绝启动"
                ),
                hint="离子弛豫/分子动力学一律用 occupations='smearing'",
                context={"occupations": occupations, "calculation": calculation},
            )
        )

    if material.metallicity is Metallicity.METAL:
        if occupations in {"", "fixed"}:
            diagnostics.append(
                Diagnostic(
                    code="qe_metallic_fixed_occupations",
                    severity=Severity.ERROR,
                    message=(
                        "金属体系的 occupations='fixed' 会在费米面处给出错误的占据，"
                        "总能量与力都不可信（且 SCF 残差可能照样收敛）"
                    ),
                    hint="配方里给金属加 occupations: smearing（配 smearing: mv/mp 与 degauss）",
                    context={"metallicity": material.metallicity.value},
                )
            )
        elif parameters.get("degauss") is None and parameters.get("sigma") is None:
            diagnostics.append(
                Diagnostic(
                    code="qe_smearing_without_degauss",
                    severity=Severity.WARNING,
                    message="开了 smearing 但没有展宽（degauss）：QE 会用默认 0.01 Ry，未必适配该体系",
                    hint="显式给 degauss（Ry）或 sigma（eV）",
                    context={"occupations": occupations},
                )
            )
    return diagnostics


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _truthy(value: Any) -> bool:
    """配方里的布尔语义参数可能是 ``true`` / ``"true"`` / ``1``（与 VASP 侧同口径）。"""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"true", "t", ".true.", "1", "yes", "on"}


__all__ = [
    "FUNCTIONAL_TAGS",
    "RELAX_ECUT_MARGIN",
    "SUPPORTED_DISPERSION",
    "VDW_DF_FAMILY",
    "validate_dipole_correction",
    "validate_dispersion_supported",
    "validate_ecutwfc_sufficiency",
    "validate_occupations_sanity",
    "validate_pseudo_functional_match",
]
