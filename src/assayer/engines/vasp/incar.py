"""VASP INCAR 标签表与渲染（设计文档 §3.3.2「INCAR」行）。

本模块是**标签的语法与类型**（白名单 + 合法值域 + 书写格式），不是物理决策：
"该不该开 +U""用哪个泛函"由 ``recipes/*.yaml`` 决定（全局判据 1）。

三条硬规则：

1. **白名单**：不在表里的标签直接报错——拼错标签是 VASP 最常见的静默事故
   （VASP 对不认识的标签只打一行 warning 然后忽略）。
2. **类型化**：布尔必须写成 ``.TRUE./.FALSE.``；``ISMEAR=-5`` 时 ``SIGMA``
   无意义，渲染时给显式诊断。
3. **稳定顺序**：按 ``dict`` 插入序（= 本文件里 ``_TAGS`` 的定义顺序）输出，
   保证同一输入渲染出的 INCAR 逐字节一致（cache_key 与文件哈希都依赖这一点）。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.material import ldau_channel_for
from assayer.models.plan import Diagnostic, Severity


class IncarTagType(str, Enum):
    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    STRING = "string"
    LIST_INT = "list_int"
    LIST_FLOAT = "list_float"
    STRING_LIST = "string_list"
    AUTO = "auto"  # 允许 "auto" 的数值标签，由引擎解析


class IncarTagSpec(BaseModel):
    """一个 INCAR 标签的元信息。"""

    model_config = ConfigDict(frozen=True)

    name: str
    type: IncarTagType
    section: str
    extra: bool = False
    allowed: tuple[Any, ...] | None = None
    min_value: float | None = None
    max_value: float | None = None
    doc: str = ""


def _t(
    name: str,
    type_: IncarTagType,
    section: str,
    *,
    extra: bool = False,
    allowed: tuple[Any, ...] | None = None,
    min_value: float | None = None,
    max_value: float | None = None,
    doc: str = "",
) -> IncarTagSpec:
    return IncarTagSpec(
        name=name,
        type=type_,
        section=section,
        extra=extra,
        allowed=allowed,
        min_value=min_value,
        max_value=max_value,
        doc=doc,
    )


#: INCAR 标签表。顺序 = 渲染顺序（分组、组内固定）。
_TAGS: tuple[IncarTagSpec, ...] = (
    # ── 通用 ──
    _t("SYSTEM", IncarTagType.STRING, "general"),
    _t(
        "PREC",
        IncarTagType.STRING,
        "general",
        allowed=("Low", "Medium", "High", "Normal", "Accurate", "Single"),
    ),
    _t(
        "ENCUT",
        IncarTagType.AUTO,
        "general",
        min_value=50.0,
        max_value=2000.0,
        doc="平面波截断能 (eV)",
    ),
    _t("ENAUG", IncarTagType.FLOAT, "general", min_value=50.0),
    _t(
        "EDIFF",
        IncarTagType.FLOAT,
        "general",
        min_value=1e-12,
        max_value=1.0,
        doc="电子步收敛判据 (eV)",
    ),
    _t("NELM", IncarTagType.INT, "general", min_value=1, max_value=10000),
    _t("NELMIN", IncarTagType.INT, "general", min_value=1, max_value=100),
    _t(
        "ALGO",
        IncarTagType.STRING,
        "general",
        allowed=(
            "Normal",
            "Fast",
            "VeryFast",
            "All",
            "Damped",
            "Subrot",
            "Eigenval",
            "None",
            "Chi",
            "GW0",
            "GW",
            "SCGW0",
            "SCGW",
        ),
    ),
    _t(
        "LREAL",
        IncarTagType.STRING,
        "general",
        allowed=("Auto", "A", "False", "F", "True", "T", ".FALSE.", ".TRUE."),
    ),
    _t("LWAVE", IncarTagType.BOOL, "general"),
    _t("LCHARG", IncarTagType.BOOL, "general"),
    _t(
        "ISTART",
        IncarTagType.INT,
        "general",
        allowed=(0, 1, 2, 3),
        doc="读入波函数的方式；断点续算用 ISTART=1（读 WAVECAR）",
    ),
    _t("LVTOT", IncarTagType.BOOL, "general"),
    _t("LVHAR", IncarTagType.BOOL, "general"),
    _t(
        "LDIPOL",
        IncarTagType.BOOL,
        "general",
        doc="偶极修正（板层/不对称体系）；由配方语义参数 dipole_correction 打开",
    ),
    _t(
        "IDIPOL",
        IncarTagType.INT,
        "general",
        allowed=(1, 2, 3, 4),
        doc="偶极修正方向：1/2/3 = a/b/c 轴，4 = 全方向（分子）；板层一般是 3",
    ),
    _t("ADDGRID", IncarTagType.BOOL, "general"),
    _t("LASPH", IncarTagType.BOOL, "general"),
    _t("ISYM", IncarTagType.INT, "general", min_value=-1, max_value=3),
    _t("SYMPREC", IncarTagType.FLOAT, "general", min_value=1e-10, max_value=1e-2),
    _t("NCORE", IncarTagType.AUTO, "general", min_value=1),
    _t("NPAR", IncarTagType.INT, "general", min_value=1),
    _t("KPAR", IncarTagType.INT, "general", min_value=1),
    _t("NSIM", IncarTagType.INT, "general", min_value=1),
    _t("NBLK", IncarTagType.INT, "general", min_value=1),
    _t("LPLANE", IncarTagType.BOOL, "general"),
    _t("NCORE_IN_IMAGE1", IncarTagType.INT, "general", min_value=1),
    _t("IVDW", IncarTagType.INT, "general", min_value=0, max_value=300, doc="色散校正方法编号"),
    _t(
        "GGA",
        IncarTagType.STRING,
        "general",
        allowed=(
            "PE",
            "RE",
            "RP",
            "PS",
            "MK",
            "ML",
            "B",
            "OR",
            "BO",
            "91",
            "CA",
            "WI",
            "HF",
            "CO",
            "AM",
            "BE",
            "BF",
            "IM",
            "RP",
            "CX",
        ),
        doc=(
            "交换-相关泛函选择。**与色散校正强耦合**：IVDW=11/12 的 D3 参数表只覆盖"
            " PE/RE/RP/PS/B 等，GGA=MK 会 fatal（'Unsupported xc functional'）"
        ),
    ),
    _t(
        "LUSE_VDW",
        IncarTagType.BOOL,
        "general",
        doc="打开非局域 vdW-DF 泛函；与 IVDW 同时开会**双计**（VASP 不报错）",
    ),
    _t(
        "PARAM1",
        IncarTagType.FLOAT,
        "general",
        doc="vdW-DF 核参数 Z_ab（如 optB86b-vdW 的 0.1234）；只在 LUSE_VDW=.TRUE. 下被读取",
    ),
    _t(
        "PARAM2",
        IncarTagType.FLOAT,
        "general",
        doc="vdW-DF 核参数（如 optB86b-vdW 的 1.0）；只在 LUSE_VDW=.TRUE. 下被读取",
    ),
    _t("LVDW", IncarTagType.BOOL, "general"),
    _t("VDW_S6", IncarTagType.FLOAT, "general"),
    _t("VDW_S8", IncarTagType.FLOAT, "general"),
    _t("VDW_SR", IncarTagType.FLOAT, "general"),
    _t("VDW_D", IncarTagType.FLOAT, "general"),
    _t("VDW_A1", IncarTagType.FLOAT, "general"),
    _t("VDW_A2", IncarTagType.FLOAT, "general"),
    _t("VDW_RADIUS", IncarTagType.FLOAT, "general"),
    _t("VDW_CNRADIUS", IncarTagType.FLOAT, "general"),
    _t("LSCS", IncarTagType.BOOL, "general"),
    _t("LSCALAPACK", IncarTagType.BOOL, "general"),
    _t("LSCALAPACK_DEBUG", IncarTagType.BOOL, "general"),
    # ── 电子步（展宽/占据）──
    _t("ISMEAR", IncarTagType.INT, "electronic", min_value=-5, max_value=5),
    _t("SIGMA", IncarTagType.FLOAT, "electronic", min_value=0.0, max_value=2.0),
    _t("ISPIN", IncarTagType.INT, "electronic", allowed=(1, 2)),
    _t("ICHARG", IncarTagType.INT, "electronic", allowed=(0, 1, 2, 4, 10, 11, 12, 13)),
    _t("NELMDL", IncarTagType.INT, "electronic", min_value=-20, max_value=20),
    _t("AMIX", IncarTagType.FLOAT, "electronic", min_value=0.0, max_value=1.0),
    _t("BMIX", IncarTagType.FLOAT, "electronic", min_value=0.0),
    _t("AMIN", IncarTagType.FLOAT, "electronic", min_value=0.0, max_value=1.0),
    _t("AMIX_MAG", IncarTagType.FLOAT, "electronic", min_value=0.0, max_value=1.0),
    _t("BMIX_MAG", IncarTagType.FLOAT, "electronic", min_value=0.0),
    _t("LMAXMIX", IncarTagType.INT, "electronic", allowed=(2, 4, 6)),
    _t("NEDOS", IncarTagType.INT, "electronic", min_value=1),
    _t(
        "NELECT",
        IncarTagType.AUTO,
        "electronic",
        min_value=0.0,
        doc="总价电子数；auto 由引擎按 Σ n_i·ZVAL_i − 电荷态 解析（带电缺陷）",
    ),
    _t("EMIN", IncarTagType.FLOAT, "electronic"),
    _t("EMAX", IncarTagType.FLOAT, "electronic"),
    _t("EFERMI", IncarTagType.FLOAT, "electronic"),
    _t("LORBIT", IncarTagType.INT, "electronic", allowed=(0, 1, 2, 5, 10, 11, 12)),
    _t(
        "NBANDS",
        IncarTagType.AUTO,
        "electronic",
        min_value=1,
        doc="空带数；auto 由引擎按元素与核数推算",
    ),
    _t("LOPTICS", IncarTagType.BOOL, "electronic"),
    _t("CSHIFT", IncarTagType.FLOAT, "electronic", min_value=0.0),
    _t("LEPSILON", IncarTagType.BOOL, "electronic"),
    _t("LCALCEPS", IncarTagType.BOOL, "electronic"),
    _t("LCALCPOL", IncarTagType.BOOL, "electronic"),
    _t("LPEAD", IncarTagType.BOOL, "electronic"),
    _t("LFINITE_TEMPERATURE", IncarTagType.BOOL, "electronic"),
    _t("ISMIN", IncarTagType.INT, "electronic"),
    # ── 离子弛豫 / 分子动力学 ──
    _t("IBRION", IncarTagType.INT, "ionic", min_value=-3, max_value=8),
    _t("ISIF", IncarTagType.INT, "ionic", min_value=0, max_value=8),
    _t("NSW", IncarTagType.INT, "ionic", min_value=0),
    _t("EDIFFG", IncarTagType.FLOAT, "ionic", doc="离子步收敛判据；负值 = 力判据 (eV/Å)"),
    _t("POTIM", IncarTagType.FLOAT, "ionic", min_value=0.0),
    _t("NFREE", IncarTagType.INT, "ionic", min_value=1),
    _t("IOPT", IncarTagType.INT, "ionic", min_value=1, max_value=8),
    _t(
        "IMAGES",
        IncarTagType.INT,
        "ionic",
        min_value=0,
        max_value=99,
        doc=(
            "NEB 的镜像数（0 = 不做 NEB）。VASP 的原生实现（chain.F）在 IMAGES>0 时"
            "从 00…0(N+1) 子目录读每个镜像的 POSCAR；上限 99 来自目录名的两位数字"
        ),
    ),
    _t(
        "SPRING",
        IncarTagType.FLOAT,
        "ionic",
        doc=(
            "NEB 的弹簧常数（eV/Å²）。负值 = 经典 NEB（力沿切向的投影，默认 -5）；"
            "0 = hyper-NEB（弹簧与真实力的组合，VASP 里由 SPRING=0 触发）；"
            "正值 = 纯弹性带（只用来给初值，不投影真实力）"
        ),
    ),
    _t("MDALGO", IncarTagType.INT, "ionic", min_value=0, max_value=3),
    _t("TEBEG", IncarTagType.FLOAT, "ionic", min_value=0.0),
    _t("TEEND", IncarTagType.FLOAT, "ionic", min_value=0.0),
    _t("SMASS", IncarTagType.FLOAT, "ionic"),
    _t("NBLOCK", IncarTagType.INT, "ionic", min_value=1),
    _t("KBLOCK", IncarTagType.INT, "ionic", min_value=1),
    # ── 磁性 / +U / SOC ──
    _t("MAGMOM", IncarTagType.LIST_FLOAT, "magnetic"),
    _t("LDAU", IncarTagType.BOOL, "magnetic"),
    _t("LDAUTYPE", IncarTagType.INT, "magnetic", allowed=(1, 2, 4)),
    _t("LDAUL", IncarTagType.LIST_INT, "magnetic"),
    _t("LDAUU", IncarTagType.LIST_FLOAT, "magnetic"),
    _t("LDAUJ", IncarTagType.LIST_FLOAT, "magnetic"),
    _t("LDAUPRINT", IncarTagType.INT, "magnetic", allowed=(0, 1, 2)),
    _t("LSORBIT", IncarTagType.BOOL, "magnetic"),
    _t("LNONCOLLINEAR", IncarTagType.BOOL, "magnetic"),
    _t("SAXIS", IncarTagType.LIST_FLOAT, "magnetic"),
    _t("GGA_COMPAT", IncarTagType.BOOL, "magnetic"),
    _t("NUPDOWN", IncarTagType.FLOAT, "magnetic"),
    _t("LSPECTRAL", IncarTagType.BOOL, "magnetic"),
    # ── 输出 / 分析 ──
    _t("LELF", IncarTagType.BOOL, "output"),
    _t("LAECHG", IncarTagType.BOOL, "output"),
    _t("NWRITE", IncarTagType.INT, "output", min_value=0, max_value=4),
    _t("NGX", IncarTagType.INT, "output", min_value=1),
    _t("NGY", IncarTagType.INT, "output", min_value=1),
    _t("NGZ", IncarTagType.INT, "output", min_value=1),
    _t("NGXF", IncarTagType.INT, "output", min_value=1),
    _t("NGYF", IncarTagType.INT, "output", min_value=1),
    _t("NGZF", IncarTagType.INT, "output", min_value=1),
    _t("PRECFOCK", IncarTagType.STRING, "output"),
    # ── 杂化泛函 / GW ──
    _t("AEXX", IncarTagType.FLOAT, "hybrid", min_value=0.0, max_value=1.0),
    _t("HFSCREEN", IncarTagType.FLOAT, "hybrid", min_value=0.0),
    _t("AGGAX", IncarTagType.FLOAT, "hybrid", min_value=0.0, max_value=1.0),
    _t("AGGAC", IncarTagType.FLOAT, "hybrid", min_value=0.0, max_value=1.0),
    _t("ALDAC", IncarTagType.FLOAT, "hybrid", min_value=0.0, max_value=1.0),
    _t("LHFONE", IncarTagType.BOOL, "hybrid"),
    _t("LHFCALC", IncarTagType.BOOL, "hybrid"),
    _t("NKRED", IncarTagType.INT, "hybrid", min_value=1),
    _t("NTAUPAR", IncarTagType.INT, "hybrid", min_value=1),
    _t("ENCUTGW", IncarTagType.FLOAT, "hybrid", min_value=1.0),
    _t("NBANDSGW", IncarTagType.INT, "hybrid", min_value=1),
)

#: 名称 → 规格
INCAR_TAGS: dict[str, IncarTagSpec] = {spec.name: spec for spec in _TAGS}

#: 渲染顺序（= ``_TAGS`` 定义顺序）
INCAR_ORDER: tuple[str, ...] = tuple(spec.name for spec in _TAGS)

SECTION_ORDER: tuple[str, ...] = (
    "general",
    "electronic",
    "ionic",
    "magnetic",
    "output",
    "hybrid",
)

#: 这些键不是 INCAR 标签（要么由 planner 消费，要么由引擎转成别的文件）
NON_INCAR_KEYS: frozenset[str] = frozenset(
    {
        "engine",
        "step_name",
        "functional",
        "hubbard_u",
        "spin_orbit",
        "dispersion",
        "lda_u",
        "encut_factor",
        "encut_min",
        "nbands_factor",
        "ediff",
        "ediffg",
        "ldaul",
        "ldauu",
        "vacuum_thickness",
        "dipole_correction",
        "selective_dynamics",
        "potcar_family",
        "potcar_variants",
        "potcar_gw",
        "potcar_index_hash",
        "pseudopotential_hash",
        "pseudopotential_index_hash",
        "kspacing",
        # 引擎解析出来的辅助量（供校验器/凭证使用，本身不是 INCAR 标签）
        "enmax",
        "enmax_fallback",
        "cores_total",
        "kpoint_density",
        "kpoint_density_line",
        "kpoint_density_target",
        "kpoints_effective_density",
        # 配方选项（toggle 之类的控制项）
        "relax_ions",
        "relax_cell",
        "relax_shape",
        "relax_volume",
        "spin_polarized",
        "compute_stress",
        # 磁性方向扫描（P3-06）：磁化方向是**语义参数**，由引擎翻译成 SAXIS + MAGMOM，
        # 不是 INCAR 标签本身
        "magnetization_axis",
        # 由引擎按"要不要非共线"选定的可执行逻辑名（vasp_ncl），平台层据此挑二进制
        "executable",
    }
)

#: ``ISMEAR=-5``（Methfessel-Paxton tetrahedron）时这些标签无意义
IGNORED_WHEN_ISMEAR_MP: frozenset[str] = frozenset({"SIGMA", "ISMIN"})

#: 布尔字面量 → Python bool
_TRUE_LITERALS = {"true", "t", ".true.", "1", "yes", "on"}
_FALSE_LITERALS = {"false", "f", ".false.", "0", "no", "off"}


class IncarValidationError(ValueError):
    """INCAR 参数不合法（白名单/类型/值域）。"""


def is_known_tag(name: str) -> bool:
    return name.upper() in INCAR_TAGS


def tag_spec(name: str) -> IncarTagSpec:
    key = name.upper()
    try:
        return INCAR_TAGS[key]
    except KeyError as exc:
        close = _closest(name)
        hint = f"；是不是想写 {close!r}？" if close else ""
        raise IncarValidationError(
            f"未知 INCAR 标签 {name!r}{hint}（VASP 会静默忽略未识别标签，"
            "所以这里直接报错；确需使用请加到 incubar 标签表）"
        ) from exc


def format_value(spec: IncarTagSpec, value: Any) -> str:
    """按标签类型格式化一个值。"""
    if spec.type is IncarTagType.BOOL:
        return ".TRUE." if _as_bool(value) else ".FALSE."
    if spec.type is IncarTagType.INT:
        return str(int(_as_number(value, spec)))
    if spec.type is IncarTagType.FLOAT:
        number = _as_number(value, spec)
        return _format_float(number)
    if spec.type is IncarTagType.AUTO:
        if isinstance(value, str) and value.lower() == "auto":
            return "auto"
        return _format_float(_as_number(value, spec))
    if spec.type is IncarTagType.LIST_INT:
        return " ".join(str(int(_as_number(v, spec))) for v in _as_sequence(value, spec))
    if spec.type is IncarTagType.LIST_FLOAT:
        return " ".join(_format_float(_as_number(v, spec)) for v in _as_sequence(value, spec))
    if spec.type is IncarTagType.STRING_LIST:
        return " ".join(str(v) for v in _as_sequence(value, spec))
    return str(value).strip()


def _format_float(number: float) -> str:
    """VASP 习惯的浮点写法：能整数就整数，否则最多 8 位有效数字。"""
    if float(number).is_integer() and abs(number) < 1e7:
        return str(int(number))
    text = f"{number:.8g}"
    return text


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in _TRUE_LITERALS:
        return True
    if text in _FALSE_LITERALS:
        return False
    raise IncarValidationError(f"{value!r} 不是合法布尔值（用 .TRUE./.FALSE.）")


def _as_number(value: Any, spec: IncarTagSpec) -> float:
    if isinstance(value, bool):
        raise IncarValidationError(f"{spec.name} 需要数值，得到布尔 {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise IncarValidationError(f"{spec.name} 需要数值，得到 {value!r}") from exc
    if spec.min_value is not None and number < spec.min_value:
        raise IncarValidationError(f"{spec.name}={number} 小于允许下限 {spec.min_value}")
    if spec.max_value is not None and number > spec.max_value:
        raise IncarValidationError(f"{spec.name}={number} 超出允许上限 {spec.max_value}")
    if spec.allowed is not None and not any(
        _numbers_equal(number, allowed) for allowed in spec.allowed
    ):
        raise IncarValidationError(f"{spec.name}={number} 不在允许取值 {spec.allowed} 内")
    return number


def _numbers_equal(left: float, right: Any) -> bool:
    try:
        return abs(float(left) - float(right)) < 1e-12
    except (TypeError, ValueError):
        return False


def _as_sequence(value: Any, spec: IncarTagSpec) -> list[Any]:
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        parts = value.replace(",", " ").split()
        if not parts:
            raise IncarValidationError(f"{spec.name} 的取值不能为空")
        return parts
    return [value]


def _closest(name: str) -> str | None:
    """给出最接近的标签名（纯编辑距离，不猜物理）。"""
    import difflib

    matches = difflib.get_close_matches(name.upper(), list(INCAR_TAGS), n=1, cutoff=0.6)
    return matches[0] if matches else None


class IncarRenderResult(BaseModel):
    """INCAR 渲染结果。"""

    model_config = ConfigDict(extra="forbid")

    text: str
    tags: dict[str, str] = Field(default_factory=dict, description="标签 → 渲染出的字面值")
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    ignored: dict[str, str] = Field(default_factory=dict, description="被忽略的标签 → 原因")


def render_incar(
    parameters: dict[str, Any],
    *,
    semantic: dict[str, Any] | None = None,
    title: str | None = None,
    strict: bool = True,
) -> IncarRenderResult:
    """把参数渲染成 INCAR 文本。

    ``parameters`` 里的键即 INCAR 标签；``NON_INCAR_KEYS`` 里的键由调用方先摘出去
    （planner 的 render_doc 已经这么做）。未知标签在 ``strict=True`` 时报错。
    """
    semantic = semantic or {}
    # +U 组只解析一次：正文循环要据此跳过同名标签，语义段据此统一渲染。
    hubbard_group = _hubbard_group(semantic)
    diagnostics: list[Diagnostic] = []
    unknown: list[str] = []
    for name in parameters:
        if name.upper() not in INCAR_TAGS:
            unknown.append(name)
    if unknown and strict:
        # 逐条走 tag_spec 以便给出"是不是想写 XXX"的提示——拼错标签是 VASP 最常见的
        # 静默事故，报错必须给出下一步。
        details = []
        for name in sorted(unknown):
            try:
                tag_spec(name)
                details.append(f"{name}（不是 planner 消费的参数）")
            except IncarValidationError as exc:
                details.append(str(exc))
        raise IncarValidationError("；".join(details))

    ismear = _as_int_soft(parameters.get("ISMEAR"))
    ignored: dict[str, str] = {}
    lines: list[str] = []
    if title:
        lines.append(f"# {title}")
    lines.append("# 由 assayer 渲染；参数来自 recipes/*.yaml + 平台偏好 + 用户意图")
    rendered: dict[str, str] = {}

    # 同义键（``ISMEAR`` 与 ``ismear``）同时存在时**取先插入的那个**（见下面
    # ``next(...)``）。这个行为本身是历史包袱：参数是按"平台 → 配方 → modifier →
    # 用户"逐层覆盖的，而覆盖按大小写敏感的键做，于是平台默认值与修饰符会各留一份。
    # 2026-11-23 实测：Al 的 modifier 写 ``ismear: -5``、平台默认 ``ISMEAR: 0``，
    # 最终 INCAR 拿到 -5（对），但这是**插入序**的巧合而不是规则。
    # 在把参数优先级整体重排之前，至少让它**可见**：值不同就报一条 INFO，审计时
    # 能追到"哪个作业按哪个值算的"。
    duplicates: dict[str, list[tuple[str, Any]]] = {}
    for key in parameters:
        upper = key.upper()
        if upper not in INCAR_TAGS:
            continue
        duplicates.setdefault(upper, []).append((key, parameters[key]))
    conflicts = {
        name: entries
        for name, entries in duplicates.items()
        if len({repr(value) for _, value in entries}) > 1
    }

    ordered = [name for name in INCAR_ORDER if name in {k.upper() for k in parameters}]
    for name in ordered:
        raw_key = next(k for k in parameters if k.upper() == name)
        spec = INCAR_TAGS[name]
        if hubbard_group is not None and name in _U_GROUP_TAGS:
            # +U 一组标签由语义段**统一渲染**（见 ``_semantic_lines``）：显式 INCAR
            # 标签与语义解析如果各写一遍，会出现重复行与"后写覆盖先写"的口径分叉
            # （审查报告 E-4）。
            continue
        if ismear == -5 and name in IGNORED_WHEN_ISMEAR_MP:
            ignored[name] = "ISMEAR=-5（四面体法）下该标签无意义"
            continue
        value = parameters[raw_key]
        if (
            isinstance(value, str)
            and value.lower() == "auto"
            and spec.type is not IncarTagType.AUTO
        ):
            raise IncarValidationError(
                f"{name}=auto 但该标签不支持自动解析；请由引擎或配方给出确定值"
            )
        text_value = format_value(spec, value)
        rendered[name] = text_value
        lines.append(f"{name:<12} = {text_value}")

    if ignored:
        diagnostics.append(
            Diagnostic(
                code="incar_ignored_tags",
                severity=Severity.INFO,
                message=f"已忽略在 ISMEAR=-5 下无意义的标签：{sorted(ignored)}",
                context={"ignored": ignored},
            )
        )
    if conflicts:
        parts = []
        for name, entries in sorted(conflicts.items()):
            used_key, used_value = entries[0]
            dropped = "、".join(f"{key}={value!r}" for key, value in entries[1:])
            parts.append(f"{name} 采用 {used_key}={used_value!r}（插入序第一份），忽略 {dropped}")
        diagnostics.append(
            Diagnostic(
                code="incar_duplicate_tag_spelling",
                severity=Severity.INFO,
                message=(
                    "同一个 INCAR 标签有大小写不同的多份参数（平台默认值 vs 配方/modifier）："
                    + "；".join(parts)
                ),
                context={
                    "conflicts": {k: sorted({key for key, _ in v}) for k, v in conflicts.items()}
                },
            )
        )
    sem = _semantic_lines(semantic, group=hubbard_group)
    if sem:
        lines.append("")
        lines.append("# ── 由 assayer 从配方语义参数渲染 ──")
        lines.extend(sem)

    return IncarRenderResult(
        text="\n".join(lines) + "\n",
        tags=rendered,
        diagnostics=diagnostics,
        ignored=ignored,
    )


def _as_int_soft(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


#: +U 组里由语义段统一渲染的标签（显式给出值时必须原样保留，见 E-4）
_U_GROUP_TAGS: frozenset[str] = frozenset({"LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ"})

#: LDAUTYPE 的 VASP 语义（渲染前校验；必须写清楚，因为 Dudarev/Liechtenstein 的
#: U、J 用法完全不同，类型写错不报错但物理变了）：
#:
#: * 1 = Liechtenstein（U 与 J 都进泛函，J 必须给）；
#: * 2 = Dudarev（只用有效 U−J，**J 实际不起作用**，VASP 常见默认写法）；
#: * 4 = Liechtenstein 变体（含额外修正项）。
_LDAUTYPE_SEMANTICS: dict[int, str] = {
    1: "Liechtenstein（U、J 都生效，需给 LDAUJ）",
    2: "Dudarev（只用有效 U−J，LDAUJ 不影响结果）",
    4: "Liechtenstein 变体（含额外修正项）",
}
DEFAULT_LDAUTYPE = 2


@dataclass(frozen=True)
class _HubbardGroup:
    """一组**口径一致**的 +U 标签（LDAU/LDAUTYPE/LDAUL/LDAUU/LDAUJ）。"""

    enabled: bool
    ldautype: int
    channels: list[int]
    u_values: list[float]
    j_values: list[float]
    elements: list[str] | None = None


def _semantic_lines(semantic: dict[str, Any], *, group: _HubbardGroup | None = None) -> list[str]:
    """把语义参数（+U 表、色散校正、SOC）写成显式 INCAR 行。

    这些行**必须由配方数据驱动**：本函数只做"表 → 行"的翻译，不含任何
    元素/泛函判断（全局判据 1）。

    ``+U`` 的输入接受三种写法（由引擎在规划期把材料属性翻译进来）：

    * 映射 ``{"Fe": 2, "Ce": 3}``（推荐：显式说明每个物种走哪个通道；
      值是 ``LDAUL`` 的 l 量子数，不是 ``LMAXMIX``）；
    * 列表 ``[2, 3]``（按 ``LDAUU`` 的元素顺序）；
    * 显式 INCAR 标签（``LDAU/LDAUTYPE/LDAUL/LDAUU/LDAUJ``）：值原样保留，
      语义参数只补缺失项。

    **只要 lda_u/ldaul/ldauu/ldauj 任一存在，就渲染完整的一组标签**（审查报告
    E-4）：缺 LDAUL 时按 B-1 的 l 量子数表推导（f→3、d→2、其余 -1），缺
    LDAUTYPE 时默认 Dudarev=2，缺 LDAUJ 时补零，绝不出现"只写了 LDAUU、
    渲染出来却没有 +U"的半组。
    """
    lines: list[str] = []
    if group is None:
        group = _hubbard_group(semantic)
    if group is not None:
        lines.extend(_hubbard_lines(group))
    if semantic.get("spin_orbit"):
        lines.append("LSORBIT      = .TRUE.")
    dispersion = semantic.get("dispersion")
    if dispersion:
        lines.append(f"# 色散校正方案：{dispersion}（IVDW 由配方/平台配置给出）")
    return lines


def _hubbard_group(semantic: dict[str, Any]) -> _HubbardGroup | None:
    """把语义参数（含显式 INCAR 标签）归并成一组 +U 标签；没有 +U 语义返回 ``None``。

    来源优先级（E-4：**显式 INCAR 标签优先，语义只做补全**）：

    * 通道：``LDAUL``/``ldaul`` 显式 > 按元素 l 量子数表推导；
    * U 值：``LDAUU`` 显式 > ``hubbard_u``（用户策略）> ``ldauu`` > 0；
    * J 值：``LDAUJ``/``ldauj`` 显式 > 0（Dudarev 下无意义）；
    * 类型：``LDAUTYPE``/``ldautype`` 显式 > 2（Dudarev）。
    """
    if not semantic:
        return None
    ldau_raw = _semantic_get(semantic, "lda_u", "LDAU")
    ldautype_raw = _semantic_get(semantic, "ldautype", "LDAUTYPE")
    hubbard = _semantic_get(semantic, "hubbard_u")
    ldauu = _semantic_get(semantic, "ldauu", "LDAUU")
    ldaul = _semantic_get(semantic, "ldaul", "LDAUL")
    ldauj = _semantic_get(semantic, "ldauj", "LDAUJ")
    requested = (
        _as_bool_lenient(ldau_raw)
        or bool(hubbard)
        or _has_u_values(ldaul)
        or _has_u_values(ldauu)
        or _has_u_values(ldauj)
        or _has_u_values(ldautype_raw)
    )
    if not requested:
        return None

    elements: list[str] | None = None
    u_values: list[float] | None = None
    if isinstance(hubbard, dict) and hubbard:
        elements = [str(key) for key in hubbard]
        u_values = [float(value) for value in hubbard.values()]
    elif isinstance(ldauu, dict) and ldauu:
        elements = [str(key) for key in ldauu]
        u_values = [float(value) for value in ldauu.values()]
    elif isinstance(ldauu, (list, tuple)):
        u_values = [float(value) for value in ldauu]
    if elements is None and isinstance(ldaul, dict) and ldaul:
        elements = [str(key) for key in ldaul]

    channels: list[int]
    if isinstance(ldaul, dict) and ldaul:
        if elements is None:  # pragma: no cover - 上面已按同一映射补出
            elements = [str(key) for key in ldaul]
        channels = [int(ldaul.get(element, ldau_channel_for(element))) for element in elements]
    elif isinstance(ldaul, (list, tuple)):
        channels = [int(value) for value in ldaul]
    elif elements is not None:
        channels = [ldau_channel_for(element) for element in elements]
    else:
        raise IncarValidationError(
            "无法生成 +U 标签组：只给了 U 值列表/LDAUTYPE/LDAUJ，缺少元素顺序。"
            "请用 hubbard_u/ldauu 的元素映射（推荐）或显式给 LDAUL 列表"
        )

    size = len(channels)
    if u_values is None:
        u_values = [0.0] * size
    if len(u_values) != size:
        raise IncarValidationError(
            f"LDAUU 有 {len(u_values)} 项、LDAUL 有 {size} 项：+U 标签必须等长"
            "（按物种顺序逐项对应，错位会把 U 加到别的元素上）"
        )
    return _HubbardGroup(
        enabled=True if ldau_raw is None else _as_bool_lenient(ldau_raw),
        ldautype=_ldautype_of(ldautype_raw),
        channels=channels,
        u_values=u_values,
        j_values=_j_values_for(ldauj, size, elements),
        elements=elements,
    )


def _hubbard_lines(group: _HubbardGroup) -> list[str]:
    lines = [
        _tag_line("LDAU", format_value(tag_spec("LDAU"), group.enabled)),
        _tag_line("LDAUTYPE", format_value(tag_spec("LDAUTYPE"), group.ldautype)),
        _tag_line("LDAUL", " ".join(str(int(channel)) for channel in group.channels)),
        _tag_line("LDAUU", " ".join(_format_float(value) for value in group.u_values)),
        _tag_line("LDAUJ", " ".join(_format_float(value) for value in group.j_values)),
    ]
    if group.elements:
        lines.append("# +U 的元素顺序：" + " ".join(group.elements))
    if group.ldautype == DEFAULT_LDAUTYPE:
        lines.append("# LDAUTYPE=2（Dudarev）：只用有效 U−J，LDAUJ 不影响结果")
    return lines


def _tag_line(name: str, formatted: str) -> str:
    return f"{name:<12} = {formatted}"


def _semantic_get(semantic: dict[str, Any], *names: str) -> Any:
    """按优先级取语义参数：先精确键名（小写语义键优先），再大小写不敏感匹配。"""
    for name in names:
        if name in semantic:
            return semantic[name]
    upper = {str(key).upper(): value for key, value in semantic.items()}
    for name in names:
        if name.upper() in upper:
            return upper[name.upper()]
    return None


def _has_u_values(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in {"", "auto"}
    if isinstance(value, (list, tuple, dict)):
        return bool(value)
    return True


def _as_bool_lenient(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in _TRUE_LITERALS


def _j_values_for(raw: Any, size: int, elements: list[str] | None) -> list[float]:
    """``LDAUJ``/``ldauj`` → 与通道等长的 J 列表（未给补 0）。"""
    if not _has_u_values(raw):
        return [0.0] * size
    if isinstance(raw, dict):
        if elements is None:  # pragma: no cover - 有 U 映射时一定有元素
            raise IncarValidationError("LDAUJ 是元素映射但缺少元素顺序")
        return [float(raw.get(element, 0.0)) for element in elements]
    if isinstance(raw, (list, tuple)):
        values = [float(value) for value in raw]
        if len(values) != size:
            raise IncarValidationError(
                f"LDAUJ 有 {len(values)} 项、LDAUL 有 {size} 项：+U 标签必须等长"
            )
        return values
    raise IncarValidationError(f"LDAUJ 的取值形式无法识别：{raw!r}")


def _ldautype_of(raw: Any) -> int:
    if not _has_u_values(raw):
        return DEFAULT_LDAUTYPE
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise IncarValidationError(f"LDAUTYPE 需要整数，得到 {raw!r}") from exc
    if value not in _LDAUTYPE_SEMANTICS:
        raise IncarValidationError(
            f"LDAUTYPE={value} 非法：合法值 "
            + "；".join(f"{key}={text}" for key, text in _LDAUTYPE_SEMANTICS.items())
        )
    return value


def incar_tag_summary(parameters: dict[str, Any]) -> str:
    """一行摘要（``plan`` 打印用）。"""
    parts = []
    for key in ("ENCUT", "ISMEAR", "SIGMA", "ISPIN", "ISIF", "EDIFFG", "LDAU"):
        for name, value in parameters.items():
            if name.upper() == key:
                parts.append(f"{key}={value}")
    return " ".join(parts)
