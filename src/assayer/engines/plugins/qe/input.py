"""QE 输入文件（``qe.in``）的渲染 —— ``pw.x`` 的 namelist + 卡片格式。

**纯函数**：``(已解析参数, 材料, 赝势条目) → 文本``。**所有语义翻译都在
:mod:`assayer.engines.plugins.qe.adapter` 的 ``resolve_parameters`` 里完成**
（VASP 语义 → QE 变量名、eV → Ry），本模块只做"把已确定的值写成 QE 的语法"。
这条分工是有意的：渲染器一旦开始"猜"，`plan` 打印出来的参数就和实际写进文件的
参数不是一回事了。

格式参照 PWSCF 用户手册的 ``INPUT_PW``；几条实测注意点：

* ``K_POINTS automatic`` 的**位移是 0/1**（以半格为单位），不是 VASP 的 0/0.5；
* ``ATOMIC_POSITIONS`` 卡片后可以带 ``if_pos`` 三个整数（1 = 允许移动）；
* ``&IONS`` 只在 ``relax``/``md`` 类计算里出现，``&CELL`` 只在 ``vc-*`` 里出现——
  多余的 namelist 会被 ``pw.x`` 直接拒绝（"reading namelist" 报错），所以按 calc 有选择地写；
* **``nstep`` / ``forc_conv_thr`` / ``etot_conv_thr`` 属于 ``&CONTROL``，不属于 ``&IONS``**
  （QE 7.6 ``Modules/input_parameters.f90:296`` 的 ``NAMELIST / control /`` 里就是这么列的）。
  写进 ``&IONS`` 会得到 ``bad line in namelist &ions`` 并以 ``Error in routine
  read_namelists`` 退出——2026-12-03 第一次真提交就是这样失败的，所以
  ``tests/test_qe_engine.py::test_rendered_namelists_only_use_variables_qe_knows``
  会按白名单校验每个 namelist 里出现的变量名；
* 字符串值一律单引号，``.true.``/``.false.`` 是 Fortran 逻辑常量（不是 ``true``）。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from assayer.engines.plugins.qe.pseudos import PseudoEntry
from assayer.models.material import MaterialSpec
from assayer.models.plan import Diagnostic
from assayer.models.render_doc import FileSection, SectionKind

#: 1 Ry = 13.605693122994 eV（CODATA 2018）
RY_IN_EV = 13.605693122994

#: QE 认可的 calculation 类型（``pw.x`` 的 ``calculation`` 变量）
CALCULATIONS: tuple[str, ...] = ("scf", "nscf", "bands", "relax", "vc-relax", "md", "vc-md")

#: 需要 ``&IONS`` 的计算类型
ION_CALCULATIONS = frozenset({"relax", "vc-relax", "md", "vc-md"})

#: 需要 ``&CELL`` 的计算类型
CELL_CALCULATIONS = frozenset({"vc-relax", "vc-md"})

#: 默认输入文件名
INPUT_FILENAME = "qe.in"


class QEInputError(ValueError):
    """QE 输入参数不合法（消息里必须给出"哪个变量、为什么"）。"""


class QEInputResult(BaseModel):
    """一次 QE 输入的渲染结果。"""

    model_config = ConfigDict(extra="forbid")

    text: str
    filename: str = INPUT_FILENAME
    diagnostics: list[Diagnostic] = Field(default_factory=list)


def render_qe_input(
    parameters: dict[str, Any],
    material: MaterialSpec,
    *,
    pseudos: list[PseudoEntry],
    title: str | None = None,
) -> QEInputResult:
    """把参数渲染成 ``pw.x`` 输入文本。"""
    calculation = str(parameters.get("calculation") or "scf").strip().lower()
    if calculation not in CALCULATIONS:
        raise QEInputError(f"未知 calculation={calculation!r}；QE 的取值：{list(CALCULATIONS)}")

    blocks: list[str] = [
        _namelist("CONTROL", _control_block(parameters, material, calculation)),
        _namelist("SYSTEM", _system_block(parameters, material, pseudos)),
        _namelist("ELECTRONS", _electrons_block(parameters)),
    ]
    if calculation in ION_CALCULATIONS:
        blocks.append(_namelist("IONS", _ions_block(parameters)))
    if calculation in CELL_CALCULATIONS:
        blocks.append(_namelist("CELL", _cell_block(parameters)))

    cards = [
        _atomic_species_card(material, pseudos),
        _cell_parameters_card(material),
        _atomic_positions_card(material, parameters),
        _k_points_card(parameters),
    ]
    header = (
        "! assayer · QE 输入（pw.x）\n"
        f"! {title or material.reduced_formula}  calculation={calculation}\n"
        "! 由 engines/plugins/qe/input.py 渲染；要改参数请改配方/平台配置\n"
    )
    return QEInputResult(text=header + "\n".join([*blocks, *cards]) + "\n")


# ---------------------------------------------------------------------------
# namelist
# ---------------------------------------------------------------------------


def _control_block(
    parameters: dict[str, Any], material: MaterialSpec, calculation: str
) -> list[tuple[str, Any]]:
    prefix = str(parameters.get("prefix") or _prefix_from(material))
    if not prefix.replace("_", "").replace("-", "").isalnum():
        raise QEInputError(f"prefix={prefix!r} 只能用字母、数字、下划线与连字符")
    values: list[tuple[str, Any]] = [
        ("calculation", calculation),
        ("prefix", prefix),
        # outdir 与 pseudo_dir 都是**相对作业目录**的路径：作业脚本先 cd 进自己的
        # 目录，QE 的 .save 因此落在作业目录里（换机器时不会指到别人家目录）。
        ("outdir", str(parameters.get("outdir") or "./tmp")),
        ("pseudo_dir", str(parameters.get("pseudo_dir") or "./pseudo")),
        # 力与应力是验收证据（最大受力、晶格常数），默认就要印出来
        ("tprnfor", True),
        ("tstress", True),
    ]
    if parameters.get("disk_io") is not None:
        values.append(("disk_io", str(parameters["disk_io"])))
    if parameters.get("verbosity") is not None:
        values.append(("verbosity", str(parameters["verbosity"])))
    # ⚠️ 这三个是 ``&CONTROL`` 的变量（QE 7.6 的 ``NAMELIST / control /``）：
    # ``nstep`` 在 ``&IONS`` 里会让 pw.x 直接 ``bad line in namelist &ions`` 退出。
    if calculation in ION_CALCULATIONS:
        values.append(("nstep", int(parameters.get("nstep") or 100)))
        if parameters.get("forc_conv_thr") is not None:
            # Ry/bohr：resolve 阶段已从 eV/Å 换过来（1 eV/Å = 0.019377 Ry/bohr）
            values.append(("forc_conv_thr", float(parameters["forc_conv_thr"])))
        if parameters.get("etot_conv_thr") is not None:
            values.append(("etot_conv_thr", float(parameters["etot_conv_thr"])))
    return values


def _system_block(
    parameters: dict[str, Any], material: MaterialSpec, pseudos: list[PseudoEntry]
) -> list[tuple[str, Any]]:
    ecutwfc = _require_float(parameters, "ecutwfc")
    ecutrho = _require_float(parameters, "ecutrho")
    values: list[tuple[str, Any]] = [
        # ibrav=0：晶格显式给在 CELL_PARAMETERS 里。用 ibrav≠0 的一组编号是**物理
        # 断言**（"这是 fcc"），一旦结构不是那个 Bravais 型 QE 会报错或悄悄换算。
        ("ibrav", 0),
        ("nat", material.num_sites),
        ("ntyp", len(pseudos)),
        ("ecutwfc", ecutwfc),
        ("ecutrho", ecutrho),
        ("occupations", str(parameters.get("occupations") or "fixed")),
    ]
    if str(parameters.get("occupations") or "fixed").startswith("tetrahedra"):
        pass  # 四面体法没有展宽参数
    else:
        smearing = parameters.get("smearing")
        if smearing:
            values.append(("smearing", str(smearing)))
        if parameters.get("degauss") is not None:
            values.append(("degauss", float(parameters["degauss"])))

    nspin = int(parameters.get("nspin") or 1)
    values.append(("nspin", nspin))
    if nspin == 2:
        moments = parameters.get("starting_magnetization") or []
        if isinstance(moments, (list, tuple)):
            values.extend(
                (f"starting_magnetization({index + 1})", float(value))
                for index, value in enumerate(moments)
            )

    if _truthy(parameters.get("lda_plus_u")):
        values.append(("lda_plus_u", True))
        values.append(
            ("U_projection_type", str(parameters.get("u_projection_type") or "ortho-atomic"))
        )
        values.append(("lda_plus_u_kind", int(parameters.get("lda_plus_u_kind") or 0)))
        hubbard = parameters.get("hubbard_u_ry") or []
        if isinstance(hubbard, (list, tuple)):
            values.extend(
                (f"Hubbard_U({index + 1})", float(value)) for index, value in enumerate(hubbard)
            )

    vdw = parameters.get("vdw_corr")
    if vdw:
        values.append(("vdw_corr", str(vdw)))
        if parameters.get("dftd3_version") is not None:
            values.append(("dftd3_version", int(parameters["dftd3_version"])))
        if parameters.get("london_rcut") is not None:
            values.append(("london_rcut", float(parameters["london_rcut"])))
    if parameters.get("tot_charge") is not None:
        values.append(("tot_charge", float(parameters["tot_charge"])))
    if parameters.get("assume_isolated"):
        values.append(("assume_isolated", str(parameters["assume_isolated"])))
    if parameters.get("nbnd") is not None:
        values.append(("nbnd", int(parameters["nbnd"])))
    return values


def _electrons_block(parameters: dict[str, Any]) -> list[tuple[str, Any]]:
    values: list[tuple[str, Any]] = [
        # QE 的收敛阈值是 **Ry**（VASP 的 EDIFF 是 eV）。换算在 resolve 阶段做，
        # 这里只写最终值；没给就用 QE 自己的默认 1e-6 Ry（写明出来便于事后核对）。
        ("conv_thr", float(parameters.get("conv_thr") or 1e-6)),
        ("mixing_beta", float(parameters.get("mixing_beta") or 0.7)),
    ]
    if parameters.get("electron_maxstep") is not None:
        values.append(("electron_maxstep", int(parameters["electron_maxstep"])))
    if parameters.get("diagonalization") is not None:
        values.append(("diagonalization", str(parameters["diagonalization"])))
    return values


def _ions_block(parameters: dict[str, Any]) -> list[tuple[str, Any]]:
    """``&IONS``：**只有**动力学相关的变量。

    ``nstep``/``forc_conv_thr``/``etot_conv_thr`` 在 ``&CONTROL``（见 ``_control_block``）。
    """
    values: list[tuple[str, Any]] = [
        ("ion_dynamics", str(parameters.get("ion_dynamics") or "bfgs")),
    ]
    if parameters.get("ion_temperature") is not None:
        values.append(("ion_temperature", str(parameters["ion_temperature"])))
    if parameters.get("delta_t") is not None:
        values.append(("delta_t", float(parameters["delta_t"])))
    return values


def _cell_block(parameters: dict[str, Any]) -> list[tuple[str, Any]]:
    return [("cell_dynamics", str(parameters.get("cell_dynamics") or "bfgs"))]


# ---------------------------------------------------------------------------
# 卡片
# ---------------------------------------------------------------------------


def _atomic_species_card(material: MaterialSpec, pseudos: list[PseudoEntry]) -> str:
    del material
    lines = ["ATOMIC_SPECIES"]
    for entry in pseudos:
        lines.append(f"  {entry.element:<3s} {_atomic_mass(entry.element):9.4f}  {entry.name}")
    return "\n".join(lines)


def _cell_parameters_card(material: MaterialSpec) -> str:
    lines = ["CELL_PARAMETERS angstrom"]
    for row in material.structure.lattice.matrix:
        lines.append("  " + " ".join(f"{float(value):.12f}" for value in row))
    return "\n".join(lines)


def _atomic_positions_card(material: MaterialSpec, parameters: dict[str, Any]) -> str:
    lines = ["ATOMIC_POSITIONS crystal"]
    flags = _if_pos(parameters)
    try:
        sites = list(material.structure.sites)
    except AttributeError as exc:  # pragma: no cover - 防御
        raise QEInputError("材料结构里没有 sites，无法渲染 ATOMIC_POSITIONS") from exc
    for index, site in enumerate(sites):
        coords = " ".join(f"{float(value):.12f}" for value in site.frac_coords)
        suffix = ""
        if flags is not None:
            if len(flags) != material.num_sites:  # pragma: no cover - 由调用方校验
                raise QEInputError(
                    f"selective_dynamics 长度 {len(flags)} 与原子数 {material.num_sites} 不一致"
                )
            suffix = "  " + " ".join(str(flag) for flag in flags[index])
        lines.append(f"  {site.specie!s:<3s} {coords}{suffix}")
    return "\n".join(lines)


def _k_points_card(parameters: dict[str, Any]) -> str:
    grid = parameters.get("kpoints_grid")
    if not grid:
        raise QEInputError("缺少 kpoints_grid：k 点密度应由引擎在规划期解析成网格")
    values = [int(v) for v in grid]
    if len(values) != 3:
        raise QEInputError(f"kpoints_grid 必须是三个整数，得到 {values!r}")
    # 位移单位是**半格**：VASP 的 0.5 在这里是 1（QE 只接受整数位移）。
    shift = parameters.get("kpoints_shift") or (0, 0, 0)
    offsets = [1 if float(value) else 0 for value in shift]
    numbers = " ".join(str(v) for v in values) + " " + " ".join(str(v) for v in offsets)
    return "K_POINTS automatic\n  " + numbers


# ---------------------------------------------------------------------------
# 骨架截面
# ---------------------------------------------------------------------------


def sections_from_parameters(parameters: dict[str, Any]) -> dict[SectionKind, dict[str, Any]]:
    """把参数切成**骨架截面**（``build_render_document`` 用）。

    截面只是"参数的分组视图"；真正的语法在 :func:`render_qe_input` 里。分成截面
    的目的是让 ``render_doc``（随计划落盘）能被人读懂，而不是一大坨扁平参数。

    键的顺序就是 QE 输入里的书写顺序——``dict`` 保序，``FileSection`` 也保序。
    """
    control_keys = (
        "prefix",
        "outdir",
        "pseudo_dir",
        "disk_io",
        "verbosity",
        "calculation",
        "nstep",
        "forc_conv_thr",
        "etot_conv_thr",
    )
    system_keys = (
        "ecutwfc",
        "ecutrho",
        "occupations",
        "smearing",
        "degauss",
        "nspin",
        "starting_magnetization",
        "lda_plus_u",
        "hubbard_u_ry",
        "u_projection_type",
        "vdw_corr",
        "dftd3_version",
        "tot_charge",
        "assume_isolated",
        "nbnd",
    )
    electron_keys = ("conv_thr", "mixing_beta", "electron_maxstep", "diagonalization")
    ion_keys = ("ion_dynamics",)
    cell_keys = ("cell_dynamics",)
    grouped: dict[SectionKind, dict[str, Any]] = {
        SectionKind.CONTROL: {key: parameters[key] for key in control_keys if key in parameters},
        SectionKind.SYSTEM: {key: parameters[key] for key in system_keys if key in parameters},
        SectionKind.ELECTRONS: {key: parameters[key] for key in electron_keys if key in parameters},
        SectionKind.IONS: {key: parameters[key] for key in ion_keys if key in parameters},
        SectionKind.K_POINTS: {
            "grid": parameters.get("kpoints_grid"),
            "shift": parameters.get("kpoints_shift"),
        },
    }
    # &CELL 只在 vc-* 里出现：静态/relax 计划里不该凭空多出一段空截面
    if any(key in parameters for key in cell_keys):
        grouped[SectionKind.CELL] = {key: parameters[key] for key in cell_keys if key in parameters}
    return grouped


def make_sections(parameters: dict[str, Any]) -> list[FileSection]:
    """骨架截面的有序列表（顺序 = 输入文件里的书写顺序）。"""
    grouped = sections_from_parameters(parameters)
    return [FileSection(kind, grouped[kind]) for kind in grouped]


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _namelist(name: str, entries: list[tuple[str, Any]]) -> str:
    lines = [f"&{name}"]
    for key, value in entries:
        lines.append(f"  {key} = {_format_value(value)}")
    lines.append("/")
    return "\n".join(lines)


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, str):
        escaped = value.replace("'", "''")
        return f"'{escaped}'"
    if isinstance(value, float):
        # 10 位有效数字：conv_thr=1e-8 这类阈值写成 %.6f 会变成 0.000000
        return f"{value:.10g}"
    return str(value)


def _require_float(parameters: dict[str, Any], name: str) -> float:
    value = parameters.get(name)
    if value is None or (isinstance(value, str) and value.lower() == "auto"):
        raise QEInputError(
            f"{name} 没有解析成数值（仍是 {value!r}）：它应由引擎在规划期解析，"
            "请检查赝势索引里的推荐截断与平台的 preferences.extra.ecutwfc_*"
        )
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise QEInputError(f"{name} 必须是数值，得到 {value!r}") from exc


def _prefix_from(material: MaterialSpec) -> str:
    """``prefix`` 只允许字母/数字/下划线：用最简式化学式，非法字符换成下划线。"""
    cleaned = "".join(char if char.isalnum() else "_" for char in material.reduced_formula)
    return cleaned or "assayer"


def _atomic_mass(element: str) -> float:
    try:
        from pymatgen.core import Element

        return float(Element(element).atomic_mass)
    except Exception:  # pragma: no cover - 元素一定来自结构，pymatgen 必然认识
        return 1.0


def _if_pos(parameters: dict[str, Any]) -> list[list[int]] | None:
    """``selective_dynamics`` → QE 的 ``if_pos``（1 = 允许移动，0 = 固定）。

    VASP 的语义是布尔（T = 可动），且两种写法都出现过：``"T T T"`` 字符串列表与
    由 poscar 段生成的 ``[[True, True, True], ...]``。两种都认；看不清就**报错**，
    不猜"哪几个方向固定"（猜错的后果是表面被整个冻住，而作业看起来正常结束）。
    """
    raw = parameters.get("selective_dynamics")
    if raw is None or raw is False:
        return None
    if raw is True:
        raise QEInputError("selective_dynamics=true 没有说明哪些原子固定：请给每原子的三向布尔列表")
    flags: list[list[int]] = []
    if isinstance(raw, str):
        tokens = raw.replace(",", " ").split()
        for token in tokens:
            flags.append([1 if token.upper().startswith("T") else 0] * 3)
        return flags
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, bool):
                flags.append([1, 1, 1] if item else [0, 0, 0])
            elif isinstance(item, str):
                parts = item.replace(",", " ").split()
                flags.append([1 if part.upper().startswith("T") else 0 for part in parts])
            elif isinstance(item, (list, tuple)):
                flags.append([1 if bool(value) else 0 for value in item])
            else:  # pragma: no cover - 防御
                raise QEInputError(f"selective_dynamics 里有无法识别的值：{item!r}")
        return flags
    raise QEInputError(f"selective_dynamics 类型不支持：{type(raw).__name__}")


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"true", "t", ".true.", "1", "yes", "on"}


__all__ = [
    "CALCULATIONS",
    "CELL_CALCULATIONS",
    "INPUT_FILENAME",
    "ION_CALCULATIONS",
    "RY_IN_EV",
    "QEInputError",
    "QEInputResult",
    "make_sections",
    "render_qe_input",
    "sections_from_parameters",
]
