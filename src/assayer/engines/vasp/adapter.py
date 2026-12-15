"""VASP 引擎适配器（设计文档 §3.4 ``EngineAdapter`` 的 VASP 实现）。

它把四件事接起来：

1. **解析自动值**：``ENCUT: auto`` → ``max(encut_min, factor × max(ENMAX))``、
   ``NCORE: auto`` → 按总核数取合理值、``NBANDS: auto`` → 按元素价电子估算；
2. **物理校验**：调用 ``validators/`` 里的纯函数（P0：ENCUT 与 k 密度）；
3. **渲染**：把 planner 交给它的 ``render_doc`` 变成 INCAR/POSCAR/KPOINTS/POTCAR；
4. **验收**：``convergence_evidence`` 与 ``parse``（P0-10 的 OUTCAR 解析）。

**物理参数一律来自配方/平台配置**：本文件里只有"公式与单位"，没有
"哪个元素该加多少 U"这类知识（全局判据 1）。
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from assayer.engines.base import (
    EngineAdapter,
    RenderOutput,
    ValidationContext,
    kpoints_fingerprint,
    parameter_value,
    sha256_of,
)
from assayer.engines.vasp.incar import (
    NON_INCAR_KEYS,
    IncarValidationError,
    is_known_tag,
    render_incar,
)
from assayer.engines.vasp.kpoints import (
    KpointsValidationError,
    densify_grid,
    render_kpoints,
)
from assayer.engines.vasp.outputs import (
    CACHE_PRODUCTS,
    DEFAULT_FILES,
    EVIDENCE_FILES,
    REQUIRED_FILES,
    STEP_OUTPUT_FILES,
)
from assayer.engines.vasp.parser import (
    convergence_report_from_outputs,
    parse_vasp_outputs,
)
from assayer.engines.vasp.poscar import PoscarValidationError, render_poscar
from assayer.engines.vasp.potcar import (
    PotcarError,
    _element_from_variant,
    _find_potcar_file,
    default_variants,
    enmax_for,
    load_enmax_index_soft,
    potcar_index_hash,
    render_potcar,
    zval_for,
)
from assayer.engines.vasp.restart import ResumeAssessment, assess_resume
from assayer.engines.vasp.validators.cost import validate_cost_guard
from assayer.engines.vasp.validators.encut import validate_encut_sufficiency
from assayer.engines.vasp.validators.functional import (
    validate_functional_pseudopotential_match,
)
from assayer.engines.vasp.validators.kpoints import validate_kpoint_density
from assayer.engines.vasp.validators.ldau import validate_ldau_sanity
from assayer.engines.vasp.validators.magnetic import (
    validate_magnetic_init_consistency,
    validate_soc_executable_match,
)
from assayer.engines.vasp.validators.slab import validate_slab_vacuum
from assayer.models.jobspec import (
    JOB_SPEC_FILENAME,
    ConvergenceRule,
    JobSpec,
)
from assayer.models.magnetism import from_cartesian as _to_spinor_basis
from assayer.models.material import Dimensionality, MaterialSpec, ldau_channel_for
from assayer.models.plan import Diagnostic, PlanStep, Severity
from assayer.models.render_doc import (
    FileDocument,
    FileSection,
    RenderDocument,
    SectionKind,
)
from assayer.models.result import ConvergenceReport, ParsedResult

#: 全部物理校验器（设计文档 §3.4 表；P1-07 起为完整集）
#:
#: 顺序有意固定：先查"根本性错配"（泛函↔赝势、+U、磁初始化），再查数值充裕度
#: （ENCUT、k 密度），最后查几何（真空层）与成本。这样 ``must=True`` 的快速
#: 预检在第一条 error 上就能提前返回，而报错内容总是最根本的那条。
VALIDATORS: tuple[Any, ...] = (
    validate_functional_pseudopotential_match,
    validate_ldau_sanity,
    validate_magnetic_init_consistency,
    validate_soc_executable_match,
    validate_encut_sufficiency,
    validate_kpoint_density,
    validate_slab_vacuum,
    validate_cost_guard,
)

#: VASP 默认每个原子的价电子数（用于 NBANDS 估算；配方可用 ``potcar_nelectrons`` 覆盖）
DEFAULT_VALENCE_ELECTRONS = 8.0

#: NBANDS 估算的默认安全系数（相对"恰好填满占据带"）
NBANDS_FACTOR = 1.5

#: 偶极修正（LDIPOL/IDIPOL）要求的最小真空层（Å）。体相的最大"间隙"通常 < 1 Å，
#: 板层 ≥ 10 Å，所以这个阈值足以把两者分开，同时不会误伤"真空 8 Å 的紧板层"。
DIPOLE_MIN_VACUUM_ANG = 5.0

VASP_VERSION_PATTERN = re.compile(r"vasp\.(\d+\.\d+\.\d+)")


class VaspAdapter(EngineAdapter):
    """VASP 适配器。"""

    name = "vasp"
    supports_fingerprint_keys: ClassVar[set[str]] = {
        "functional",
        "ENCUT",
        "KPOINTS_density",
        "LDAU",
        "POTCAR_hash",
        "ISIF",
        "EDIFFG",
        "ISPIN",
        "IVDW",
    }

    def __init__(
        self,
        *,
        potcar_root: str | None = None,
        enmax_index_path: str | Path | None = None,
        require_local_potcar: bool = False,
        executable: str = "vasp_std",
        kpoint_density_target: float | None = None,
        strict_incar: bool = True,
        hubbard_u_table: dict[str, float] | None = None,
    ) -> None:
        self.potcar_root = potcar_root
        self.enmax_index_path = enmax_index_path
        self.require_local_potcar = require_local_potcar
        self.executable = executable
        self.kpoint_density_target = kpoint_density_target
        self.strict_incar = strict_incar
        #: 元素 → U_eff (eV)。数值来自**平台/课题组配置**
        #: （``platform.preferences.hubbard_u_table``）；引擎只负责把配方里的
        #: ``ldauu: auto`` 查表填成数字，不含"哪个元素该加多少 U"的知识（全局判据 1）。
        self.hubbard_u_table = {str(k): float(v) for k, v in (hubbard_u_table or {}).items()}
        # 索引读不到（文件缺失/损坏）不让适配器构造失败：本机没有赝势库/索引是
        # 常态（规划在本地、计算在集群）。原因记在 ``_index_error``，由
        # ``resolve_parameters`` 写进 ``enmax_fallback``、``plan`` 诊断可见（E-2）。
        self._index, self._index_error = load_enmax_index_soft(enmax_index_path)

    # ------------------------------------------------------------ 引擎元信息

    def required_executables(self) -> list[str]:
        return [self.executable]

    def is_known_tag(self, name: str) -> bool:
        """这个键是不是本引擎的输入标签（INCAR 标签）。

        给 **selector 用**：参数解析需要按大小写归一引擎标签，而"标签名怎么拼"
        是引擎的知识——由引擎提供判定函数，``selector/`` 就不必 import ``engines/``
        （设计文档 §2.1 的依赖方向）。
        """
        return is_known_tag(name)

    def fingerprint_view(self, parameters: dict[str, Any], keys: Sequence[str]) -> dict[str, Any]:
        """VASP 的指纹投影（设计文档 §3.2.1 ``fingerprint_keys``）。

        ``fingerprint_keys`` 里写的是**科学输入名**，与 ``resolved_parameters``
        里的键不是一一对应，必须在这里展开成真实参数：

        * ``KPOINTS_density`` → ``{kpoints_grid, kpoints_scheme}``；
        * ``LDAU`` → ``{ldaul, ldauu, ldauj, ldautype, lda_u}``（含显式 INCAR
          标签的别名归一，E-4 之后两者是同一份事实）；
        * ``POTCAR_hash`` → ``{pseudopotential_hash, potcar_variants}``；
        * 其余（``functional``/``ENCUT``/``ISIF``/``EDIFFG``/``ISPIN``/``IVDW``…）
          按名取（大小写不敏感）。

        缺键一律写 ``None``（不省略）：配方声明了就一定进 cache_key。返回值只含
        ``keys`` 里的键，``cores_total``/``NCORE`` 这类运维参数不得出现。
        """
        view: dict[str, Any] = {}
        for key in keys:
            upper = str(key).upper()
            if upper == "KPOINTS_DENSITY":
                # 采样参数**全部**进投影（grid/scheme/line_density/path/shift/
                # density/patch…）：只取 grid+scheme 会让线密度/位移变化命中旧缓存。
                view[key] = kpoints_fingerprint(parameters)
            elif upper == "LDAU":
                view[key] = {
                    "ldaul": _alias_parameter(parameters, "ldaul", "LDAUL"),
                    "ldauu": _alias_parameter(parameters, "ldauu", "LDAUU"),
                    "ldauj": _alias_parameter(parameters, "ldauj", "LDAUJ"),
                    "ldautype": _alias_parameter(parameters, "ldautype", "LDAUTYPE"),
                    "lda_u": _alias_parameter(parameters, "lda_u", "LDAU"),
                }
            elif upper == "POTCAR_HASH":
                view[key] = {
                    "pseudopotential_hash": parameter_value(parameters, "pseudopotential_hash"),
                    "potcar_variants": parameter_value(parameters, "potcar_variants"),
                }
            else:
                view[key] = parameter_value(parameters, str(key))
        return view

    def engine_binary_version(self) -> str | None:
        """本地不安装 VASP，版本只能从远端探测。

        P0 阶段返回 ``None``：``cache_key`` 里显式记 ``unknown``（绝不留空），
        提交后由 ``doctor``/提交回执把远端 ``vasp_std`` 的版本回填进 provenance。
        """
        return None

    def restart_assets(self) -> list[str]:
        return ["WAVECAR", "CHGCAR"]

    # ------------------------------------------------------------ 参数解析

    def resolve_parameters(
        self,
        parameters: dict[str, Any],
        material: MaterialSpec,
        *,
        step_name: str = "",
    ) -> dict[str, Any]:
        resolved = dict(parameters)
        elements = list(material.elements)

        # ── 赝势变体与 ENMAX ──
        variants = self._variants(elements, resolved)
        resolved["potcar_variants"] = variants
        enmax, enmax_fallback = self._resolve_enmax_table(elements)
        resolved["enmax"] = enmax
        if enmax_fallback is not None:
            # 不给 ENCUT 留下"静默猜 400"的余地：回退原因随参数进 plan 诊断（E-2）
            resolved["enmax_fallback"] = enmax_fallback
        # 规划期的赝势哈希：覆盖"元素顺序 + 变体 + 索引里的 ENMAX/SHA256"。
        # 渲染期若拿到真实 POTCAR，会用内容哈希覆盖它（见 render 里的回填）。
        resolved["pseudopotential_hash"] = potcar_index_hash(elements, variants, self._index)

        # ── ENCUT ──
        resolved["ENCUT"] = self._resolve_encut(resolved, enmax)
        if enmax_fallback is not None:
            # 只有 ENCUT 本身是 auto 时，回退才是"值的来源"；显式 ENCUT 只是
            # 失去了 ENMAX 参照（校验器仍会告警），诊断文案要分清两者。
            enmax_fallback["encut_fallback"] = _is_auto(parameters.get("ENCUT"))

        # ── NCORE / KPAR ──
        # 核数来自 plannar 的资源估算（``resource_request.total_cores``）；plan 阶段就会
        # 传进来，所以这里能把 ``NCORE: auto`` 解析成确定值——渲染时不再出现 auto。
        resolved.update(self._resolve_parallel(resolved))

        # ── ISPIN / MAGMOM ──
        resolved.update(self._resolve_spin(resolved, material))

        # ── NBANDS ──
        resolved["NBANDS"] = self._resolve_nbands(resolved, material, elements)

        # ── LDAUL/LDAUU 通道与 U 值（l 量子数：p=1 / d=2 / f=3；-1=不加 U；
        #    U 值查平台表）──
        resolved.update(self._resolve_hubbard(resolved, material))

        # ── 带电缺陷：NELECT = Σ n·ZVAL − q ──
        charge_values = self._resolve_charge(resolved, material)
        if charge_values.get("NELECT", "keep") is None:
            resolved.pop("NELECT", None)
        else:
            resolved.update(charge_values)

        # ── 偶极修正：语义参数 → LDIPOL/IDIPOL ──
        resolved.update(self._resolve_dipole(resolved, material))

        # ── 色散校正 → IVDW ──
        resolved.update(self._resolve_dispersion(resolved))

        # ── ISMEAR/SIGMA 兜底（金属判据在配方里，这里只保证有值）──
        if "ISMEAR" not in resolved:
            resolved["ISMEAR"] = 0
        if "SIGMA" not in resolved:
            resolved["SIGMA"] = 0.05

        resolved["kpoints_density"] = self._resolve_kpoint_density(resolved)
        resolved.update(self._resolve_kpoint_grid(resolved, material))
        return resolved

    def _resolve_kpoint_grid(
        self, parameters: dict[str, Any], material: MaterialSpec
    ) -> dict[str, Any]:
        """把 k 网格在**规划期**算出来（而不是留给渲染期）。

        理由：``plan`` 必须能打印"实际会用的 k 网格"，而校验器
        （``kpoint_density``）也只有拿到网格才能判断密度够不够。
        计算是纯函数，渲染期与规划期结果一致。
        """
        scheme = str(parameters.get("kpoints_scheme") or "auto_density")
        if scheme != "auto_density":
            return {}
        density = parameters.get("kpoints_density")
        if density is None:
            return {}
        grid = densify_grid(
            material.structure,
            float(density),
            shift=tuple(parameters.get("kpoints_shift") or (0, 0, 0)),
            gamma_centered=bool(parameters.get("kpoints_gamma_centered", True)),
        )
        values = [int(v) for v in grid.grid]
        # 二维/板层：**真空方向只需要 1 个 k 点**（那个方向没有色散）。按晶格长度
        # 算出来的网格会给 c 轴 2 个点，白算一倍 k 点，还会让 ISMEAR=-5 更不稳
        # （Al(111) 板层实测：84 个 k 点里有一半来自 k_z=2）。
        if material.dimensionality is Dimensionality.LAYER_2D:
            values[_vacuum_axis(material)] = 1
        effective = float(grid.effective_density)
        return {
            "kpoints_grid": values,
            "kpoints_effective_density": round(effective, 4),
        }

    def _variants(self, elements: list[str], parameters: dict[str, Any]) -> dict[str, str]:
        explicit = parameters.get("potcar_variants")
        if isinstance(explicit, dict) and explicit:
            return {str(k): str(v) for k, v in explicit.items()}
        return default_variants(elements, self._index)

    def _resolve_encut(self, parameters: dict[str, Any], enmax: dict[str, float]) -> float:
        """ENCUT：显式值 > ``factor × max(ENMAX)``；两者都拿不到时回退 ``encut_min``。

        回退**必须可见**：``enmax`` 为空说明"索引里读不到这个体系的 ENMAX"，
        此时 ``_resolve_enmax_table`` 会留下 ``enmax_fallback``，由
        :meth:`validate_steps` 报成 ``encut_enmax_*`` WARNING（E-2）。为什么不
        升成 ERROR：本机无赝势库/索引是离线规划的常态，缺数据不等于配置错误；
        但"ENCUT 取的是兜底值"这件事必须能在 plan 诊断里查到。
        """
        raw = parameters.get("ENCUT")
        if raw is None or (isinstance(raw, str) and raw.lower() == "auto"):
            factor = float(parameters.get("encut_factor") or 1.3)
            floor = float(parameters.get("encut_min") or 400.0)
            if not enmax:
                return floor
            return max(floor, math.ceil(max(enmax.values()) * factor))
        return float(raw)

    def _resolve_enmax_table(
        self, elements: list[str]
    ) -> tuple[dict[str, float], dict[str, Any] | None]:
        """元素 → ENMAX 表；读不全时返回 ``({}, 回退原因)`` 而不是静默吞错（E-2）。

        **回退条件**（三种必须互相区分，诊断里带 ``reason``）：

        * ``index_unavailable``：索引文件缺失/损坏（构造适配器时已软失败）；
        * ``index_missing_elements``：索引里没有这些元素的记录；
        * ``index_incomplete``：有元素记录但缺 ``enmax`` 字段。

        回退后果：``ENCUT: auto`` 取 ``encut_min``（默认 400 eV）。是否真的回退
        了由调用方看 ``resolved["ENCUT"]``，原因写在 ``resolved["enmax_fallback"]``；
        ``validate_steps`` 据此产出可在 ``plan`` 诊断里看到的 WARNING。离线规划
        **不会**因为"本机没有 POTCAR/索引"而失败——这是常态（设计文档 §3.3.2）。
        """
        if self._index_error is not None:
            return {}, {
                "reason": "index_unavailable",
                "detail": self._index_error,
                "missing": list(elements),
            }
        missing = [element for element in elements if element not in self._index]
        incomplete = [
            element
            for element in elements
            if element in self._index and _index_enmax_value(self._index[element]) is None
        ]
        if missing or incomplete:
            info: dict[str, Any] = {
                "reason": "index_missing_elements" if missing else "index_incomplete",
                "missing": missing,
                "incomplete": incomplete,
            }
            info.update(self._local_potcar_status(missing))
            return {}, info
        try:
            return enmax_for(elements, self._index), None
        except (PotcarError, TypeError, ValueError) as exc:
            # ``enmax: abc`` 之类非数值：归 index_incomplete（降级成诊断），
            # 绝不让 float() 的 ValueError 把整个 plan 打崩（E-2 修复项）。
            return {}, {"reason": "index_incomplete", "detail": str(exc), "missing": []}

    def _local_potcar_status(self, missing: list[str]) -> dict[str, Any]:
        """索引缺元素时，本地 POTCAR 库到底有没有这些元素（区分"该刷新索引"与"真缺"）。"""
        info: dict[str, Any] = {
            "potcar_root_configured": bool(self.potcar_root),
            "potcar_root_readable": False,
            "potcar_files_missing": [],
        }
        if not self.potcar_root:
            return info
        root = Path(self.potcar_root).expanduser()
        if not root.is_dir():
            return info
        info["potcar_root_readable"] = True
        # 按"目录名解析出的元素"判断，而不是拿元素名当变体名去查：库只有
        # ``PAW_PBE/Fe_pv/POTCAR`` 时，``Fe/POTCAR`` 查不到会被误报"本地也没有 Fe"
        # （E-2 修复项）。索引里有 source 的先按 source 精确查。
        present: set[str] = set()
        for element in missing:
            source = str(((self._index or {}).get(element) or {}).get("source") or "").strip("/")
            if source and (root / source).is_file():
                present.add(element)
                continue
            if _find_potcar_file(root, element, element, self._index) is not None:
                present.add(element)
        if len(present) < len(missing):
            for potcar in root.glob("**/POTCAR"):
                parsed_element = _element_from_variant(potcar.parent.name)
                if parsed_element is not None and parsed_element in missing:
                    present.add(parsed_element)
        info["potcar_files_missing"] = [element for element in missing if element not in present]
        return info

    def _resolve_parallel(self, parameters: dict[str, Any]) -> dict[str, Any]:
        """NCORE 取"能整除总核数且不超过 8"的取值，避免 VASP 报 NCORE 非法。

        核数来源优先级：显式 ``cores_total`` > ``KPAR``/``NCORE`` 已给定时不动。
        """
        cores = _int_or_none(parameters.get("cores_total"))
        if cores is None:
            return {}
        if _is_auto(parameters.get("NCORE")):
            ncore = 1
            for candidate in (8, 7, 6, 5, 4, 3, 2):
                if cores % candidate == 0:
                    ncore = candidate
                    break
            return {"NCORE": ncore}
        return {}

    def _resolve_spin(self, parameters: dict[str, Any], material: MaterialSpec) -> dict[str, Any]:
        values: dict[str, Any] = {}
        magnetic = bool(material.magnetic or material.has_magnetic_element)
        if _is_auto(parameters.get("ISPIN")) or parameters.get("ISPIN") is None:
            values["ISPIN"] = 2 if magnetic else 1
        spin_orbit = bool(parameters.get("spin_orbit") or parameters.get("LSORBIT"))
        noncollinear = spin_orbit or bool(parameters.get("LNONCOLLINEAR"))
        if spin_orbit:
            values["LSORBIT"] = True
        if noncollinear:
            # LNONCOLLINEAR 在 LSORBIT=.TRUE. 时其实由 VASP 自动置位，**但显式写出来**
            # 才能让 OUTCAR 回显、校验器与解析器都不必去猜。
            values["LNONCOLLINEAR"] = True
            values["ISPIN"] = 2
            # 非共线 + SOC 只有 vasp_ncl 支持：vasp_std 会直接拒绝（不是静默降级），
            # 但那样提交出去才发现等于白排一次队，所以在**规划期**就把可执行名定下来。
            values["executable"] = "vasp_ncl"
        resolved_ispin = values.get("ISPIN", parameters.get("ISPIN"))
        # MAGMOM 只在**真的自旋极化**时才有意义：ISPIN=1 时 VASP 直接忽略它，
        # 但写一个全 0 的 MAGMOM 会让 magnetic_init_consistency 判成"从对称点出发"
        # 而拦下整个作业（P3-02 的 NiAl 请求真实撞到：非磁化合物显式 ISPIN=1，
        # 引擎却因为"含 Ni 这个磁性元素"仍写了 MAGMOM 全零）。
        moments = _magmoms(material) if magnetic else []
        if moments and _as_int(resolved_ispin) == 2:
            if noncollinear:
                values.update(self._noncollinear_moments(moments, parameters))
            else:
                values["MAGMOM"] = moments
        return values

    def _noncollinear_moments(
        self, moments: list[float], parameters: dict[str, Any]
    ) -> dict[str, Any]:
        """非共线：``MAGMOM`` 必须是 **3N** 个数，且给在**自旋子基底**里。

        两条都是实测出来的（测试机，2026-11-24）：

        * 只给 N 个数时 VASP 直接报
          ``ERROR: You have set 2 value(s) for MAGMOM; however for noncollinear
          calculations (LNONCOLLINEAR=T), MAGMOM has to be a list of 3*NIONS values``
          并退出——**干净的拒绝**，但发现它的时机是作业已经排上队之后；
        * 给了 3N 个数时，``MAGMOM`` 被解释为 ``{σ₁,σ₂,σ₃}`` 基底下的分量，
          而 ``σ₃`` 指向 ``SAXIS``。所以"让磁矩沿笛卡尔方向 d"必须写成
          ``R_y(-β)R_z(-α)·d``，**不能直接把 d 抄进 MAGMOM**（``SAXIS=0 0 1`` 时
          两者恰好相同，这是最容易蒙对也最容易蒙错的巧合）。

        处理方式：``SAXIS`` 取磁化方向本身（VASP Wiki：「两种方法原理上等价，但换 SAXIS
        在实现上更精确」），``MAGMOM`` 沿局部 z（即 ``0 0 m``）；用户显式给了 ``SAXIS``
        时按用户给的算，并把方向换算到那个基底。
        """
        axis = _as_vector(parameters.get("magnetization_axis")) or (0.0, 0.0, 1.0)
        norm = math.sqrt(sum(component * component for component in axis))
        if norm <= 0.0:
            raise IncarValidationError("magnetization_axis 不能是零矢量")
        unit: tuple[float, float, float] = (
            axis[0] / norm,
            axis[1] / norm,
            axis[2] / norm,
        )
        raw_saxis = parameters.get("SAXIS")
        # 杂化泛函（LHFCALC）**不支持 SAXIS ≠ 0 0 1**（VASP Wiki「SAXIS」页的 Warning：
        # 这类方法内部把 ISYM 设成 3，而 ISYM=3 只支持默认 SAXIS）。这时换成
        # "改 MAGMOM"那条路：自旋子基底与笛卡尔基底重合，方向直接写进 MAGMOM。
        hybrid = bool(parameters.get("LHFCALC"))
        if hybrid:
            saxis: tuple[float, float, float] = (0.0, 0.0, 1.0)
        else:
            saxis = _as_vector(raw_saxis) or unit
        if saxis == (0.0, 0.0, 0.0):
            raise IncarValidationError("SAXIS 不能是零矢量")
        values: list[float] = []
        for moment in moments:
            vector = (moment * unit[0], moment * unit[1], moment * unit[2])
            spinor = _to_spinor_basis(vector, saxis)
            values.extend(round(component, 6) for component in spinor)
        resolved: dict[str, Any] = {"MAGMOM": values}
        if not hybrid:
            # 写成字符串而不是列表：``SAXIS`` 是 LIST_FLOAT，列表会在参数解析层的
            # "auto 判定"里被求哈希（P1 记录过 TypeError）；渲染器按空白拆字符串。
            resolved["SAXIS"] = " ".join(f"{component:.6f}" for component in saxis)
        return resolved

    def _resolve_charge(self, parameters: dict[str, Any], material: MaterialSpec) -> dict[str, Any]:
        """``NELECT: auto`` → ``Σ n_i·ZVAL_i − charge_state``（带电缺陷）。

        为什么必须显式给 NELECT：VASP 只从 POTCAR 算出**中性**体系的电子数；带电缺陷
        要靠增删电子实现，不给 NELECT 就永远算的是中性体系（而"缺陷形成能"看上去
        照样有数——这是最典型的静默错误）。ZVAL 取自赝势索引（不是主族价电子数），
        缺了就报错而不是猜。

        未声明 ``charge_state`` 的材料（完整晶体）不该带 NELECT：配方里写 ``auto``
        只表示"需要时由引擎解析"，这里把键**摘掉**，避免一个多此一举的 INCAR 行。
        """
        raw = parameters.get("NELECT")
        if raw is not None and not _is_auto(raw):
            return {}
        charge = material.charge_state
        if charge is None:
            if raw is None:
                return {}
            return {"NELECT": None}  # 调用方据此删除该键
        try:
            zval = zval_for(list(material.elements), self._index)
        except PotcarError as exc:
            raise IncarValidationError(
                f"带电缺陷（charge_state={charge}）无法解析 NELECT：{exc}"
            ) from exc
        per_element = dict.fromkeys(zval, 0)
        for site in material.structure:
            symbol = str(site.specie)
            per_element[symbol] = per_element.get(symbol, 0) + 1
        neutral = sum(count * zval[element] for element, count in per_element.items())
        nelect = float(neutral) - float(charge)
        if nelect <= 0:
            raise IncarValidationError(
                f"解析出的 NELECT={nelect} 非正（Σ n·ZVAL={neutral}，电荷态 {charge}）："
                "电荷态与体系规模不匹配"
            )
        return {"NELECT": nelect}

    def _resolve_dipole(self, parameters: dict[str, Any], material: MaterialSpec) -> dict[str, Any]:
        """配方语义参数 ``dipole_correction`` → ``LDIPOL`` + ``IDIPOL``。

        为什么必须在引擎里翻译：``dipole_correction: true`` 是配方写的**语义**，
        而 VASP 要的是两个标签；以前只有校验器读这个键，渲染器根本不写 ⇒
        配方写了偶极修正，实际作业里**没有**（2026-11-22 发现）。
        ``IDIPOL`` 取真空方向（c 轴最长/间隙最大 ⇒ 3），这是板层模型的通用约定。
        """
        wanted = parameters.get("dipole_correction")
        if not _truthy(wanted):
            return {}
        gap = _max_vacuum_gap(material)
        if gap < DIPOLE_MIN_VACUUM_ANG:
            # 体相（没有真空）里的 LDIPOL/IDIPOL 没有物理意义：带电体相的屏蔽靠
            # VASP 的自动中和背景电荷（由 NELECT ≠ ΣZVAL 触发），不是偶极修正。
            raise IncarValidationError(
                f"dipole_correction 只对板层/分子（真空 ≥ {DIPOLE_MIN_VACUUM_ANG:.0f} Å）有意义，"
                f"当前结构的最大真空只有 {gap:.1f} Å。体相带电缺陷请去掉 dipole_correction："
                "VASP 会自动加中和背景电荷，不需要 IDIPOL"
            )
        if not _is_auto(parameters.get("IDIPOL")) and parameters.get("IDIPOL") is not None:
            return {"LDIPOL": True, "IDIPOL": int(parameters["IDIPOL"])}
        return {"LDIPOL": True, "IDIPOL": _vacuum_axis(material) + 1}

    def _resolve_nbands(
        self,
        parameters: dict[str, Any],
        material: MaterialSpec,
        elements: list[str],
    ) -> int:
        raw = parameters.get("NBANDS")
        if raw is not None and not _is_auto(raw):
            return int(raw)
        # 优先用**赝势的** ZVAL 求和：默认的"每原子 8 个价电子"对 Al（3）、Si（4）
        # 会把 NBANDS 高估 2–3 倍，整条 SCF 就白算 2–3 倍时间（Al 板层实测 96 带 vs 36 带）。
        electrons: float | None = None
        try:
            zval = zval_for(elements, self._index)
            counts: dict[str, int] = {}
            for site in material.structure:
                symbol = str(site.specie)
                counts[symbol] = counts.get(symbol, 0) + 1
            electrons = float(sum(counts.get(el, 0) * zval.get(el, 0.0) for el in elements))
        except PotcarError:
            electrons = None
        if electrons is None or electrons <= 0:
            electrons_per_atom = float(
                parameters.get("valence_electrons_per_atom") or DEFAULT_VALENCE_ELECTRONS
            )
            electrons = electrons_per_atom * material.num_sites
        spin_factor = 2.0 if int(parameters.get("ISPIN") or 1) == 2 else 1.0
        occupied = electrons / 2.0 * spin_factor
        # 每步可以覆盖安全系数：LOPTICS/光学需要 2–3× 占据带（默认 1.5× 只是 SCF 的下限），
        # 见 recipes/builtin/optics_dielectric.yaml。配方里的 ``nbands_factor`` 走这里。
        factor = float(parameters.get("nbands_factor") or NBANDS_FACTOR)
        if factor < 1.0:
            raise IncarValidationError(f"nbands_factor 必须 ≥ 1.0，收到 {factor}")
        # NBANDS 必须是核数的整数倍附近；向上取到偶数，兼容 ISPIN=1/2 两种情形
        estimate = math.ceil(occupied * factor)
        return max(8, estimate + (estimate % 2))

    def _resolve_dispersion(self, parameters: dict[str, Any]) -> dict[str, Any]:
        """色散校正方案 → IVDW 编号（**映射表**，不是物理判断）。"""
        mapping = {
            "none": 0,
            "D2": 1,
            "D3": 11,
            "D3BJ": 12,
            "D4": 13,
            "vdW-DF": 0,
            "vdW-DF2": 0,
            "optB86b-vdW": 0,
            "IVDW": None,
        }
        raw = parameters.get("dispersion")
        if raw in (None, "", "none"):
            return {}
        key = str(raw)
        if key not in mapping:
            raise IncarValidationError(f"未知色散校正方案 {key!r}；已知：{sorted(mapping)}")
        values: dict[str, Any] = {}
        if "IVDW" in parameters and not _is_auto(parameters.get("IVDW")):
            values["IVDW"] = int(parameters["IVDW"])
        elif mapping[key] is not None:
            values["IVDW"] = mapping[key]
        if key.startswith("vdW-DF") or key.startswith("optB86b"):
            values["LVDW"] = False
        values["dispersion"] = key
        return values

    def _resolve_hubbard(
        self, parameters: dict[str, Any], material: MaterialSpec
    ) -> dict[str, Any]:
        """把 +U 语义（含**显式 INCAR 标签**）解析成一组确定的标签值（E-4）。

        触发条件：``lda_u``/``hubbard_u`` 存在，**或**显式给了
        ``LDAU/LDAUL/LDAUU/LDAUJ/LDAUTYPE`` 任一（旧实现只认前两者，显式写标准
        INCAR 标签的配方因此静默失效）。两项都是**逐物种**的（顺序必须与
        POTCAR/POSCAR 的物种顺序一致，见 ``validators/ldau.py``）：

        * **通道号**：显式 ``LDAUL``/``ldaul`` 优先；未给时只做"材料属性 → VASP
          约定"的翻译（f 价电子→3、d 区→2、其余 -1，B-1 口径）；
        * **U 值**：显式 ``LDAUU`` 优先，其次用户策略 ``hubbard_u``，再次引擎语义
          ``ldauu``，最后平台/课题组 ``hubbard_u_table``，都没有取 0；
        * **LDAUTYPE**：显式值原样保留（1=Liechtenstein/2=Dudarev/4=变体），未给
          默认 2（Dudarev：只用 U−J，J 不影响结果）；
        * **LDAUJ**：显式值原样保留，未给补 0（Dudarev 下无物理意义）。

        返回值同时带小写语义键（校验器/解释报告）与大写标签键（渲染骨架），
        两边由同一份解析结果生成——校验口径与渲染口径不会再分叉。
        """
        if not _hubbard_requested(parameters):
            return {}
        ordered = _ordered_elements_from_material(material)
        channels = self._resolve_ldaul(parameters, ordered)
        u_values = self._resolve_u_values(parameters, ordered)
        j_values = self._resolve_ldauj(parameters, ordered)
        ldautype = self._resolve_ldautype(parameters)
        values: dict[str, Any] = {
            "ldaul": channels,
            "ldauu": u_values,
            "ldauj": [j_values[element] for element in ordered],
            "ldautype": ldautype,
            # 与 ``hubbard_u`` 同义（元素 → U）：渲染器的语义段统一读这个键
            "hubbard_u": dict(u_values),
        }
        # 渲染器读 LDAUL/LDAUU/LDAUJ（大写标签）；小写键供校验器与解释报告使用
        values["LDAUL"] = [channels[element] for element in ordered]
        values["LDAUU"] = [u_values[element] for element in ordered]
        values["LDAUJ"] = [j_values[element] for element in ordered]
        values["LDAUTYPE"] = ldautype
        explicit_ldau = _explicit_parameters_get(parameters, "LDAU")
        values["LDAU"] = True if explicit_ldau is None else _truthy(explicit_ldau)
        if "lda_u" not in parameters:
            values["lda_u"] = bool(values["LDAU"])
        return values

    def _resolve_ldaul(self, parameters: dict[str, Any], ordered: list[str]) -> dict[str, int]:
        """``LDAUL`` 逐物种的通道号（VASP 约定：``LDAUL`` 是 l 量子数，-1/1/2/3）。

        显式 ``LDAUL``（INCAR 标签）优先于语义 ``ldaul``（元素映射/列表）；
        都没给时按 :func:`assayer.models.material.ldau_channel_for` 的 B-1 表推导
        （f 价电子→3、d 区→2、其余 -1），与 ``validators/ldau.py`` 同一口径。

        **显式列表长度 ≠ 物种数时直接报错**（E-4 修复项）：短一项目前会静默
        改用推导值，等于把用户写的通道换掉了（数值静默改变）。B-1 的推导只在
        完全没给 LDAUL 时发生。
        """
        explicit = parameters.get("LDAUL")
        if explicit is None:
            explicit = parameters.get("ldaul")
        if isinstance(explicit, dict):
            try:
                return {
                    element: int(explicit.get(element, ldau_channel_for(element)))
                    for element in ordered
                }
            except (TypeError, ValueError) as exc:
                raise IncarValidationError(
                    f"LDAUL 的取值必须是整数 l 量子数（-1/1/2/3），得到 {explicit!r}"
                ) from exc
        if isinstance(explicit, (list, tuple)):
            if len(explicit) != len(ordered):
                raise IncarValidationError(
                    f"LDAUL 有 {len(explicit)} 项，而物种有 {len(ordered)} 个（{' '.join(ordered)}）："
                    "显式 +U 标签必须与物种一一对应，错位会把通道加到错误元素上；"
                    "不会回退到推导值"
                )
            try:
                return {
                    element: int(value) for element, value in zip(ordered, explicit, strict=True)
                }
            except (TypeError, ValueError) as exc:
                raise IncarValidationError(
                    f"LDAUL 的取值必须是整数 l 量子数（-1/1/2/3），得到 {explicit!r}"
                ) from exc
        if explicit is not None and not _is_auto(explicit):
            raise IncarValidationError(f"LDAUL 的取值形式无法识别：{explicit!r}")
        return {element: ldau_channel_for(element) for element in ordered}

    def _resolve_u_values(self, parameters: dict[str, Any], ordered: list[str]) -> dict[str, float]:
        """逐物种的 U_eff：显式 ``LDAUU`` > 用户策略 > 语义 ``ldauu`` > 平台 U 表 > 0。"""
        declared = self._declared_u_values(parameters, ordered)
        values: dict[str, float] = {}
        for element in ordered:
            if element in declared:
                values[element] = declared[element]
            elif element in self.hubbard_u_table:
                values[element] = self.hubbard_u_table[element]
            else:
                values[element] = 0.0
        return values

    def _declared_u_values(
        self, parameters: dict[str, Any], ordered: list[str]
    ) -> dict[str, float]:
        """显式/语义给出的 U 值（元素 → U），未给的元素不出现。

        优先级：显式 INCAR ``LDAUU`` > 用户策略 ``hubbard_u`` > 引擎语义 ``ldauu``。
        列表形式按**物种顺序**逐项对应；**显式给出的列表长度不符直接报错**，
        绝不回退到平台 U 表/推导值（E-4 修复项：那会把用户写的 9.9 静默换成 6.2）。
        """
        for source in ("LDAUU", "hubbard_u", "ldauu"):
            raw = parameters.get(source)
            mapped = _mapping_from_raw(raw, ordered, tag=source)
            if mapped is not None:
                return mapped
        return {}

    def _resolve_ldauj(self, parameters: dict[str, Any], ordered: list[str]) -> dict[str, float]:
        """``LDAUJ``/``ldauj``：显式值原样保留，未给补 0（Dudarev 下 J 无意义）。"""
        raw = parameters.get("LDAUJ")
        if raw is None:
            raw = parameters.get("ldauj")
        mapped = _mapping_from_raw(raw, ordered, tag="LDAUJ")
        return {element: (mapped or {}).get(element, 0.0) for element in ordered}

    def _resolve_ldautype(self, parameters: dict[str, Any]) -> int:
        """``LDAUTYPE``：显式值原样保留；未给默认 2（Dudarev）。

        VASP 语义：1=Liechtenstein（U、J 都生效）、2=Dudarev（只用有效 U−J，
        J 不影响结果）、4=Liechtenstein 变体（含额外修正项）。非法值直接报错，
        不让 VASP 静默按默认处理。
        """
        raw = _explicit_parameters_get(parameters, "LDAUTYPE")
        if raw is None:
            raw = _explicit_parameters_get(parameters, "ldautype")
        if raw is None or _is_auto(raw):
            return 2
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise IncarValidationError(f"LDAUTYPE 需要整数，得到 {raw!r}") from exc
        if value not in (1, 2, 4):
            raise IncarValidationError(
                f"LDAUTYPE={value} 非法：1=Liechtenstein（U、J 都生效）、"
                "2=Dudarev（只用有效 U−J，默认）、4=Liechtenstein 变体"
            )
        return value

    def _resolve_kpoint_density(self, parameters: dict[str, Any]) -> float:
        raw = parameters.get("kpoints_density")
        if raw is not None and not _is_auto(raw):
            return float(raw)
        return float(self.kpoint_density_target or 40.0)

    # ------------------------------------------------------------ 渲染骨架（P5-01）

    def build_render_document(
        self,
        *,
        recipe_id: str,
        recipe_version: str,
        step_name: str,
        parameters: dict[str, Any],
        material: MaterialSpec,
    ) -> RenderDocument:
        """搭出 VASP 四件套的骨架（INCAR/KPOINTS/POSCAR/POTCAR）。

        这段逻辑 P5-01 之前住在 ``planner/render.py``：planner 用一张
        ``ENGINE_OUTPUT_FILES`` 表决定"哪个引擎出哪几个文件"，表里只有 vasp，
        所以**加一个引擎必须改 planner**（设计文档 §13 的反例）。现在骨架由引擎
        产出，planner 只把它塞进 ``PlanStep.extra["render_doc"]``。

        ``parameters`` 是**引擎解析之后**的扁平参数（``ENCUT: auto`` 已变成数值、
        k 网格已算出），因此校验器（``kpoint_density`` 等）与渲染器看到的是同一份。
        """
        incar_parameters = _incar_payload_parameters(parameters)
        kpoints_section = {
            key[len("kpoints_") :]: value
            for key, value in parameters.items()
            if key.startswith("kpoints_")
        }
        # KPOINTS 截面把 ``kpoints_*`` 前缀的参数**原样**交给引擎，不在这里枚举键名。
        # 枚举过一次，新增 ``scheme: patch``（P3-07 的有效质量要三维 patch）时
        # ``center_point``/``radius``/``spacing`` 全被悄悄丢掉——渲染出的是 Γ 点上的
        # 一个球，跑完还对得上"有没有算出东西"，但物理完全错了。
        kpoints_section.setdefault("scheme", "auto_density")
        kpoints_section.setdefault("shift", [0, 0, 0])
        kpoints_section.setdefault("gamma_centered", True)
        files = [
            FileDocument(
                "INCAR",
                [
                    FileSection(
                        SectionKind.INCAR,
                        {
                            "parameters": incar_parameters,
                            "semantic": _semantic_parameters(parameters),
                            "functional": parameters.get("functional"),
                        },
                    )
                ],
            ),
            FileDocument(
                "KPOINTS",
                [FileSection(SectionKind.KPOINTS, kpoints_section)],
            ),
            FileDocument(
                "POSCAR",
                [
                    FileSection(
                        SectionKind.POSCAR,
                        {
                            "title": f"{material.reduced_formula} {recipe_id}:{step_name}",
                            "vacuum_thickness": parameters.get("vacuum_thickness"),
                            "selective_dynamics": parameters.get("selective_dynamics"),
                        },
                    )
                ],
            ),
            FileDocument(
                "POTCAR",
                [
                    FileSection(
                        SectionKind.POTCAR,
                        {
                            "family": parameters.get("potcar_family"),
                            "variants": parameters.get("potcar_variants"),
                            "functional": parameters.get("functional"),
                            "gw": parameters.get("potcar_gw", False),
                        },
                    )
                ],
            ),
        ]
        return RenderDocument(
            engine=self.name,
            step_name=step_name,
            parameters=parameters,
            material=material,
            files=files,
        )

    def job_spec(self, step: PlanStep) -> JobSpec:
        """本作业的运行规范（平台层照它生成提交脚本，P5-01）。

        收敛判据的两条规则对应 VASP 的两类作业：
        弛豫只认离子步标记；静态计算（``NSW=0``）没有离子步，改用电子步的
        ``aborting loop because EDIFF is reached``——但**必须同时**回显 ``NSW=0``，
        否则弛豫作业的中间离子步也会打这条行，拿它当收敛会放过"力没收敛"的作业。
        """
        parameters = dict(step.resolved_parameters or {})
        return JobSpec(
            engine=self.name,
            executable=str(parameters.get("executable") or "vasp"),
            arguments=[],
            stdout="vasp.out",
            convergence=[
                ConvergenceRule(
                    patterns=["reached required accuracy@OUTCAR"],
                    note="离子步收敛（弛豫类作业的唯一终态标记）",
                ),
                ConvergenceRule(
                    patterns=[
                        "NSW[[:space:]]*=[[:space:]]*0@INCAR",
                        "aborting loop because EDIFF is reached@OUTCAR",
                    ],
                    note="静态计算（NSW=0）没有 reached required accuracy，电子步收敛行即终态",
                ),
            ],
            version_probe=r"vasp\.[0-9]+\.[0-9]+@OUTCAR",
            summary_file="OUTCAR",
            summary_patterns=[
                "reached required accuracy",
                "aborting loop because EDIFF is reached",
                "General timing",
                "Total CPU time used",
                "Elapsed time",
            ],
            summary_tail_patterns=["FORCES: max atom"],
            prepare=["potcar"],
            scratch_files=["OUTCAR", "CONTCAR", "CHGCAR", "WAVECAR"],
        )

    # ------------------------------------------------------------ 产物契约（P5-01）

    def evidence_files(self) -> list[str]:
        return list(EVIDENCE_FILES)

    def fetch_files(self) -> list[str]:
        return list(DEFAULT_FILES)

    def fetch_step_files(self, step_name: str) -> list[str]:
        return list(STEP_OUTPUT_FILES.get(step_name, []))

    def required_outputs(self) -> tuple[str, ...]:
        return REQUIRED_FILES

    def cache_products(self, step_name: str) -> tuple[str, ...]:
        del step_name
        return CACHE_PRODUCTS

    # ------------------------------------------------------------ 校验

    def validate_steps(
        self,
        steps: list[tuple[PlanStep, dict[str, Any]]],
        *,
        material: MaterialSpec,
        must: bool = True,
    ) -> list[Diagnostic]:
        diagnostics: list[Diagnostic] = []
        for step, parameters in steps:
            resource_estimate = (step.extra or {}).get("resource_estimate") or {}
            fallback = _enmax_fallback_diagnostic(step.id, parameters)
            if fallback is not None:
                diagnostics.append(fallback)
            context = ValidationContext(
                material=material,
                step=step,
                parameters=parameters,
                render_doc=step.extra.get("render_doc") if step.extra else None,
                enmax=dict(parameters.get("enmax") or {}),
                pseudopotentials=dict(parameters.get("potcar_variants") or {}),
                kpoint_density_target=parameters.get("kpoints_density"),
                platform_limits=dict(resource_estimate.get("platform_limits") or {}),
            )
            for check in VALIDATORS:
                for diagnostic in check(context):
                    diagnostics.append(
                        diagnostic.model_copy(
                            update={
                                "context": {
                                    **diagnostic.context,
                                    "step": step.id,
                                    "check": diagnostic.code,
                                }
                            }
                        )
                    )
            if must and any(d.severity is Severity.ERROR for d in diagnostics):
                # must 模式只做快速预检：一旦有 MUST 级问题就可以提前返回
                return diagnostics
        return diagnostics

    # ------------------------------------------------------------ 渲染

    def render(self, step: PlanStep, context: ValidationContext) -> RenderOutput:
        render_doc = (step.extra or {}).get("render_doc")
        if not render_doc:
            raise ValueError(f"作业 {step.id} 缺少 render_doc（plan 阶段没有产出渲染骨架）")
        if render_doc.get("engine") != self.name:
            raise ValueError(
                f"render_doc 的引擎是 {render_doc.get('engine')!r}，不是 {self.name!r}"
            )

        output = RenderOutput()
        parameters = dict(render_doc.get("parameters") or {})
        incar_parameters = {
            key: value
            for key, value in parameters.items()
            if key.upper() not in {k.upper() for k in NON_INCAR_KEYS}
            and not key.startswith(("kpoints_", "poscar_", "potcar_"))
        }
        # 语义段读**解析后的** +U 键；显式 INCAR 标签也一并传入，保证
        # render_incar 能把"显式值优先、语义只补全"合成同一组标签（E-4）。
        semantic = {
            key: parameters[key]
            for key in (
                "hubbard_u",
                "functional",
                "spin_orbit",
                "dispersion",
                "lda_u",
                "ldaul",
                "ldauu",
                "ldauj",
                "ldautype",
                "LDAU",
                "LDAUL",
                "LDAUU",
                "LDAUJ",
                "LDAUTYPE",
            )
            if key in parameters
        }
        # 没显式给 SYSTEM 时用作业 id 填上：VASP 会把它原样写进 EIGENVAL/DOSCAR
        # 的首部（否则是 "unknown system"），出图与归档时的可追溯性全靠它。
        # 注意它**不在** fingerprint_keys 里，所以不会改变 cache_key。
        if not any(key.upper() == "SYSTEM" for key in incar_parameters):
            incar_parameters["SYSTEM"] = step.id
        try:
            incar = render_incar(
                incar_parameters,
                semantic=semantic,
                title=f"{step.id} ({step.recipe_id} v{step.recipe_version})",
                strict=self.strict_incar,
            )
        except IncarValidationError as exc:
            raise IncarValidationError(f"{step.id}：{exc}") from exc
        output.add("INCAR", incar.text)
        output.diagnostics.extend(incar.diagnostics)

        kpoints_section = _section(render_doc, "kpoints") or {}
        kpoints_section.setdefault("density", parameters.get("kpoints_density"))
        kpoints_section.setdefault("line_density", parameters.get("kpoints_density_line"))
        # 规划期已算出的网格（``kpoint_density`` 校验器看的就是它）
        if parameters.get("kpoints_grid") and not kpoints_section.get("grid"):
            kpoints_section["grid"] = list(parameters["kpoints_grid"])
        try:
            kpoints = render_kpoints(kpoints_section, context.material, title=f"{step.id} KPOINTS")
        except KpointsValidationError as exc:
            raise KpointsValidationError(f"{step.id}：{exc}") from exc
        output.add("KPOINTS", kpoints.text)
        output.diagnostics.extend(kpoints.diagnostics)
        # 把渲染确认后的网格回填进参数（cache_key 与 provenance 都用它）
        if kpoints.grid is not None:
            step.resolved_parameters["kpoints_grid"] = list(kpoints.grid)
            if kpoints.effective_density is not None:
                step.resolved_parameters["kpoints_effective_density"] = round(
                    kpoints.effective_density, 4
                )

        poscar_section = _section(render_doc, "poscar") or {}
        try:
            poscar = render_poscar(context.material, poscar_section, title=f"{step.id} POSCAR")
        except PoscarValidationError as exc:
            raise PoscarValidationError(f"{step.id}：{exc}") from exc
        output.add("POSCAR", poscar.text)
        output.diagnostics.extend(poscar.diagnostics)

        output.diagnostics.extend(self._render_potcar(step, parameters, output))
        # 运行规范随输入一起上传：平台层不再认识 vasp.out / OUTCAR（P5-01）
        output.add(JOB_SPEC_FILENAME, self.job_spec(step).document())
        return output

    # ------------------------------------------------------------ 断点续算（P2-02）

    def check_resume(
        self,
        step: PlanStep,
        *,
        previous_incar: str,
        previous_kpoints: str,
        current_kpoints: str,
        artifacts: Mapping[str, int] | None = None,
    ) -> ResumeAssessment:
        """判定"上次运行的断点能不能给本次计算续算"（纯函数，不连远端）。

        ``current_kpoints`` 是**本次计划重新渲染出的 KPOINTS 文本**——拿它和远端
        上次那份比，比"计划参数"更硬：line 模式这类非网格 k 点也能比。
        """
        parameters = step.resolved_parameters or {}
        return assess_resume(
            current_nbands=_as_int(parameters.get("NBANDS")),
            current_encut_ev=_as_float(parameters.get("ENCUT")),
            current_kpoints=current_kpoints,
            previous_incar=previous_incar,
            previous_kpoints=previous_kpoints,
            artifacts=dict(artifacts or {}),
        )

    def render_resume(
        self,
        step: PlanStep,
        *,
        has_wavecar: bool,
        has_chgcar: bool,
        contcar_text: str | None = None,
    ) -> RenderOutput:
        """渲染"续算"输入：同一份输入 + ``ISTART``/``ICHARG`` 读断点，POSCAR 换 CONTCAR。

        与 :meth:`render` 共用同一条渲染路径（只在参数与 POSCAR 上覆盖），避免
        "正常提交和续算各渲染一套"之后两侧分叉。``ISTART``/``ICHARG`` 只在对应
        断点文件确实存在时加：没有 WAVECAR 却写 ISTART=1，VASP 会直接报错退出。
        """
        render_doc = dict((step.extra or {}).get("render_doc") or {})
        if not render_doc:
            raise ValueError(f"作业 {step.id} 缺少 render_doc（plan 阶段没有产出渲染骨架）")
        material_payload = render_doc.get("material")
        if material_payload is None:
            raise ValueError(f"作业 {step.id} 的 render_doc 缺少材料信息，无法渲染续算输入")
        material = (
            material_payload
            if isinstance(material_payload, MaterialSpec)
            else MaterialSpec.model_validate(material_payload)
        )

        resume_updates: dict[str, Any] = {}
        if has_wavecar:
            resume_updates["ISTART"] = 1
        if has_chgcar:
            resume_updates["ICHARG"] = 1
        parameters = dict(render_doc.get("parameters") or {})
        parameters.update(resume_updates)
        render_doc["parameters"] = parameters

        resume_step = step.model_copy(
            update={
                "resolved_parameters": {**step.resolved_parameters, **resume_updates},
                "extra": {**(step.extra or {}), "render_doc": render_doc},
            }
        )
        context = ValidationContext(
            material=material,
            step=resume_step,
            parameters=parameters,
            render_doc=render_doc,
            enmax=dict(step.resolved_parameters.get("enmax") or {}),
            pseudopotentials=dict(step.resolved_parameters.get("potcar_variants") or {}),
            kpoint_density_target=step.resolved_parameters.get("kpoints_density"),
        )
        output = self.render(resume_step, context)
        if contcar_text and contcar_text.strip():
            # 几何断点：拿上次写出的 CONTCAR 当本次 POSCAR（VASP 续算的标准做法）
            output.files["POSCAR"] = contcar_text
            output.hashes["POSCAR"] = sha256_of(contcar_text)
        return output

    def _render_potcar(
        self, step: PlanStep, parameters: dict[str, Any], output: RenderOutput
    ) -> list[Diagnostic]:
        material_elements = _ordered_elements(step)
        potcar = render_potcar(
            material_elements,
            potcar_root=self.potcar_root,
            index=self._index,
            variants=parameters.get("potcar_variants"),
            require_local=self.require_local_potcar,
        )
        output.pseudopotentials = {e.element: e.variant for e in potcar.entries}
        # 有真实内容哈希就用它覆盖规划期的索引哈希；没有（本地无库）就保留索引哈希，
        # **绝不置空**——"留空会让换了赝势却命中缓存"（设计文档 §3.6）。
        if potcar.combined_hash is not None:
            output.pseudopotential_hash = potcar.combined_hash
        if potcar.text is not None:
            output.add("POTCAR", potcar.text)
        # 无论本地能否拼装，都写出清单：远端拼装与 provenance 都用它
        import json

        output.add(
            "POTCAR.manifest.json", json.dumps(potcar.manifest, ensure_ascii=False, indent=2)
        )
        diagnostics = list(potcar.diagnostics)
        if potcar.combined_hash is None:
            diagnostics.append(
                Diagnostic(
                    code="potcar_hash_unknown",
                    severity=Severity.WARNING,
                    message=(
                        "本地没有赝势库，无法计算 POTCAR **内容**哈希："
                        "cache_key 用的是规划期的**索引哈希**（元素顺序 + 变体 + ENMAX/索引 SHA256），"
                        "它已经能区分赝势变体与库版本；真实内容哈希由远端拼装后回填"
                    ),
                    context={"step": step.id},
                )
            )
        return diagnostics

    # ------------------------------------------------------------ 验收

    def convergence_evidence(self, outputs: Mapping[str, str | bytes]) -> ConvergenceReport:
        return convergence_report_from_outputs(outputs)

    def parse(
        self,
        outputs: Mapping[str, str | bytes],
        *,
        step_id: str = "",
        cache_key: str = "",
    ) -> ParsedResult:
        return parse_vasp_outputs(outputs, step_id=step_id, cache_key=cache_key)


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _section(render_doc: dict[str, Any], kind: str) -> dict[str, Any] | None:
    for document in render_doc.get("files", []):
        for section in document.get("sections", []):
            if section.get("kind") == kind:
                return dict(section.get("payload") or {})
    return None


def _alias_parameter(parameters: Mapping[str, Any], *names: str) -> Any:
    """按优先级取别名参数（先精确键名，再大小写不敏感；都缺返回 ``None``）。"""
    for name in names:
        if name in parameters:
            return parameters[name]
    return parameter_value(parameters, names[0])


#: ENMAX 回退原因 → 诊断代码（三种原因必须能互相区分，审查报告 E-2）
_ENMAX_FALLBACK_CODES: dict[str, str] = {
    "index_unavailable": "encut_enmax_index_unavailable",
    "index_missing_elements": "encut_enmax_index_missing_elements",
    "index_incomplete": "encut_enmax_index_incomplete",
}


def _enmax_fallback_diagnostic(step_id: str, parameters: Mapping[str, Any]) -> Diagnostic | None:
    """把 ``resolve_parameters`` 记下的 ENMAX 回退原因变成 plan 可见的 WARNING。

    为什么用 WARNING 而不是 ERROR：本机没有赝势库/索引是离线规划的常态，缺数据
    不等于配置错误；但"ENCUT 取了兜底值 / 没有 ENMAX 参照"必须能查到（E-2）。
    """
    info = parameters.get("enmax_fallback")
    if not isinstance(info, Mapping):
        return None
    reason = str(info.get("reason") or "unknown")
    code = _ENMAX_FALLBACK_CODES.get(reason, "encut_enmax_fallback")
    missing = [str(element) for element in (info.get("missing") or [])]
    incomplete = [str(element) for element in (info.get("incomplete") or [])]
    encut = _as_float(parameters.get("ENCUT"))
    encut_text = f"{encut:.0f}" if encut is not None else "（未解析）"
    if reason == "index_unavailable":
        head = f"ENMAX 索引不可用（{info.get('detail') or '文件缺失/损坏'}）"
    elif reason == "index_missing_elements":
        head = f"ENMAX 索引里缺少元素 {missing}"
        if incomplete:
            head += f"，且 {incomplete} 缺 enmax 字段"
    else:
        head = f"ENMAX 索引里元素 {incomplete or missing} 缺少 enmax 字段"
    if info.get("encut_fallback"):
        tail = f"；ENCUT=auto 已回退到兜底值 {encut_text} eV（无法确认是否充分）"
    else:
        tail = f"；ENCUT={encut_text} 为显式值，不受回退影响"
    if reason == "index_missing_elements":
        if info.get("potcar_files_missing"):
            tail += (
                f"；本地 POTCAR_ROOT 下也没有 {list(info.get('potcar_files_missing') or [])} "
                "的 POTCAR 文件"
            )
        elif info.get("potcar_root_readable"):
            tail += "；本地 POTCAR 库里有这些元素，请刷新索引"
        elif info.get("potcar_root_configured"):
            tail += "；配置的 POTCAR_ROOT 本机不可读（远端路径？）"
        else:
            tail += "；本机未配置 POTCAR 库（离线规划可行，但 ENCUT 没有赝势依据）"
    return Diagnostic(
        code=code,
        severity=Severity.WARNING,
        message=head + tail,
        hint=(
            "用 assayer doctor --write-enmax-index 从 POTCAR_ROOT 生成权威索引；"
            "离线规划时可显式写 ENCUT 消除猜测"
        ),
        context={
            "step": step_id,
            "check": code,
            "reason": reason,
            "missing": missing,
            "incomplete": incomplete,
            "encut": encut,
            "encut_fallback": bool(info.get("encut_fallback")),
            "potcar_root_readable": bool(info.get("potcar_root_readable")),
            "potcar_files_missing": list(info.get("potcar_files_missing") or []),
        },
    )


#: **不进** INCAR 正文的参数：它们要么是引擎的自我描述，要么由语义段单独承载
#: （``hubbard_u`` 要展开成 LDAUL/LDAUU/LDAUJ，``functional`` 影响赝势与回显）。
_NON_INCAR_PARAMETERS = frozenset(
    {"engine", "step_name", "hubbard_u", "functional", "dispersion", "enmax_fallback"}
)

#: 由语义段承载的参数名（``render_incar(..., semantic=...)`` 读它们）。
_SEMANTIC_PARAMETERS = (
    "hubbard_u",
    "functional",
    "spin_orbit",
    "dispersion",
    "lda_u",
    "ldaul",
    "ldauu",
    "ldauj",
    "ldautype",
)


def _incar_payload_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    """渲染骨架里 INCAR 截面的参数视图（与 ``plan.py`` 回填时的口径一致）。"""
    return {
        key: value
        for key, value in parameters.items()
        if not key.startswith(("kpoints_", "poscar_", "potcar_"))
        and key not in _NON_INCAR_PARAMETERS
    }


def _semantic_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    return {key: parameters[key] for key in _SEMANTIC_PARAMETERS if key in parameters}


def _is_auto(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.lower() == "auto")


def _hubbard_requested(parameters: Mapping[str, Any]) -> bool:
    """这一份参数是否要求 +U（语义键或**显式 INCAR +U 标签**任一存在）。

    旧实现只看 ``lda_u``/``hubbard_u``：配方直接写标准 INCAR 标签
    （``LDAU=.TRUE.`` + ``LDAUL``/``LDAUU``）时整条 +U 语义不解析、标签又被渲染
    过滤器丢弃，+U 静默失效（审查报告 E-4）。
    """
    if _truthy(_explicit_parameters_get(parameters, "lda_u")) or _truthy(
        _explicit_parameters_get(parameters, "LDAU")
    ):
        return True
    if isinstance(_explicit_parameters_get(parameters, "hubbard_u"), dict):
        return True
    for name in ("LDAUL", "ldaul", "LDAUU", "ldauu", "LDAUJ", "ldauj", "LDAUTYPE", "ldautype"):
        raw = _explicit_parameters_get(parameters, name)
        if raw is None or _is_auto(raw):
            continue
        if isinstance(raw, (list, tuple, dict)) and not raw:
            continue
        if isinstance(raw, str) and not raw.strip():
            continue
        return True
    return False


def _explicit_parameters_get(parameters: Mapping[str, Any], name: str) -> Any:
    """取参数：先精确键名（``LDAUL`` 与 ``ldaul`` 是两份东西，精确名优先），
    再大小写不敏感匹配。"""
    if name in parameters:
        return parameters[name]
    upper = name.upper()
    for key, value in parameters.items():
        if str(key).upper() == upper:
            return value
    return None


def _mapping_from_raw(
    raw: Any, ordered: list[str], *, tag: str = "LDAUU"
) -> dict[str, float] | None:
    """把 ``{"Ce": 4.5}`` / ``[4.5, 0.0]`` 归一成"元素 → 数值"。

    ``None`` 只表示"这份来源没给值"（缺失/``auto``/空映射）。**显式给出但形状
    不对（列表/字符串长度 ≠ 物种数、数值不可解析）一律抛
    :class:`IncarValidationError`**——不能当作"没给"然后回退平台表/推导值，
    那会让用户写的 +U 数值静默变成另一组（审查报告 E-4 修复项）。
    """
    if raw is None or _is_auto(raw):
        return None
    if isinstance(raw, dict):
        if not raw:
            return None
        try:
            return {str(element): float(value) for element, value in raw.items()}
        except (TypeError, ValueError) as exc:
            raise IncarValidationError(f"{tag} 的数值无法解析成浮点数：{raw!r}") from exc
    if isinstance(raw, (list, tuple)):
        if len(raw) != len(ordered):
            raise IncarValidationError(
                f"{tag} 有 {len(raw)} 项，而物种有 {len(ordered)} 个（{' '.join(ordered)}）："
                "显式 +U 标签必须与物种一一对应，错位会把 U/J 加到错误元素上；"
                "不会回退到平台表或推导值"
            )
        try:
            return {element: float(value) for element, value in zip(ordered, raw, strict=True)}
        except (TypeError, ValueError) as exc:
            raise IncarValidationError(f"{tag} 的数值无法解析成浮点数：{raw!r}") from exc
    if isinstance(raw, str):
        parts = raw.replace(",", " ").split()
        if len(parts) != len(ordered):
            raise IncarValidationError(
                f"{tag} 有 {len(parts)} 项，而物种有 {len(ordered)} 个（{' '.join(ordered)}）："
                "显式 +U 标签必须与物种一一对应，不会回退到平台表或推导值"
            )
        try:
            return {element: float(value) for element, value in zip(ordered, parts, strict=True)}
        except ValueError as exc:
            raise IncarValidationError(f"{tag} 的数值无法解析成浮点数：{raw!r}") from exc
    raise IncarValidationError(f"{tag} 的取值形式无法识别：{raw!r}")


def _index_enmax_value(entry: Any) -> float | None:
    """索引条目的 ENMAX：缺失或**非数值**都返回 ``None``（交给 index_incomplete 诊断）。"""
    if not isinstance(entry, Mapping):
        return None
    value = entry.get("enmax")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _truthy(value: Any) -> bool:
    """配方里的布尔语义参数可能是 ``true`` / ``"true"`` / ``1``。"""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"true", "t", ".true.", "1", "yes", "on"}


def _vacuum_axis(material: MaterialSpec) -> int:
    """真空方向（0/1/2）：取"晶格长度 − 原子投影跨度"最大的轴。

    板层模型的真空几乎总在 c 轴，但把"板层重排成 a 轴加真空"的体系也认——
    ``IDIPOL`` 必须指向**真实**的真空方向，指错了偶极修正会加在错误的方向上。
    """
    return _vacuum_gaps(material).index(max(_vacuum_gaps(material)))


def _max_vacuum_gap(material: MaterialSpec) -> float:
    """三个方向里最大的"晶格长度 − 原子投影跨度"（Å）。体相 ≈ 0.3 Å，板层 ≫ 10 Å。"""
    return max(_vacuum_gaps(material))


def _vacuum_gaps(material: MaterialSpec) -> list[float]:
    try:
        matrix = material.structure.lattice.matrix
        lengths = material.structure.lattice.abc
        gaps: list[float] = []
        for axis in range(3):
            projections = [
                sum(float(site.frac_coords[i]) * float(matrix[i][axis]) for i in range(3))
                for site in material.structure
            ]
            span = (max(projections) - min(projections)) if projections else 0.0
            gaps.append(float(lengths[axis]) - span)
        return gaps
    except Exception:  # pragma: no cover - 结构退化时按约定取 c
        return [0.0, 0.0, 1.0]


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _magmoms(material: MaterialSpec) -> list[float]:
    moments: list[float] = []
    for site in material.structure:
        explicit = site.properties.get("magmom") if hasattr(site, "properties") else None
        if explicit is not None:
            moments.append(float(explicit))
            continue
        declared = material.magnetic_moments.get(str(site.specie))
        moments.append(float(declared) if declared is not None else 0.0)
    return moments


def _ordered_elements_from_material(material: MaterialSpec) -> list[str]:
    """材料里的元素顺序（= POSCAR 物种出现顺序，POTCAR 必须一致）。"""
    order: list[str] = []
    for site in material.structure:
        symbol = str(site.specie)
        if symbol not in order:
            order.append(symbol)
    return order


def _ordered_elements(step: PlanStep) -> list[str]:
    """POTCAR 顺序必须与 POSCAR 物种顺序一致。"""
    doc = (step.extra or {}).get("render_doc") or {}
    material = doc.get("material")
    if material is not None:
        return _ordered_elements_from_material(material)
    raise ValueError(f"作业 {step.id} 的 render_doc 里没有材料，无法确定 POTCAR 顺序")


def _as_int(value: Any) -> int | None:
    """宽松取整（``"12"`` / ``12.0`` / ``12`` 都能读；读不出返回 ``None``）。"""
    if value is None:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _as_vector(value: Any) -> tuple[float, float, float] | None:
    """三元素方向参数：列表/元组，或 ``"0 0 1"`` / ``"0,0,1"`` 字符串。

    ``SAXIS`` 与 ``magnetization_axis`` 都可能以字符串形式出现在配方里（见
    ``recipes/builtin/magnetic_anisotropy.yaml`` 的 notes：列表会在参数解析层的
    auto 判定里被求哈希而报 TypeError），所以两种写法都要认。
    """
    if value is None:
        return None
    if isinstance(value, str):
        items: list[Any] = value.replace(",", " ").split()
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return None
    if len(items) != 3:
        return None
    try:
        return (float(items[0]), float(items[1]), float(items[2]))
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    """宽松取浮点（读不出返回 ``None``，绝不把 ``None`` 当 0）。"""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
