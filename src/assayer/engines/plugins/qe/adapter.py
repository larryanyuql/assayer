"""量子化学引擎 Quantum ESPRESSO（``pw.x``）的适配器 —— P5-01 的插件位验证对象。

这个文件存在的意义不只是"多支持一个引擎"，而是回答一个问题：

> **加一个引擎，到底要改多少核心代码？**

设计文档 §13 的承诺是"只落 ``engines/``"。P5-01 之前那是不成立的：
``planner/render.py`` 里有一张只有 vasp 的 ``ENGINE_OUTPUT_FILES`` 表、
``cli/commands/{status,fetch}.py`` 里硬编码了 OUTCAR 与 VASP 的收敛行、
两个平台适配器的作业脚本写着 ``> vasp.out`` 与 POTCAR 拼装块。于是 QE 的实现
顺带把那些泄漏的抽象补齐了（见 ``models/render_doc.py``、``models/jobspec.py``、
``engines/registry.py``、``engines/validators/``），**之后**新增引擎才真的只需要
``engines/`` + 配方/平台 YAML。

## 能力范围（P5-01 明说支持什么、不支持什么）

支持：``scf`` / ``relax`` / ``vc-relax`` 三类计算；自动 k 网格（与 VASP 同一公式）；
UPF 索引与哈希；截断能自动解析；金属/绝缘体的展宽；+U（``ortho-atomic``）；
D2/D3/D3BJ/D4 累计色散校正；带电体系的 ``tot_charge``；板层的 ``assume_isolated='2D'``；
三源判定（调度器 + 退出码 + ``pw.out``）；能量/受力/应力/墙钟解析。

**不支持，且会明确报错或留诊断**（不静默降级）：

* 断点续算（``restart_assets`` 声明了 ``qe.save``，但没有实现续算判定——续算请求
  由 CLI 降级为全新计算）；
* 非共线/自旋轨道（``starting_magnetization`` 只是共线近似的初始磁矩）；
* 能带/态密度/输运等派生计算（QE 侧没有对应解析器，配方 ``engines.qe`` 也没声明）；
* vdW-DF 家族泛函（需要换 ``input_dft``，不是加一个校正项）；
* 赝势文件上传（与 POTCAR 同一条合规口径：只维护索引与哈希）。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from assayer.engines.base import (
    EngineAdapter,
    RenderOutput,
    ValidationContext,
    kpoints_fingerprint,
    parameter_value,
)
from assayer.engines.kpoints import KpointsValidationError, densify_grid
from assayer.engines.plugins.qe.geometry import geometry_patch_program
from assayer.engines.plugins.qe.input import (
    INPUT_FILENAME,
    QEInputError,
    make_sections,
    render_qe_input,
)
from assayer.engines.plugins.qe.output import (
    RY_IN_EV,
    STDOUT_FILENAME,
    convergence_report_from_outputs,
    parse_qe_outputs,
)
from assayer.engines.plugins.qe.pseudos import (
    PseudoEntry,
    PseudoError,
    cutoffs_from,
    load_pseudo_index,
    pseudo_entries,
    pseudo_hash_for,
)
from assayer.engines.plugins.qe.validators import (
    validate_dipole_correction,
    validate_dispersion_supported,
    validate_occupations_sanity,
    validate_pseudo_functional_match,
)
from assayer.engines.plugins.qe.validators import (
    validate_ecutwfc_sufficiency as _validate_ecutwfc,
)
from assayer.engines.validators.cost import validate_cost_guard
from assayer.engines.validators.kpoints import validate_kpoint_density
from assayer.engines.validators.slab import validate_slab_vacuum
from assayer.models.jobspec import JOB_SPEC_FILENAME, ConvergenceRule, GeometryPatch, JobSpec
from assayer.models.material import Dimensionality, MaterialSpec
from assayer.models.plan import (
    STAGED_INPUT_FILENAMES,
    Diagnostic,
    PlanStep,
    Severity,
)
from assayer.models.render_doc import (
    FileDocument,
    RenderDocument,
)
from assayer.models.result import ConvergenceReport, ParsedResult

#: 1 eV/Å = 0.038894 Ry/bohr（力阈值换算）
EV_PER_ANG_IN_RY_PER_BOHR = 0.0388944

#: 全部校验器（顺序：先根本性错配，再数值充裕度，最后几何与成本——与 VASP 侧一致，
#: ``must=True`` 的快速预检能在第一条 error 上提前返回，且报错总是最根本的那条）
VALIDATORS: tuple[Any, ...] = (
    validate_pseudo_functional_match,
    validate_occupations_sanity,
    validate_dispersion_supported,
    validate_dipole_correction,
    _validate_ecutwfc,
    validate_kpoint_density,
    validate_slab_vacuum,
    validate_cost_guard,
)

#: 引擎不提供断点续算（见模块文档）：声明产物只为让 CLI 知道"有文件可查"，
#: 续算判定本身没有实现，请求会被降级为全新计算。
RESTART_ASSETS: tuple[str, ...] = ("qe.save",)


class QEAdapter(EngineAdapter):
    """Quantum ESPRESSO（``pw.x``）适配器。"""

    name = "qe"
    supports_fingerprint_keys: ClassVar[set[str]] = {
        "functional",
        "ecutwfc",
        "ecutrho",
        "KPOINTS_density",
        "pseudo_hash",
        "calculation",
        "conv_thr",
        "forc_conv_thr",
        "nspin",
        "occupations",
        "degauss",
        "lda_u",
        "dispersion",
    }

    def __init__(
        self,
        *,
        pseudo_root: str | None = None,
        pseudo_index_path: str | None = None,
        ecutwfc_factor: float = 1.2,
        ecutwfc_min: float = 40.0,
        ecutrho_ratio: float = 8.0,
        kpoint_density_target: float | None = None,
        hubbard_u_table: dict[str, float] | None = None,
    ) -> None:
        self.pseudo_root = pseudo_root
        self.ecutwfc_factor = float(ecutwfc_factor)
        self.ecutwfc_min = float(ecutwfc_min)
        self.ecutrho_ratio = float(ecutrho_ratio)
        self.kpoint_density_target = kpoint_density_target
        #: 元素 → U_eff (eV)。与 VASP 同一口径：**数值来自平台/课题组配置**，
        #: 引擎只负责"eV → Ry"的换算，不含"哪个元素该加多少 U"的知识（全局判据 1）。
        self.hubbard_u_table = {str(k): float(v) for k, v in (hubbard_u_table or {}).items()}
        self._index = load_pseudo_index(pseudo_index_path)

    # ------------------------------------------------------------ 引擎元信息

    def required_executables(self) -> list[str]:
        return ["pw.x"]

    def engine_binary_version(self) -> str | None:
        """本地不安装 QE：版本从远端作业输出里读（``pw.out`` 首部）。

        返回 ``None`` = "不知道"：``cache_key`` 里显式记 ``unknown``，提交后由
        心跳/解析结果的 provenance 回填——与 VASP 侧完全同构。
        """
        return None

    def restart_assets(self) -> list[str]:
        return list(RESTART_ASSETS)

    def fingerprint_view(self, parameters: dict[str, Any], keys: Sequence[str]) -> dict[str, Any]:
        """QE 的指纹投影（设计文档 §3.2.1 ``fingerprint_keys``）。

        ``KPOINTS_density`` 在 QE 里展开成 K_POINTS 卡片的网格与位移
        （``kpoints_grid``/``kpoints_shift``，与 ``engines/plugins/qe/input.py``
        消费的参数名一致）；``pseudo_hash`` 展开成规划期的
        ``pseudopotential_hash``；其余键按名大小写不敏感取。

        与 VASP 同一契约：只含 ``keys`` 里的键、缺键写 ``None``、值可 JSON
        序列化（``cores_total`` 等运维参数不得出现）。
        """
        view: dict[str, Any] = {}
        for key in keys:
            upper = str(key).upper()
            if upper == "KPOINTS_DENSITY":
                view[key] = kpoints_fingerprint(parameters)
            elif upper == "PSEUDO_HASH":
                view[key] = {
                    "pseudopotential_hash": parameter_value(parameters, "pseudopotential_hash")
                }
            else:
                view[key] = parameter_value(parameters, str(key))
        return view

    # ------------------------------------------------------------ 参数解析

    def resolve_parameters(
        self,
        parameters: dict[str, Any],
        material: MaterialSpec,
        *,
        step_name: str = "",
    ) -> dict[str, Any]:
        del step_name
        resolved = dict(parameters)
        entries = self._entries(resolved, material)
        resolved["pseudo_files"] = {entry.element: entry.name for entry in entries}
        resolved["pseudo_variants"] = {entry.element: entry.variant for entry in entries}
        resolved["pseudopotential_hash"] = pseudo_hash_for(entries)
        hint_wfc, hint_rho = cutoffs_from(entries)
        resolved["pseudo_ecutwfc"] = hint_wfc
        resolved["pseudo_ecutrho"] = hint_rho

        resolved["ecutwfc"] = self._resolve_ecutwfc(resolved, hint_wfc)
        resolved["ecutrho"] = self._resolve_ecutrho(resolved, hint_rho)
        resolved["pseudo_dir"] = self._pseudo_dir(resolved)
        resolved["calculation"] = str(resolved.get("calculation") or "scf").strip().lower()

        resolved.update(self._resolve_thresholds(resolved))
        resolved.update(self._resolve_occupations(resolved))
        resolved.update(self._resolve_spin(resolved, material))
        resolved.update(self._resolve_hubbard(resolved, material, entries))
        resolved.update(self._resolve_dispersion(resolved))
        resolved.update(self._resolve_charge(resolved, material))
        resolved.update(self._resolve_isolated(resolved, material))
        resolved.update(self._resolve_kpoint_grid(resolved, material))
        # 逻辑名 → 平台 env.executables 查表（P3-06 的口径：作业级可执行名）
        resolved["executable"] = "qe"
        return resolved

    def _entries(self, parameters: dict[str, Any], material: MaterialSpec) -> list[PseudoEntry]:
        elements = _ordered_elements(material)
        variants = parameters.get("pseudo_variants")
        return pseudo_entries(
            elements,
            self._index,
            variants=variants if isinstance(variants, dict) else None,
        )

    def _pseudo_dir(self, parameters: dict[str, Any]) -> str:
        explicit = parameters.get("pseudo_dir")
        if explicit:
            return str(explicit)
        if self.pseudo_root:
            return str(self.pseudo_root).rstrip("/")
        return "./pseudo"

    def _resolve_ecutwfc(self, parameters: dict[str, Any], hint: float | None) -> float:
        raw = parameters.get("ecutwfc")
        if raw is not None and not _is_auto(raw):
            return float(raw)
        if hint is None:
            # 没有推荐值就不要"按经验给一个"：取平台下限并在校验器里报
            # `qe_ecutwfc_no_reference`（宁可显式告警，也不假装有依据）。
            return self.ecutwfc_min
        return float(max(self.ecutwfc_min, _ceil(hint * self.ecutwfc_factor)))

    def _resolve_ecutrho(self, parameters: dict[str, Any], hint: float | None) -> float:
        raw = parameters.get("ecutrho")
        if raw is not None and not _is_auto(raw):
            return float(raw)
        ecutwfc = float(parameters.get("ecutwfc") or 0.0)
        ratio = self.ecutrho_ratio
        if hint and ecutwfc:
            # 索引里给了推荐 ecutrho 就用它的比例（超软/PAW 的推荐比例差别很大：
            # USPP 常见 8–12，NC 常见 4）。比例取错会让应力明显偏差。
            ratio = max(ratio, hint / ecutwfc)
        return float(_ceil(ecutwfc * ratio))

    def _resolve_thresholds(self, parameters: dict[str, Any]) -> dict[str, Any]:
        """VASP 语义的阈值 → QE 变量（**单位换算集中在这里**）。

        * ``EDIFF``（eV）→ ``conv_thr``（Ry）
        * ``EDIFFG``（eV/Å，负值表示力判据）→ ``forc_conv_thr``（Ry/bohr）
        * ``NSW`` → ``nstep``，``NELM`` → ``electron_maxstep``
        """
        values: dict[str, Any] = {}
        if _is_auto(parameters.get("conv_thr")) or parameters.get("conv_thr") is None:
            ediff = _number(parameters.get("ediff"))
            values["conv_thr"] = (ediff / RY_IN_EV) if ediff else 1e-6
        if parameters.get("electron_maxstep") is None:
            nelm = _number(parameters.get("nelm"))
            if nelm:
                values["electron_maxstep"] = int(nelm)
        if parameters.get("nstep") is None:
            nsw = _number(parameters.get("nsw"))
            if nsw:
                values["nstep"] = int(nsw)
        if parameters.get("forc_conv_thr") is None and parameters.get("etot_conv_thr") is None:
            ediffg = _number(parameters.get("ediffg"))
            if ediffg is not None:
                if ediffg < 0:
                    values["forc_conv_thr"] = round(abs(ediffg) * EV_PER_ANG_IN_RY_PER_BOHR, 10)
                else:
                    values["etot_conv_thr"] = ediffg / RY_IN_EV
        return values

    def _resolve_occupations(self, parameters: dict[str, Any]) -> dict[str, Any]:
        """``occupations``/``smearing``/``degauss``：显式值优先，否则按 VASP 语义翻译。

        ``ISMEAR=-5``（四面体法）在 QE 里是 ``tetrahedra``，但**离子弛豫**不允许用它；
        为避免"提交后才被 pw.x 拒绝"，这里对弛豫类计算直接降级成 ``smearing``，
        并让 ``validate_occupations_sanity`` 把这件事报出来。
        """
        values: dict[str, Any] = {}
        explicit = parameters.get("occupations")
        calculation = str(parameters.get("calculation") or "scf").lower()
        if explicit:
            values["occupations"] = str(explicit)
        else:
            ismear = _number(parameters.get("ismear"))
            if ismear is None:
                return values
            if int(ismear) == -5:
                values["occupations"] = (
                    "smearing"
                    if calculation in {"relax", "vc-relax", "md", "vc-md"}
                    else "tetrahedra"
                )
            elif int(ismear) in (0, 1, 2):
                values["occupations"] = "smearing"
            else:
                return values

        occupations = str(values.get("occupations"))
        if occupations.startswith("tetrahedra"):
            return values
        if parameters.get("smearing") is None:
            ismear = _number(parameters.get("ismear"))
            values["smearing"] = "mv" if ismear in (None, 0) else "mp"
        if parameters.get("degauss") is None and parameters.get("sigma") is not None:
            # ``sigma`` 是 VASP 语义的 eV；QE 的 degauss 是 Ry
            values["degauss"] = float(parameters["sigma"]) / RY_IN_EV
        return values

    def _resolve_spin(self, parameters: dict[str, Any], material: MaterialSpec) -> dict[str, Any]:
        explicit = parameters.get("ISPIN")
        if explicit is not None:
            try:
                nspin = 2 if int(explicit) == 2 else 1
            except (TypeError, ValueError):
                nspin = 2 if (material.magnetic or material.has_magnetic_element) else 1
        else:
            nspin = 2 if (material.magnetic or material.has_magnetic_element) else 1
        values: dict[str, Any] = {"nspin": nspin}
        if nspin == 2:
            moments = _starting_magnetizations(material)
            if moments:
                values["starting_magnetization"] = moments
        return values

    def _resolve_hubbard(
        self,
        parameters: dict[str, Any],
        material: MaterialSpec,
        entries: list[PseudoEntry],
    ) -> dict[str, Any]:
        """+U：``hubbard_u``（eV，元素 → U）→ ``Hubbard_U(i)``（**Ry**，逐物种）。

        QE 的 ``lda_plus_u_kind=0``（简单 +U）没有"通道号"这个概念：作用在哪个 l
        由赝势本身决定，所以不需要 VASP 的 ``LDAUL``。这也是"同一份配方能同时喂给
        两个引擎"的一个好例子——语义相同、变量表不同，翻译住在各自的适配器里。
        """
        declared = parameters.get("hubbard_u")
        if not (parameters.get("lda_u") or isinstance(declared, dict)):
            return {}
        table: dict[str, float] = {}
        if isinstance(declared, dict):
            table = {str(k): float(v) for k, v in declared.items()}
        ordered = [entry.element for entry in entries]
        values_ry: list[float] = []
        for element in ordered:
            u_ev = table.get(element)
            if u_ev is None:
                u_ev = self.hubbard_u_table.get(element, 0.0)
            values_ry.append(u_ev / RY_IN_EV)
        active = any(value > 0 for value in values_ry)
        return {
            "lda_plus_u": active,
            "hubbard_u_ry": values_ry if active else [],
            "u_projection_type": "ortho-atomic" if active else None,
        }

    def _resolve_dispersion(self, parameters: dict[str, Any]) -> dict[str, Any]:
        """``dispersion`` 语义值 → ``vdw_corr``/``dftd3_version``（**映射表**）。

        VASP 的 ``IVDW`` 与 QE 的 ``dftd3_version`` 是两套编号（VASP 11 零阻尼 / 12 BJ；
        QE 3/4），照抄会让色散项悄悄变味——P3-10 在 ``IVDW=11 vs 12`` 上真实撞过一次。
        """
        raw = parameters.get("dispersion")
        if raw in (None, "", "none"):
            return {}
        mapping = {
            "D2": ("grimme", None),
            "D3": ("grimme-d3", 3),
            "D3BJ": ("grimme-d3", 4),
            "D4": ("dftd4", None),
        }
        if str(raw) not in mapping:
            # vdW-DF 家族要换 input_dft（不是加校正项）：不猜，交给校验器报
            return {}
        corr, version = mapping[str(raw)]
        values: dict[str, Any] = {"vdw_corr": corr}
        if version is not None:
            values["dftd3_version"] = version
        return values

    def _resolve_charge(self, parameters: dict[str, Any], material: MaterialSpec) -> dict[str, Any]:
        """``tot_charge: auto`` → 材料的电荷态（QE 的 ``tot_charge`` 就是净电荷）。"""
        raw = parameters.get("tot_charge")
        if raw is not None and not _is_auto(raw):
            return {}
        charge = material.charge_state
        if charge is None:
            # 完整晶体（没有声明电荷态）：把键摘掉，避免一个多此一举的 tot_charge
            return {"tot_charge": None}
        return {"tot_charge": float(charge)}

    def _resolve_kpoint_grid(
        self, parameters: dict[str, Any], material: MaterialSpec
    ) -> dict[str, Any]:
        """规划期就把 k 网格算出来（与 VASP 用**同一个**密度公式）。"""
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
        if material.dimensionality is Dimensionality.LAYER_2D:
            values[_vacuum_axis(material)] = 1
        return {
            "kpoints_grid": values,
            "kpoints_effective_density": round(float(grid.effective_density), 4),
        }

    # ------------------------------------------------------------ 渲染骨架

    def _resolve_isolated(
        self, parameters: dict[str, Any], material: MaterialSpec
    ) -> dict[str, Any]:
        """``dipole_correction`` → ``assume_isolated='2D'``（QE 的"孤立板层"方案）。

        与 VASP 的 ``LDIPOL``/``IDIPOL`` 语义对应、变量不同：QE 用 ``assume_isolated``
        给板层加真空修正。**这条不能少**：``slab_vacuum`` 校验器看到
        ``dipole_correction: true`` 就认为"偶极已处理"，若引擎什么都不写，作业会在
        没有修正的情况下跑完——功函数/吸附能系统性偏移而没有任何报错。
        """
        raw = parameters.get("assume_isolated")
        if raw:
            return {}
        if not _truthy(parameters.get("dipole_correction")):
            return {}
        if material.dimensionality is Dimensionality.LAYER_2D:
            return {"assume_isolated": "2D"}
        # 体相里 dipole_correction 没有物理意义（VASP 侧会直接报错）：不猜，留参数
        # 层面的取值由校验器解释（qe_dipole_correction_bulk）。
        return {}

    def build_render_document(
        self,
        *,
        recipe_id: str,
        recipe_version: str,
        step_name: str,
        parameters: dict[str, Any],
        material: MaterialSpec,
    ) -> RenderDocument:
        """QE 输入只有一个文件（``qe.in``），按 namelist/卡片切截面。"""
        del recipe_version
        files = [
            FileDocument(INPUT_FILENAME, make_sections(parameters)),
        ]
        return RenderDocument(
            engine=self.name,
            step_name=step_name,
            parameters=parameters,
            material=material,
            files=files,
        )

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
            context = ValidationContext(
                material=material,
                step=step,
                parameters=parameters,
                render_doc=step.extra.get("render_doc") if step.extra else None,
                pseudopotentials=dict(parameters.get("pseudo_files") or {}),
                kpoint_density_target=parameters.get("kpoints_density")
                or self.kpoint_density_target,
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
        parameters = dict(render_doc.get("parameters") or {})
        material = _material_of(render_doc, step)
        entries = _entries_from_parameters(parameters, material)
        try:
            qe_input = render_qe_input(
                parameters,
                material,
                pseudos=entries,
                title=f"{step.id} ({step.recipe_id} v{step.recipe_version})",
            )
        except QEInputError as exc:
            raise QEInputError(f"{step.id}：{exc}") from exc

        output = RenderOutput()
        output.add(qe_input.filename, qe_input.text)
        output.diagnostics.extend(qe_input.diagnostics)
        output.pseudopotentials = {entry.element: entry.name for entry in entries}
        # 赝势哈希来自规划期（索引哈希或内容哈希）：**绝不置空**——置空会让
        # "换了赝势却命中缓存"发生（设计文档 §3.6）。
        output.pseudopotential_hash = parameters.get("pseudopotential_hash")
        if not output.pseudopotential_hash:
            output.diagnostics.append(
                Diagnostic(
                    code="pseudo_hash_unknown",
                    severity=Severity.WARNING,
                    message="没有解析出赝势哈希：cache_key 里会记 unknown，换了 UPF 仍可能命中缓存",
                    context={"step": step.id},
                )
            )
        output.add(JOB_SPEC_FILENAME, self.job_spec(step).document())
        return output

    def job_spec(self, step: PlanStep) -> JobSpec:
        """本作业的运行规范（平台层照它生成提交脚本，P5-01）。

        收敛判据两条规则（**或**关系），每条都带"输入侧守卫"，防止把静态计算的
        判据套到弛豫作业上：

        * 静态（``calculation = 'scf'``）：电子步收敛即终态；
        * 弛豫（``relax``/``vc-relax``）：必须有 ``bfgs converged``——否则中途停下的
          弛豫作业的**中间离子步**也会打印 "convergence has been achieved"。

        **上游结构写回输入（P5-04）**：当配方声明了 ``restart_from: {structure: pw.out}``
        时，就位块会把上游的 ``pw.out`` 拷进本目录，这里再把"怎么把它的最终结构写进
        ``qe.in``"作为 ``prepare: [geometry]`` 交给平台执行。VASP 不需要这一步
        （它读的是独立文件 ``POSCAR``），QE 的几何是内联的——不写回就等于第二步从
        原始构型开跑（P5-01 的缺陷）。
        """
        staged_structure = "structure" in (step.inputs_from or {})
        return JobSpec(
            engine=self.name,
            executable="qe",
            arguments=["-in", INPUT_FILENAME],
            stdout=STDOUT_FILENAME,
            convergence=[
                ConvergenceRule(
                    patterns=[
                        "convergence has been achieved@" + STDOUT_FILENAME,
                        r"calculation\s*=\s*'scf'@" + INPUT_FILENAME,
                    ],
                    note="静态计算：电子步收敛即终态",
                ),
                ConvergenceRule(
                    patterns=["bfgs converged@" + STDOUT_FILENAME],
                    note="离子/晶胞弛豫：必须有 BFGS 收敛标记",
                ),
            ],
            version_probe=r"Program\s+(?:PWSCF|pw\.x)\s+v\.?\s*[0-9][0-9.]*@" + STDOUT_FILENAME,
            summary_file=STDOUT_FILENAME,
            summary_patterns=[
                "convergence has been achieved",
                "convergence NOT achieved",
                "bfgs converged",
                "End of BFGS Geometry Optimization",
                r"PWSCF\s+:",
            ],
            summary_tail_patterns=[r"!\s+total energy"],
            # QE 的 UPF 由 pseudo_dir 直接引用，**没有** POTCAR 那种"按清单拼装"的前置步骤；
            # 但有"把上游结构写回 qe.in"这一步（几何内联，没有等价于 POSCAR 的文件）
            prepare=["geometry"] if staged_structure else [],
            geometry=(
                GeometryPatch(
                    source_file=STAGED_INPUT_FILENAMES["structure"],
                    input_file=INPUT_FILENAME,
                    program=geometry_patch_program(),
                )
                if staged_structure
                else None
            ),
            scratch_files=[STDOUT_FILENAME, INPUT_FILENAME],
        )

    # ------------------------------------------------------------ 产物契约

    def evidence_files(self) -> list[str]:
        # 输入文件也在证据里：``calculation``（scf / relax / vc-relax）决定"什么算收敛"，
        # 而 pw.x **不回显** namelist，只能从 qe.in 读。它只有 ~2 KB。
        return [STDOUT_FILENAME, INPUT_FILENAME, ".assayer_status", ".assayer_summary"]

    def fetch_files(self) -> list[str]:
        return [STDOUT_FILENAME, INPUT_FILENAME, ".assayer_status", ".assayer_summary"]

    def fetch_step_files(self, step_name: str) -> list[str]:
        del step_name
        # P5-01 不解析 QE 的 XML/.save：这两类文件体积大且没有解析器，按需 --files 补拉。
        return []

    def required_outputs(self) -> tuple[str, ...]:
        return (STDOUT_FILENAME, INPUT_FILENAME, ".assayer_status")

    def cache_products(self, step_name: str) -> tuple[str, ...]:
        """QE 没有可回放的 CAS 产物（P5-01）。

        下游 QE 步骤要靠 ``<prefix>.save/`` 目录（电荷密度 + 波函数）续算，它是**目录**
        而不是单个文件，与 CAS 的"文件名 → 内容"模型不匹配。要做这件事得先给 CAS
        加目录产物；在它落地之前返回空集，宁可让下游重算，也不要假装能回放。
        """
        del step_name
        return ()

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
        return parse_qe_outputs(outputs, step_id=step_id, cache_key=cache_key)


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _entries_from_parameters(
    parameters: dict[str, Any], material: MaterialSpec
) -> list[PseudoEntry]:
    """从已解析参数还原赝势条目（渲染期不再读索引文件：参数里已经有确定值）。"""
    files = parameters.get("pseudo_files")
    if not isinstance(files, dict) or not files:
        raise PseudoError(
            "参数里没有 pseudo_files：渲染前必须由 resolve_parameters 解析出 UPF 文件名"
        )
    variants = parameters.get("pseudo_variants") or {}
    entries: list[PseudoEntry] = []
    for element in _ordered_elements(material):
        name = files.get(element)
        if not name:
            raise PseudoError(f"pseudo_files 里缺少 {element} 的 UPF 文件名")
        entries.append(
            PseudoEntry(
                element=element,
                name=str(name),
                variant=str((variants or {}).get(element) or "default"),
            )
        )
    return entries


def _material_of(render_doc: dict[str, Any], step: PlanStep) -> MaterialSpec:
    payload = render_doc.get("material")
    if payload is None:
        raise ValueError(f"作业 {step.id} 的 render_doc 缺少材料信息，无法渲染 QE 输入")
    if isinstance(payload, MaterialSpec):
        return payload
    return MaterialSpec.model_validate(payload)


def _ordered_elements(material: MaterialSpec) -> list[str]:
    order: list[str] = []
    for site in material.structure.sites:
        symbol = str(site.specie)
        if symbol not in order:
            order.append(symbol)
    return order


def _starting_magnetizations(material: MaterialSpec) -> list[float]:
    """逐物种的初始磁矩（QE 要 ``[-1, 1]`` 的相对值，符号保留以表达 AFM）。

    来源与 VASP 的 MAGMOM 相同：``site.properties["magmom"]`` 优先，其次
    ``material.magnetic_moments``；按最大绝对磁矩归一化——QE 只接受相对值，
    直接写 μB 数值会被它截断在 ±1（"看起来设了磁矩，其实全是 1"）。
    """
    ordered = _ordered_elements(material)
    if not ordered:
        return []
    totals: dict[str, list[float]] = {element: [] for element in ordered}
    for site in material.structure.sites:
        symbol = str(site.specie)
        explicit = site.properties.get("magmom") if hasattr(site, "properties") else None
        declared = material.magnetic_moments.get(symbol)
        value = explicit if explicit is not None else declared
        totals.setdefault(symbol, []).append(float(value) if value is not None else 0.0)
    averages = [
        sum(totals.get(element, [0.0])) / max(1, len(totals.get(element, [0.0])))
        for element in ordered
    ]
    scale = max((abs(value) for value in averages), default=0.0)
    if scale <= 0.0:
        return []
    return [round(max(-1.0, min(1.0, value / scale)), 6) for value in averages]


def _vacuum_axis(material: MaterialSpec) -> int:
    """真空方向（0/1/2）：取"晶格长度 − 原子投影跨度"最大的轴（与 VASP 侧同口径）。"""
    gaps = _vacuum_gaps(material)
    return gaps.index(max(gaps))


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


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _is_auto(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.lower() == "auto")


def _ceil(value: float) -> float:
    import math

    return float(math.ceil(value))


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"true", "t", ".true.", "1", "yes", "on"}


__all__ = [
    "EV_PER_ANG_IN_RY_PER_BOHR",
    "RESTART_ASSETS",
    "STDOUT_FILENAME",
    "VALIDATORS",
    "KpointsValidationError",  # re-export：调用方捕获 k 网格错误时不必 import 两个模块
    "QEAdapter",
]
