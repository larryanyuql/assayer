"""引擎适配器抽象接口（设计文档 §3.4 ``EngineAdapter``）。

本模块是"引擎 ↔ 平台"交接面的唯一定义处，装着三类东西：

* 数据形状：:class:`RenderOutput`（渲染产物）与 :class:`ValidationContext`
  （校验/渲染用的只读上下文）；
* :class:`EngineAdapter` ABC：引擎必须实现的抽象方法，以及所有引擎语义相同的
  默认实现（证据文件清单、缓存产物、指纹视图等）；
* 共享工具：:func:`sha256_of`、:func:`parameter_value`、:func:`kpoints_fingerprint`。

**任何物理参数都不在这里**——它们来自 ``recipes/*.yaml``（全局判据 1）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.material import MaterialSpec
from assayer.models.plan import Diagnostic, PlanStep
from assayer.models.render_doc import RenderDocument
from assayer.models.result import ConvergenceReport, ParsedResult


class RenderOutput(BaseModel):
    """渲染结果：文件名 → 内容（文本或字节）。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    files: dict[str, str | bytes] = Field(default_factory=dict)
    pseudopotential_hash: str | None = None
    pseudopotentials: dict[str, str] = Field(
        default_factory=dict, description="元素 → 实际使用的 POTCAR 变体名/路径"
    )
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    hashes: dict[str, str] = Field(default_factory=dict, description="文件名 → sha256")

    def add(self, filename: str, content: str | bytes) -> None:
        self.files[filename] = content
        self.hashes[filename] = sha256_of(content)


class ValidationContext(BaseModel):
    """一次校验所需的全部上下文（校验器只读，不改状态）。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    material: MaterialSpec
    step: PlanStep | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    render_doc: dict[str, Any] | None = None
    enmax: dict[str, float] = Field(default_factory=dict, description="元素 → ENMAX (eV)")
    pseudopotentials: dict[str, str] = Field(default_factory=dict)
    platform_limits: dict[str, Any] = Field(default_factory=dict)
    kpoint_density_target: float | None = None


class EngineAdapter(ABC):
    """引擎适配器契约（设计文档 §3.4）。新增 QE/CP2K 只需实现这个接口。

    P5-01 补了两处**接口层**的能力，都是为了让"新增引擎"真的只落在 ``engines/``：

    * :meth:`build_render_document`：渲染骨架由引擎生产。以前由 ``planner/render.py``
      按 ``ENGINE_OUTPUT_FILES`` 一张表造，表里只有 vasp ⇒ 加一个引擎必须改 planner。
    * :meth:`evidence_files` / :meth:`fetch_files` / :meth:`required_outputs` /
      :meth:`cache_products`：**哪些文件能判定、要拉回、能当缓存产物**是引擎事实。
      以前它们是 ``cli/commands/{status,fetch}.py`` 里的常量（``OUTCAR``/``CONVERGENCE`` 行），
      加一个引擎就必须在 cli 里加分支。
    """

    #: 引擎标识（"vasp"），与配方 ``engines:`` 段的键一致
    name: str = ""

    #: 本引擎认可的指纹键（设计文档 §3.2.1 fingerprint_keys）
    supports_fingerprint_keys: ClassVar[set[str]] = set()

    # ------------------------------------------------------------------ 生命周期

    def fingerprint_view(self, parameters: dict[str, Any], keys: Sequence[str]) -> dict[str, Any]:
        """把已解析参数投影成参与 ``cache_key`` 的科学输入视图。

        设计文档 §3.6 / §3.2.1 的 ``fingerprint_keys``：配方声明了哪些键参与
        内容寻址，``cache_key`` 就**只能**看这些键——核数布局（``cores_total`` /
        ``NCORE``）、渲染辅助量（``SYSTEM``）这类运维参数不得影响命中。

        默认实现按"键名大小写不敏感、精确匹配"取参数（``ENCUT`` 与 ``encut``
        等价）；**有别名或复合键的引擎必须覆写**（如 VASP 的
        ``KPOINTS_density``/``LDAU``/``POTCAR_hash`` 各自展开成一组真实参数）。

        缺键语义：**一律写 ``None``，不能省略**——"配方声明了就必须进 cache_key"，
        省略会让"以前没有、后来补上的科学输入"从缓存键里消失（命中旧结果）。
        返回值必须是确定性、可 JSON 序列化的纯结构（不含 pydantic/numpy 对象）。
        """
        index = {str(name).upper(): value for name, value in parameters.items()}
        return {key: index.get(str(key).upper()) for key in keys}

    @abstractmethod
    def required_executables(self) -> list[str]:
        """远端必须具备的可执行名，如 ``["vasp_std", "vasp_gam"]``。"""

    @abstractmethod
    def engine_binary_version(self) -> str | None:
        """探测引擎版本；探测不到返回 ``None``（此时 cache_key 记 ``unknown``）。"""

    @abstractmethod
    def restart_assets(self) -> list[str]:
        """断点续算所需的产物，如 ``["WAVECAR", "CHGCAR"]``。"""

    def is_known_tag(self, name: str) -> bool:
        """这个键是不是**本引擎的**输入标签（VASP 的 INCAR 标签等）。

        给 ``selector/`` 归一大小写用（它不得 import ``engines/``）。默认 ``False``：
        不声明标签表的引擎只是失去"同义大小写归并"，不会算错。
        """
        return False

    # ------------------------------------------------------------------ 规划期

    @abstractmethod
    def resolve_parameters(
        self,
        parameters: dict[str, Any],
        material: MaterialSpec,
        *,
        step_name: str = "",
    ) -> dict[str, Any]:
        """把参数里的 ``auto`` 解析成确定值（ENCUT / NBANDS / NCORE / KPOINTS）。

        解析必须是**纯函数**：同一输入必然得到同一输出，否则 cache_key 不可复现。
        """

    @abstractmethod
    def validate_steps(
        self,
        steps: list[tuple[PlanStep, dict[str, Any]]],
        *,
        material: MaterialSpec,
        must: bool = True,
    ) -> list[Diagnostic]:
        """渲染前的参数校验（设计文档 §3.4 物理校验器）。"""

    @abstractmethod
    def build_render_document(
        self,
        *,
        recipe_id: str,
        recipe_version: str,
        step_name: str,
        parameters: dict[str, Any],
        material: MaterialSpec,
    ) -> RenderDocument:
        """为这一步搭出**渲染骨架**（要出哪几个文件、每个文件由哪些截面组成）。

        骨架随 ``PlanStep.extra["render_doc"]`` 落盘，``render()`` 再把它填成正文。
        planner 只负责调用与保存，不再知道任何引擎的文件名或截面名。
        """

    # ------------------------------------------------------------------ 渲染期

    @abstractmethod
    def render(self, step: PlanStep, context: ValidationContext) -> RenderOutput:
        """把 ``PlanStep.extra["render_doc"]`` 渲染成具体文件内容。

        渲染产物里**必须**包含 ``assayer.job.json``（见
        :mod:`assayer.models.jobspec`）：平台层据此生成提交脚本，否则它无迹可循。
        """

    # ------------------------------------------------------------------ 验收期

    #: 判定/轮询要拉回的关键文件（``status --poll``）。默认只要心跳。
    def evidence_files(self) -> list[str]:
        return [".assayer_status"]

    #: ``fetch`` 默认拉回的产物（基础清单）。
    def fetch_files(self) -> list[str]:
        return [".assayer_status", ".assayer_summary"]

    #: 按步骤名追加的产物（能带步的 EIGENVAL 之类），默认不加。
    def fetch_step_files(self, step_name: str) -> list[str]:
        del step_name
        return []

    #: 缺了就不能判定的文件（缺失时**拒绝判定**，不拿半个输出下结论）。
    def required_outputs(self) -> tuple[str, ...]:
        return (".assayer_status",)

    #: 可以进 CAS ``outputs/`` 供给下游回放的产物（P3-01 未决项 2），默认没有。
    def cache_products(self, step_name: str) -> tuple[str, ...]:
        del step_name
        return ()

    @abstractmethod
    def convergence_evidence(self, outputs: Mapping[str, str | bytes]) -> ConvergenceReport:
        """三源交叉判定（全局判据 3）：只看单一来源视为未完成。"""

    @abstractmethod
    def parse(
        self,
        outputs: Mapping[str, str | bytes],
        *,
        step_id: str = "",
        cache_key: str = "",
    ) -> ParsedResult:
        """把原始输出解析成结构化结果（``converged=False`` 时不许写结果库）。"""


def sha256_of(content: str | bytes) -> str:
    import hashlib

    payload = content.encode("utf-8") if isinstance(content, str) else content
    return hashlib.sha256(payload).hexdigest()


def parameter_value(parameters: Mapping[str, Any], name: str) -> Any:
    """大小写不敏感地取一个已解析参数（取不到返回 ``None``）。

    引擎参数空间里同一个科学输入的键名大小写是历史包袱（配方模板常写大写
    ``ENCUT``，平台偏好写小写 ``ediffg``，planner 的归一只覆盖 INCAR 标签），
    指纹投影必须把 ``ENCUT``/``encut`` 视为同一个键，否则换个写法就会换
    ``cache_key``。
    """
    upper = name.upper()
    for key, value in parameters.items():
        if str(key).upper() == upper:
            return value
    return None


#: ``kpoints_*`` 采样参数在指纹里的规范键序（缺键写 ``None``；其余 ``kpoints_*``
#: 追加在末尾）。``kpoints_effective_density`` 是从网格推导出来的运维量，不参与。
_KPOINT_FINGERPRINT_KEYS: tuple[str, ...] = (
    "kpoints_grid",
    "kpoints_scheme",
    "kpoints_density",
    "kpoints_line_density",
    "kpoints_path",
    "kpoints_shift",
    "kpoints_gamma_centered",
    "kpoints_center_point",
    "kpoints_radius",
    "kpoints_spacing",
)
_KPOINT_FINGERPRINT_EXCLUDED: frozenset[str] = frozenset({"kpoints_effective_density"})


def kpoints_fingerprint(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """把**全部** ``kpoints_*`` 采样参数投影成确定性视图（P-2 修复项）。

    ``fingerprint_keys`` 里的 ``KPOINTS_density`` 是"k 点采样"的统称：网格不是
    唯一输入——线模式的 ``line_density``/``path``、patch 的 ``center_point``/
    ``radius``/``spacing``、显式网格的 ``shift`` 都会改变物理结果。只投影
    ``{grid, scheme}`` 会让"线密度 60→120"命中旧缓存（审查报告 P-2）。

    缺键一律写 ``None``（保证"配方声明了就进 cache_key"）；键名统一小写
    ``kpoints_*``，先规范键序、再按字典序追加其它 ``kpoints_*`` 参数，结果
    确定且可 JSON 序列化。
    """
    found: dict[str, Any] = {}
    for key, value in parameters.items():
        name = str(key).lower()
        if not name.startswith("kpoints_") or name in _KPOINT_FINGERPRINT_EXCLUDED:
            continue
        found.setdefault(name, value)
    view: dict[str, Any] = {name: found.get(name) for name in _KPOINT_FINGERPRINT_KEYS}
    for name in sorted(found):
        if name not in view:
            view[name] = found[name]
    return view
