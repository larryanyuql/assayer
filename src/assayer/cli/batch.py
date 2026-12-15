"""``assayer batch`` 的批量展开（P4-01 批量入口，设计文档 §3.1 C）。

职责边界（P4 拆得很细，别越界）：

* **本模块**：把「批量材料 + 请求模板」展开成**请求列表**——读结构文件
  （``materials:`` 的 glob/目录/列表）、按查询条件筛 Materials Project 的**本地
  summary 导出**（``materials_project: query``）、套用请求模板、按结构指纹去重、
  逐条记录跳过与失败原因。
* ``cli/commands/batch.py``：``batch expand`` 打印/落盘请求列表；``batch plan``
  逐条走已有的 ``Planner`` 并写批次清单。
* ``cli/commands/batch_run.py``：``batch run``——并行配额（:class:`JobBudget` /
  :func:`decide_submission`）与 ``on_error`` 策略（P4-02）。
* **不在这里**：结果汇总与看板（P4-03）、分级筛选工作流（P4-04）。本模块只放
  **批量域的纯逻辑**（展开、配额算术、运行 id、清单载荷），不碰 SQLite/远端。

**分级筛选（P4-04）复用同一次展开**：``batch.workflow:`` 指向一份工作流文档
（``assayer.workflow/1``）时，本模块照常展开材料、平台与策略，只是**不再有批次级的
``calculations``**——每阶段算什么由工作流文档声明（审批看 :mod:`assayer.cli.workflow`）。
``batch expand/plan/run`` 遇到这种批次会明确拒绝并指向 ``assayer workflow``，
免得"配了工作流却按平铺批次跑"这种静默降级。

**为什么放在 ``cli/``**：它要同时读文件、造 ``models`` 对象、套 ``config`` 路径，
正是组合根的活；放进 ``selector/``/``planner/`` 会把下层拉进 IO 依赖（设计文档 §2.1）。

**"单条坏材料不拖垮整批"**：结构文件读不出来、MP 条目缺字段、glob 没匹配到，
都只记进 ``failures``/``skipped`` 并继续——批量入口的第一件事是让 100 条里的
99 条能跑起来。真正"按策略停止"是 ``batch run`` 的 ``on_error``（P4-02）。
"""

from __future__ import annotations

import glob as globlib
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from assayer.cli.common import (
    InputError,
    apply_material_properties,
    calculations_from_document,
    request_from_document,
)
from assayer.cli.context import AppContext
from assayer.models.calc import CalcSpec, Request
from assayer.models.material import MaterialSpec, Metallicity, Source
from assayer.models.plan import ExecutionPlan
from assayer.models.platform import PlatformSpec
from assayer.planner.plan import Planner

#: 请求列表（``batch expand --json / --out``）的 schema
EXPAND_SCHEMA = "assayer.batch.expand/1"
#: 批次清单（``batch plan`` / ``batch run``）的 schema
MANIFEST_SCHEMA = "assayer.batch.manifest/1"

_ALLOWED_BATCH_KEYS = {
    "materials",
    "materials_project",
    "template",
    "calculations",
    "workflow",
    "platform",
    "material_properties",
    "policy",
    "keep_duplicates",
}
_ALLOWED_POLICY_KEYS = {"max_parallel_jobs", "on_error"}
#: ``policy.on_error`` 的取值：``continue`` = 单条失败只记录、继续下一条；
#: ``stop`` = 失败后不再提交后续条目（已提交的作业不撤回）。P4-02 在 ``batch run`` 里执行。
ON_ERROR_CHOICES = ("continue", "stop")

#: ``materials:`` 指向目录时认哪些**后缀**（小写比较；其余文件忽略，且不报错）。
#: C-4：以前用的是 glob 模式表（``*.cif``/``*.CIF``/``*.vasp``/``*.poscar``…），
#: 于是漏了 ``.VASP``/``.mcif``/``.contcar``；而且 Windows 的 glob 不区分大小写、
#: POSIX 区分——同一份批次在两类机器上会静默算出不同的材料数。现在统一按
#: ``path.suffix.lower()`` 判定，大小写不敏感。
_DIRECTORY_SUFFIXES: frozenset[str] = frozenset({".cif", ".mcif", ".vasp", ".poscar", ".contcar"})

#: 没有后缀、按**文件名前缀**认的结构文件（VASP 惯例：``POSCAR``/``CONTCAR``、
#: ``POSCAR_Si``、``CONTCAR_relaxed``…）。大小写不敏感。
_DIRECTORY_NAME_PREFIXES = ("POSCAR", "CONTCAR")

#: ``materials_project.query`` 支持的过滤键（拼错的键必须报错，不能静默放行）
_MP_QUERY_KEYS = {
    "material_ids",
    "formula",
    "chemsys",
    "elements_all",
    "elements_any",
    "exclude_elements",
    "is_metal",
    "band_gap_min",
    "band_gap_max",
    "min_sites",
    "max_sites",
    "limit",
}


class _MissingField(RuntimeError):
    """MP 条目缺少某个过滤条件需要的字段（记成 failure，不猜）。"""


@dataclass(frozen=True)
class BatchPolicy:
    """批量调度策略：并行配额（作业数上限）与单条失败后的处置（P4-02 执行）。"""

    max_parallel_jobs: int | None = None
    on_error: str = "continue"

    def as_dict(self) -> dict[str, Any]:
        return {"max_parallel_jobs": self.max_parallel_jobs, "on_error": self.on_error}


@dataclass(frozen=True)
class MaterialEntry:
    """一条已展开的材料（批量入口的最小单位）。"""

    entry_id: str
    material: MaterialSpec
    source: str
    source_path: str
    properties: dict[str, Any] = field(default_factory=dict)
    fingerprint: str = ""

    @property
    def formula(self) -> str:
        return self.material.reduced_formula

    @property
    def num_sites(self) -> int:
        return self.material.num_sites


@dataclass(frozen=True)
class BatchSkip:
    """有意跳过（去重、MP 条目没有结构）——不算失败，但必须可查。"""

    source: str
    reason: str
    detail: str


@dataclass(frozen=True)
class BatchFailure:
    """展开失败（读不出结构、glob 没匹配、缺字段）——单条失败不中断整批。"""

    source: str
    reason: str
    detail: str


@dataclass(frozen=True)
class _Draft:
    """展开过程中的半成品材料（还没定 id、还没去重）。"""

    entry_id: str
    material: MaterialSpec
    source: str
    source_path: str
    properties: dict[str, Any]


@dataclass
class BatchExpansion:
    """一次批量展开的完整结果（请求列表由 :meth:`requests` 惰性构造）。"""

    batch_file: Path
    batch_id: str
    template_path: Path | None
    template_document: dict[str, Any]
    calculations: list[CalcSpec]
    platform: str | None
    policy: BatchPolicy
    material_properties: dict[str, Any]
    entries: list[MaterialEntry]
    skipped: list[BatchSkip]
    failures: list[BatchFailure]
    warnings: list[str]
    counts: dict[str, Any]
    #: 批次用的是分级筛选工作流（P4-04）时指向那份工作流文档；平铺批次为 ``None``
    workflow_path: Path | None = None

    @property
    def is_workflow(self) -> bool:
        return self.workflow_path is not None

    def requests(self, *, platform: str | None = None) -> list[tuple[MaterialEntry, Request]]:
        """展开成 ``(材料条目, Request)``；平台优先级：CLI > batch > 模板。"""
        workflow_path = self.workflow_path
        if workflow_path is not None:
            raise InputError(
                f"{self.batch_file.name} 用的是分级工作流 {workflow_path.name}："
                "每个阶段算什么由工作流文档决定，没有「一份」批次级请求可展开"
                "（用 `assayer workflow plan/run`）"
            )
        resolved_platform = platform or self.platform
        pairs: list[tuple[MaterialEntry, Request]] = []
        for entry in self.entries:
            request = request_from_document(
                self.template_document,
                label=f"{self.batch_file.name}（材料 {entry.entry_id}）",
                base_dir=self.batch_file.parent,
                platform=resolved_platform,
                material=entry.material,
            )
            pairs.append((entry, request))
        return pairs


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def load_batch(path: str | Path, *, keep_duplicates: bool = False) -> BatchExpansion:
    """读取批量文件并展开材料（不规划、不提交、不连任何远端）。"""
    batch_file = Path(path)
    if not batch_file.is_file():
        raise InputError(f"批量文件不存在：{batch_file}")
    try:
        document = yaml.safe_load(batch_file.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise InputError(f"{batch_file} 的 YAML 语法错误：{exc}") from exc
    if not isinstance(document, dict):
        raise InputError(f"{batch_file} 的顶层必须是映射")

    if "batch" not in document:
        raise InputError(
            f"{batch_file} 缺少 batch: 段（设计文档 §3.1 C；示例见 examples/batch_si.yaml）"
        )
    extra_top = set(document) - {"batch"}
    if extra_top:
        raise InputError(
            f"{batch_file} 顶层只允许 batch: 段，多了 {sorted(extra_top)}"
            "——materials/template/policy 都要写在 batch: 里面"
        )
    block = document["batch"]
    if not isinstance(block, dict):
        raise InputError(f"{batch_file} 的 batch: 段必须是映射")
    unknown = set(block) - _ALLOWED_BATCH_KEYS
    if unknown:
        raise InputError(
            f"{batch_file} 的 batch: 段里有未知键 {sorted(unknown)}；"
            f"支持：{sorted(_ALLOWED_BATCH_KEYS)}"
        )

    base_dir = batch_file.parent
    warnings: list[str] = []
    workflow_path = _workflow_block(block, batch_file)
    if workflow_path is not None:
        # 分级筛选批次：材料/平台/策略照常展开，阶段内容由工作流文档声明
        template_document: dict[str, Any] = {}
        template_path: Path | None = None
        calculations: list[CalcSpec] = []
    else:
        template_document, template_path = _load_template(block, batch_file, warnings)
        calculations = calculations_from_document(
            template_document, label=str(template_path or batch_file)
        )
    platform = _platform_name(block.get("platform"))
    policy = _parse_policy(block.get("policy"))
    material_properties = _parse_properties(
        block.get("material_properties"), label="material_properties"
    )
    keep_flag = block.get("keep_duplicates", False)
    if not isinstance(keep_flag, bool):
        raise InputError("batch.keep_duplicates 必须是 true/false")
    keep = keep_flag or keep_duplicates

    drafts: list[_Draft] = []
    skipped: list[BatchSkip] = []
    failures: list[BatchFailure] = []
    counts: dict[str, Any] = {}

    if block.get("materials") is not None:
        if isinstance(block["materials"], (list, tuple)) and not block["materials"]:
            raise InputError("batch.materials 是空列表：至少给一个路径/glob/目录")
        path_drafts, path_skips, path_failures = _expand_path_materials(
            block["materials"], base_dir=base_dir, defaults=material_properties
        )
        drafts.extend(path_drafts)
        skipped.extend(path_skips)
        failures.extend(path_failures)
        counts["materials"] = {
            "considered": len(path_drafts) + len(path_failures),
            "expanded": len(path_drafts),
        }

    if block.get("materials_project") is not None:
        mp_drafts, mp_skips, mp_failures, mp_counts = _expand_materials_project(
            block["materials_project"], base_dir=base_dir, defaults=material_properties
        )
        drafts.extend(mp_drafts)
        skipped.extend(mp_skips)
        failures.extend(mp_failures)
        counts["materials_project"] = mp_counts

    if block.get("materials") is None and block.get("materials_project") is None:
        raise InputError(
            f"{batch_file} 的 batch: 段没有材料来源：请给 materials:（glob/目录/列表）"
            "或 materials_project:（本地 summary 导出 + query）"
        )

    entries, duplicates = _finalize(drafts, keep_duplicates=keep)
    skipped.extend(duplicates)
    counts["entries"] = len(entries)
    counts["skipped"] = len(skipped)
    counts["failed"] = len(failures)

    batch_id = _batch_id(batch_file, entries, calculations, platform)
    if not entries:
        warnings.append("这一批没有展开出任何材料：先看 failures（每条都带具体原因）")

    return BatchExpansion(
        batch_file=batch_file,
        batch_id=batch_id,
        template_path=template_path,
        template_document=template_document,
        calculations=calculations,
        platform=platform,
        policy=policy,
        material_properties=material_properties,
        entries=entries,
        skipped=skipped,
        failures=failures,
        warnings=warnings,
        counts=counts,
        workflow_path=workflow_path,
    )


# ---------------------------------------------------------------------------
# 模板与策略
# ---------------------------------------------------------------------------


def _workflow_block(block: dict[str, Any], batch_file: Path) -> Path | None:
    """``batch.workflow:`` → 工作流文件路径（P4-04）。

    与 ``template:`` / ``calculations:`` **互斥**：平铺批次说"每个材料算这些"，
    分级工作流说"先算这些、筛掉一部分、再算那些"——两种权威同时存在时，
    谁覆盖谁都是猜的，所以直接拒绝。
    """
    raw = block.get("workflow")
    if raw is None:
        return None
    if "template" in block or "calculations" in block:
        raise InputError(
            "batch: 里 workflow: 与 template:/calculations: 只能给一个——"
            "阶段自己声明每一步算什么，再叠一份批次级请求文档就有两个权威"
            "（把计算写进工作流文档的 stages[].calculations）"
        )
    path = _resolve(raw, batch_file.parent)
    if not path.is_file():
        raise InputError(f"工作流文件不存在：{path}")
    return path


def refuse_workflow_batch(expansion: BatchExpansion, *, command: str) -> None:
    """平铺批次命令遇到分级工作流批次时明确拒绝（不静默降级成一次性跑完）。"""
    workflow_path = expansion.workflow_path
    if workflow_path is None:
        return
    raise InputError(
        f"{command} 不执行分级筛选：这份批次用的是工作流 {workflow_path.name}"
        f"（阶段 + 筛选规则 + 升级）。请用 "
        f"`assayer workflow plan {expansion.batch_file}` 审查阶段与粗筛参数，"
        f"或 `assayer workflow run {expansion.batch_file}` 执行"
    )


def _load_template(
    block: dict[str, Any], batch_file: Path, warnings: list[str]
) -> tuple[dict[str, Any], Path | None]:
    has_template = "template" in block
    has_inline = "calculations" in block
    if has_template and has_inline:
        raise InputError(
            "batch: 里的 template: 与 calculations: 只能给一个（模板本身就是一份请求文档）"
        )
    if not has_template and not has_inline:
        raise InputError(
            "batch: 缺少 template:/calculations:/workflow:——批量入口必须知道「每个材料算什么」"
            "（template 指向一份请求 YAML，其 material 段会被逐条覆盖；"
            "分级筛选则用 workflow: 指向一份工作流文档，见 `assayer workflow run`）"
        )
    if has_inline:
        return {"calculations": block["calculations"]}, None

    template_path = _resolve(block["template"], batch_file.parent)
    if not template_path.is_file():
        raise InputError(f"批量模板不存在：{template_path}")
    try:
        document = yaml.safe_load(template_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise InputError(f"{template_path} 的 YAML 语法错误：{exc}") from exc
    if not isinstance(document, dict):
        raise InputError(f"{template_path} 的顶层必须是映射")
    if "calculations" not in document:
        raise InputError(f"批量模板 {template_path} 缺少 calculations 段")
    if "material" in document:
        warnings.append(
            f"模板 {template_path.name} 里的 material 段被忽略：批量材料来自 materials/materials_project"
        )
        document = {key: value for key, value in document.items() if key != "material"}
    return document, template_path


def _platform_name(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        raw = raw.get("name")
    if not isinstance(raw, str) or not raw.strip():
        raise InputError("batch.platform 必须是平台名（字符串）")
    return raw.strip()


def _parse_policy(raw: Any) -> BatchPolicy:
    if raw is None:
        return BatchPolicy()
    if not isinstance(raw, dict):
        raise InputError("batch.policy 必须是映射（max_parallel_jobs / on_error）")
    unknown = set(raw) - _ALLOWED_POLICY_KEYS
    if unknown:
        raise InputError(
            f"batch.policy 里有未知键 {sorted(unknown)}；支持：{sorted(_ALLOWED_POLICY_KEYS)}"
            "——单条请求的 accuracy/functional 等写在模板的 calculations[i].policy 里"
        )
    parallel = raw.get("max_parallel_jobs")
    if parallel is not None and (
        isinstance(parallel, bool) or not isinstance(parallel, int) or parallel < 1
    ):
        raise InputError("batch.policy.max_parallel_jobs 必须是 ≥1 的整数")
    on_error = str(raw.get("on_error") or "continue")
    if on_error not in ON_ERROR_CHOICES:
        raise InputError(
            f"batch.policy.on_error 只能是 {list(ON_ERROR_CHOICES)}，得到 {on_error!r}"
        )
    return BatchPolicy(max_parallel_jobs=parallel, on_error=on_error)


def _parse_properties(raw: Any, *, label: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise InputError(f"batch.{label} 必须是映射（material.properties 的同一套字段）")
    return dict(raw)


# ---------------------------------------------------------------------------
# materials: 路径来源
# ---------------------------------------------------------------------------


def _expand_path_materials(
    raw: Any, *, base_dir: Path, defaults: dict[str, Any]
) -> tuple[list[_Draft], list[BatchSkip], list[BatchFailure]]:
    drafts: list[_Draft] = []
    failures: list[BatchFailure] = []
    for item in _as_list(raw):
        pattern, entry_id, entry_properties = _path_item(item)
        matches = _expand_pattern(pattern, base_dir)
        if not matches:
            failures.append(
                BatchFailure(
                    source=pattern,
                    reason="no_match",
                    detail=f"没有匹配到任何文件（相对 {base_dir} 解析；目录只认结构文件名）",
                )
            )
            continue
        for path in matches:
            try:
                material, source = _load_structure(path)
            except Exception as exc:
                failures.append(
                    BatchFailure(
                        source=str(path),
                        reason="unreadable",
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue
            properties = {**defaults, **entry_properties}
            drafts.append(
                _Draft(
                    entry_id=entry_id or path.stem,
                    material=apply_material_properties(material, properties),
                    source=source,
                    source_path=str(path),
                    properties=properties,
                )
            )
    return drafts, [], failures


def _path_item(item: Any) -> tuple[str, str | None, dict[str, Any]]:
    """规范化 ``materials:`` 的一项：``str`` 或 ``{path|glob, id?, properties?}``。"""
    if isinstance(item, str):
        return item, None, {}
    if not isinstance(item, dict):
        raise InputError("materials 的每一项必须是路径字符串或 {path, id, properties} 映射")
    unknown = set(item) - {"path", "glob", "id", "properties"}
    if unknown:
        raise InputError(
            f"materials 条目里有未知键 {sorted(unknown)}；支持：path/glob/id/properties"
        )
    pattern = item.get("path", item.get("glob"))
    if not isinstance(pattern, str) or not pattern.strip():
        raise InputError("materials 条目缺少 path（或 glob）")
    entry_id = item.get("id")
    if entry_id is not None and (not isinstance(entry_id, str) or not entry_id.strip()):
        raise InputError("materials 条目的 id 必须是非空字符串")
    properties = _parse_properties(item.get("properties"), label="materials[].properties")
    return pattern, (entry_id.strip() if entry_id else None), properties


def _expand_pattern(pattern: str, base_dir: Path) -> list[Path]:
    """把 ``materials:`` 的一项展开成结构文件列表（排序固定，便于复现）。

    * 目录：只认 :data:`_DIRECTORY_SUFFIXES` 的后缀（**大小写不敏感**，C-4）与
      ``POSCAR*``/``CONTCAR*`` 命名的文件（其余文件忽略，不报错）；
    * glob：``glob.glob`` 语义（支持 ``**``），相对路径按**批量文件所在目录**解析；
    * 单文件：等价于"没有通配符的 glob"。
    """
    candidate = Path(pattern)
    target = candidate if candidate.is_absolute() else base_dir / candidate
    if target.is_dir():
        paths = [item for item in target.iterdir() if _is_directory_structure(item)]
    elif candidate.is_absolute():
        paths = [Path(m) for m in globlib.glob(str(candidate), recursive=True)]
    else:
        paths = [
            base_dir / m for m in globlib.glob(pattern, root_dir=str(base_dir), recursive=True)
        ]

    unique = {p.resolve() for p in paths if p.is_file()}
    return sorted(unique, key=lambda p: str(p).lower())


def _is_directory_structure(path: Path) -> bool:
    """目录扫描认得的结构文件（C-4）：后缀小写归一，或 ``POSCAR*``/``CONTCAR*`` 命名。"""
    if not path.is_file():
        return False
    name = path.name.upper()
    if name.startswith(_DIRECTORY_NAME_PREFIXES):
        return True
    return path.suffix.lower() in _DIRECTORY_SUFFIXES


def _load_structure(path: Path) -> tuple[MaterialSpec, str]:
    """按后缀/文件名读结构；**不猜**——后缀不认识就报错，让用户改文件名。"""
    suffix = path.suffix.lower()
    name = path.name.upper()
    if suffix in {".cif", ".mcif"}:
        return MaterialSpec.from_cif(str(path)), "cif"
    if suffix in {".vasp", ".poscar", ".contcar"} or name.startswith(("POSCAR", "CONTCAR")):
        return MaterialSpec.from_poscar(str(path)), "poscar"
    raise InputError(
        f"{path.name} 的后缀不在支持范围：用 .cif/.CIF/.vasp/.poscar/.POSCAR，"
        "或用 POSCAR*/CONTCAR* 命名"
    )


# ---------------------------------------------------------------------------
# materials_project: 本地 summary 导出 + 查询
# ---------------------------------------------------------------------------


def _expand_materials_project(
    raw: Any, *, base_dir: Path, defaults: dict[str, Any]
) -> tuple[list[_Draft], list[BatchSkip], list[BatchFailure], dict[str, Any]]:
    if not isinstance(raw, dict):
        raise InputError("materials_project 必须是映射（summary: <文件> + query: {...}）")
    unknown = set(raw) - {"summary", "query"}
    if unknown:
        raise InputError(f"materials_project 里有未知键 {sorted(unknown)}；支持：summary/query")
    summary_value = raw.get("summary")
    if not summary_value:
        raise InputError(
            "materials_project 缺少 summary:——P4-01 读的是**本地**的 MP summary 导出"
            "（JSON）；直接调 MP API 需要联网与 API key，不在本任务范围"
        )
    summary_path = _resolve(summary_value, base_dir)
    if not summary_path.is_file():
        raise InputError(f"MP summary 文件不存在：{summary_path}")
    try:
        document = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InputError(f"{summary_path} 不是合法 JSON：{exc}") from exc

    items = document.get("materials") if isinstance(document, dict) else document
    if not isinstance(items, list):
        raise InputError(
            f"{summary_path} 的顶层必须是列表，或含 materials 列表的映射（MP summary 导出的两种形态）"
        )
    query = _parse_mp_query(raw.get("query"))

    drafts: list[_Draft] = []
    skipped: list[BatchSkip] = []
    failures: list[BatchFailure] = []
    filtered = 0
    truncated = 0
    for index, item in enumerate(items):
        source = f"{summary_path.name}#[{index}]"
        if not isinstance(item, dict):
            failures.append(
                BatchFailure(source=source, reason="invalid_entry", detail="条目不是映射")
            )
            continue
        material_id = item.get("material_id")
        source = f"{summary_path.name}#[{index}]" + (f" {material_id}" if material_id else "")
        structure = None
        try:
            raw_structure = item.get("structure")
            if isinstance(raw_structure, dict):
                structure = _structure_from_dict(raw_structure)
        except Exception as exc:
            failures.append(
                BatchFailure(
                    source=source, reason="unreadable", detail=f"{type(exc).__name__}: {exc}"
                )
            )
            continue
        try:
            if not _mp_matches(item, query, structure):
                filtered += 1
                continue
        except _MissingField as exc:
            failures.append(BatchFailure(source=source, reason="missing_field", detail=str(exc)))
            continue
        if structure is None:
            skipped.append(
                BatchSkip(
                    source=source,
                    reason="no_structure",
                    detail="条目没有 structure 字段（summary 未带结构），无法生成请求",
                )
            )
            continue
        properties = {**defaults, **_mp_properties(item)}
        metadata = _mp_metadata(item)
        material = MaterialSpec.from_structure(
            structure,
            source=Source.MP_ID,
            source_path=str(summary_path),
            metadata=metadata,
        )
        drafts.append(
            _Draft(
                entry_id=str(material_id or f"mp-{index}"),
                material=apply_material_properties(material, properties),
                source="mp_id",
                source_path=str(summary_path),
                properties=properties,
            )
        )

    limit = query.get("limit")
    if limit is not None and len(drafts) > limit:
        truncated = len(drafts) - limit
        drafts = drafts[:limit]

    counts = {
        "summary": str(summary_path),
        "considered": len(items),
        "matched": len(drafts) + truncated,
        "filtered_out": filtered,
        "skipped_no_structure": len(skipped),
        "truncated": truncated,
        "limit": limit,
    }
    return drafts, skipped, failures, counts


def _structure_from_dict(payload: dict[str, Any]) -> Any:
    """MP summary 里的 ``structure`` 是 pymatgen 的 ``as_dict()`` 形式。"""
    from pymatgen.core import Structure

    return Structure.from_dict(payload)


def _parse_mp_query(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise InputError("materials_project.query 必须是映射")
    unknown = set(raw) - _MP_QUERY_KEYS
    if unknown:
        raise InputError(
            f"materials_project.query 里有未知键 {sorted(unknown)}；"
            f"支持：{sorted(_MP_QUERY_KEYS)}（拼错的键不会被静默忽略）"
        )
    query = dict(raw)
    for key in ("material_ids", "elements_all", "elements_any", "exclude_elements"):
        if key in query:
            value = query[key]
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise InputError(f"query.{key} 必须是字符串或字符串列表")
            # 元素符号统一成 "Si"/"Fe" 形态：用户写 "si" 也要能命中（但只做大小写归一，
            # 不做元素周期表校验——不认识的符号只会匹配不到，不会被悄悄改成别的元素）
            query[key] = [_element_token(v) for v in value if v.strip()]
    if "formula" in query and (
        not isinstance(query["formula"], str) or not query["formula"].strip()
    ):
        raise InputError("query.formula 必须是非空字符串（约化式，如 SiO2）")
    if "chemsys" in query and (
        not isinstance(query["chemsys"], str) or not query["chemsys"].strip()
    ):
        raise InputError("query.chemsys 必须是非空字符串（如 Si-O）")
    for key in ("band_gap_min", "band_gap_max"):
        if key in query and (
            isinstance(query[key], bool) or not isinstance(query[key], (int, float))
        ):
            raise InputError(f"query.{key} 必须是数值（eV）")
    for key in ("min_sites", "max_sites", "limit"):
        if key in query and (
            isinstance(query[key], bool) or not isinstance(query[key], int) or query[key] < 1
        ):
            raise InputError(f"query.{key} 必须是 ≥1 的整数")
    if "is_metal" in query and not isinstance(query["is_metal"], bool):
        raise InputError("query.is_metal 必须是 true/false")
    return query


def _mp_matches(item: dict[str, Any], query: dict[str, Any], structure: Any) -> bool:
    """按查询条件判定一条 MP 条目（``structure`` 可能为 None）。"""
    material_ids = query.get("material_ids")
    if material_ids is not None:
        material_id = item.get("material_id")
        if material_id is None:
            raise _MissingField("条目缺少 material_id，无法按 material_ids 过滤")
        if str(material_id) not in set(material_ids):
            return False

    if "is_metal" in query:
        if item.get("is_metal") is None:
            raise _MissingField("条目缺少 is_metal 字段，无法按 is_metal 过滤")
        if bool(item["is_metal"]) != bool(query["is_metal"]):
            return False

    if "band_gap_min" in query or "band_gap_max" in query:
        gap = item.get("band_gap")
        if not isinstance(gap, (int, float)) or isinstance(gap, bool):
            raise _MissingField("条目缺少数值型 band_gap，无法按 band_gap 过滤")
        if "band_gap_min" in query and gap < float(query["band_gap_min"]):
            return False
        if "band_gap_max" in query and gap > float(query["band_gap_max"]):
            return False

    needs_elements = any(
        key in query for key in ("chemsys", "elements_all", "elements_any", "exclude_elements")
    )
    elements: set[str] = set()
    if needs_elements:
        elements = _mp_elements(item, structure)
        if "elements_all" in query and not set(query["elements_all"]) <= elements:
            return False
        if "elements_any" in query and not (set(query["elements_any"]) & elements):
            return False
        if "exclude_elements" in query and (set(query["exclude_elements"]) & elements):
            return False
        if "chemsys" in query:
            wanted = {token for token in str(query["chemsys"]).split("-") if token.strip()}
            wanted = {_element_token(token) for token in wanted}
            if wanted != elements:
                return False

    if "formula" in query:
        formula = item.get("formula_pretty")
        if formula is None and structure is not None:
            formula = structure.composition.reduced_formula
        if formula is None:
            raise _MissingField("条目缺少 formula_pretty 且没有 structure，无法按 formula 过滤")
        if _normalize_formula(str(formula)) != _normalize_formula(str(query["formula"])):
            return False

    if "min_sites" in query or "max_sites" in query:
        nsites = item.get("nsites")
        if nsites is None and structure is not None:
            nsites = len(structure)
        if not isinstance(nsites, int):
            raise _MissingField("条目缺少 nsites 且没有 structure，无法按位点数过滤")
        if "min_sites" in query and nsites < int(query["min_sites"]):
            return False
        if "max_sites" in query and nsites > int(query["max_sites"]):
            return False
    return True


def _mp_elements(item: dict[str, Any], structure: Any) -> set[str]:
    raw = item.get("elements")
    if isinstance(raw, (list, tuple)) and raw:
        return {_element_token(str(element)) for element in raw}
    if structure is not None:
        return {_element_token(str(site.specie)) for site in structure}
    raise _MissingField("条目既没有 elements 也没有 structure，无法做元素过滤")


def _element_token(value: str) -> str:
    token = value.strip()
    return token[:1].upper() + token[1:].lower() if token else token


def _normalize_formula(value: str) -> str:
    return "".join(value.split())


def _mp_properties(item: dict[str, Any]) -> dict[str, Any]:
    """从 MP 条目映射出材料性质（**只做提示**，不参与计算参数的任何决定）。"""
    properties: dict[str, Any] = {}
    if isinstance(item.get("is_metal"), bool):
        properties["metallicity"] = (
            Metallicity.METAL.value if item["is_metal"] else Metallicity.SEMICONDUCTOR.value
        )
    gap = item.get("band_gap")
    if isinstance(gap, (int, float)) and not isinstance(gap, bool):
        properties["band_gap_ev"] = float(gap)
    return properties


def _mp_metadata(item: dict[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for source_key, target_key in (
        ("material_id", "material_id"),
        ("formula_pretty", "formula_pretty"),
        ("chemsys", "chemsys"),
        ("is_stable", "is_stable"),
        ("theoretical", "theoretical"),
    ):
        if item.get(source_key) is not None:
            metadata[target_key] = item[source_key]
    return metadata


# ---------------------------------------------------------------------------
# 去重与命名
# ---------------------------------------------------------------------------


def _finalize(
    drafts: list[_Draft], *, keep_duplicates: bool
) -> tuple[list[MaterialEntry], list[BatchSkip]]:
    used: dict[str, int] = {}
    seen: dict[str, str] = {}
    entries: list[MaterialEntry] = []
    skipped: list[BatchSkip] = []
    for draft in drafts:
        fingerprint = draft.material.fingerprint()
        # 去重键用**内容指纹**（结构 + 磁序/磁矩/金属性/带隙/vdW/电荷态），不是结构指纹：
        # 同一个 POSCAR 的 FM 与 AFM、metal 与 semiconductor 是两条不同的科学问题，
        # 用结构指纹去重会把其中一条**静默丢掉**（那条计算永远不会发生）。阶段审查
        # 的 D1 就是这条；决策记录里原本写的就是"内容指纹"。
        content_key = draft.material.content_fingerprint()
        base = _slug(draft.entry_id)
        count = used.get(base, 0) + 1
        used[base] = count
        entry_id = base if count == 1 else f"{base}-{count}"
        if not keep_duplicates and content_key in seen:
            skipped.append(
                BatchSkip(
                    source=draft.source_path,
                    reason="duplicate",
                    detail=f"与 {seen[content_key]} 的内容指纹相同（--keep-duplicates 可保留）",
                )
            )
            continue
        seen.setdefault(content_key, entry_id)
        entries.append(
            MaterialEntry(
                entry_id=entry_id,
                material=draft.material,
                source=draft.source,
                source_path=draft.source_path,
                properties=draft.properties,
                fingerprint=fingerprint,
            )
        )
    return entries, skipped


def _slug(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_." else "_" for char in value)
    return cleaned.strip("._") or "material"


def _batch_id(
    batch_file: Path,
    entries: list[MaterialEntry],
    calculations: list[CalcSpec],
    platform: str | None,
) -> str:
    """批次 id：由**科学内容**决定（材料指纹 + 计算意图 + 平台），与机器路径无关。"""
    payload = {
        "schema": "assayer.batch.id/1",
        "entries": [[entry.entry_id, entry.fingerprint] for entry in entries],
        "calculations": [calc.requirement_key() for calc in calculations],
        "platform": platform,
    }
    digest = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()[:8]
    return f"{_slug(batch_file.stem)}-{digest}"


# ---------------------------------------------------------------------------
# 并行配额（P4-02）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JobBudget:
    """一次批次执行里"同时在飞"的**作业数**上限。

    口径：在飞 = 已提交且未到终态（``QUEUED``/``RUNNING``/``SUSPENDED``/…）。
    只统计**本批次自己的运行**——历史运行留下的未终态记录（作业早就不在了、
    只是没人轮询）会把批次永久堵死，那比"两个批次加起来超配额"更难排查；
    要按整台机器卡总量，请调平台 ``max_parallel_jobs`` 或 CLI。
    """

    max_jobs: int
    source: str = "platform"
    ceiling: int | None = None
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "max_jobs": self.max_jobs,
            "source": self.source,
            "platform_ceiling": self.ceiling,
            "notes": list(self.notes),
        }


def resolve_budget(
    policy: BatchPolicy,
    *,
    platform_spec: PlatformSpec | None = None,
    override: int | None = None,
) -> JobBudget:
    """定出本次的作业数上限。

    优先级与理由：

    1. ``--max-parallel``（CLI）——**显式意图**，直接生效；高于平台上限时只提示、
       不偷偷改小（用户可能知道集群的软限制，静默改小会让"为什么只跑 5 个"无从查）。
    2. ``batch.policy.max_parallel_jobs``——**只能收紧**平台配额：平台的上限是
       机器事实（许可证/队列限制），批次策略是"这一次我想用多少"。
    3. 平台 ``resources.max_parallel_jobs``——默认值。
    """
    ceiling = int(platform_spec.resources.max_parallel_jobs) if platform_spec else None
    if override is not None:
        if override < 1:
            raise InputError(f"--max-parallel 必须是 ≥1 的整数，得到 {override}")
        notes: tuple[str, ...] = ()
        if ceiling is not None and override > ceiling:
            notes = (
                f"--max-parallel={override} 高于平台 {platform_spec.name if platform_spec else '?'}"
                f" 的 max_parallel_jobs={ceiling}：按显式意图执行，但集群可能拒绝超出的作业",
            )
        return JobBudget(max_jobs=override, source="cli", ceiling=ceiling, notes=notes)
    if policy.max_parallel_jobs is not None:
        wanted = int(policy.max_parallel_jobs)
        max_jobs = min(wanted, ceiling) if ceiling is not None else wanted
        notes = ()
        if ceiling is not None and wanted > ceiling:
            notes = (
                f"批次策略 max_parallel_jobs={wanted} 被平台上限 {ceiling} 收紧"
                "（平台是机器事实，策略只能收紧不能放宽；要放宽用 --max-parallel）",
            )
        return JobBudget(max_jobs=max_jobs, source="policy", ceiling=ceiling, notes=notes)
    if ceiling is None:
        raise InputError(
            "没有可用的并行配额：批量文件没写 policy.max_parallel_jobs，所选平台也没有"
            " resources.max_parallel_jobs；请补一处或用 --max-parallel 显式指定"
        )
    return JobBudget(max_jobs=ceiling, source="platform", ceiling=ceiling)


@dataclass(frozen=True)
class QuotaDecision:
    """一条材料能否立刻提交。

    ``action``：

    * ``submit``——立刻提交；
    * ``drain``——本条自己就超过配额，必须等**前批清零**后整条提交（原子单位）；
    * ``wait``——配额被占用，等腾出槽位再提交。
    """

    action: str
    detail: str = ""

    @property
    def allowed(self) -> bool:
        return self.action in {"submit", "drain"}


def decide_submission(budget: JobBudget, *, inflight: int, needed: int) -> QuotaDecision:
    """按"在飞作业数 + 本条要提交的作业数"决定提交/等待。

    为什么单条材料是**原子单位**：一条材料的作业就是它的 DAG，下游要么等上游产物
    要么带 ``afterok`` 依赖；把一条材料拆成两次提交会让 DAG 悬空（下游等一个永远
    不会出现的上游）。所以 ``needed > 配额`` 时不是"提交一半"，而是"等前批清零后
    整条提交"，并在清单与审计里记 ``quota_overrun``——宁可超一条材料的量，也不留半个 run。
    """
    if needed <= 0:
        return QuotaDecision("submit", "本条没有要提交的作业（全部命中 CAS）")
    if inflight + needed <= budget.max_jobs:
        return QuotaDecision("submit", f"在飞 {inflight} + 本条 {needed} ≤ 配额 {budget.max_jobs}")
    if inflight == 0:
        return QuotaDecision(
            "drain",
            f"本条需要 {needed} 个作业 > 配额 {budget.max_jobs}："
            "一条材料的作业是原子单位，等前批清零后整条提交",
        )
    return QuotaDecision(
        "wait",
        f"在飞 {inflight} + 本条 {needed} > 配额 {budget.max_jobs}：等腾出槽位",
    )


def _entry_slug(entry_id: str) -> str:
    """把 ``entry_id`` 压成适合做运行目录名的片段。

    短 id 原样用；长 id 取前 16 字符 + 全 id 的 6 位哈希。**只用前 16 字符会撞号**：
    两个前 16 字符相同、内容也相同的条目（``--keep-duplicates`` 允许）会得到同一个
    ``run_id``，第二条被记成 ``resumed`` 而永不提交（P4 阶段审查 D4）。哈希后缀让
    撞号只剩理论可能；短 id 的既有运行目录不受影响（重跑仍能认出已提交的作业）。
    """
    slug = _slug(entry_id)
    if len(slug) <= 16:
        return slug
    digest = hashlib.sha256(slug.encode("utf-8")).hexdigest()[:6]
    return f"{slug[:16]}-{digest}"


def batch_run_id(batch_id: str, entry: MaterialEntry, request: Request) -> str:
    """条目对应的**确定性**运行 id。

    为什么要确定性：``batch run`` 重跑同一个批次时，必须能认出"这条材料已经提交过"，
    否则第二次执行会把整批重算一遍（重复提交比漏提交更贵）。id 里带请求指纹，
    材料或计算意图一变就是另一个 run，不会把两批作业混进同一个运行目录。
    """
    return f"{batch_id}-{_entry_slug(entry.entry_id)}-{request.request_fingerprint()[:6]}"


# ---------------------------------------------------------------------------
# 单条请求 → 计划（batch plan / batch run 共用）
# ---------------------------------------------------------------------------


def plan_request(
    context: AppContext,
    request: Request,
    *,
    force: bool = False,
    request_id: str | None = None,
) -> ExecutionPlan:
    """把一条请求编译成计划（与 ``assayer plan`` 走**同一条**装配路径，只是不打印）。

    ``request_id`` 由批量层给定（:func:`batch_run_id`），这样计划落盘的运行目录
    与提交时的运行目录是同一个。
    """
    spec = context.platform(request.platform)
    engine = context.engine(spec.engine, platform=spec.name)
    planner = Planner(
        context.registry,
        spec,
        engine,
        scoring=context.scoring,
        # CAS 查询以可调用对象注入：planner/ 不 import state/（依赖方向 §2.1）
        cache_lookup=context.cached_result,
    )
    return planner.plan(request, request_id=request_id, use_cache=not force)


# ---------------------------------------------------------------------------
# 输出载荷
# ---------------------------------------------------------------------------

#: 计划会被**真的去跑**的条目状态（计 steps / core·h / 缓存命中的范围）。
#: ``deferred`` 也算：它只是"这一轮没轮到提交"，重跑同一批次就会提交，机时不是省了。
#: ``blocked``/``failed``/``skipped`` 不算：计划被拒、没产出或被策略跳过，那些作业不会跑。
_RUNNABLE_STATUSES = frozenset(
    {"planned", "submitted", "resumed", "completed", "cached", "rendered", "deferred"}
)


def manifest_document(
    expansion: BatchExpansion,
    records: list[dict[str, Any]],
    *,
    command: str,
    platform: str | None,
    policy: dict[str, Any],
    counts_extra: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """批次清单（``batch plan`` / ``batch run`` 共用一份 schema）。

    清单是"这批到底发生了什么"的唯一结构化出口：材料 → run_id、作业数、机时、
    缓存命中、阻断原因、失败原因、被跳过的材料，一次写全。``command`` 区分是
    哪条命令写的；``extra`` 给 ``batch run`` 挂并行配额的实际执行情况。

    两个口径分开记（以前混在 ``planned`` 里，延迟条目一多就说不清）：

    * ``planned`` / ``blocked``：**计划**层面的账（拿到几个计划、几个被拒）；
    * ``steps`` / ``total_core_hours`` / ``cache_hits``：**会真的跑**的作业的账
      （阻断与被策略跳过的条目不算，延迟的算——延迟只是没轮到，机时没省）。
    """
    planned = [record for record in records if "num_steps" in record]
    runnable = [record for record in records if record.get("status") in _RUNNABLE_STATUSES]
    failures = [failure_payload(failure) for failure in expansion.failures]
    failures.extend(
        {
            "source": record.get("source_path", "-"),
            "reason": record.get("reason") or "entry_failed",
            "detail": record.get("error", ""),
        }
        for record in records
        if record.get("status") == "failed"
    )
    document: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "batch_id": expansion.batch_id,
        "batch_file": str(expansion.batch_file),
        "template": str(expansion.template_path) if expansion.template_path else None,
        "platform": platform or expansion.platform,
        "policy": policy,
        "command": command,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "counts": {
            "entries": len(expansion.entries),
            "planned": len(planned),
            "failed": sum(1 for record in records if record.get("status") == "failed"),
            "blocked": sum(1 for record in records if record.get("blocking")),
            "steps": sum(int(record.get("num_steps", 0)) for record in runnable),
            "total_core_hours": round(
                sum(float(record.get("total_core_hours", 0.0)) for record in runnable), 4
            ),
            "cache_hits": sum(int(record.get("cache_hits", 0)) for record in runnable),
            "skipped_core_hours": round(
                sum(float(record.get("skipped_core_hours", 0.0)) for record in runnable), 4
            ),
            "skipped": len(expansion.skipped),
            "expansion_failures": len(expansion.failures),
        },
        "entries": records,
        "skipped": [skip_payload(skip) for skip in expansion.skipped],
        "failures": failures,
        "warnings": list(expansion.warnings),
    }
    document["counts"].update(counts_extra or {})
    document.update(extra or {})
    return document


def expand_payload(expansion: BatchExpansion, *, platform: str | None = None) -> dict[str, Any]:
    """请求列表载荷（``batch expand --json/--out``；``requests`` 可直接被 P4-02 重读）。"""
    pairs = expansion.requests(platform=platform)
    entries: list[dict[str, Any]] = []
    for entry, request in pairs:
        entries.append(
            {
                "entry_id": entry.entry_id,
                "formula": entry.formula,
                "num_sites": entry.num_sites,
                "fingerprint": entry.fingerprint,
                "source": entry.source,
                "source_path": entry.source_path,
                "properties": entry.properties,
                "calculations": [calc.calculation_type for calc in request.calculations],
                "request_fingerprint": request.request_fingerprint(),
            }
        )
    return {
        "schema": EXPAND_SCHEMA,
        "batch_id": expansion.batch_id,
        "batch_file": str(expansion.batch_file),
        "template": str(expansion.template_path) if expansion.template_path else None,
        "platform": platform or expansion.platform,
        "policy": expansion.policy.as_dict(),
        "counts": expansion.counts,
        "warnings": list(expansion.warnings),
        "entries": entries,
        "skipped": [skip_payload(skip) for skip in expansion.skipped],
        "failures": [failure_payload(failure) for failure in expansion.failures],
        "requests": [request.model_dump(mode="json") for _, request in pairs],
    }


def skip_payload(skip: BatchSkip) -> dict[str, Any]:
    return {"source": skip.source, "reason": skip.reason, "detail": skip.detail}


def failure_payload(failure: BatchFailure) -> dict[str, Any]:
    return {"source": failure.source, "reason": failure.reason, "detail": failure.detail}


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _as_list(raw: Any) -> list[Any]:
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return [raw]


def _resolve(value: Any, base_dir: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"路径必须是非空字符串，得到 {value!r}")
    candidate = Path(value)
    return candidate.resolve() if candidate.is_absolute() else (base_dir / candidate).resolve()


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
