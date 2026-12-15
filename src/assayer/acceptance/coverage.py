"""P3-11 覆盖度验收：把"每个配方都有真实算例 + 回归用例"做成**可校验的数据**。

为什么不是一张文档表格：文档会漂移。这里把矩阵写成 ``assayer/coverage.yaml``，
由 ``assayer coverage`` 与 ``tests/test_coverage.py`` 同时校验三件事——

1. **配方无遗漏**：``recipes/builtin/`` 里每个配方在矩阵里恰好出现一次，且
   ``type`` 与配方的 ``calculation_type`` 一致（配方改名/新增/删除而矩阵没跟上，
   会立刻失败）；
2. **证据存在**：每条记录的回归用例在 ``tests/`` 里真的存在，fixture 真的在仓库里
   （防止"引用了一个早已删掉的测试"这种假覆盖）；
3. **十大类型都有覆盖**：P3 的十类（电子结构/稳定性/力学/热学/光学/磁性/输运/
   催化/表面界面/vdW）每类至少一个 ``covered`` 配方。

真实算例的**数值**（层间距、带隙、形成能……）记录在 ``real_case.key_values`` 里，
带容差；它们来自``.acceptance`` 下不入库的集群产物，所以这里只记"当时测到多少、
容差多大、用什么命令跑的"，复核时按 ``real_case.command`` 重跑。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from assayer.registry.schema import CALCULATION_TYPES

COVERAGE_SCHEMA = "assayer.coverage/1"

#: P3 覆盖度的十类（任务清单 §6 P3-01…P3-10）。``structure_optimization`` 是它们
#: 共同的前置（P0/P1 已交付），也要求有算例；``high_throughput`` 属 P4，不在本任务。
P3_TYPES: tuple[str, ...] = (
    "electronic_structure",
    "structure_optimization",
    "stability",
    "mechanical",
    "thermal",
    "optical",
    "magnetic",
    "transport",
    "catalysis",
    "surface",
    "vdw",
)

Status = Literal["covered", "partial", "blocked"]

#: 数值证据的两种成色（P3-12 引入）：
#:
#: * ``asserted``：至少一个关键值由 **git 内的真实夹具 + 测试断言**钉住
#:   （``KeyValue.source`` 指到 ``regression.tests`` 里的节点）；
#: * ``recorded``：关键值只是集群产物的**观测记录**（留档在 gitignore 的
#:   ``.acceptance/``），CI 不重算。
#:
#: 以前用一个 ``covered`` 同时承担"配方能跑"和"数值已验收"两种含义，于是矩阵把
#: P3-03 自己判为"不能当验收证据"的弹性常数登记成 covered。拆开之后，断言才诚实。
Evidence = Literal["asserted", "recorded"]


class RecipeLike(Protocol):
    """校验只需要配方的 id 与类型（不把 registry 拖进本模块的依赖里）。"""

    id: str
    calculation_type: str


class KeyValue(BaseModel):
    """一个关键值 + 容差。``value`` 允许字符串（如"间接"、"拒绝判定"）。"""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float | str
    unit: str = ""
    tolerance: float | None = None
    note: str = ""
    #: ``evidence=asserted`` 的配方至少要有一个关键值给出断言它的测试节点
    #: （``tests/test_x.py::test_y``，必须出现在 ``regression.tests`` 里）。
    source: str = ""

    @field_validator("value", mode="before")
    @classmethod
    def _coerce_numeric_string(cls, value: object) -> object:
        # YAML 1.1 会把 ``1e-6`` 这类没写小数点的科学计数法解析成字符串；pydantic 的
        # ``float | str`` 联合对字符串输入会保持 str，于是"数字"逃过容差检查。这里
        # 先把能转成 float 的字符串转掉，剩下的（"间接"、"拒绝判定"）才是真标签。
        if isinstance(value, str):
            try:
                return float(value.strip())
            except ValueError:
                return value
        return value

    @model_validator(mode="after")
    def _numeric_needs_tolerance(self) -> KeyValue:
        if isinstance(self.value, int | float) and self.tolerance is None:
            raise ValueError(f"关键值 {self.name!r} 是数字，必须给 tolerance（容差是验收的一部分）")
        return self


class RealCase(BaseModel):
    """一次真实集群算例（不入库的产物只记路径与关键数字）。"""

    model_config = ConfigDict(extra="forbid")

    host: str
    date: str
    system: str
    command: str = ""
    artifacts: list[str] = Field(default_factory=list)
    key_values: list[KeyValue] = Field(default_factory=list)


class Regression(BaseModel):
    """单元样本回归：测试节点 + 样本文件。"""

    model_config = ConfigDict(extra="forbid")

    tests: list[str] = Field(default_factory=list)
    fixtures: list[str] = Field(default_factory=list)
    note: str = ""


class CoverageEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recipe: str
    type: str
    status: Status
    evidence: Evidence = "recorded"
    reason: str = ""
    caveats: list[str] = Field(default_factory=list)
    real_case: RealCase
    regression: Regression

    @model_validator(mode="after")
    def _not_covered_needs_reason(self) -> CoverageEntry:
        if self.status != "covered" and not self.reason.strip():
            raise ValueError(f"{self.recipe}：status={self.status} 必须写 reason")
        return self


class CoverageManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str
    updated: str
    types: dict[str, str] = Field(description="计算类型 → 中文名（用于报告）")
    recipes: list[CoverageEntry]

    @model_validator(mode="after")
    def _schema_and_duplicates(self) -> CoverageManifest:
        if self.schema_version != COVERAGE_SCHEMA:
            raise ValueError(
                f"coverage.yaml 的 schema 是 {self.schema_version!r}，期望 {COVERAGE_SCHEMA!r}"
            )
        names = [entry.recipe for entry in self.recipes]
        duplicated = sorted({name for name in names if names.count(name) > 1})
        if duplicated:
            raise ValueError(f"配方在矩阵里重复：{duplicated}")
        unknown = sorted(set(self.types) - set(CALCULATION_TYPES))
        if unknown:
            raise ValueError(f"types 里有未知计算类型：{unknown}")
        return self


class TypeSummary(BaseModel):
    type: str
    label: str
    recipes: int = 0
    covered: int = 0
    partial: int = 0
    blocked: int = 0


class CoverageReport(BaseModel):
    """校验结果：矩阵本身 + 问题清单（空 = 通过）。"""

    entries: list[CoverageEntry]
    by_type: list[TypeSummary]
    problems: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def counts(self) -> dict[str, int]:
        return {
            status: sum(1 for entry in self.entries if entry.status == status)
            for status in ("covered", "partial", "blocked")
        }

    @property
    def recorded_only(self) -> list[str]:
        """``covered`` 但数值只有观测记录（CI 不重算）的配方——对外要说清的那批。"""
        return [
            entry.recipe
            for entry in self.entries
            if entry.status == "covered" and entry.evidence == "recorded"
        ]


def coverage_path() -> Path:
    """矩阵文件位置：仓库里是 ``assayer/coverage.yaml``（与 ``recipes/`` 同级）。"""
    return Path(__file__).resolve().parents[3] / "coverage.yaml"


def load_coverage(path: str | Path | None = None) -> CoverageManifest:
    """读并校验覆盖度矩阵（默认仓库根的 ``assayer/coverage.yaml``）。

    ``path`` 给定时用它；文件不存在抛 ``FileNotFoundError``，顶层不是映射抛
    ``ValueError``——两者都是"矩阵本身坏了"，不是"缺一条记录"。
    """
    target = Path(path) if path is not None else coverage_path()
    if not target.is_file():
        raise FileNotFoundError(f"找不到覆盖度矩阵 {target}")
    document = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{target} 的顶层必须是映射")
    return CoverageManifest.model_validate(document)


def _test_exists(repo_root: Path, node: str) -> str | None:
    """校验 ``tests/test_x.py::test_y`` 真的存在；返回问题描述或 ``None``。"""
    if "::" not in node:
        return f"回归用例 {node!r} 应写成 'tests/test_x.py::test_name'"
    relative, name = node.split("::", 1)
    path = repo_root / relative
    if not path.is_file():
        return f"回归用例 {node!r} 的测试文件不存在"
    body = path.read_text(encoding="utf-8", errors="replace")
    if not re.search(rf"^def {re.escape(name)}\s*\(", body, flags=re.MULTILINE):
        return f"回归用例 {node!r} 在 {relative} 里找不到（测试改名/删除了，矩阵没跟上）"
    return None


def _example_paths(command: str) -> list[str]:
    """从 ``real_case.command`` 里抽出仓库内示例路径（``examples/*.yaml``）。

    只校验 ``examples/`` 下的引用：``.acceptance/``、``.assayer-test/`` 是运行时
    产物，本来就不入库。P3-12 之前有 7 条命令指向早已改名的示例文件，而校验器
    只查测试与夹具，命令面一直是自由文本。
    """
    return re.findall(r"examples/[A-Za-z0-9_.\-/]+\.ya?ml", command)


def build_report(
    manifest: CoverageManifest,
    recipes: Sequence[RecipeLike],
    *,
    repo_root: Path | None = None,
    strict_evidence: bool = False,
) -> CoverageReport:
    """校验矩阵并汇总到类型。

    ``repo_root`` 默认是 ``assayer/``（``coverage.yaml`` 所在目录）——测试节点与
    样本路径都相对它写（``tests/test_x.py::test_y``、``tests/fixtures/...``）。
    """
    root = repo_root or coverage_path().parent
    problems: list[str] = []

    by_recipe = {recipe.id: recipe for recipe in recipes}
    listed = {entry.recipe for entry in manifest.recipes}
    missing = sorted(set(by_recipe) - listed)
    unknown = sorted(listed - set(by_recipe))
    if missing:
        problems.append(f"内置配方没有进覆盖度矩阵：{missing}")
    if unknown:
        problems.append(f"矩阵里有不存在于内置配方库的条目：{unknown}")

    for entry in manifest.recipes:
        recipe = by_recipe.get(entry.recipe)
        if recipe is not None and entry.type != recipe.calculation_type:
            problems.append(
                f"{entry.recipe}：矩阵写的类型是 {entry.type!r}，配方实际是 "
                f"{recipe.calculation_type!r}"
            )
        if entry.status == "covered":
            if not entry.real_case.host or not entry.real_case.date:
                problems.append(f"{entry.recipe}：covered 但缺真实算例（host/date）")
            if not entry.real_case.key_values:
                problems.append(f"{entry.recipe}：covered 但没有任何关键值（无法验收容差）")
            if not entry.regression.tests:
                problems.append(f"{entry.recipe}：covered 但没有回归用例")
        for node in entry.regression.tests:
            issue = _test_exists(root, node)
            if issue:
                problems.append(f"{entry.recipe}：{issue}")
        for fixture in entry.regression.fixtures:
            if not (root / fixture).exists():
                problems.append(f"{entry.recipe}：样本文件不存在：{fixture}")
        if entry.status == "covered" and entry.evidence == "asserted":
            sourced = [item for item in entry.real_case.key_values if item.source]
            if not sourced:
                problems.append(
                    f"{entry.recipe}：evidence=asserted 但没有任何关键值给出 source 测试节点"
                )
            if not entry.regression.fixtures:
                problems.append(f"{entry.recipe}：evidence=asserted 但没有 git 内的真实夹具")
            for item in sourced:
                if item.source not in entry.regression.tests:
                    problems.append(
                        f"{entry.recipe}：关键值 {item.name!r} 的 source {item.source!r} "
                        "不在 regression.tests 里"
                    )
        for example in _example_paths(entry.real_case.command):
            if not (root / example).exists():
                problems.append(f"{entry.recipe}：command 引用的示例不存在：{example}")

    if strict_evidence:
        for entry in manifest.recipes:
            if entry.status == "covered" and entry.evidence == "recorded":
                problems.append(
                    f"{entry.recipe}：covered 但数值只有观测记录（evidence=recorded），CI 不重算"
                )

    by_type: list[TypeSummary] = []
    for calculation_type in CALCULATION_TYPES:
        entries = [entry for entry in manifest.recipes if entry.type == calculation_type]
        if not entries:
            continue
        by_type.append(
            TypeSummary(
                type=calculation_type,
                label=manifest.types.get(calculation_type, calculation_type),
                recipes=len(entries),
                covered=sum(1 for entry in entries if entry.status == "covered"),
                partial=sum(1 for entry in entries if entry.status == "partial"),
                blocked=sum(1 for entry in entries if entry.status == "blocked"),
            )
        )

    for summary in by_type:
        if summary.type in P3_TYPES and summary.covered == 0:
            problems.append(f"计算类型 {summary.label}（{summary.type}）没有任何 covered 配方")

    return CoverageReport(entries=manifest.recipes, by_type=by_type, problems=problems)
