"""引擎插件位验收（P5-04）：新增引擎只落 ``engines/``，核心不改。

**验收判据**（任务清单 P5-04）："新增引擎/调度器只落在 ``engines/``、``platforms/``，
核心零改动"。这句话要能被**复查**，不能只靠"当时改得不多"。三组断言：

1. **落点**：每份平台 YAML 的 ``engine:`` / ``scheduler:`` 都登记过；登记的工厂造出的
   适配器 ``name`` 与键一致（两边不许各说各话），且每个登记过的引擎至少有一个平台能用它。
2. **边界**：``selector/ planner/ state/ analysis/`` 与 ``platforms/`` 的**代码行**里
   不许出现引擎名字；``models/`` 只许把它当**声明与默认值**（``Literal``/默认值/字段
   说明）；``cli/`` 只许当**查表**（``"引擎": 函数``），不许当判据。planner 对引擎的
   了解只许是 :class:`~assayer.engines.base.EngineAdapter` 的公开方法——这条用 AST 扫
   ``self.engine.<attr>`` 来钉（它比"再加一个引擎试试"更早发现问题）。
3. **反事实**：一个从未存在过的第三引擎（``mock``），只"实现接口 + 登记一行"，就能把
   作业规范交给**平台层**渲染出提交脚本——核心没有为它改一个字。

调度器那一半在 :mod:`tests.test_scheduler_registry`（同一套"只扫代码行"的口径，
工具在 :mod:`tests.source_scan`）。
"""

from __future__ import annotations

import ast
import re

import pytest
import yaml

from assayer.engines.base import EngineAdapter, RenderOutput, ValidationContext
from assayer.engines.registry import (
    ENGINE_FACTORIES,
    available_engines,
    create_engine,
)
from assayer.models.jobspec import JOB_SPEC_FILENAME, ConvergenceRule, JobSpec, job_spec_from_files
from assayer.models.material import MaterialSpec
from assayer.models.plan import PlanStep
from assayer.models.render_doc import FileDocument, FileSection, RenderDocument, SectionKind
from assayer.models.result import ConvergenceReport, ParsedResult
from assayer.platforms.registry import SCHEDULER_ADAPTERS, create_adapter
from source_scan import SRC, code_lines, sources

#: 平台配置目录（真源：``assayer/src/assayer/config/platforms/``）
PLATFORMS_DIR = SRC / "config" / "platforms"


def _platform_documents() -> dict[str, dict]:
    documents: dict[str, dict] = {}
    for path in sorted(PLATFORMS_DIR.glob("*.yaml")):
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(payload, dict), f"{path.name} 不是映射"
        documents[path.stem] = payload
    return documents


# ---------------------------------------------------------------------------
# 1) 落点：注册表 ↔ 平台配置
# ---------------------------------------------------------------------------


def test_every_platform_yaml_names_a_registered_engine_and_scheduler():
    documents = _platform_documents()
    assert documents, f"{PLATFORMS_DIR} 下没有任何平台配置"

    for name, document in documents.items():
        engine = document.get("engine", "vasp")
        scheduler = document.get("scheduler", "local")
        assert engine in ENGINE_FACTORIES, (
            f"{name}.yaml 的 engine: {engine!r} 没在 engines/registry.py 登记；"
            f"已登记：{available_engines()}"
        )
        assert scheduler in SCHEDULER_ADAPTERS, (
            f"{name}.yaml 的 scheduler: {scheduler!r} 没在 platforms/registry.py 登记；"
            f"已登记：{sorted(SCHEDULER_ADAPTERS)}"
        )


def test_every_registered_engine_is_reachable_from_some_platform():
    """登记的引擎必须至少有一个平台能用它——否则它只是注册表里的一个死条目。"""
    used = {document.get("engine", "vasp") for document in _platform_documents().values()}

    unreachable = sorted(set(ENGINE_FACTORIES) - used)
    assert not unreachable, (
        f"这些引擎登记了但没有平台配置引用：{unreachable}。"
        "新增引擎时要连平台 YAML 一起给（或说明它只用于单测）"
    )


@pytest.mark.parametrize("engine_name", sorted(ENGINE_FACTORIES))
def test_registered_factory_builds_an_adapter_that_reports_its_own_name(context, engine_name):
    """``ENGINE_FACTORIES`` 的键 == 适配器的 ``name``：两边不许各说各话。

    不一致的后果是静默的：配方按 ``engines.<键>`` 取参数、``build_step_graph`` 按
    ``engine.name`` 选步骤，两个名字一旦分叉，计划会"成功"生成却查不到步骤。
    """
    platform_name = next(
        name
        for name, document in _platform_documents().items()
        if document.get("engine", "vasp") == engine_name
    )
    spec = context.platform(platform_name)
    adapter = create_engine(engine_name, spec)

    assert adapter.name == engine_name
    assert adapter.required_executables(), "适配器必须声明远端要有的可执行名（doctor 用它）"
    assert isinstance(adapter.engine_binary_version(), str | None)


# ---------------------------------------------------------------------------
# 2) 边界：核心层不许把引擎名字当判据
# ---------------------------------------------------------------------------


def _engine_literal() -> re.Pattern[str]:
    """引擎名字的**字面量**（引号包起来）。名字取自注册表，新增引擎自动纳入。"""
    names = "|".join(re.escape(name) for name in sorted(ENGINE_FACTORIES))
    return re.compile(rf"""["']({names})["']""")


def _comparison(literal: re.Pattern[str]) -> re.Pattern[str]:
    """把引擎名字当**判据**用：``== "vasp"``、``!= 'qe'``、``startswith("qe")``…"""
    names = "|".join(re.escape(name) for name in sorted(ENGINE_FACTORIES))
    return re.compile(
        rf"""(==|!=|\bin\b|\bstartswith\b|\bendswith\b)\s*[\(\[]?\s*["']({names})["']"""
    )


def test_core_and_platform_layers_never_name_an_engine():
    """``selector/ planner/ state/ analysis/`` 与 ``platforms/`` 的代码里不许有引擎名。

    这几层"不认识引擎名"是插件位的本质：引擎差异只能以
    ``assayer.job.json``（运行规范）、``render_doc``（渲染骨架）与参数的形式流过，
    不许以名字相认。注释与 docstring 除外——那里写引擎名是在解释历史。
    """
    literal = _engine_literal()
    offenders: list[str] = []
    for path in sources("selector", "planner", "state", "analysis", "platforms"):
        for line_no, line in code_lines(path):
            if literal.search(line):
                offenders.append(f"{path.relative_to(SRC)}:{line_no}: {line.strip()}")

    assert not offenders, (
        "核心/平台层出现引擎名字（应改走 job.json、render_doc 或注入的协议）：\n"
        + "\n".join(offenders)
    )


def test_models_and_cli_only_use_engine_names_as_declarations():
    """``models/`` 与 ``cli/`` 里，引擎名字只许是**声明**或**查表键**，不许是判据。

    允许的三种形态（都有真实用法）：

    * 声明：``EngineName = Literal["vasp", "qe"]``、``engine: str = "vasp"``（默认值）；
    * 字段说明：``Field(description="… {'vasp': 'vasp_std'} …")``；
    * 查表：``ENGINE_FACTORIES = {"vasp": _make_vasp}``、``_RESULT_ENRICHERS = {"vasp": …}``。

    不允许的是 ``if engine == "qs"`` 这类分支——它把"新增引擎要改核心"钉死。
    """
    literal = _engine_literal()
    comparison = _comparison(literal)
    names = sorted(ENGINE_FACTORIES)
    offenders: list[str] = []

    for path in sources("models", "cli"):
        for line_no, line in code_lines(path):
            if not literal.search(line):
                continue
            if comparison.search(line):
                offenders.append(f"{path.relative_to(SRC)}:{line_no}: {line.strip()}")
                continue
            declaration = any(
                shape in line
                for shape in (
                    "Literal[",
                    "default_factory=",
                    "description=",
                    *(f'"{name}":' for name in names),
                    *(f"'{name}':" for name in names),
                    *(f'= "{name}"' for name in names),
                    *(f"= '{name}'" for name in names),
                )
            )
            if not declaration:
                offenders.append(f"{path.relative_to(SRC)}:{line_no}: {line.strip()}")

    assert not offenders, (
        "models/cli 里出现了引擎名字的**判据**（只允许声明与查表）：\n" + "\n".join(offenders)
    )


def _engine_protocol() -> set[str]:
    return {name for name in dir(EngineAdapter) if not name.startswith("_")}


def test_planner_talks_to_the_engine_only_through_the_protocol():
    """planner 里每一处 ``self.engine.<attr>`` 都必须是 ``EngineAdapter`` 的公开成员。

    这条比"再加一个引擎试试"更早暴露抽象泄漏：planner 一旦伸手去够某个引擎的私有
    能力（``self.engine.vasp_xxx``），第二个引擎就会缺那件东西。
    """
    allowed = _engine_protocol()
    used: set[str] = set()
    for path in sources("planner"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "engine"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "self"
            ):
                used.add(node.attr)

    assert used, "planner 里没有 self.engine.<...>？那引擎适配器没被用上"
    leaked = sorted(used - allowed)
    assert not leaked, f"planner 用了 EngineAdapter 之外的能力：{leaked}（允许：{sorted(allowed)}）"


# ---------------------------------------------------------------------------
# 3) 反事实：第三引擎
# ---------------------------------------------------------------------------


class _MockEngine(EngineAdapter):
    """一个只存在于用例里的"第三引擎"：刻意不用任何真实引擎的知识。

    它做到"能被规划—渲染—交给平台"所需的最小集合，因此它是插件位的**探针**：
    如果哪天核心代码要看引擎名字才能工作，这个类就跑不起来。
    """

    name = "mock"

    def required_executables(self) -> list[str]:
        return ["mock.x"]

    def engine_binary_version(self) -> str | None:
        return "1.0.0"

    def restart_assets(self) -> list[str]:
        return []

    def resolve_parameters(self, parameters, material, *, step_name=""):
        del material, step_name
        return dict(parameters)

    def validate_steps(self, steps, *, material, must=True):
        del steps, material, must
        return []

    def build_render_document(
        self, *, recipe_id, recipe_version, step_name, parameters, material
    ) -> RenderDocument:
        del recipe_id, recipe_version
        return RenderDocument(
            engine=self.name,
            step_name=step_name,
            parameters=parameters,
            material=material,
            files=[
                FileDocument(
                    "mock.in",
                    [FileSection(SectionKind.README, {"title": step_name})],
                )
            ],
        )

    def render(self, step: PlanStep, context: ValidationContext) -> RenderOutput:
        del context
        spec = JobSpec(
            engine=self.name,
            executable=self.name,
            arguments=["mock.in"],
            stdout="mock.out",
            convergence=[
                ConvergenceRule(
                    patterns=["mock converged@mock.out"],
                    note="第三引擎自己的收敛标记（平台不认，只照抄）",
                )
            ],
        )
        output = RenderOutput()
        output.add("mock.in", f"&mock\n  step='{step.step_name}'\n/\n")
        output.add(JOB_SPEC_FILENAME, spec.document())
        return output

    def convergence_evidence(self, outputs) -> ConvergenceReport:  # pragma: no cover - 不判定
        raise NotImplementedError

    def parse(self, outputs, *, step_id="", cache_key="") -> ParsedResult:  # pragma: no cover
        raise NotImplementedError


def _mock_step() -> PlanStep:
    return PlanStep(
        id="Si/mock:scf",
        recipe_id="mock_recipe",
        recipe_version="1.0.0",
        step_name="scf",
        engine=_MockEngine.name,
        resolved_parameters={"executable": _MockEngine.name},
    )


def test_a_third_engine_only_needs_the_interface_a_registry_line_and_a_platform_entry(
    context, si_poscar, monkeypatch
):
    """反事实：新增引擎 = 实现接口 + 注册表一行 +（平台 YAML 里登记可执行名）。

    这里把三处"改动"都摆出来，核心（selector/planner/state/models/cli）一行不动：
    平台层从 ``assayer.job.json`` 里拿到"跑什么、怎么判、留什么"，因此它不需要
    认识这个引擎。
    """
    monkeypatch.setitem(
        ENGINE_FACTORIES,
        _MockEngine.name,
        lambda spec, config=None: _MockEngine(),
    )
    assert _MockEngine.name in available_engines()

    base_spec = context.platform("local")
    # 平台侧的唯一改动：可执行逻辑名 → 真实名字（这是平台知识，写在平台 YAML 里）
    env = base_spec.env.model_copy(
        update={"executables": {**base_spec.env.executables, "mock": "mock.x"}}
    )
    platform_spec = base_spec.model_copy(update={"env": env})

    engine = create_engine(_MockEngine.name, platform_spec)
    assert engine.name == _MockEngine.name

    step = _mock_step()
    material = MaterialSpec.from_poscar(str(si_poscar))
    output = engine.render(step, ValidationContext(material=material, step=step))
    files = dict(output.files)

    # 平台只认运行规范，不认引擎
    job = job_spec_from_files(files)
    assert job.engine == _MockEngine.name
    assert job.stdout == "mock.out"
    assert [rule.patterns for rule in job.convergence] == [["mock converged@mock.out"]]

    script = create_adapter(platform_spec).render_submit_script(step, files=files)

    assert "mock.x" in script, "平台没把逻辑名解析成平台表里的真实名字"
    assert "mock converged" in script, "引擎写的收敛判据没有进脚本"
    assert f"ASSAYER_ENGINE={_MockEngine.name}" in script
    assert "ASSAYER_EXIT" in script
    assert "vasp_std" not in script, "平台替一个没登记的引擎挑了 VASP 的二进制"
