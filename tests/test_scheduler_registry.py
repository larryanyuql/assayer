"""调度器插件位（P5-02）：注册表、组合根、以及"核心零改动"的守卫。

**验收判据**（任务清单 P5-02）："新增调度器不改动核心代码"。
这句话以前是假的：``cli/context.py`` 里写死 ``if spec.scheduler == "slurm"``，
``submit``/``resume``/``reconcile`` 三处各写死一句
``script_name = "job.slurm" if spec.scheduler == "slurm" else "run.sh"``。
加 PBS 要同时改四个文件，漏一处就会把 ``job.pbs`` 当 ``run.sh`` 上传，
远端 ``qsub`` 找不到文件——看起来像"提交失败"，真实原因是组合根没跟上。

这组用例把两件事钉住：

* **注册表覆盖全部调度器字面量**：``models.platform.Scheduler`` 里加一个值而
  ``SCHEDULER_ADAPTERS`` 忘了登记，这里立刻红（而不是等到用户配了平台才炸）。
* **核心不许出现调度器名字**：``planner`` / ``selector`` / ``state`` / ``cli`` 的
  源码里不许有 ``"slurm"`` / ``"pbs"`` / ``"lsf"`` 这类字面量分支。
  这是一条**源码级**断言——它比"再加一个调度器试试"更早发现问题。
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import get_args

import pytest
from rich.console import Console

from assayer.cli.commands.submit import run_submit
from assayer.cli.common import load_request
from assayer.models.platform import Scheduler
from assayer.planner.plan import Planner
from assayer.platforms.base import PlatformAdapter
from assayer.platforms.local.adapter import LocalAdapter
from assayer.platforms.lsf.adapter import LsfAdapter
from assayer.platforms.pbs.adapter import PbsAdapter
from assayer.platforms.registry import (
    SCHEDULER_ADAPTERS,
    SchedulerNotAvailable,
    available_schedulers,
    create_adapter,
)
from assayer.platforms.slurm.adapter import SlurmAdapter
from fake_remote import FakeTransport
from source_scan import SRC, code_lines, sources

#: 调度器字面量 → 期望的适配器类与提交脚本名
_EXPECTED = {
    "local": (LocalAdapter, "run.sh"),
    "slurm": (SlurmAdapter, "job.slurm"),
    "pbs": (PbsAdapter, "job.pbs"),
    "lsf": (LsfAdapter, "job.lsf"),
}


def _console() -> Console:
    return Console(file=io.StringIO(), width=200, force_terminal=False)


# ---------------------------------------------------------------------------
# 1) 注册表
# ---------------------------------------------------------------------------


def test_registry_covers_every_scheduler_literal():
    """``Scheduler`` 的每个取值都必须有适配器，反之亦然（两边不许各说各话）。"""
    literals = set(get_args(Scheduler))
    registered = set(SCHEDULER_ADAPTERS)

    assert literals == registered, (
        f"调度器字面量与注册表不一致：只在 Scheduler 里 = {sorted(literals - registered)}，"
        f"只在注册表里 = {sorted(registered - literals)}"
    )
    assert available_schedulers() == sorted(literals)


@pytest.mark.parametrize("scheduler", sorted(_EXPECTED))
def test_registry_builds_the_right_adapter(scheduler):
    adapter_class, script_name = _EXPECTED[scheduler]

    assert SCHEDULER_ADAPTERS[scheduler] is adapter_class
    assert adapter_class.submit_script_name == script_name
    # 提交脚本名是**适配器声明的**，不是组合根猜的
    assert isinstance(script_name, str) and script_name


@pytest.mark.parametrize(
    ("platform", "scheduler", "script_name"),
    [
        ("local", "local", "run.sh"),
        ("generic_slurm", "slurm", "job.slurm"),
        ("generic_pbs", "pbs", "job.pbs"),
        ("generic_lsf", "lsf", "job.lsf"),
    ],
)
def test_context_builds_the_adapter_from_the_platform_yaml(
    context, platform, scheduler, script_name
):
    """组合根只按平台配置查表：四份真实平台 YAML 都要落到对的适配器上。"""
    spec = context.platform(platform)
    adapter = context.platform_adapter(platform)

    assert spec.scheduler == scheduler
    assert isinstance(adapter, PlatformAdapter)
    assert adapter.scheduler == scheduler
    assert adapter.submit_script_name == script_name
    assert adapter.name == platform


def test_unknown_scheduler_names_the_alternatives(monkeypatch):
    """未登记的调度器必须报错并列出可选项（不是静默退回 local）。"""
    monkeypatch.delitem(SCHEDULER_ADAPTERS, "pbs")
    spec = type("S", (), {"scheduler": "pbs", "name": "x"})()

    with pytest.raises(SchedulerNotAvailable) as excinfo:
        create_adapter(spec)  # type: ignore[arg-type]

    message = str(excinfo.value)
    assert "pbs" in message
    assert "lsf" in message and "slurm" in message


# ---------------------------------------------------------------------------
# 2) 核心零改动：源码里不许有调度器分支
# ---------------------------------------------------------------------------

#: 调度器名字的字面量（引号包起来的形态，避免误伤注释里的"SLURM"说明）
_SCHEDULER_LITERAL = re.compile(r"""["'](slurm|pbs|lsf)["']""", re.IGNORECASE)
#: 提交脚本名的字面量：只能出现在 platforms/ 里
_SCRIPT_NAME_LITERAL = re.compile(r"""["'](job\.slurm|job\.pbs|job\.lsf)["']""")


def test_planner_selector_state_and_cli_never_name_a_scheduler():
    """核心层（planner/selector/state/cli）不许按调度器名字分支。"""
    offenders: list[str] = []
    for path in sources("planner", "selector", "state", "cli"):
        for line_no, line in code_lines(path):  # 注释与 docstring 不算硬编码
            if _SCHEDULER_LITERAL.search(line) or _SCRIPT_NAME_LITERAL.search(line):
                offenders.append(f"{path.relative_to(SRC)}:{line_no}: {line.strip()}")
    assert not offenders, "核心层出现调度器硬编码（应改用 platforms/registry.py）：\n" + "\n".join(
        offenders
    )


def test_script_names_live_only_in_the_platform_layer():
    """``job.slurm``/``job.pbs``/``job.lsf`` 只许出现在 ``platforms/`` 里。"""
    offenders: list[str] = []
    for path in sources("models", "engines", "registry", "analysis", "acceptance"):
        for line_no, line in code_lines(path):
            if _SCRIPT_NAME_LITERAL.search(line):
                offenders.append(f"{path.relative_to(SRC)}:{line_no}: {line.strip()}")
    assert not offenders, "提交脚本名泄漏到平台层之外：\n" + "\n".join(offenders)


# ---------------------------------------------------------------------------
# 3) 端到端：新平台只靠配置 + 注册表就能提交
# ---------------------------------------------------------------------------

#: 静态 SCF → 非自洽能带：两步链，正好能验证"下游钉上游作业号"
BAND_REQUEST = "examples/Si2_band.yaml"


def _plan(context, *, platform: str, run_id: str):
    request = load_request(Path(__file__).resolve().parent.parent / BAND_REQUEST, platform=platform)
    spec = context.platform(platform)
    engine = context.engine(spec.engine, platform=spec.name)
    return Planner(
        context.registry,
        spec,
        engine,
        scoring=context.scoring,
        cache_lookup=context.cached_result,
    ).plan(request, request_id=run_id, use_cache=False)


def _patch_transport(monkeypatch, transports: dict[str, FakeTransport]) -> None:
    original = LocalAdapter.__init__

    def patched(self, spec, *, name="local", transport=None):
        original(self, spec, name=name, transport=transport or transports[spec.name])

    monkeypatch.setattr(LocalAdapter, "__init__", patched, raising=True)


def _submit(context, plan, tmp_path) -> int:
    plan_path = tmp_path / f"{plan.request_id}.plan.json"
    plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return run_submit(
        context,
        console=_console(),
        input_path=None,
        plan_path=str(plan_path),
        platform=None,
        only=None,
        yes=True,
        dry_run=False,
        force=False,
    )


@pytest.mark.parametrize(
    ("platform", "submitter", "script_name"),
    [("generic_pbs", "qsub", "job.pbs"), ("generic_lsf", "bsub", "job.lsf")],
)
def test_cli_submits_with_the_adapter_script_name(
    context, tmp_path, monkeypatch, platform, submitter, script_name
):
    """``assayer submit`` 在新平台上必须上传**该调度器的**脚本名，并调对命令。"""
    transport = FakeTransport(tmp_path / "remote", job_id_start=1000)
    _patch_transport(monkeypatch, {platform: transport})
    plan = _plan(context, platform=platform, run_id=f"p5-02-{submitter}")

    exit_code = _submit(context, plan, tmp_path)

    assert exit_code == 0
    uploaded = {name for entry in transport.uploads for name in entry["files"]}
    assert script_name in uploaded, uploaded
    assert "run.sh" not in uploaded
    assert "job.slurm" not in uploaded

    submitted = [command for command in transport.submits if submitter in command]
    assert len(submitted) == len(plan.steps)
    # 下游作业必须钉在**真实的上游作业号**上（PBS 带 .fake 后缀、LSF 是 done(…)）
    upstream_ids = {
        str(context.store.load_job(plan.request_id, step.id).remote_job_id)
        for step in plan.steps[:-1]
    }
    assert upstream_ids and all(upstream_ids), upstream_ids
    downstream = submitted[-1]
    if submitter == "qsub":
        pinned = re.search(r"depend=afterok:([\w.]+)", downstream)
        assert pinned, downstream
        assert pinned.group(1) in upstream_ids
    else:
        pinned = re.search(r"done\((\d+)\)", downstream)
        assert pinned, downstream
        assert pinned.group(1) in upstream_ids
