"""P2-04 审计日志 + 配额守卫的验收。

任务清单 P2-04 的判据：**提交/取消均落审计（谁/何时/平台/作业/参数指纹）；
超配额直接拒绝**。交付物：``audit.log`` + ``max_cost_core_hours`` 拒绝。

三层验收，全部离线可跑：

1. **审计落盘**：每次 ``append_audit`` 同时进 SQLite 与用户级 ``~/.assayer/audit.log``
   （JSONL，append-only），带 schema/时间/操作者/主机/进程/命令行；
2. **命令级审计**：真的跑一遍 ``submit``（假远端）与 ``cancel``，断言两条命令都留下
   "谁 / 何时 / 平台 / 作业 / cache_key / plan_fingerprint" 的可追溯记录；
3. **配额守卫**：``submit`` 在连远端之前按"本次实际要提交的作业"核一遍
   ``max_cost_core_hours``，超了直接拒绝 + 落失败记录 + 落 ``quota_rejected`` 审计，
   不渲染、不上传、不建运行目录；缓存命中的作业不计入。
"""

from __future__ import annotations

import getpass
import io
import json
from pathlib import Path

import pytest
from rich.console import Console

from assayer.cli.commands.submit import _check_submit_quota, run_submit
from assayer.cli.common import load_request
from assayer.models.plan import ExecutionPlan
from assayer.planner.plan import Planner
from assayer.state.guards import QuotaExceededError
from assayer.state.store import AUDIT_SCHEMA, JobStore

REQUEST = Path(__file__).resolve().parent.parent / "examples" / "Si2_relax.yaml"


def _console() -> Console:
    return Console(file=io.StringIO(), width=160, force_terminal=False)


def _plan(context, *, run_id: str = "audit-run") -> ExecutionPlan:
    request = load_request(REQUEST, platform="local")
    spec = context.platform("local")
    engine = context.engine(spec.engine, platform=spec.name)
    return Planner(context.registry, spec, engine, scoring=context.scoring).plan(
        request, request_id=run_id
    )


def _write_plan(plan: ExecutionPlan, directory: Path) -> Path:
    path = directory / f"{plan.request_id}.plan.json"
    path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return path


def _audit_entries(context) -> list[dict]:
    path = context.audit_log
    assert path.is_file(), f"审计日志应存在：{path}"
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


@pytest.fixture
def fake_remote(context, monkeypatch, tmp_path):
    """把 local 平台的传输换成假远端（submit / cancel 都走它）。"""
    from assayer.platforms.local.adapter import LocalAdapter
    from fake_remote import FakeTransport

    transport = FakeTransport(tmp_path / "remote")
    original = LocalAdapter.__init__

    def patched(self, spec, *, name="local", transport=None):
        original(self, spec, name=name, transport=transport or shared_transport)

    shared_transport = transport
    monkeypatch.setattr(LocalAdapter, "__init__", patched, raising=True)
    return transport


def _run_submit(context, plan_path: Path, *, dry_run: bool = False) -> int:
    return run_submit(
        context,
        console=_console(),
        input_path=None,
        plan_path=str(plan_path),
        platform=None,
        only=None,
        yes=True,
        dry_run=dry_run,
        force=False,
    )


# ---------------------------------------------------------------------------
# 1) 审计日志本身：JSONL + 谁/何时/命令
# ---------------------------------------------------------------------------


def test_append_audit_writes_jsonl_with_identity(context):
    context.store.append_audit(
        "submit",
        {
            "run_id": "r-1",
            "step_id": "Si2/opt",
            "platform": "local",
            "cache_key": "abc123",
            "plan_fingerprint": "fp-1",
            "detail": "远端作业 1",
        },
    )

    entries = _audit_entries(context)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["schema"] == AUDIT_SCHEMA
    assert entry["action"] == "submit"
    assert entry["run_id"] == "r-1"
    assert entry["step_id"] == "Si2/opt"
    assert entry["platform"] == "local"
    assert entry["cache_key"] == "abc123"
    assert entry["plan_fingerprint"] == "fp-1"
    # 谁 / 何时 / 在哪 / 哪条命令
    assert entry["actor"] == getpass.getuser()
    assert entry["host"]
    assert isinstance(entry["pid"], int)
    assert entry["cwd"]
    assert "command" in entry
    assert entry["at"].endswith("Z")

    # SQLite 里也要有同一事件的轨迹（审计双落盘）
    events = context.store.events("r-1")
    assert events and events[-1].actor == entry["actor"]
    assert events[-1].evidence["action"] == "submit"


def test_audit_actor_can_be_overridden(context, monkeypatch):
    """共享账号 / CI 用 ASSAYER_ACTOR 标明真实操作者。"""
    monkeypatch.setenv("ASSAYER_ACTOR", "reviewer@lab")
    context.store.append_audit("cancel", {"run_id": "r-2", "step_id": "s"})
    assert _audit_entries(context)[-1]["actor"] == "reviewer@lab"


def test_audit_log_is_append_only(context):
    context.store.append_audit("submit", {"run_id": "r-3", "step_id": "a"})
    context.store.append_audit("cancel", {"run_id": "r-3", "step_id": "b"})
    entries = _audit_entries(context)
    assert [entry["action"] for entry in entries] == ["submit", "cancel"]
    # 每次一个 JSON 对象、一行（JSONL 才能被 grep/流式处理）
    for line in context.audit_log.read_text(encoding="utf-8").splitlines():
        assert json.loads(line)["schema"] == AUDIT_SCHEMA


def test_audit_write_failure_is_visible_not_fatal(context, tmp_path):
    """审计写不进去不能把命令带崩，但必须发出 RuntimeWarning（静默丢审计更糟）。"""
    blocker = tmp_path / "audit-as-dir"
    blocker.mkdir()
    store = JobStore(tmp_path / "state.db", audit_path=blocker)
    with pytest.warns(RuntimeWarning):
        store.append_audit("submit", {"run_id": "r-4", "step_id": "s"})
    # SQLite 那一份仍然落下了
    assert store.events("r-4")


# ---------------------------------------------------------------------------
# 2) 命令级：submit / cancel 都落审计
# ---------------------------------------------------------------------------


def test_submit_writes_audit_entry(context, fake_remote, tmp_path):
    plan = _plan(context, run_id="audit-submit")
    plan_path = _write_plan(plan, tmp_path)

    assert _run_submit(context, plan_path) == 0

    entries = [entry for entry in _audit_entries(context) if entry["action"] == "submit"]
    assert len(entries) == len(plan.steps)
    step_by_id = {step.id: step for step in plan.steps}
    for entry in entries:
        assert entry["run_id"] == "audit-submit"
        assert entry["platform"] == "local"
        assert entry["cache_key"] == step_by_id[entry["step_id"]].cache_key
        assert entry["plan_fingerprint"] == plan.fingerprint
        assert entry["material_fingerprint"] == plan.material_fingerprint
        assert entry["remote_job_id"]
        assert entry["scheduler"] == "local"
        assert entry["actor"] == getpass.getuser()
    # 真的提交了（假远端收到过 sbatch/nohup 一类命令）
    assert fake_remote.commands


def test_cancel_writes_audit_entry(context, fake_remote, tmp_path):
    from typer.testing import CliRunner

    from assayer.cli.main import app

    plan = _plan(context, run_id="audit-cancel")
    plan_path = _write_plan(plan, tmp_path)
    assert _run_submit(context, plan_path) == 0

    result = CliRunner().invoke(app, ["cancel", "audit-cancel"])

    assert result.exit_code == 0, result.output
    entries = [entry for entry in _audit_entries(context) if entry["action"] == "cancel"]
    assert len(entries) == len(plan.steps)
    for entry in entries:
        assert entry["run_id"] == "audit-cancel"
        assert entry["platform"] == "local"
        assert entry["cache_key"]
        assert entry["plan_fingerprint"] == plan.fingerprint
        assert entry["remote_job_id"]
        assert entry["state_before"] in {"QUEUED", "RUNNING"}
        assert entry["actor"] == getpass.getuser()


# ---------------------------------------------------------------------------
# 3) 配额守卫：超配额直接拒绝，不连接远端
# ---------------------------------------------------------------------------


def test_submit_rejects_over_quota_before_any_remote_action(context, fake_remote, tmp_path):
    plan = _plan(context, run_id="quota-reject")
    # local 平台配额 200 core·h；把第一个作业抬到 500 ⇒ 必然超
    plan.steps[0].estimated_core_hours = 500.0
    plan_path = _write_plan(plan, tmp_path)

    with pytest.raises(QuotaExceededError) as raised:
        _run_submit(context, plan_path)

    message = str(raised.value)
    assert "200.0 core·h" in message or "200 core·h" in message
    assert "max_cost_core_hours" in message
    # 拒绝发生在渲染/上传/提交之前
    assert fake_remote.commands == []
    assert not context.runs("quota-reject").exists()
    # 失败记录 + 审计
    failures = context.store.list_failures("quota-reject")
    assert failures and "配额" in failures[0]["reason"]
    rejected = [entry for entry in _audit_entries(context) if entry["action"] == "quota_rejected"]
    assert rejected and rejected[-1]["limit"] == 200
    assert rejected[-1]["estimated_core_hours"] >= 500.0


def test_quota_guard_excludes_cache_hits_and_applies_step_override(context):
    plan = _plan(context, run_id="quota-accounting")
    spec = context.platform("local")
    step = plan.steps[0]
    step.estimated_core_hours = 500.0
    step.cache_hit = True  # 命中缓存的作业不提交、不花机时 ⇒ 不计入

    # 全部命中：0 core·h，不触发
    _check_submit_quota(context, plan, [step], spec)

    # 未命中但参数把上限收紧到 1 core·h ⇒ 拒绝（平台 200 与 1 取小）
    step.cache_hit = False
    step.estimated_core_hours = 2.0
    step.resolved_parameters["max_cost_core_hours"] = 1.0
    with pytest.raises(QuotaExceededError) as raised:
        _check_submit_quota(context, plan, [step], spec)
    assert "1.0 core·h" in str(raised.value)


def test_submit_guard_maps_quota_rejection_to_failure_exit_code(context, fake_remote, tmp_path):
    """CLI 层把配额拒绝翻译成稳定退出码（EXIT_FAILURE），而不是抛栈。"""
    from assayer.cli import main as cli_main

    plan = _plan(context, run_id="quota-exit")
    plan.steps[0].estimated_core_hours = 500.0
    plan_path = _write_plan(plan, tmp_path)

    code = cli_main._guard(
        "submit",
        run_submit,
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
    assert code == cli_main.EXIT_FAILURE


# ---------------------------------------------------------------------------
# 5) doctor：审计日志不可写时报 WARN（不是 FAIL、也不是静默）
# ---------------------------------------------------------------------------


def test_doctor_warns_when_audit_log_is_unwritable(context, tmp_path, monkeypatch):
    from assayer.cli.commands import doctor as doctor_module

    # 让 $ASSAYER_HOME/audit.log 是一个**目录**：父目录可建，但追加打开必失败
    bad_home = tmp_path / "home"
    bad_home.mkdir()
    (bad_home / "audit.log").mkdir()
    monkeypatch.setattr(context, "home", bad_home)

    captured: dict[str, list] = {}
    monkeypatch.setattr(
        doctor_module,
        "_print_checks",
        lambda console, checks: captured.setdefault("checks", checks),
    )
    doctor_module.run_doctor(
        context, console=Console(file=io.StringIO(), width=120), platform="local"
    )

    rows = {name: verdict for name, verdict, _ in captured["checks"]}
    assert rows["审计日志"] == "WARN", "审计不可写只算 WARN，但必须报出来"
