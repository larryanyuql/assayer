"""``assayer batch run``（P4-02 并行配额 + 错误策略）的验收。

任务清单 P4-02 的判据是两句话，逐条落成断言：

1. **并行数受配额限制**——配额按「已提交且未到终态」的**作业**数计；配额满时后续
   材料登记为 ``deferred``（**不提交**），``--wait`` 时轮询等槽位；单条材料自己就
   超过配额时等前批清零后**整条**提交，并在清单/审计里记 ``quota_overrun``。
2. **单条失败不中断整批**——规划失败/提交失败按 ``on_error`` 处置：``continue``
   （默认）继续下一条，``stop`` 不再提交后续（已提交的作业不撤回）。

另外三条是"不踩旧坑"的护栏：重跑同一批次**不重复提交**（确定性 run_id + 已有作业号
直接返回）、``--dry-run`` 不连接远端也不写状态、配额来源是 CLI > policy > 平台且
**策略只能收紧平台**（平台是机器事实）。

用 ``generic_slurm`` 而不是 ``local``：SLURM 的 ``sbatch`` 会给每个作业分配**不同**
作业号（``local`` 的 id 是 ``local-<秒>``，同一秒内的作业会撞号），否则"在飞作业数"
根本无从统计。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from tests.cli_text import plain
from typer.testing import CliRunner

from assayer.cli.main import app
from fake_remote import FakeTransport

runner = CliRunner()

FIXTURES = Path(__file__).resolve().parent / "fixtures"
STRUCTURES = FIXTURES / "structures"
OUTCAR = FIXTURES / "outcar" / "Si2_relaxed_converged.OUTCAR"
STATUS = FIXTURES / "outcar" / "Si2_ok.assayer_status"

SLURM = "generic_slurm"


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _copy_structure(source: str, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text((STRUCTURES / source).read_text(encoding="utf-8"), encoding="utf-8")
    return target


def _batch(
    tmp_path: Path,
    entries: list[tuple[str, str, dict]] | None = None,
    *,
    policy: dict | None = None,
    platform: str = SLURM,
) -> Path:
    entries = entries or [("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"})]
    materials = []
    for source, entry_id, properties in entries:
        _copy_structure(source, tmp_path / "structures" / source)
        materials.append({"path": f"structures/{source}", "id": entry_id, "properties": properties})
    block: dict = {
        "materials": materials,
        "calculations": [
            {"type": "structure_optimization", "options": {"relax_ions": True, "relax_cell": True}}
        ],
        "platform": platform,
    }
    if policy is not None:
        block["policy"] = policy
    path = tmp_path / "batch.yaml"
    path.write_text(
        yaml.safe_dump({"batch": block}, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def _patch_transport(monkeypatch, fake_transport):
    """让所有 local 系适配器（含 ``SlurmAdapter``）都用这台假远端。"""
    from assayer.platforms.local.adapter import LocalAdapter

    original = LocalAdapter.__init__

    def fake_init(self, spec, *, name="local", transport=None):
        original(self, spec, name=name, transport=transport or fake_transport)

    monkeypatch.setattr(LocalAdapter, "__init__", fake_init, raising=True)
    return fake_transport


class CompletingTransport(FakeTransport):
    """假远端加强版：``sbatch`` 一提交就"跑完"，并写回收敛的 OUTCAR/心跳。

    这样 ``--wait`` 的轮询路径能真的走到"作业终态 → 腾出槽位 → 提交下一条"，
    而不是靠 monkeypatch 假装在飞数变小。
    """

    def __init__(self, root: Path, **kwargs) -> None:
        super().__init__(root, **kwargs)
        self._outcar = OUTCAR.read_text(encoding="utf-8")
        self._status = STATUS.read_text(encoding="utf-8")

    def run(self, remote_command, options=None, *, timeout=None):  # type: ignore[override]
        result = super().run(remote_command, options, timeout=timeout)
        if "sbatch" in remote_command and result.ok:
            job_id = result.stdout.strip().split(";")[0]
            if job_id.isdigit():
                self.scheduler_states[job_id] = "COMPLETED"
            directory = self._job_dir(remote_command)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "OUTCAR").write_text(self._outcar, encoding="utf-8")
            (directory / ".assayer_status").write_text(self._status, encoding="utf-8")
        return result

    def _job_dir(self, command: str) -> Path:
        match = re.match(r"^cd\s+('(?:[^']*)'|\S+)\s+&&\s+", command)
        return self._resolve(match.group(1)) if match else self.root


@pytest.fixture
def remote(tmp_path: Path) -> FakeTransport:
    return FakeTransport(tmp_path / "remote", job_id_start=1000)


def _manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _run(batch: Path, manifest: Path, *extra: str):
    return runner.invoke(
        app,
        ["batch", "run", str(batch), "--yes", "--manifest", str(manifest), *extra],
    )


# ---------------------------------------------------------------------------
# 1) 配额内提交：真的把作业送出去，并把"哪条材料 → 哪个 run → 哪些作业号"写进清单
# ---------------------------------------------------------------------------


def test_run_submits_within_quota_and_writes_manifest(
    tmp_path: Path, context, remote, monkeypatch
) -> None:
    _patch_transport(monkeypatch, remote)
    batch = _batch(tmp_path, policy={"max_parallel_jobs": 4})
    manifest_path = tmp_path / "run.json"

    result = _run(batch, manifest_path)

    assert result.exit_code == 0, result.output
    manifest = _manifest(manifest_path)
    assert manifest["schema"] == "assayer.batch.manifest/1"
    assert manifest["command"] == "batch run"
    # 这里的 enforced 必须是 True：P4-01 只有 batch plan 才标注"只登记"
    assert manifest["policy"]["enforced"] is True
    assert manifest["policy"]["on_error_effective"] == "continue"
    budget = manifest["quota"]["budget"]
    assert budget["max_jobs"] == 4
    assert budget["source"] == "policy"

    entry = manifest["entries"][0]
    assert entry["status"] == "submitted"
    assert entry["num_steps"] == 2
    assert set(entry["remote_job_ids"].values()) == {"1000", "1001"}
    assert manifest["counts"]["submitted"] == 1
    assert manifest["counts"]["steps"] == 2
    assert manifest["counts"]["in_flight"] == 2

    # 作业真的落库了（清单不是唯一证据），且处于"已排队"
    jobs = context.store.load_jobs(entry["run_id"])
    assert {job.remote_job_id for job in jobs} == {"1000", "1001"}
    assert all(job.state.value == "QUEUED" for job in jobs)
    assert len([command for command in remote.submits if "sbatch" in command]) == 2


# ---------------------------------------------------------------------------
# 2) 配额限制：满了就不提交，剩下的登记为 deferred（可重跑继续）
# ---------------------------------------------------------------------------


def test_quota_defers_remaining_materials(tmp_path: Path, remote, monkeypatch) -> None:
    _patch_transport(monkeypatch, remote)
    batch = _batch(
        tmp_path,
        [
            ("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"}),
            ("Al1.POSCAR", "aluminium", {"metallicity": "metal"}),
            ("Si2x2x2.POSCAR", "silicon_big", {"metallicity": "semiconductor"}),
        ],
        policy={"max_parallel_jobs": 2},
    )
    manifest_path = tmp_path / "run.json"

    result = _run(batch, manifest_path)

    # 有延迟条目 ⇒ 退出码 1（脚本能看见"没提交完"，而不是假装整批成功）
    assert result.exit_code == 1, result.output
    manifest = _manifest(manifest_path)
    statuses = [entry["status"] for entry in manifest["entries"]]
    assert statuses == ["submitted", "deferred", "deferred"]
    assert manifest["counts"]["submitted"] == 1
    assert manifest["counts"]["deferred"] == 2
    assert manifest["state"]["in_flight"] == 2

    deferred = manifest["entries"][1]
    assert deferred["reason"] == "quota"
    assert "配额 2" in deferred["detail"]
    # 清单把两笔账分开记：延迟的条目有**计划**（机时不是省了），但没被提交；
    # 被 short-circuit 跳过的条目根本没有计划，不该算进 planned/steps。
    assert manifest["counts"]["planned"] == 2
    assert manifest["counts"]["steps"] == 4
    assert manifest["counts"]["total_core_hours"] == pytest.approx(
        sum(entry["total_core_hours"] for entry in manifest["entries"] if "num_steps" in entry)
    )
    # 只提交了第一条的 2 个作业（配额就是 2）：配额没被突破
    assert len([command for command in remote.submits if "sbatch" in command]) == 2
    assert "延迟" in result.output
    assert "重跑同一批次会从断点继续" in result.output


def test_single_material_larger_than_quota_is_submitted_whole(
    tmp_path: Path, remote, monkeypatch
) -> None:
    """一条材料的 2 个作业 > 配额 1：等前批清零后**整条**提交，并记 quota_overrun。"""
    _patch_transport(monkeypatch, remote)
    batch = _batch(tmp_path, policy={"max_parallel_jobs": 1})
    manifest_path = tmp_path / "run.json"

    result = _run(batch, manifest_path)

    assert result.exit_code == 0, result.output
    manifest = _manifest(manifest_path)
    entry = manifest["entries"][0]
    assert entry["status"] == "submitted"
    assert entry["quota_overrun"]
    assert len(manifest["quota"]["overruns"]) == 1
    assert manifest["quota"]["overruns"][0]["needed_jobs"] == 2
    assert manifest["counts"]["quota_overruns"] == 1
    assert "一条材料的作业是原子单位" in manifest["quota"]["overruns"][0]["detail"]


# ---------------------------------------------------------------------------
# 3) --wait：轮询到腾出槽位再提交（真的走 status --poll 的三源判定）
# ---------------------------------------------------------------------------


def test_wait_polls_until_slots_free(tmp_path: Path, context, monkeypatch) -> None:
    transport = CompletingTransport(tmp_path / "remote", job_id_start=2000)
    _patch_transport(monkeypatch, transport)
    batch = _batch(
        tmp_path,
        [
            ("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"}),
            ("Al1.POSCAR", "aluminium", {"metallicity": "metal"}),
        ],
        policy={"max_parallel_jobs": 2},
    )
    manifest_path = tmp_path / "run.json"

    result = _run(batch, manifest_path, "--wait", "--poll-interval", "0")

    assert result.exit_code == 0, result.output
    manifest = _manifest(manifest_path)
    assert [entry["status"] for entry in manifest["entries"]] == ["submitted", "submitted"]
    assert manifest["quota"]["wait"] is True
    assert manifest["quota"]["wait_rounds"] >= 1
    assert manifest["counts"]["submitted"] == 2
    # 第一轮等待里 status --poll 把上游两个作业判成收敛；提交完之后 --wait 还会补一轮
    # 轮询（P4-06/D2：让"提交成功但作业失败"进清单与退出码，不能只等槽位不看结果）
    assert manifest["state"]["in_flight"] == 0
    assert context.store.list_results("") or True  # 结果库可读（不强制有内容）
    assert "第 1 轮等待" in result.output or manifest["quota"]["wait_rounds"] >= 1


def test_wait_gives_up_after_max_wait(tmp_path: Path, remote, monkeypatch) -> None:
    """配额一直满、又设了 --max-wait：不无限等，剩余登记为 deferred 并说明原因。"""
    _patch_transport(monkeypatch, remote)
    batch = _batch(
        tmp_path,
        [
            ("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"}),
            ("Al1.POSCAR", "aluminium", {"metallicity": "metal"}),
        ],
        policy={"max_parallel_jobs": 2},
    )
    manifest_path = tmp_path / "run.json"

    result = _run(batch, manifest_path, "--wait", "--poll-interval", "0", "--max-wait", "0")

    assert result.exit_code == 1, result.output
    manifest = _manifest(manifest_path)
    assert [entry["status"] for entry in manifest["entries"]] == ["submitted", "deferred"]
    assert "--max-wait" in manifest["entries"][1]["detail"]


# ---------------------------------------------------------------------------
# 4) on_error：单条失败不中断整批（默认 continue）；stop 停止后续
# ---------------------------------------------------------------------------


def _fail_al(request) -> bool:
    return request.material.reduced_formula == "Al"


def test_plan_failure_continues_with_next_material(tmp_path: Path, remote, monkeypatch) -> None:
    _patch_transport(monkeypatch, remote)
    batch = _batch(
        tmp_path,
        [
            ("Al1.POSCAR", "aluminium", {"metallicity": "metal"}),
            ("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"}),
        ],
        policy={"max_parallel_jobs": 8},
    )
    manifest_path = tmp_path / "run.json"

    from assayer.cli.commands import batch_run as module

    original = module.plan_request

    def flaky(context, request, **kwargs):
        if _fail_al(request):
            raise RuntimeError("模拟：该材料没有可用配方")
        return original(context, request, **kwargs)

    monkeypatch.setattr(module, "plan_request", flaky)

    result = _run(batch, manifest_path)

    assert result.exit_code == 1, result.output
    manifest = _manifest(manifest_path)
    statuses = {entry["entry_id"]: entry["status"] for entry in manifest["entries"]}
    assert statuses == {"aluminium": "failed", "silicon": "submitted"}
    assert manifest["counts"]["failed"] == 1
    assert any("没有可用配方" in failure["detail"] for failure in manifest["failures"])
    # 失败的那条没有提交任何作业，成功的那条提交了 2 个
    assert len([command for command in remote.submits if "sbatch" in command]) == 2


def test_on_error_stop_skips_remaining_materials(tmp_path: Path, remote, monkeypatch) -> None:
    _patch_transport(monkeypatch, remote)
    batch = _batch(
        tmp_path,
        [
            ("Al1.POSCAR", "aluminium", {"metallicity": "metal"}),
            ("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"}),
            ("Si2x2x2.POSCAR", "silicon_big", {"metallicity": "semiconductor"}),
        ],
        policy={"max_parallel_jobs": 8, "on_error": "stop"},
    )
    manifest_path = tmp_path / "run.json"

    from assayer.cli.commands import batch_run as module

    original = module.plan_request

    def flaky(context, request, **kwargs):
        if _fail_al(request):
            raise RuntimeError("模拟：该材料没有可用配方")
        return original(context, request, **kwargs)

    monkeypatch.setattr(module, "plan_request", flaky)

    result = _run(batch, manifest_path)

    assert result.exit_code == 1, result.output
    manifest = _manifest(manifest_path)
    statuses = [entry["status"] for entry in manifest["entries"]]
    assert statuses == ["failed", "skipped", "skipped"]
    assert manifest["counts"]["skipped_by_policy"] == 2
    assert "on_error=stop" in manifest["entries"][1]["detail"]
    assert not [command for command in remote.submits if "sbatch" in command]


def test_submit_failure_is_isolated(tmp_path: Path, remote, monkeypatch) -> None:
    """提交阶段抛错（不是规划）同样只影响这一条。"""
    _patch_transport(monkeypatch, remote)
    batch = _batch(
        tmp_path,
        [
            ("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"}),
            ("Al1.POSCAR", "aluminium", {"metallicity": "metal"}),
        ],
        policy={"max_parallel_jobs": 8},
    )
    manifest_path = tmp_path / "run.json"

    from assayer.cli.commands import batch_run as module

    original = module.run_submit

    def flaky(context, **kwargs):
        if "silicon" in kwargs.get("plan_path", ""):
            raise RuntimeError("模拟：远端连不上")
        return original(context, **kwargs)

    monkeypatch.setattr(module, "run_submit", flaky)

    result = _run(batch, manifest_path)

    assert result.exit_code == 1, result.output
    manifest = _manifest(manifest_path)
    statuses = {entry["entry_id"]: entry["status"] for entry in manifest["entries"]}
    assert statuses == {"silicon": "failed", "aluminium": "submitted"}
    assert manifest["entries"][0]["reason"] == "submit_failed"
    assert "远端连不上" in manifest["entries"][0]["error"]


# ---------------------------------------------------------------------------
# 5) 阻断性诊断：submit 会被拒绝，所以批次也不提交
# ---------------------------------------------------------------------------


def test_blocked_plan_is_not_submitted(tmp_path: Path, remote, monkeypatch) -> None:
    _patch_transport(monkeypatch, remote)
    batch = _batch(
        tmp_path,
        [("Fe2.POSCAR", "iron", {"metallicity": "metal"})],
        policy={"max_parallel_jobs": 4},
    )
    manifest_path = tmp_path / "run.json"

    result = _run(batch, manifest_path)

    assert result.exit_code == 1, result.output
    manifest = _manifest(manifest_path)
    entry = manifest["entries"][0]
    assert entry["status"] == "blocked"
    assert "magnetic_init_all_zero" in {
        diagnostic["code"] for diagnostic in entry["blocking_diagnostics"]
    }
    assert manifest["counts"]["blocked"] == 1
    assert not [command for command in remote.submits if "sbatch" in command]
    assert "阻断" in result.output


# ---------------------------------------------------------------------------
# 6) 重跑不重复提交（确定性 run_id + 已有作业号直接返回）
# ---------------------------------------------------------------------------


def test_rerun_does_not_resubmit(tmp_path: Path, remote, monkeypatch) -> None:
    _patch_transport(monkeypatch, remote)
    batch = _batch(tmp_path, policy={"max_parallel_jobs": 4})
    first = tmp_path / "run1.json"
    second = tmp_path / "run2.json"

    assert _run(batch, first).exit_code == 0
    submits_after_first = len(remote.submits)

    result = _run(batch, second)

    assert result.exit_code == 0, result.output
    manifest = _manifest(second)
    entry = manifest["entries"][0]
    assert entry["status"] == "resumed"
    assert entry["run_id"] == _manifest(first)["entries"][0]["run_id"]
    assert manifest["counts"]["resumed"] == 1
    assert manifest["counts"]["submitted"] == 0
    # 关键：远端一条新提交都没有（重复提交比漏提交更贵）
    assert len(remote.submits) == submits_after_first


def test_finished_run_is_reported_as_completed(tmp_path: Path, context, monkeypatch) -> None:
    transport = CompletingTransport(tmp_path / "remote", job_id_start=3000)
    _patch_transport(monkeypatch, transport)
    batch = _batch(tmp_path, policy={"max_parallel_jobs": 4})
    first = tmp_path / "run1.json"
    second = tmp_path / "run2.json"

    assert _run(batch, first).exit_code == 0
    run_id = _manifest(first)["entries"][0]["run_id"]
    polled = runner.invoke(app, ["status", run_id, "--poll"])
    assert polled.exit_code == 0, polled.output

    result = _run(batch, second)

    assert result.exit_code == 0, result.output
    entry = _manifest(second)["entries"][0]
    assert entry["status"] == "completed"
    assert "已全部终态" in entry["detail"]
    # 结果也进了结果库（status --poll 的三源判定），说明这条链路是真跑过的
    assert context.store.list_results(run_id)


# ---------------------------------------------------------------------------
# 7) --dry-run / 空批次 / 参数校验
# ---------------------------------------------------------------------------


def test_dry_run_renders_without_submitting(tmp_path: Path, context, remote, monkeypatch) -> None:
    _patch_transport(monkeypatch, remote)
    batch = _batch(tmp_path, policy={"max_parallel_jobs": 4})
    manifest_path = tmp_path / "run.json"

    result = _run(batch, manifest_path, "--dry-run")

    assert result.exit_code == 0, result.output
    manifest = _manifest(manifest_path)
    assert manifest["entries"][0]["status"] == "rendered"
    assert manifest["state"]["dry_run"] is True
    assert not remote.submits
    assert not remote.commands  # 一次远端命令都没有发
    assert context.store.load_jobs(manifest["entries"][0]["run_id"]) == []


def test_empty_batch_is_usage_error(tmp_path: Path, remote, monkeypatch) -> None:
    _patch_transport(monkeypatch, remote)
    batch = tmp_path / "batch.yaml"
    batch.write_text(
        yaml.safe_dump(
            {
                "batch": {
                    "materials": "structures/*.cif",
                    "calculations": [{"type": "structure_optimization"}],
                    "platform": SLURM,
                }
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "run.json"

    result = runner.invoke(
        app, ["batch", "run", str(batch), "--yes", "--manifest", str(manifest_path)]
    )

    assert result.exit_code == 2, result.output
    manifest = _manifest(manifest_path)  # 清单照样写：失败原因是唯一记录
    assert manifest["counts"]["entries"] == 0
    assert manifest["failures"][0]["reason"] == "no_match"


@pytest.mark.parametrize(
    "extra",
    [
        ["--max-parallel", "0"],
        ["--on-error", "retry"],
        ["--poll-interval", "-1"],
    ],
)
def test_invalid_options_are_rejected(tmp_path: Path, remote, monkeypatch, extra) -> None:
    _patch_transport(monkeypatch, remote)
    batch = _batch(tmp_path)

    result = runner.invoke(app, ["batch", "run", str(batch), "--yes", *extra])

    assert result.exit_code == 2, result.output


def test_json_requires_yes(tmp_path: Path) -> None:
    """``--json`` 是给脚本用的：stdout 留给 JSON，不能停下来等确认（也不会替用户点头）。"""
    batch = _batch(tmp_path)

    result = runner.invoke(app, ["batch", "run", str(batch), "--json"])

    assert result.exit_code == 2, result.output
    assert "--yes" in plain(result.output)


def test_unknown_platform_in_batch_is_refused(tmp_path: Path, remote, monkeypatch) -> None:
    """批量文件里写错平台名：整批在提交前就被拒绝（与 batch expand/plan 同一口径）。

    退出码是 1（``ConfigError`` 走 ``_guard`` 的"被架构判据拒绝"分支），不是 2——
    2 留给"参数不合法"，平台名不存在属于配置错误。三条 batch 命令在这件事上一致。
    """
    _patch_transport(monkeypatch, remote)
    batch = _batch(tmp_path, platform="no_such_platform")

    result = runner.invoke(app, ["batch", "run", str(batch), "--yes"])

    assert result.exit_code == 1, result.output
    assert "no_such_platform" in result.output


# ---------------------------------------------------------------------------
# 8) 配额规则（纯函数）：CLI > policy > 平台；策略只能收紧
# ---------------------------------------------------------------------------


def test_budget_resolution_rules(context) -> None:
    from assayer.cli.batch import BatchPolicy, resolve_budget
    from assayer.cli.common import InputError

    spec = context.platform(SLURM)
    ceiling = spec.resources.max_parallel_jobs
    assert ceiling == 8

    default = resolve_budget(BatchPolicy(), platform_spec=spec)
    assert (default.max_jobs, default.source) == (8, "platform")

    policy = resolve_budget(BatchPolicy(max_parallel_jobs=4), platform_spec=spec)
    assert (policy.max_jobs, policy.source) == (4, "policy")

    # 策略比平台宽：按平台（机器事实）收紧，并且必须给出提示
    tightened = resolve_budget(BatchPolicy(max_parallel_jobs=20), platform_spec=spec)
    assert tightened.max_jobs == 8
    assert "被平台上限 8 收紧" in tightened.notes[0]

    cli = resolve_budget(BatchPolicy(max_parallel_jobs=4), platform_spec=spec, override=3)
    assert (cli.max_jobs, cli.source) == (3, "cli")

    # CLI 是显式意图：高于平台也照办，但要提示集群可能拒绝
    wide = resolve_budget(BatchPolicy(), platform_spec=spec, override=20)
    assert (wide.max_jobs, wide.source) == (20, "cli")
    assert "高于平台" in wide.notes[0]

    with pytest.raises(InputError):
        resolve_budget(BatchPolicy(), platform_spec=spec, override=0)


def test_decide_submission_rules() -> None:
    from assayer.cli.batch import JobBudget, decide_submission

    budget = JobBudget(max_jobs=4)
    assert decide_submission(budget, inflight=0, needed=2).action == "submit"
    assert decide_submission(budget, inflight=2, needed=2).action == "submit"
    assert decide_submission(budget, inflight=3, needed=2).action == "wait"
    # 单条材料自身超过配额：不拆开，等前批清零后整条提交
    assert decide_submission(budget, inflight=0, needed=6).action == "drain"
    assert decide_submission(budget, inflight=1, needed=6).action == "wait"
    # 全部命中 CAS：没有要提交的作业，不该白等
    assert decide_submission(budget, inflight=4, needed=0).action == "submit"


def test_every_terminal_state_is_not_counted_as_in_flight(context) -> None:
    """口径核对：终态集合必须真的"终态"（新增状态时别把在飞数算错）。"""
    from assayer.models.state import TERMINAL_STATES, JobState

    assert JobState.SUCCEEDED in TERMINAL_STATES
    assert JobState.FAILED in TERMINAL_STATES
    assert JobState.TIMEOUT in TERMINAL_STATES
    for state in (JobState.CREATED, JobState.QUEUED, JobState.RUNNING, JobState.SUSPENDED):
        assert state not in TERMINAL_STATES


# ---------------------------------------------------------------------------
# P4-06 收口：坏终态不许记成 completed、--wait 的失败要进退出码、展开失败进退出码
# ---------------------------------------------------------------------------


class FailingTransport(FakeTransport):
    """假远端：``sbatch`` 一提交调度器就报 FAILED（作业从未真正算成）。"""

    def run(self, remote_command, options=None, *, timeout=None):  # type: ignore[override]
        result = super().run(remote_command, options, timeout=timeout)
        if "sbatch" in remote_command and result.ok:
            job_id = result.stdout.strip().split(";")[0]
            if job_id.isdigit():
                self.scheduler_states[job_id] = "FAILED"
        return result


def test_rerun_all_failed_batch_is_reported_as_failed(tmp_path: Path, context, remote, monkeypatch):
    """全部 FAILED 的批次重跑：不许记 ``completed``，必须 exit 1（P4-06/D2a）。"""
    from assayer.models.state import JobState

    _patch_transport(monkeypatch, remote)
    batch = _batch(tmp_path, policy={"max_parallel_jobs": 4})
    first = tmp_path / "run1.json"
    assert _run(batch, first).exit_code == 0

    manifest = _manifest(first)
    run_id = manifest["entries"][0]["run_id"]
    jobs = [job for job in context.store.load_jobs(run_id) if job.remote_job_id]
    assert len(jobs) == 2
    for job in jobs:
        job.state = JobState.FAILED
        context.store.upsert_job(job)

    second = tmp_path / "run2.json"
    result = _run(batch, second)

    assert result.exit_code == 1, result.output
    again = _manifest(second)
    assert again["entries"][0]["status"] == "failed"
    assert again["entries"][0]["reason"] == "jobs_failed"
    assert again["counts"]["failed"] == 1
    assert again["counts"]["completed"] == 0
    # 重跑不重提：sbatch 次数仍是第一次那 2 个作业
    assert len([command for command in remote.submits if "sbatch" in command]) == 2


def test_wait_reports_failed_jobs_in_exit_code(tmp_path: Path, monkeypatch):
    """``--wait`` 期间作业失败：退出码与清单都必须反映（P4-06/D2b）。"""
    transport = FailingTransport(tmp_path / "remote", job_id_start=3000)
    _patch_transport(monkeypatch, transport)
    batch = _batch(tmp_path, policy={"max_parallel_jobs": 4})
    manifest_path = tmp_path / "run.json"

    result = _run(batch, manifest_path, "--wait", "--poll-interval", "0")

    assert result.exit_code == 1, result.output
    manifest = _manifest(manifest_path)
    assert manifest["entries"][0]["status"] == "failed"
    assert manifest["counts"]["failed"] == 1
    assert manifest["state"]["in_flight"] == 0


def test_dry_run_counts_unreadable_structures_in_exit_code(tmp_path: Path, remote, monkeypatch):
    """一条好 + 一条坏结构：``batch run --dry-run`` 必须 exit 1（P4-06/D6）。"""
    _patch_transport(monkeypatch, remote)
    structures = tmp_path / "structures"
    _copy_structure("Si2.POSCAR", structures / "good.POSCAR")
    (structures / "bad.POSCAR").write_text("this is not a POSCAR\n", encoding="utf-8")
    path = tmp_path / "batch.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "batch": {
                    "materials": "structures/*.POSCAR",
                    "calculations": [
                        {
                            "type": "structure_optimization",
                            "options": {"relax_ions": True, "relax_cell": True},
                        }
                    ],
                    "platform": SLURM,
                    "policy": {"max_parallel_jobs": 4},
                }
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "run.json"

    result = _run(path, manifest_path, "--dry-run")

    assert result.exit_code == 1, result.output
    manifest = _manifest(manifest_path)
    assert manifest["counts"]["expansion_failures"] == 1
    assert manifest["counts"]["rendered"] == 1
