"""``assayer workflow``（P4-04 分级筛选工作流）的验收。

任务清单 §7 的判据是一句话：**粗筛参数与升级策略正确**。这里把它拆成四组断言：

1. **粗筛参数**：``workflow plan`` 里粗筛阶段解析后的 ``EDIFF``/``EDIFFG``/``NSW``/
   k 网格就是工作流文档写的那一套（而不是配方默认值）；
2. **升级策略**：升级阶段**不继承**粗筛的降级项（参数回到配方默认的 1E-6 / -0.01 /
   密度 40），输入是粗筛最后一个作业的 ``CONTCAR``（材料指纹因此变化）；
3. **筛选**：``passed`` / ``rejected`` / ``no_result`` / ``pending`` 四类判定各自的
   触发条件与理由（``checks`` 带规则、期望、实测值）；被筛掉的材料**不升级**；
4. **边界**：批次的 ``workflow:`` 与 ``template:/calculations:`` 互斥、
   ``batch expand/plan/run`` 拒绝分级批次、``--no-wait`` 可以断点续跑、
   ``--dry-run`` 不连远端。

用 ``generic_slurm`` + 假远端（与 ``test_batch_run.py`` 同一套）：作业提交后立刻"跑完"
并写回 OUTCAR/``.assayer_status``/CONTCAR，所以"阶段 1 跑完 → 筛选 → 阶段 2 提交"
整条链路可以在离线测试里真的走一遍。
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from assayer.cli.main import app
from assayer.cli.workflow import (
    DECISION_NO_RESULT,
    DECISION_PASSED,
    DECISION_PENDING,
    DECISION_REJECTED,
    SUMMARY_SCHEMA,
    decision_counts,
    discover_workflows,
    evaluate_screen,
    final_step,
    load_workflow,
    render_csv,
    render_markdown,
    summary_document,
)
from assayer.models.material import MaterialSpec
from assayer.registry.workflow import (
    ScreenRules,
    WorkflowValidationError,
    load_workflow_file,
    validate_workflow_document,
)
from fake_remote import FakeTransport

runner = CliRunner()

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FIXTURES = HERE / "fixtures"
STRUCTURES = FIXTURES / "structures"
OUTCAR = FIXTURES / "outcar" / "Si2_relaxed_converged.OUTCAR"
STATUS = FIXTURES / "outcar" / "Si2_ok.assayer_status"
BUILTIN_WORKFLOW = REPO / "recipes" / "builtin" / "workflows" / "high_throughput.yaml"

SLURM = "generic_slurm"


# ---------------------------------------------------------------------------
# 辅助：结构、批次、假远端
# ---------------------------------------------------------------------------


def _copy_structure(source: str, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text((STRUCTURES / source).read_text(encoding="utf-8"), encoding="utf-8")
    return target


def _relaxed_contcar(poscar: Path, *, scale: float = 1.004) -> str:
    """把结构"弛豫"一点：晶格整体缩放，指纹因此与原结构不同（升级输入必须换指纹）。"""
    lines = poscar.read_text(encoding="utf-8").splitlines()
    scale_factor = float(lines[1].split()[0])
    lattice = [
        [float(value) * scale * scale_factor for value in lines[index].split()]
        for index in (2, 3, 4)
    ]
    rebuilt = [
        lines[0].replace("POSCAR", "CONTCAR"),
        "1.00000000000000",
        *("  ".join(f"{value:.10f}" for value in row) for row in lattice),
        *lines[5:],
    ]
    return "\n".join(rebuilt) + "\n"


def _workflow_file(tmp_path: Path, *, name: str = "high_throughput") -> Path:
    """把内置工作流复制到临时目录（测试不依赖仓库路径被写）。"""
    target = tmp_path / "workflows" / f"{name}.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(BUILTIN_WORKFLOW.read_text(encoding="utf-8"), encoding="utf-8")
    return target


def _tight_screen_workflow(tmp_path: Path, *, max_force: float) -> Path:
    """同一份工作流，但把粗筛的受力门槛收紧（用来验证"筛掉就不升级"）。"""
    document = yaml.safe_load(BUILTIN_WORKFLOW.read_text(encoding="utf-8"))
    document["id"] = "high_throughput_tight"
    document["stages"][0]["screen"]["max_force_ev_per_ang"] = max_force
    target = tmp_path / "workflows" / "high_throughput_tight.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(document, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return target


def _batch(
    tmp_path: Path,
    *,
    entries: list[tuple[str, str, dict]] | None = None,
    workflow: Path | None = None,
    extra: dict | None = None,
    policy: dict | None = None,
) -> Path:
    entries = entries or [
        ("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"}),
        ("Al1.POSCAR", "aluminium", {"metallicity": "metal"}),
    ]
    materials = []
    for source, entry_id, properties in entries:
        _copy_structure(source, tmp_path / "structures" / source)
        materials.append({"path": f"structures/{source}", "id": entry_id, "properties": properties})
    block: dict = {
        "materials": materials,
        "workflow": str(workflow or _workflow_file(tmp_path)),
        "platform": SLURM,
        "policy": policy or {"max_parallel_jobs": 8, "on_error": "continue"},
    }
    block.update(extra or {})
    path = tmp_path / "batch.yaml"
    path.write_text(
        yaml.safe_dump({"batch": block}, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def _patch_transport(monkeypatch, fake_transport):
    from assayer.platforms.local.adapter import LocalAdapter

    original = LocalAdapter.__init__

    def fake_init(self, spec, *, name="local", transport=None):
        original(self, spec, name=name, transport=transport or fake_transport)

    monkeypatch.setattr(LocalAdapter, "__init__", fake_init, raising=True)
    return fake_transport


class CompletingTransport(FakeTransport):
    """假远端加强版：``sbatch`` 一提交就"跑完"并写回 OUTCAR/心跳/**CONTCAR**。

    CONTCAR 是分级筛选的关键：阶段 2 的输入就是它。这里写的是"略为弛豫过"的结构，
    所以升级阶段拿到的材料指纹一定与原始结构不同（测试据此断言"用的是粗筛构型"）。
    """

    def __init__(self, root: Path, **kwargs) -> None:
        super().__init__(root, **kwargs)
        self._outcar = OUTCAR.read_text(encoding="utf-8")
        self._status = STATUS.read_text(encoding="utf-8")
        self._contcars = {
            "Si2.POSCAR": _relaxed_contcar(STRUCTURES / "Si2.POSCAR"),
            "Al1.POSCAR": _relaxed_contcar(STRUCTURES / "Al1.POSCAR"),
        }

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
            poscar = directory / "POSCAR"
            text = poscar.read_text(encoding="utf-8") if poscar.is_file() else ""
            source = "Si2.POSCAR" if "Si " in text or "Si\n" in text else "Al1.POSCAR"
            (directory / "CONTCAR").write_text(self._contcars[source], encoding="utf-8")
        return result

    def _job_dir(self, command: str) -> Path:
        import re

        match = re.match(r"^cd\s+('(?:[^']*)'|\S+)\s+&&\s+", command)
        return self._resolve(match.group(1)) if match else self.root


@pytest.fixture
def remote(tmp_path: Path) -> FakeTransport:
    return FakeTransport(tmp_path / "remote", job_id_start=1000)


def _report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _run(batch: Path, report: Path, *extra: str):
    return runner.invoke(
        app,
        [
            "workflow",
            "run",
            str(batch),
            "--yes",
            "--poll-interval",
            "0",
            "--report",
            str(report),
            *extra,
        ],
    )


def _plan(batch: Path, report: Path, *extra: str):
    return runner.invoke(app, ["workflow", "plan", str(batch), "--report", str(report), *extra])


# ---------------------------------------------------------------------------
# 1) 工作流文档：加载、层、位置相关的默认值
# ---------------------------------------------------------------------------


def test_builtin_workflow_is_discoverable_and_not_a_recipe(context) -> None:
    """内置工作流能被 ``workflow list`` 发现，但**不会**被当成配方加载。"""
    assert context.registry.errors == []
    assert "high_throughput" not in context.registry

    entries = discover_workflows(context.registry)
    assert [entry.id for entry in entries] == ["high_throughput"]
    workflow = entries[0].workflow
    assert entries[0].layer == "builtin"
    assert workflow.version == "1.0.0"
    assert workflow.stage_ids == ["coarse", "upgrade"]
    assert workflow.stages[0].input == "original"
    assert workflow.stages[1].input == "previous"
    assert workflow.stages[0].screen is not None
    assert workflow.stages[0].screen.max_force_ev_per_ang == pytest.approx(0.1)
    assert workflow.stages[1].screen is None


def test_load_workflow_by_id_and_by_path(context, tmp_path: Path) -> None:
    by_id = load_workflow(context.registry, "high_throughput")
    by_path = load_workflow(context.registry, BUILTIN_WORKFLOW)
    assert by_id.id == by_path.id == "high_throughput"
    # 路径也落回它所在的层：报告里"这条规则是内置的还是覆盖的"要能看出来
    assert by_path.layer == "builtin"

    copied = _workflow_file(tmp_path, name="copied")
    document = copied.read_text(encoding="utf-8").replace("id: high_throughput", "id: copied")
    copied.write_text(document, encoding="utf-8")
    entry = load_workflow(context.registry, copied)
    assert entry.id == "copied"
    assert entry.layer == "file"


def test_stage_input_defaults_are_positional() -> None:
    document = {
        "schema": "assayer.workflow/1",
        "id": "toy",
        "version": "1.0.0",
        "stages": [
            {"id": "first", "calculations": [{"type": "structure_optimization"}]},
            {"id": "second", "calculations": [{"type": "structure_optimization"}]},
        ],
    }
    workflow = validate_workflow_document(document)
    assert [stage.input for stage in workflow.stages] == ["original", "previous"]
    # 固化进文档：报告与复核不会有两套解释
    assert workflow.as_dict()["stages"][1]["input"] == "previous"


@pytest.mark.parametrize(
    ("mutation", "needle"),
    [
        ({"schema": "assayer.recipe/1"}, "schema 必须是"),
        ({"stages": []}, "缺少 stages"),
        ({"extra": 1}, "未知键"),
        (
            {
                "stages": [
                    {"id": "a", "calculations": [{"type": "structure_optimization"}]},
                    {"id": "a", "calculations": [{"type": "structure_optimization"}]},
                ]
            },
            "阶段 id 重复",
        ),
        (
            {
                "stages": [
                    {
                        "id": "a",
                        "input": "previous",
                        "calculations": [{"type": "structure_optimization"}],
                    }
                ]
            },
            "不能 input: previous",
        ),
        (
            {"stages": [{"id": "a", "calculations": [{"type": "not_a_type"}]}]},
            "未知 calculation_type",
        ),
        (
            {
                "stages": [
                    {"id": "a", "calculations": [{"type": "structure_optimization", "opt": 1}]}
                ]
            },
            "未知键",
        ),
        (
            {
                "stages": [
                    {
                        "id": "a",
                        "calculations": [{"type": "structure_optimization"}],
                        "screen": {"max_forces": 0.1},
                    }
                ]
            },
            "screen 有未知键",
        ),
        (
            {
                "stages": [
                    {
                        "id": "a",
                        "calculations": [{"type": "structure_optimization"}],
                        "screen": {"require": ["bandgap"]},
                    }
                ]
            },
            "require 里有未知字段",
        ),
        (
            {
                "stages": [
                    {
                        "id": "a",
                        "calculations": [{"type": "structure_optimization"}],
                        "screen": {"band_gap_ev": "约等于1"},
                    }
                ]
            },
            "比较式",
        ),
    ],
)
def test_workflow_document_rejects_bad_input(mutation: dict, needle: str) -> None:
    document = {
        "schema": "assayer.workflow/1",
        "id": "toy",
        "version": "1.0.0",
        "stages": [{"id": "a", "calculations": [{"type": "structure_optimization"}]}],
    }
    document.update(mutation)
    with pytest.raises(WorkflowValidationError) as excinfo:
        validate_workflow_document(document)
    assert needle in str(excinfo.value)


def test_workflow_file_roundtrip(tmp_path: Path) -> None:
    path = _workflow_file(tmp_path)
    workflow = load_workflow_file(path, source_layer="builtin")
    assert workflow.source_layer == "builtin"
    assert workflow.stage("coarse").calculation_types == ["structure_optimization"]


# ---------------------------------------------------------------------------
# 2) 粗筛参数与升级策略（判据的正面）
# ---------------------------------------------------------------------------


def test_plan_shows_coarse_parameters_and_upgrade_defaults(tmp_path: Path) -> None:
    """``workflow plan``：粗筛参数 = 工作流写的降级值；升级参数 = 配方默认值。"""
    batch = _batch(tmp_path)
    report_path = tmp_path / "plan.json"
    result = _plan(batch, report_path)
    assert result.exit_code == 0, result.output

    report = _report(report_path)
    assert report["schema"] == "assayer.workflow.report/1"
    assert report["command"] == "workflow plan"
    assert report["workflow"]["id"] == "high_throughput"
    # 批次里 workflow: 指向的是测试临时目录里的副本 ⇒ 层是 file（指到内置文件时是 builtin）
    assert report["workflow"]["source_layer"] == "file"

    coarse = report["stages"][0]
    assert coarse["id"] == "coarse"
    assert coarse["input"] == "original"
    assert coarse["final"] is False
    assert [entry["status"] for entry in coarse["entries"]] == ["planned", "planned"]
    parameters = coarse["entries"][0]["parameters"]
    assert parameters["EDIFF"] == pytest.approx(1.0e-4)
    assert parameters["EDIFFG"] == pytest.approx(-0.05)
    assert parameters["NSW"] == 60
    assert parameters["kpoints_density"] == pytest.approx(20.0)
    # ENCUT 不动：粗筛只放宽收敛判据与 k 网格（见工作流文件里的说明）
    assert parameters["ENCUT"] == pytest.approx(400.0)
    assert coarse["entries"][0]["final_step"].endswith("relax_cell")
    assert coarse["entries"][0]["blocking"] == 0

    upgrade = report["stages"][1]
    assert upgrade["id"] == "upgrade"
    assert upgrade["preview"] is True
    assert upgrade["parameters"]["EDIFF"] == pytest.approx(1.0e-6)
    assert upgrade["parameters"]["EDIFFG"] == pytest.approx(-0.01)
    assert upgrade["parameters"]["NSW"] == 200
    assert upgrade["parameters"]["kpoints_density"] == pytest.approx(40.0)
    # 升级不继承降级项：两套参数必须真的不同
    assert upgrade["parameters"]["EDIFF"] != pytest.approx(parameters["EDIFF"])
    assert upgrade["parameters"]["kpoints_density"] > parameters["kpoints_density"]


def test_plan_empty_batch_is_usage_error(tmp_path: Path) -> None:
    """一条材料都没展开出来：报告照写（failures 是唯一记录），退出码 2。"""
    block = {
        "materials": "structures/NOPE*.POSCAR",
        "workflow": str(_workflow_file(tmp_path)),
        "platform": SLURM,
        "policy": {"max_parallel_jobs": 4},
    }
    batch = tmp_path / "empty.yaml"
    batch.write_text(
        yaml.safe_dump({"batch": block}, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    report_path = tmp_path / "plan.json"
    result = _plan(batch, report_path)
    assert result.exit_code == 2, result.output
    report = _report(report_path)
    assert report["schema"] == "assayer.workflow.report/1"
    assert [failure["reason"] for failure in report["batch"]["failures"]] == ["no_match"]


# ---------------------------------------------------------------------------
# 3) 筛选判定（单元）：四类判定各自的触发条件
# ---------------------------------------------------------------------------


def _result(**fields):
    from assayer.models.records import ResultRecord

    payload = {
        "run_id": "r1",
        "step_id": "Si/structure_optimization:relax_cell",
        "cache_key": "abc123",
        "energy_ev": -10.8,
        "max_force_ev_per_ang": 0.0089,
        "recorded_at": "2026-12-01T00:00:00+08:00",
    }
    payload.update(fields)
    return ResultRecord(**payload)


def test_screen_passes_when_metrics_within_limits() -> None:
    rules = ScreenRules(require=["energy_ev"], max_force_ev_per_ang=0.1)
    decision = evaluate_screen(rules, result=_result(), jobs=[])
    assert decision.decision == DECISION_PASSED
    assert all(check["passed"] for check in decision.checks)
    assert "最大受力" in decision.reason or decision.reason == "通过"


def test_screen_rejects_force_above_limit() -> None:
    rules = ScreenRules(max_force_ev_per_ang=0.005)
    decision = evaluate_screen(rules, result=_result(), jobs=[])
    assert decision.decision == DECISION_REJECTED
    failed = [check for check in decision.checks if not check["passed"]]
    assert failed[0]["rule"] == "max_force_ev_per_ang"
    assert failed[0]["actual"] == pytest.approx(0.0089)
    assert "0.0089" in decision.reason


def test_screen_rejects_missing_required_field() -> None:
    rules = ScreenRules(require=["band_gap_ev"])
    decision = evaluate_screen(rules, result=_result(), jobs=[])
    assert decision.decision == DECISION_REJECTED
    assert decision.checks[0]["rule"] == "require:band_gap_ev"
    assert "缺证据" in decision.checks[0]["message"]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [(">=0.5", DECISION_PASSED), ("<0.5", DECISION_REJECTED), ("==0.8", DECISION_PASSED)],
)
def test_screen_band_gap_window(expression: str, expected: str) -> None:
    rules = ScreenRules(band_gap_ev=expression)
    decision = evaluate_screen(rules, result=_result(band_gap_ev=0.8), jobs=[])
    assert decision.decision == expected


def test_screen_pending_when_jobs_are_live() -> None:
    from assayer.models.records import JobRecord
    from assayer.models.state import JobState

    job = JobRecord(run_id="r1", step_id="s", state=JobState.RUNNING)
    decision = evaluate_screen(ScreenRules(), result=None, jobs=[job])
    assert decision.decision == DECISION_PENDING
    assert "未到终态" in decision.reason


def test_screen_no_result_reports_failure_reason() -> None:
    from assayer.models.records import JobRecord
    from assayer.models.state import JobState

    job = JobRecord(run_id="r1", step_id="s", state=JobState.FAILED)
    decision = evaluate_screen(
        ScreenRules(),
        result=None,
        jobs=[job],
        failures=[{"reason": "OUTCAR 无收敛证据"}],
    )
    assert decision.decision == DECISION_NO_RESULT
    assert "OUTCAR 无收敛证据" in decision.reason
    assert decision.checks[0]["passed"] is False


def test_screen_without_rules_passes_everything() -> None:
    decision = evaluate_screen(None, result=_result(), jobs=[])
    assert decision.decision == DECISION_PASSED
    assert "未设筛选规则" in decision.reason


def test_decision_counts_covers_all_kinds() -> None:
    counts = decision_counts(
        [
            {"decision": DECISION_PASSED},
            {"decision": DECISION_REJECTED},
            {"decision": DECISION_NO_RESULT},
            {"decision": DECISION_PENDING},
            {"decision": DECISION_REJECTED},
        ]
    )
    assert counts == {
        DECISION_PASSED: 1,
        DECISION_REJECTED: 2,
        DECISION_NO_RESULT: 1,
        DECISION_PENDING: 1,
    }


def test_final_step_is_the_dag_sink(context) -> None:
    """筛选用"最终结果"：DAG 的汇点（结构优化是 relax_cell，不是 relax_ions）。"""
    from assayer.cli.batch import plan_request
    from assayer.models.calc import CalcPolicy, CalcSpec, Request

    material = MaterialSpec.from_poscar(str(STRUCTURES / "Si2.POSCAR"))
    request = Request(
        material=material,
        calculations=[
            CalcSpec(calculation_type="structure_optimization", policy=CalcPolicy(accuracy="fast"))
        ],
        platform="local",
    )
    plan = plan_request(context, request, request_id="probe-final-step")
    step = final_step(plan)
    assert step.step_name == "relax_cell"
    assert plan.steps and len(plan.steps) == 2


# ---------------------------------------------------------------------------
# 4) 端到端：粗筛 → 筛选 → 升级
# ---------------------------------------------------------------------------


def test_run_upgrades_only_passed_entries(tmp_path: Path, context, monkeypatch) -> None:
    transport = _patch_transport(
        monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=2000)
    )
    batch = _batch(tmp_path)
    report_path = tmp_path / "run.json"

    result = _run(batch, report_path)

    assert result.exit_code == 0, result.output
    report = _report(report_path)
    assert report["command"] == "workflow run"
    assert report["state"]["dry_run"] is False

    coarse, upgrade = report["stages"]
    assert coarse["id"] == "coarse" and upgrade["id"] == "upgrade"
    assert [entry["status"] for entry in coarse["entries"]] == ["submitted", "submitted"]
    assert coarse["drain"]["finished"] is True
    # 粗筛参数进报告（判据"粗筛参数正确"的证据面）
    assert coarse["entries"][0]["parameters"]["EDIFF"] == pytest.approx(1.0e-4)
    assert coarse["entries"][0]["parameters"]["kpoints_density"] == pytest.approx(20.0)

    # 两条都通过筛选（受力 0.0089 ≤ 0.1），于是都升级
    assert coarse["counts"]["decisions"][DECISION_PASSED] == 2
    assert [decision["decision"] for decision in coarse["decisions"]] == [
        DECISION_PASSED,
        DECISION_PASSED,
    ]
    assert [entry["status"] for entry in upgrade["entries"]] == ["submitted", "submitted"]
    assert report["counts"]["upgraded"] == 2
    assert report["counts"]["rejected"] == 0

    # 升级阶段的输入是粗筛的 CONTCAR（材料指纹变、run_id 变、产物路径指到 outputs/CONTCAR）
    coarse_by_entry = {entry["entry_id"]: entry for entry in coarse["entries"]}
    for decision, entry in zip(coarse["decisions"], upgrade["entries"], strict=True):
        structure_path = Path(decision["structure"]["path"])
        assert structure_path.name == "CONTCAR"
        assert structure_path.parent.name == "outputs"
        assert structure_path.is_file()
        assert entry["source"].startswith("previous:coarse")
        assert Path(entry["source_path"]).name == "CONTCAR"
        assert entry["run_id"] != coarse_by_entry[decision["entry_id"]]["run_id"]
        # 输入材料确实是"弛豫后"的构型：材料指纹与原批次条目不同
        original = next(
            item for item in report["batch"]["entries"] if item["entry_id"] == decision["entry_id"]
        )
        assert entry["material_fingerprint"] != original["fingerprint"]

    # 升级阶段的参数是配方默认值（不继承粗筛的降级项）
    upgrade_parameters = upgrade["entries"][0]["parameters"]
    assert upgrade_parameters["EDIFF"] == pytest.approx(1.0e-6)
    assert upgrade_parameters["EDIFFG"] == pytest.approx(-0.01)
    assert upgrade_parameters["kpoints_density"] == pytest.approx(40.0)

    # 4 + 4 个作业都真的提交了（两次阶段各 2 条材料 × 2 个作业）
    assert len([command for command in transport.submits if "sbatch" in command]) == 8

    # 结果库里两阶段的 recipe 是同一个配方，但解析后参数不同（这就是"粗筛 vs 升级"）
    stage_two_run = upgrade["entries"][0]["run_id"]
    assert context.store.list_results(stage_two_run), "升级阶段的收敛结果应已入库"


def test_run_rejected_entries_are_not_upgraded(tmp_path: Path, context, monkeypatch) -> None:
    """受力门槛收紧到 0.001：两条都被筛掉 → **一条都不升级**，但退出码仍是 0。"""
    transport = _patch_transport(
        monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=3000)
    )
    workflow = _tight_screen_workflow(tmp_path, max_force=0.001)
    batch = _batch(tmp_path, workflow=workflow)
    report_path = tmp_path / "run.json"

    result = _run(batch, report_path)

    assert result.exit_code == 0, result.output
    report = _report(report_path)
    coarse, upgrade = report["stages"]
    assert coarse["counts"]["decisions"][DECISION_REJECTED] == 2
    assert all(decision["decision"] == DECISION_REJECTED for decision in coarse["decisions"])
    checks = {check["rule"]: check for check in coarse["decisions"][0]["checks"]}
    force_check = checks["max_force_ev_per_ang"]
    assert force_check["actual"] == pytest.approx(0.0089012, abs=1e-6)
    assert force_check["passed"] is False
    assert checks["require:energy_ev"]["passed"] is True
    assert checks["require:max_force_ev_per_ang"]["passed"] is True

    # 阶段 2 一条都不提交，并且逐条说明"为什么没有它"
    assert upgrade["entries"] == []
    assert {skip["entry_id"] for skip in upgrade["skipped"]} == {"silicon", "aluminium"}
    assert {skip["reason"] for skip in upgrade["skipped"]} == {"not_passed"}
    assert report["counts"]["upgraded"] == 0
    assert report["counts"]["rejected"] == 2
    # 只有粗筛的 4 个作业（2 条材料 × 2 个作业）
    assert len([command for command in transport.submits if "sbatch" in command]) == 4


def test_run_without_wait_reports_pending_then_resumes(
    tmp_path: Path, context, monkeypatch
) -> None:
    transport = _patch_transport(
        monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=4000)
    )
    batch = _batch(tmp_path)

    first_report = tmp_path / "first.json"
    first = _run(batch, first_report, "--no-wait")

    # 还没等终态 ⇒ 筛选无法判定、阶段 2 不开始 ⇒ 退出码 1（"没走完，重跑继续"）
    assert first.exit_code == 1, first.output
    report = _report(first_report)
    assert report["state"]["wait"] is False
    assert report["counts"]["pending"] == 2
    assert report["counts"]["upgraded"] == 0
    assert {entry["status"] for entry in report["stages"][0]["entries"]} == {"submitted"}
    assert len([command for command in transport.submits if "sbatch" in command]) == 4

    # 重跑（这次等终态）：阶段 1 不重提，接着筛选与升级
    second_report = tmp_path / "second.json"
    second = _run(batch, second_report)

    assert second.exit_code == 0, second.output
    report = _report(second_report)
    assert {entry["status"] for entry in report["stages"][0]["entries"]} == {"resumed"}
    assert report["counts"]["upgraded"] == 2
    # 4（粗筛）+ 4（升级）= 8：没有重复提交粗筛
    assert len([command for command in transport.submits if "sbatch" in command]) == 8


def test_run_dry_run_renders_without_submitting(tmp_path: Path, context, monkeypatch) -> None:
    transport = _patch_transport(
        monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=5000)
    )
    batch = _batch(tmp_path)
    report_path = tmp_path / "dry.json"

    result = _run(batch, report_path, "--dry-run")

    assert result.exit_code == 0, result.output
    report = _report(report_path)
    assert report["state"]["dry_run"] is True
    assert [entry["status"] for entry in report["stages"][0]["entries"]] == ["rendered", "rendered"]
    assert report["stages"][0]["decisions"] == []
    assert report["counts"]["upgraded"] == 0
    assert transport.submits == []


# ---------------------------------------------------------------------------
# 5) 边界：批次写法与命令归属
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["expand", "plan", "run"])
def test_batch_commands_refuse_workflow_batch(tmp_path: Path, command: str) -> None:
    """配了工作流的批次不许被 ``batch *`` 静默当成平铺批次跑。"""
    batch = _batch(tmp_path)
    args = ["batch", command, str(batch)]
    if command == "run":
        args.append("--yes")
    result = runner.invoke(app, args)
    assert result.exit_code == 2, result.output
    assert "assayer workflow" in result.output


def test_workflow_batch_rejects_template_or_calculations(tmp_path: Path) -> None:
    batch = _batch(tmp_path, extra={"calculations": [{"type": "structure_optimization"}]})
    result = runner.invoke(app, ["workflow", "plan", str(batch)])
    assert result.exit_code == 2
    assert "只能给一个" in result.output


def test_workflow_run_needs_a_workflow(tmp_path: Path) -> None:
    """批次里没写 ``workflow:`` 也没给 ``--workflow`` → 明确报"该给哪一个"。"""
    materials = [{"path": "structures/Si2.POSCAR", "id": "silicon"}]
    _copy_structure("Si2.POSCAR", tmp_path / "structures" / "Si2.POSCAR")
    block = {"materials": materials, "platform": SLURM, "policy": {"max_parallel_jobs": 4}}
    path = tmp_path / "plain.yaml"
    path.write_text(
        yaml.safe_dump({"batch": block}, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    result = runner.invoke(app, ["workflow", "plan", str(path)])
    assert result.exit_code == 2
    assert "workflow:" in result.output
    assert "assayer workflow run" in result.output


def test_workflow_of_batch_must_match_cli_flag(tmp_path: Path) -> None:
    batch = _batch(tmp_path)
    other = _tight_screen_workflow(tmp_path, max_force=0.2)
    result = runner.invoke(app, ["workflow", "plan", str(batch), "--workflow", str(other)])
    assert result.exit_code == 2
    assert "不一致" in result.output


def test_json_output_requires_yes(tmp_path: Path) -> None:
    batch = _batch(tmp_path)
    result = runner.invoke(app, ["workflow", "run", str(batch), "--json"])
    assert result.exit_code == 2
    assert "--yes" in result.output


def test_workflow_list_shows_stages_and_rules(context) -> None:
    from assayer.cli.commands.workflow import run_workflow_list

    console = Console(width=200, record=True)
    code = run_workflow_list(context, console=console)
    text = console.export_text()
    assert code == 0
    assert "high_throughput" in text
    assert "coarse" in text and "upgrade" in text
    assert "受力 ≤ 0.1 eV/Å" in text
    assert "旅游" not in text  # 防止表头/内容被"美化"成别的意思


def test_workflow_list_json(context) -> None:
    from assayer.cli.commands.workflow import run_workflow_list

    console = Console(width=200, record=True)
    code = run_workflow_list(context, console=console, json_output=True)
    payload = json.loads(console.export_text())
    assert code == 0
    assert payload["schema"] == "assayer.workflow.list/1"
    assert [item["id"] for item in payload["workflows"]] == ["high_throughput"]
    assert payload["workflows"][0]["stages"][0]["screen"]["max_force_ev_per_ang"] == pytest.approx(
        0.1
    )


# ---------------------------------------------------------------------------
# 6) 汇总表（P4-05）：一行一条材料，表是报告的视图
# ---------------------------------------------------------------------------


def _fake_report() -> dict:
    """一份最小但字段完整的工作流报告：一条升级成功、一条被受力门槛筛掉。"""
    coarse_parameters = {
        "EDIFF": 1.0e-4,
        "EDIFFG": -0.05,
        "NSW": 60,
        "ENCUT": 400.0,
        "kpoints_density": 20.0,
        "kpoints_grid": [7, 7, 7],
    }
    upgrade_parameters = {
        "EDIFF": 1.0e-6,
        "EDIFFG": -0.01,
        "NSW": 200,
        "ENCUT": 400.0,
        "kpoints_density": 40.0,
        "kpoints_grid": [13, 13, 13],
    }

    def decision(entry_id, run_id, energy, force, kind, reason, parameters):
        return {
            "entry_id": entry_id,
            "run_id": run_id,
            "stage": "coarse" if parameters is coarse_parameters else "upgrade",
            "final_step": "Si/structure_optimization:relax_cell",
            "parameters": parameters,
            "result": {
                "step_id": "Si/structure_optimization:relax_cell",
                "cache_key": "c",
                "energy_ev": energy,
                "band_gap_ev": None,
                "max_force_ev_per_ang": force,
                "walltime_seconds": 1.0,
                "recorded_at": "2026-12-01T00:00:00Z",
            },
            "decision": kind,
            "reason": reason,
            "checks": [],
        }

    return {
        "schema": "assayer.workflow.report/1",
        "command": "workflow run",
        "generated_at": "2026-12-01T19:00:00+08:00",
        "workflow": {
            "id": "high_throughput",
            "version": "1.0.0",
            "source_file": "C:/repo/recipes/builtin/workflows/high_throughput.yaml",
            "source_layer": "builtin",
            "stage_ids": ["coarse", "upgrade"],
        },
        "batch": {
            "id": "batch-demo",
            "file": "examples/batch_demo.yaml",
            "platform": "local",
            "policy": {"max_parallel_jobs": 2, "on_error": "continue"},
            "counts": {"materials": {"considered": 2, "expanded": 2}, "entries": 2},
            "entries": [
                {
                    "entry_id": "a",
                    "formula": "Si",
                    "num_sites": 2,
                    "fingerprint": "f1",
                    "source": "poscar",
                    "source_path": "a.POSCAR",
                },
                {
                    "entry_id": "b",
                    "formula": "Al",
                    "num_sites": 1,
                    "fingerprint": "f2",
                    "source": "poscar",
                    "source_path": "b.POSCAR",
                },
            ],
            "skipped": [],
            "failures": [],
        },
        "stages": [
            {
                "id": "coarse",
                "input": "original",
                "final": False,
                "parameters": coarse_parameters,
                "counts": {"entries": 2, "steps": 4, "total_core_hours": 4.0},
                "entries": [
                    {"entry_id": "a", "status": "completed", "run_id": "run-a1"},
                    {"entry_id": "b", "status": "completed", "run_id": "run-b1"},
                ],
                "skipped": [],
                "decisions": [
                    decision("a", "run-a1", -10.84, 0.0, "passed", "通过", coarse_parameters),
                    decision(
                        "b",
                        "run-b1",
                        -3.72,
                        0.5,
                        "rejected",
                        "最大受力 0.5000 > 0.1 eV/Å",
                        coarse_parameters,
                    ),
                ],
            },
            {
                "id": "upgrade",
                "input": "previous",
                "final": True,
                "parameters": upgrade_parameters,
                "counts": {"entries": 1, "steps": 2, "total_core_hours": 2.0},
                "entries": [
                    {
                        "entry_id": "a",
                        "status": "completed",
                        "run_id": "run-a2",
                        "parameters": upgrade_parameters,
                    }
                ],
                "skipped": [
                    {"entry_id": "b", "reason": "not_passed", "detail": "上一阶段判定 rejected"}
                ],
                "decisions": [
                    decision("a", "run-a2", -10.85, 0.0, "passed", "通过", upgrade_parameters)
                ],
            },
        ],
        "counts": {
            "stages": 2,
            "entries": 2,
            "steps": 6,
            "total_core_hours": 6.0,
            "passed": 2,
            "rejected": 1,
            "no_result": 0,
            "pending": 0,
            "upgraded": 1,
        },
        "state": {"wait": True, "dry_run": False, "poll_interval": 0, "max_wait": None},
    }


def test_summary_document_compresses_report_into_rows() -> None:
    summary = summary_document(_fake_report())

    assert summary["schema"] == SUMMARY_SCHEMA
    assert summary["workflow"]["id"] == "high_throughput"
    assert [stage["id"] for stage in summary["stages"]] == ["coarse", "upgrade"]
    # 阶段参数进表：粗筛是工作流写的降级项，升级回到配方默认
    assert summary["stages"][0]["parameters"]["EDIFF"] == pytest.approx(1.0e-4)
    assert summary["stages"][1]["parameters"]["EDIFF"] == pytest.approx(1.0e-6)

    rows = {row["entry_id"]: row for row in summary["rows"]}
    assert set(rows) == {"a", "b"}
    assert [cell["decision"] for cell in rows["a"]["stages"]] == ["passed", "passed"]
    assert rows["a"]["final"]["energy_ev"] == pytest.approx(-10.85)
    # 级差 = 最终阶段 − 第一阶段（meV）：−10.85 − (−10.84) = −10 meV
    assert rows["a"]["delta_mev"] == pytest.approx(-10.0, abs=1e-6)
    # 被筛掉的那条没有升级阶段，最终结果停在粗筛，备注带规则原话
    assert rows["b"]["stages"][1]["decision"] is None
    assert rows["b"]["final"]["energy_ev"] == pytest.approx(-3.72)
    assert rows["b"]["delta_mev"] is None
    assert "最大受力" in rows["b"]["note"]

    counts = summary["counts"]
    assert counts["entries"] == 2
    assert counts["results"] == 2
    assert counts["upgraded"] == 1
    assert counts["passed"] == 2
    assert counts["rejected"] == 1
    assert counts["delta_mev"]["count"] == 1


def test_summary_markdown_has_funnel_parameters_and_every_row() -> None:
    text = render_markdown(summary_document(_fake_report()))

    assert "分级筛选汇总表：high_throughput v1.0.0" in text
    assert "| coarse | 原始结构 | 2 | 1 | 1 | 0 | 0 |" in text
    assert "| upgrade | 上一阶段 CONTCAR | 1 | 1 | 0 | 0 | 0 |" in text
    assert "EDIFF=0.0001" in text and "EDIFF=1e-06" in text
    # 一行一条材料：两条都在，判定与能量逐列摊开
    assert "| a | Si | 2 | passed | -10.840000 | passed | -10.850000 |" in text
    assert "| b | Al | 1 | rejected | -3.720000 | — | — | — | 0.5000 |" in text
    # 合计里有级差统计（末−首）
    assert "级差（最终阶段 − 第一阶段）" in text
    assert "-10.00 meV" in text


def test_summary_csv_is_machine_readable() -> None:
    csv_text = render_csv(summary_document(_fake_report()))
    rows = list(csv.DictReader(io.StringIO(csv_text)))

    assert [row["entry_id"] for row in rows] == ["a", "b"]
    header = set(rows[0])
    assert {"entry_id", "formula", "num_sites"} <= header
    assert {
        "coarse_decision",
        "coarse_energy_ev",
        "upgrade_decision",
        "upgrade_energy_ev",
        "final_energy_ev",
        "delta_mev",
        "note",
    } <= header
    passed, rejected = rows
    assert passed["coarse_decision"] == "passed"
    assert passed["upgrade_decision"] == "passed"
    assert passed["delta_mev"] == "-10"
    assert rejected["coarse_decision"] == "rejected"
    assert rejected["upgrade_decision"] == ""
    assert "最大受力" in rejected["note"]


def test_summary_refuses_document_that_is_not_a_report() -> None:
    with pytest.raises(ValueError, match="不是工作流报告"):
        summary_document({"schema": "assayer.summary/1"})


def test_workflow_summary_command_writes_table(tmp_path: Path, context, monkeypatch) -> None:
    """``workflow summary``：从 ``workflow run`` 的报告渲染表；后缀定格式，CSV 带 BOM。"""
    transport = _patch_transport(
        monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=6000)
    )
    assert transport is not None
    batch = _batch(tmp_path)
    report_path = tmp_path / "run.json"
    run = _run(batch, report_path)
    assert run.exit_code == 0, run.output

    markdown_path = tmp_path / "summary.md"
    result = runner.invoke(app, ["workflow", "summary", str(report_path), "-o", str(markdown_path)])
    assert result.exit_code == 0, result.output
    text = markdown_path.read_text(encoding="utf-8")
    assert "分级筛选汇总表" in text
    assert "silicon" in text and "aluminium" in text
    assert "| coarse |" in text and "| upgrade |" in text
    assert "已写出" in result.output

    csv_path = tmp_path / "summary.csv"
    result = runner.invoke(
        app, ["workflow", "summary", str(report_path), "--format", "csv", "-o", str(csv_path)]
    )
    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8-sig"))))
    assert {row["entry_id"] for row in rows} == {"silicon", "aluminium"}
    assert all(row["coarse_decision"] == "passed" for row in rows)

    # 不写盘时打到 stdout（给管道用），并且是 JSON 也可以
    result = runner.invoke(app, ["workflow", "summary", str(report_path), "--format", "json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["schema"] == SUMMARY_SCHEMA
    assert len(payload["rows"]) == 2


def test_workflow_run_writes_summary_table(tmp_path: Path, context, monkeypatch) -> None:
    """``workflow run --summary out.csv``：跑完顺手落一份汇总表（P4-05 的一句话交付）。"""
    _patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=6100))
    batch = _batch(tmp_path)
    report_path = tmp_path / "run.json"
    csv_path = tmp_path / "summary.csv"

    result = _run(batch, report_path, "--summary", str(csv_path))

    assert result.exit_code == 0, result.output
    assert csv_path.is_file()
    rows = {
        row["entry_id"]: row
        for row in csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8-sig")))
    }
    assert set(rows) == {"silicon", "aluminium"}
    assert all(row["upgrade_decision"] == "passed" for row in rows.values())
    assert "汇总表已写入" in result.output


def test_workflow_summary_latest_report_by_default(tmp_path: Path, context, monkeypatch) -> None:
    """不给报告路径时取 ``$PROJECT/.assayer/workflows/`` 里最新的一份。"""
    _patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=6200))
    batch = _batch(tmp_path)
    result = runner.invoke(app, ["workflow", "run", str(batch), "--yes", "--poll-interval", "0"])
    assert result.exit_code == 0, result.output

    latest = runner.invoke(app, ["workflow", "summary"])
    assert latest.exit_code == 0, latest.output
    assert "分级筛选汇总表" in latest.output
    assert "silicon" in latest.output


def test_workflow_summary_reports_missing_or_foreign_report(tmp_path: Path) -> None:
    missing = runner.invoke(app, ["workflow", "summary", str(tmp_path / "nope.json")])
    assert missing.exit_code == 2
    assert "工作流报告不存在" in missing.output

    foreign = tmp_path / "other.json"
    foreign.write_text(json.dumps({"schema": "assayer.summary/1"}), encoding="utf-8")
    result = runner.invoke(app, ["workflow", "summary", str(foreign)])
    assert result.exit_code == 2
    assert "不是工作流报告" in result.output

    bad_format = runner.invoke(app, ["workflow", "summary", str(foreign), "--format", "xlsx"])
    assert bad_format.exit_code == 2
    assert "不支持的汇总表格式" in bad_format.output


def test_workflow_summary_works_on_plan_report(tmp_path: Path, context) -> None:
    """``workflow plan`` 的报告也能渲染（后续阶段是参数预览，没有逐条判定）。"""
    batch = _batch(tmp_path)
    report_path = tmp_path / "plan.json"
    plan = _plan(batch, report_path)
    assert plan.exit_code == 0, plan.output

    result = runner.invoke(app, ["workflow", "summary", str(report_path), "--format", "json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert len(payload["rows"]) == 2
    # 预览阶段的参数也要进表（否则"升级用哪套参数"在计划阶段就查不到了）
    assert payload["stages"][1]["parameters"]["EDIFF"] == pytest.approx(1.0e-6)
    assert payload["counts"]["results"] == 0
    assert all(row["final"] is None for row in payload["rows"])


def test_workflow_summary_marks_rejected_materials(tmp_path: Path, context, monkeypatch) -> None:
    """被筛掉的材料在表里是 ``rejected`` 且**没有**升级列（表不许把没跑的写成通过）。"""
    _patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=6300))
    workflow = _tight_screen_workflow(tmp_path, max_force=0.001)
    batch = _batch(tmp_path, workflow=workflow)
    report_path = tmp_path / "run.json"
    markdown_path = tmp_path / "summary.md"

    result = _run(batch, report_path, "--summary", str(markdown_path))

    assert result.exit_code == 0, result.output
    text = markdown_path.read_text(encoding="utf-8")
    assert "rejected" in text
    assert "最大受力" in text
    assert "| upgrade | 上一阶段 CONTCAR | 0 | 0 | 0 | 0 | 0 |" in text


# ---------------------------------------------------------------------------
# P4-06 收口：阻断与展开失败进 counts/退出码；坏 CONTCAR 降级而不是崩掉
# ---------------------------------------------------------------------------


class BadContcarTransport(CompletingTransport):
    """假远端：作业"跑完"了，但 ``CONTCAR`` 是截断的坏文件（传输截断/占位的形态）。"""

    def run(self, remote_command, options=None, *, timeout=None):  # type: ignore[override]
        result = super().run(remote_command, options, timeout=timeout)
        if "sbatch" in remote_command and result.ok:
            (self._job_dir(remote_command) / "CONTCAR").write_text("garbage\n", encoding="utf-8")
        return result


def test_plan_reports_blocking_material_in_counts_and_exit_code(
    tmp_path: Path, monkeypatch
) -> None:
    """Fe 未声明磁序 ⇒ 有阻断诊断：``workflow plan`` 必须 counts.blocked=1 且 exit 1。

    P4 阶段审查 D5：这一步是提交前唯一的审查门，曾把"会被 submit 拒绝"的材料报成
    ``blocked=0``、exit 0，与 ``batch plan`` 对同一材料 exit 1 自相矛盾。
    """
    batch = _batch(tmp_path, entries=[("Fe1.POSCAR", "iron", {})])
    report_path = tmp_path / "plan.json"

    result = _plan(batch, report_path)

    assert result.exit_code == 1, result.output
    report = _report(report_path)
    assert report["counts"]["blocked"] == 1
    assert report["stages"][0]["entries"][0]["blocking"] >= 1


def test_bad_contcar_degrades_to_no_result_instead_of_crashing(tmp_path: Path, monkeypatch) -> None:
    """粗筛 ``CONTCAR`` 坏掉：这一条记 ``no_result``、报告照写、其余材料照常升级。

    P4 阶段审查 D3：以前 ``_upstream_from`` 里没有 try，pymatgen 对截断文件抛
    ``IndexError``，整条 ``workflow run`` 崩在阶段 1 之后——报告与审计都不写，
    重跑又因为"产物已在本机"不再 fetch 而永远过不去。
    """
    transport = BadContcarTransport(tmp_path / "remote", job_id_start=4000)
    _patch_transport(monkeypatch, transport)
    batch = _batch(tmp_path)
    report_path = tmp_path / "run.json"

    result = _run(batch, report_path)

    assert result.exit_code == 1, result.output  # 部分成功，不是崩溃的 2
    assert "Traceback" not in result.output
    report = _report(report_path)
    coarse = report["stages"][0]["decisions"]
    assert [decision["decision"] for decision in coarse] == ["no_result", "no_result"]
    assert all("CONTCAR 解析失败" in decision["reason"] for decision in coarse)
    # 坏结构不进升级：第二阶段没有条目，但报告仍完整
    assert report["stages"][1]["entries"] == []
    assert report["counts"]["no_result"] == 2
    assert report["counts"]["upgraded"] == 0


def test_plan_counts_unreadable_structures_in_exit_code_and_output(
    tmp_path: Path, monkeypatch
) -> None:
    """一条好 + 一条坏结构：``workflow plan`` 必须 exit 1 并在终端打印展开失败（D6）。"""
    structures = tmp_path / "structures"
    _copy_structure("Si2.POSCAR", structures / "good.POSCAR")
    (structures / "bad.POSCAR").write_text("this is not a POSCAR\n", encoding="utf-8")
    batch = tmp_path / "batch.yaml"
    batch.write_text(
        yaml.safe_dump(
            {
                "batch": {
                    "materials": "structures/*.POSCAR",
                    "workflow": str(_workflow_file(tmp_path)),
                    "platform": SLURM,
                    "policy": {"max_parallel_jobs": 8},
                }
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    report_path = tmp_path / "plan.json"

    result = _plan(batch, report_path)

    assert result.exit_code == 1, result.output
    assert "展开失败" in result.output
    assert "bad.POSCAR" in result.output
    report = _report(report_path)
    assert report["counts"]["expansion_failures"] == 1
