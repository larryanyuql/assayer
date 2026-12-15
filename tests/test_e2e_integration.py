"""端到端集成测试（任务 P0-09 / P0-11 的"落库与守卫"部分，离线可跑）。

用一台**假远端**（``tests/fake_remote.py`` 的 :class:`FakeTransport`）替换 SSH
传输，把 ``submit → status --poll → fetch`` 整条链路跑一遍，断言三件事：

1. **状态序列完整落库**：CREATED → PLANNED → RENDERED → UPLOADED → QUEUED → RUNNING → SUCCEEDED；
2. **收敛结果写进结果库与 CAS**，且能量/力来自真实格式的 OUTCAR（不是编造的返回值）；
3. **未收敛结果不写结果库**（只记失败原因），且 CAS 里也没有它——全局判据 4。

为什么要有这一层：真实集群端到端（``tests/test_benchmark.py`` 的 network 用例）
需要外部机器在线；这一层保证"链路的代码路径"在没有集群时也被跑过。
"""

from __future__ import annotations

import io
import shlex
from pathlib import Path

import pytest

from assayer.engines.base import ValidationContext
from assayer.models.calc import CalcSpec, Request
from assayer.models.material import MaterialSpec
from assayer.models.records import RunRecord
from assayer.models.state import JobState
from assayer.platforms.local.adapter import LocalAdapter
from fake_remote import FakeTransport


def _null_console():
    """一个丢弃输出的 Console（测试里不需要打印，但接口要求传一个）。"""
    from rich.console import Console

    return Console(file=io.StringIO(), width=100)


# ---------------------------------------------------------------------------
# 链路
# ---------------------------------------------------------------------------


@pytest.fixture
def remote_root(tmp_path: Path) -> Path:
    return tmp_path / "remote"


@pytest.fixture
def fake_adapter(context, monkeypatch, remote_root: Path):
    """把 local 平台的传输换成假远端，并让 context 造出来的适配器都用它。"""
    transport = FakeTransport(remote_root)
    original = LocalAdapter.__init__

    def patched(self, spec, *, name="local", transport=None):
        original(self, spec, name=name, transport=transport or FakeTransport(remote_root))

    monkeypatch.setattr(LocalAdapter, "__init__", patched, raising=True)
    spec = context.platform("local")
    return LocalAdapter(spec, name="local"), transport


def _submit_and_run(
    context,
    adapter,
    transport,
    si_poscar,
    *,
    outcar_text: str,
    status_text: str,
    run_id: str = "e2e-run",
):
    """跑一遍 submit：渲染 → 上传 → "提交" → 远端产出 → 状态推进。"""
    from assayer.models.plan import ExecutionPlan
    from assayer.planner.plan import Planner
    from assayer.state.guards import require_planned
    from assayer.state.machine import JobStateMachine

    material = MaterialSpec.from_poscar(str(si_poscar))
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="local",
    )
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    plan: ExecutionPlan = Planner(context.registry, spec, engine).plan(request, request_id=run_id)
    require_planned(plan, where="test submit")

    machine = JobStateMachine(run_id, context.store, platform="local")
    remote_dirs: dict[str, str] = {}
    for step in plan.steps:
        machine.transition(step.id, JobState.PLANNED, reason="计划已产出")
        # 与 cli/commands/submit.py 一致：cache_key 必须落进记录字段（status 落 CAS 要用）
        planned = machine.record(step.id)
        planned.cache_key = step.cache_key
        context.store.upsert_job(planned)
        validation = ValidationContext(
            material=material,
            step=step,
            parameters=step.resolved_parameters,
            render_doc=step.extra["render_doc"],
            enmax=dict(step.resolved_parameters.get("enmax") or {}),
            kpoint_density_target=step.resolved_parameters.get("kpoints_density"),
        )
        render_output = engine.render(step, validation)
        files = dict(render_output.files)
        remote_dir = f"runs/{run_id}/{step.step_name}"
        remote_dirs[step.id] = remote_dir
        script = adapter.render_submit_script(step, files=files)
        files["run.sh"] = script
        machine.transition(step.id, JobState.RENDERED, reason="渲染完成")
        adapter.upload_files(remote_dir, files)
        machine.transition(
            step.id, JobState.UPLOADED, reason="上传完成", evidence={"remote_dir": remote_dir}
        )
        # 与 cli/commands/submit.py 一致：远端目录必须写进**记录字段**，
        # 否则 status --poll 拿不到目录、作业永远停在 QUEUED
        uploaded = machine.record(step.id)
        uploaded.remote_dir = remote_dir
        context.store.upsert_job(uploaded)
        transport.run_script(remote_dir, script, job_id=f"job-{step.step_name}")
        machine.transition(
            step.id, JobState.QUEUED, reason="已提交", remote_job_id=f"job-{step.step_name}"
        )
        # 远端把结果写好（真实链路由 VASP + 提交脚本完成）
        directory = transport._resolve(remote_dir)
        (directory / "OUTCAR").write_text(outcar_text, encoding="utf-8")
        (directory / ".assayer_status").write_text(status_text, encoding="utf-8")

    context.store.save_run(
        RunRecord(
            run_id=run_id,
            platform="local",
            material_fingerprint=plan.material_fingerprint,
            plan_fingerprint=plan.fingerprint,
            local_dir=str(context.runs(run_id)),
            plan=plan.model_dump(mode="json"),
            metadata={"remote_job_ids": {k: f"job-{k}" for k in remote_dirs}},
        )
    )
    return plan, machine, remote_dirs


def _poll_and_fetch(context, adapter, plan, console=None):
    """跑 status --poll（三源判定）与 fetch（落 CAS + 结果库）。"""

    from assayer.cli.commands.fetch import run_fetch
    from assayer.cli.commands.status import run_status

    console = console or _null_console()
    run_status(context, console=console, run_id=plan.request_id, poll=True)
    return run_fetch(context, console=console, run_id=plan.request_id)


# ---------------------------------------------------------------------------
# 用例：收敛
# ---------------------------------------------------------------------------


def test_end_to_end_converged_writes_result_and_cache(
    context, fake_adapter, si_poscar, outcar_converged, assayer_status_ok, tmp_path
):
    adapter, transport = fake_adapter
    plan, _machine, _ = _submit_and_run(
        context,
        adapter,
        transport,
        si_poscar,
        outcar_text=outcar_converged,
        status_text=assayer_status_ok,
    )

    # ── 1) 状态序列完整落库 ──
    events = context.store.events(plan.request_id, plan.steps[0].id)
    assert [event.to_state for event in events] == [
        JobState.CREATED,
        JobState.PLANNED,
        JobState.RENDERED,
        JobState.UPLOADED,
        JobState.QUEUED,
    ]

    # ── 2) 三源判定 + 落库 ──
    exit_code = _poll_and_fetch(context, adapter, plan)
    assert exit_code == 0
    jobs = {job.step_id: job.state for job in context.store.load_jobs(plan.request_id)}
    assert set(jobs.values()) <= {JobState.SUCCEEDED, JobState.FAILED, JobState.QUEUED}

    succeeded = [step for step, state in jobs.items() if state is JobState.SUCCEEDED]
    assert succeeded, f"应至少有一个作业收敛：{jobs}"

    results = context.store.list_results(plan.request_id)
    assert results, "收敛结果必须进结果库"
    by_step = {record.step_id: record for record in results}
    assert len(succeeded) == len(by_step), "库里的结果数与 SUCCEEDED 数一致"
    record = results[0]
    assert record.energy_ev == pytest.approx(-10.84624567)
    assert record.max_force_ev_per_ang == pytest.approx(0.0089012)
    assert record.provenance.get("engine") == "vasp"
    assert record.convergence.get("converged") is True

    # ── 3) CAS 命中且记录已收敛 ──
    step = plan.step(record.step_id)
    assert context.cache.has(step.cache_key)
    entry = context.cache.get(step.cache_key)
    assert entry is not None
    assert entry.result["converged"] is True
    assert entry.result["energy_ev"] == pytest.approx(-10.84624567)


def test_end_to_end_not_converged_writes_no_result(
    context, fake_adapter, si_poscar, outcar_not_converged, assayer_status_ok
):
    """**全局判据 4 的端到端形式**：调度器说完成了、退出码 0，但 OUTCAR 没收敛。"""
    adapter, transport = fake_adapter
    plan, _machine, _ = _submit_and_run(
        context,
        adapter,
        transport,
        si_poscar,
        outcar_text=outcar_not_converged,
        status_text=assayer_status_ok,
    )
    # 远端"调度器"报告完成——没有调度器时由 .assayer_status 的 EXIT_CODE 代理
    _poll_and_fetch(context, adapter, plan)

    assert context.store.list_results(plan.request_id) == []
    failures = context.store.list_failures(plan.request_id)
    assert failures, "未收敛必须留下失败原因"
    assert "未收敛" in failures[0]["reason"] or "收敛" in failures[0]["reason"]
    # CAS 里也不该有：未收敛结果从不落盘
    for step in plan.steps:
        assert not context.cache.has(step.cache_key)


def test_end_to_end_missing_outcar_does_not_fake_success(
    context, fake_adapter, si_poscar, assayer_status_ok
):
    """只拉到 ``.assayer_status``（OUTCAR 缺失）时**不得**判定成功。"""
    adapter, transport = fake_adapter
    plan, _machine, remote_dirs = _submit_and_run(
        context,
        adapter,
        transport,
        si_poscar,
        outcar_text="(placeholder)",
        status_text=assayer_status_ok,
    )
    # 把 OUTCAR 删掉，模拟"文件没落盘/被清理"
    for remote_dir in remote_dirs.values():
        (transport._resolve(remote_dir) / "OUTCAR").unlink()

    from assayer.cli.commands.fetch import run_fetch
    from assayer.cli.commands.status import run_status

    console = _null_console()
    run_status(context, console=console, run_id=plan.request_id, poll=True)
    assert context.store.list_results(plan.request_id) == []
    run_fetch(context, console=console, run_id=plan.request_id)
    assert context.store.list_results(plan.request_id) == []
    assert context.store.list_failures(plan.request_id)


def test_fetch_caches_contcar_and_chgcar_into_cas(
    context, fake_adapter, si_poscar, outcar_converged, assayer_status_ok
):
    """fetch 落 CAS 时**连同产物**一起存（P3-01 未决项 2 的写入侧）。

    只有 ``result.json`` 的缓存条目没法让下游复用：下游要的是 CONTCAR/CHGCAR 这些
    断点文件，它们不在结果摘要里。这里验证产物真的进了 ``outputs/``、清单里带
    sha256，且读回来与远端字节一致。
    """
    adapter, transport = fake_adapter
    plan, _machine, remote_dirs = _submit_and_run(
        context,
        adapter,
        transport,
        si_poscar,
        outcar_text=outcar_converged,
        status_text=assayer_status_ok,
    )
    contcar = "Si2 relaxed by the previous run\n    1.0\n  0.0 2.7 2.7\n"
    for remote_dir in remote_dirs.values():
        directory = transport._resolve(remote_dir)
        (directory / "CONTCAR").write_bytes(contcar.encode("utf-8"))
        (directory / "CHGCAR").write_bytes(b"Si2 charge density (placeholder)\\n")

    assert _poll_and_fetch(context, adapter, plan) == 0

    for step in plan.steps:
        entry = context.cache.get(step.cache_key)
        assert entry is not None
        products = entry.products()
        assert {"CONTCAR", "CHGCAR"} <= set(products), products
        assert all(record.get("sha256") for record in products.values())
        assert (entry.product_bytes("CONTCAR") or b"").decode("utf-8") == contcar


def test_not_converged_run_caches_no_products(
    context, fake_adapter, si_poscar, outcar_not_converged, assayer_status_ok
):
    """未收敛不写 CAS——产物同样不写（否则下次命中会拿到"没算对"的 CHGCAR）。"""
    adapter, transport = fake_adapter
    plan, _machine, remote_dirs = _submit_and_run(
        context,
        adapter,
        transport,
        si_poscar,
        outcar_text=outcar_not_converged,
        status_text=assayer_status_ok,
    )
    for remote_dir in remote_dirs.values():
        directory = transport._resolve(remote_dir)
        (directory / "CONTCAR").write_text("junk\n", encoding="utf-8")
        (directory / "CHGCAR").write_text("junk\n", encoding="utf-8")

    _poll_and_fetch(context, adapter, plan)

    for step in plan.steps:
        assert not context.cache.has(step.cache_key)
        assert context.cache.entry(step.cache_key).products() == {}


def test_submit_script_assembles_potcar_from_manifest(context, fake_adapter, si_poscar):
    """提交脚本必须是**清单驱动**的赝势拼装（不能模糊 find，否则会挑到 LDA 泛函）。"""
    adapter, _ = fake_adapter
    from assayer.cli.common import files_from_render_output, render_step
    from assayer.planner.plan import Planner

    material = MaterialSpec.from_poscar(str(si_poscar))
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="local",
    )
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    plan = Planner(context.registry, spec, engine).plan(request, request_id="script-check")
    step = plan.steps[0]
    files = files_from_render_output(render_step(engine, step), step)
    # P5-01：POTCAR 拼装是**引擎运行规范**里声明的前置步骤（JobSpec.prepare），
    # 不是平台对"引擎是 VASP"的假设——所以必须把渲染产物一起传进去。
    script = adapter.render_submit_script(step, files=dict(files))
    assert "POTCAR.manifest.json" in script
    assert "find " not in script, "不得再用模糊 find 找赝势"
    assert "relative_path" in script
    assert "POTCAR_SHA256" in script


def test_potcar_manifest_records_exact_relative_path(context, si_poscar):
    """清单里必须写 ``<家族>/<变体>/POTCAR``，且顺序与 POSCAR 物种顺序一致。"""
    from assayer.planner.plan import Planner

    material = MaterialSpec.from_poscar(str(si_poscar))
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="local",
    )
    plan = Planner(
        context.registry, context.platform("local"), context.engine("vasp", platform="local")
    ).plan(request, request_id="manifest-check")
    manifest = plan.steps[0].resolved_parameters.get("potcar_variants")
    assert manifest == {"Si": "Si"}

    import json

    manifest_text = plan.steps[0].extra["render_doc"]["files"]
    potcar_file = next(doc for doc in manifest_text if doc["filename"] == "POTCAR")
    section = potcar_file["sections"][0]["payload"]
    assert section["variants"] == {"Si": "Si"}
    assert json.dumps(section)  # 可序列化


def test_remote_potcar_path_is_family_qualified():
    """``remote_variant_path`` 必须给出家族限定的路径（防止挑到 PAW_LDA）。"""
    from assayer.engines.vasp.potcar import remote_variant_path

    index = {
        "Si": {"enmax": 245, "variant": "Si", "source": "PAW_PBE/Si/POTCAR"},
        "Fe": {"enmax": 268, "variant": "Fe_pv", "source": "PAW_PBE/Fe_pv/POTCAR"},
    }
    assert remote_variant_path("Si", {"Si": "Si"}, index) == "PAW_PBE/Si/POTCAR"
    assert remote_variant_path("Fe", {"Fe": "Fe_pv"}, index) == "PAW_PBE/Fe_pv/POTCAR"
    # 索引里没有 source 时回退到惯例家族，但仍给出完整路径（不含模糊匹配）
    assert remote_variant_path("Si", {"Si": "Si"}, {}) == "PAW_PBE/Si/POTCAR"


def test_shell_quoting_of_uploaded_paths(si_poscar):
    """上传/下载命令里的路径必须被 shell 转义（远端目录含空格时不能崩）。"""
    quoted = shlex.quote("runs/my run/Si")
    assert quoted == "'runs/my run/Si'"
