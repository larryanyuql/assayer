"""P2-01 CAS 内容寻址缓存的验收：命中跳过、``--force`` 强制重算。

任务清单 P2-01 的两条判据：

1. **相同输入二次规划命中缓存并跳过**——``plan`` 给命中作业打 ``cache_hit``
   标记（含能量/来源证据），``submit`` 默认跳过它们且不渲染、不上传；
2. **``--force`` 强制重算**——规划期不查 CAS（``use_cache=False``），提交期把
   落盘计划里的命中标记作废。

CAS 的**写入**路径（收敛才写、未收敛不写）已由 P0-09 的
``tests/test_e2e_integration.py`` 覆盖；这里用 ``ResultCache.put_result`` 直接造
"上一次运行留下的收敛结果"，把验收入口钉在规划/提交两侧，避免依赖远端。
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
import yaml
from rich.console import Console

from assayer.cli.common import load_request
from assayer.models.calc import CalcSpec, Request
from assayer.models.material import MaterialSpec
from assayer.models.plan import ExecutionPlan
from assayer.models.platform import PlatformSpec
from assayer.models.result import ConvergenceEvidence, ConvergenceReport, ParsedResult
from assayer.models.state import JobState
from assayer.planner.plan import Planner
from assayer.platforms.base import step_dir_name
from fake_remote import FakeTransport

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
REQUEST = EXAMPLES / "Si2_relax.yaml"


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _console() -> Console:
    return Console(file=io.StringIO(), width=140, force_terminal=False)


def _text(console: Console) -> str:
    return console.file.getvalue()  # type: ignore[union-attr]


def _converged(step_id: str, cache_key: str, energy: float) -> ParsedResult:
    """一份"三源一致、已收敛"的结果（与 fetch 落库的形态一致）。"""
    return ParsedResult(
        step_id=step_id,
        cache_key=cache_key,
        converged=True,
        energy_ev=energy,
        max_force_ev_per_ang=0.008,
        walltime_seconds=12.0,
        convergence=ConvergenceReport(
            converged=True,
            sources_used=("scheduler", "exit_code", "outcar"),
            evidence=(
                ConvergenceEvidence(source="scheduler", detail="COMPLETED", positive=True),
                ConvergenceEvidence(source="exit_code", detail="0", value=0, positive=True),
                ConvergenceEvidence(
                    source="outcar", detail="reached required accuracy", positive=True
                ),
            ),
            reason="三源一致：调度器正常结束、退出码 0、OUTCAR 有收敛标记",
        ),
    )


def _plan(context, *, use_cache: bool = True, request_id: str | None = None) -> ExecutionPlan:
    request = load_request(REQUEST)
    spec = context.platform(request.platform)
    engine = context.engine(spec.engine, platform=spec.name)
    planner = Planner(
        context.registry,
        spec,
        engine,
        scoring=context.scoring,
        cache_lookup=context.cached_result,
    )
    return planner.plan(request, request_id=request_id, use_cache=use_cache)


def _prime(context, plan: ExecutionPlan, *, energy: float = -10.84) -> None:
    """把整份计划的作业写成"已收敛缓存"（模拟上一次 fetch/status 落库）。"""
    for step in plan.steps:
        context.cache.put_result(
            step.cache_key,
            _converged(step.id, step.cache_key, energy),
            provenance={"run_id": "previous-run", "remote_job_id": "12345"},
        )


def _run_submit(
    context,
    console: Console,
    *,
    force: bool = False,
    dry_run: bool = True,
    plan_path: str | None = None,
) -> int:
    from assayer.cli.commands.submit import run_submit

    return run_submit(
        context,
        console=console,
        input_path=str(REQUEST) if plan_path is None else None,
        plan_path=plan_path,
        platform=None,
        only=None,
        yes=True,
        dry_run=dry_run,
        force=force,
    )


def _run_dirs(context) -> list[Path]:
    """本次测试里已落盘运行目录（空 + 不存在都算"没有作业被渲染"）。"""
    root = context.runs()
    return sorted(root.iterdir()) if root.is_dir() else []


def _patch_local_transport(monkeypatch, fake: FakeTransport) -> None:
    """把 local 适配器的传输层换成假远端（真正走上传/提交，而不是 dry-run 空转）。"""
    from assayer.platforms.local.adapter import LocalAdapter

    original = LocalAdapter.__init__

    def patched(self, spec, *, name="local", transport=None):
        original(self, spec, name=name, transport=transport or fake)

    monkeypatch.setattr(LocalAdapter, "__init__", patched, raising=True)


def _rendered_steps(context) -> set[str]:
    """所有运行目录里已渲染的作业目录名。"""
    return {path.name for run in _run_dirs(context) for path in run.iterdir() if path.is_dir()}


def _safe(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in value)


# ---------------------------------------------------------------------------
# 规划期：命中标记 / 指纹不变 / --force
# ---------------------------------------------------------------------------


def test_second_plan_hits_cache_and_keeps_fingerprint(context):
    cold = _plan(context)
    assert cold.cache_hits == []
    assert cold.metadata["cache"]["hit_count"] == 0
    assert "命中缓存" not in cold.summary()

    _prime(context, cold)
    warm = _plan(context, request_id=cold.request_id)

    # 命中命中到了每一个作业（这份配方是 relax_ions → relax_cell 两步）
    assert len(warm.steps) == len(cold.steps)
    assert {step.cache_hit for step in warm.steps} == {True}
    assert warm.metadata["cache"]["hits"] == [step.id for step in warm.steps]
    assert warm.metadata["cache"]["hit_count"] == len(warm.steps)
    assert warm.cache_hit_core_hours == pytest.approx(warm.total_core_hours)
    assert "命中缓存" in warm.summary()
    assert "[命中，跳过]" in warm.summary()

    # 每个命中都带证据：cache_key 必须与计划里的一致（不然就是"看起来命中"）
    for step in warm.steps:
        cache = step.extra["cache"]
        assert cache["cache_key"] == step.cache_key
        assert cache["energy_ev"] == pytest.approx(-10.84)
        assert cache["run_id"] == "previous-run"
        assert cache["cached_at"]

    # 命中只加标记、不改科学输入 ⇒ 计划指纹与冷启动完全一致（可复现）
    assert warm.fingerprint == cold.fingerprint
    assert warm.request_id == cold.request_id


def test_force_plan_ignores_cache(context):
    cold = _plan(context)
    _prime(context, cold)

    forced = _plan(context, use_cache=False, request_id=cold.request_id)
    assert forced.cache_hits == []
    assert forced.metadata["cache"]["hit_count"] == 0
    assert all("cache" not in step.extra for step in forced.steps)
    # 指纹仍与冷启动一致：--force 只是"不看缓存"，不换配方/参数
    assert forced.fingerprint == cold.fingerprint


def test_cache_hit_requires_converged_result(context):
    cold = _plan(context)
    target = cold.steps[0]

    # 手工放一份"未收敛"的 result.json：规划器必须拒绝把它当命中
    entry = context.cache.entry(target.cache_key)
    entry.path.mkdir(parents=True, exist_ok=True)
    (entry.path / "result.json").write_text(
        json.dumps({"converged": False, "energy_ev": -1.0}), encoding="utf-8"
    )

    warm = _plan(context)
    assert all(not step.cache_hit for step in warm.steps)


def test_cached_steps_do_not_count_against_quota(context, si_poscar):
    """P2-01 × 成本守卫：命中缓存的作业不会被提交，就不该占本次配额。"""
    from assayer.config import BUILTIN_PLATFORMS_DIR

    document = yaml.safe_load((BUILTIN_PLATFORMS_DIR / "local.yaml").read_text(encoding="utf-8"))
    document["resources"]["max_cost_core_hours"] = 1.0
    spec = PlatformSpec.model_validate(document)
    request = Request(
        material=MaterialSpec.from_poscar(str(si_poscar)),
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="local",
    )
    engine = context.engine("vasp", platform="local")

    cold = Planner(context.registry, spec, engine, cache_lookup=context.cached_result).plan(request)
    assert any(d.code == "cost_guard" for d in cold.diagnostics), "冷启动必然超 1 core·h 配额"

    _prime(context, cold)
    warm = Planner(context.registry, spec, engine, cache_lookup=context.cached_result).plan(
        request, request_id=cold.request_id
    )
    assert warm.cache_hits and not any(d.code == "cost_guard" for d in warm.diagnostics)


# ---------------------------------------------------------------------------
# 提交期：命中跳过 / --force 重算 / 计划落盘后再验
# ---------------------------------------------------------------------------


def test_submit_skips_cached_steps_without_rendering(context):
    cold = _plan(context)
    _prime(context, cold)

    console = _console()
    assert _run_submit(context, console, dry_run=True) == 0
    text = _text(console)

    assert "CAS 命中，跳过提交" in text
    assert "全部" in text and "无需提交任何作业" in text
    # 幂等：没有产生新运行、也没有渲染任何作业（渲染=假远端动作的前半步）
    assert context.store.list_runs() == []
    assert _run_dirs(context) == []


def test_submit_force_resubmits_cached_steps(context):
    cold = _plan(context)
    _prime(context, cold)

    console = _console()
    assert _run_submit(context, console, force=True, dry_run=True) == 0
    text = _text(console)

    assert "--force" in text
    assert "跳过提交" not in text
    rendered = _rendered_steps(context)
    assert rendered == {_safe(step.id) for step in cold.steps}
    # 每个渲染目录里都有 VASP 四件套，证明走的是真实渲染路径而不是空转
    for name in rendered:
        files = {path.name for path in next(context.runs().iterdir()).joinpath(name).iterdir()}
        assert {"INCAR", "POSCAR", "KPOINTS"} <= files


def test_submit_skips_only_cached_subset(context):
    """只有上游命中、且**产物齐备**时才跳过它（P3-01 未决项 2 的产物回放前提）。"""
    cold = _plan(context)
    cached_step, pending_step = cold.steps[0], cold.steps[-1]
    context.cache.put_result(
        cached_step.cache_key,
        _converged(cached_step.id, cached_step.cache_key, -10.84),
        provenance={"run_id": "previous-run", "remote_job_id": "12345"},
    )
    # 下游要拿这条上游的 CONTCAR：CAS 里必须真有它，否则会被重新纳入提交（见下一个用例）
    context.cache.put_outputs(cached_step.cache_key, {"CONTCAR": "Si2 relaxed\n"})

    console = _console()
    assert _run_submit(context, console, dry_run=True) == 0
    text = _text(console)

    assert "CAS 命中，跳过提交" in text
    assert "提交准备" in text and "另跳过 1 个 CAS 命中作业" in text
    assert _rendered_steps(context) == {_safe(pending_step.id)}


def test_cached_upstream_without_products_is_resubmitted(context):
    """命中的上游**没有**缓存产物时不许装作"能复用"：把它加回来重算（方案 C 回退）。

    这是老缓存条目（``put_outputs`` 接线之前只有 ``result.json``）的真实处境：
    若照旧跳过上游，下游脚本等的是一个永远不存在的远端目录，最后以
    ``STAGING_FAILED=timeout`` 收场——比直接重算更贵。
    """
    cold = _plan(context)
    cached_step = cold.steps[0]
    context.cache.put_result(
        cached_step.cache_key,
        _converged(cached_step.id, cached_step.cache_key, -10.84),
        provenance={"run_id": "previous-run", "remote_job_id": "12345"},
    )

    console = _console()
    assert _run_submit(context, console, dry_run=True) == 0
    text = _text(console)

    assert "重新提交该上游" in text
    assert "另跳过" not in text
    # 两个作业都要提交（上游被加回来）
    assert _rendered_steps(context) == {_safe(step.id) for step in cold.steps}
    audits = [
        json.loads(line)
        for line in context.audit_log.read_text(encoding="utf-8").splitlines()
        if line
    ]
    fallback = [item for item in audits if item["action"] == "product_replay_fallback"]
    assert fallback and fallback[0]["step_id"] == cached_step.id
    assert fallback[0]["product"] == "CONTCAR"


def test_submit_rechecks_hits_against_live_cache(context, tmp_path):
    """``--plan`` 复用的计划可能过时：命中标记要在提交前对 CAS 现状再验一次。"""
    cold = _plan(context)
    _prime(context, cold)
    warm = _plan(context)
    assert all(step.cache_hit for step in warm.steps)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(warm.model_dump_json(indent=2), encoding="utf-8")

    # 计划里带命中标记，但 CAS 已被清空（模拟手工清理/缓存被删）
    for step in cold.steps:
        context.cache.invalidate(step.cache_key)

    console = _console()
    assert _run_submit(context, console, plan_path=str(plan_path), dry_run=True) == 0
    text = _text(console)

    assert "CAS 已无该条目" in text
    assert _rendered_steps(context) == {_safe(step.id) for step in cold.steps}


# ---------------------------------------------------------------------------
# CLI 规划入口：二次规划看得出命中，--force 看不出来
# ---------------------------------------------------------------------------


def test_plan_command_marks_hits_and_force_bypasses(context):
    from assayer.cli.commands.plan import run_plan

    first = _plan(context)
    _prime(context, first)

    console = _console()
    assert run_plan(context, input_path=str(REQUEST), console=console) == 0
    assert "缓存命中" in _text(console)

    forced_console = _console()
    assert run_plan(context, input_path=str(REQUEST), console=forced_console, force=True) == 0
    forced_text = _text(forced_console)
    assert "--force" in forced_text
    assert "缓存命中" not in forced_text


# ---------------------------------------------------------------------------
# 4) 真正的提交路径（不是 dry-run）：--force 必须重传重提，命中必须零远端动作
# ---------------------------------------------------------------------------


def test_cached_run_really_skips_all_remote_work(context, tmp_path, monkeypatch):
    """命中 CAS 时，非 dry-run 的 submit 也不该上传/提交任何东西（T1）。"""
    transport = FakeTransport(tmp_path / "remote")
    _patch_local_transport(monkeypatch, transport)
    cold = _plan(context)
    _prime(context, cold)

    assert _run_submit(context, _console(), dry_run=False) == 0

    assert transport.uploads == [], "全部命中时不该上传任何文件"
    assert transport.submits == [], "全部命中时不该提交任何作业"
    assert context.store.list_runs() == [], "全部命中时不该新开运行"


def test_force_really_resubmits_and_reuploads(context, tmp_path, monkeypatch):
    """``--force`` 必须真的重传重提（旧用例只验证到本地重新渲染，T1）。"""
    transport = FakeTransport(tmp_path / "remote")
    _patch_local_transport(monkeypatch, transport)
    cold = _plan(context)
    _prime(context, cold)
    plan_path = tmp_path / "cold.plan.json"
    plan_path.write_text(cold.model_dump_json(indent=2), encoding="utf-8")

    assert (
        _run_submit(context, _console(), force=True, dry_run=False, plan_path=str(plan_path)) == 0
    )

    assert transport.uploads, "--force 必须真的上传"
    uploaded = set().union(*(set(item["files"]) for item in transport.uploads))
    assert {"INCAR", "POSCAR", "KPOINTS"} <= uploaded, "重算要重传 VASP 输入"
    assert len(transport.submits) == len(cold.steps), "每个作业都要真的提交"
    jobs = context.store.load_jobs(cold.request_id)
    assert len(jobs) == len(cold.steps)
    assert {job.state for job in jobs} == {JobState.QUEUED}


# ---------------------------------------------------------------------------
# P3-01 未决项 2：产物回放（上游命中 CAS，下游不再等一个不存在的远端目录）
# ---------------------------------------------------------------------------


def _cache_upstream_with(context, step, products: dict[str, str]) -> None:
    context.cache.put_result(
        step.cache_key,
        _converged(step.id, step.cache_key, -10.84),
        provenance={"run_id": "previous-run", "remote_job_id": "12345"},
    )
    if products:
        context.cache.put_outputs(step.cache_key, products)


def test_cached_products_are_replayed_into_downstream_workdir(context, tmp_path, monkeypatch):
    contcar = "Si2 relaxed by the previous run\n    1.0\n  0.0 2.7 2.7\n"
    """上游命中且产物在缓存里：下游只上传、不等待，脚本改走"本地已就位"分支。"""
    transport = FakeTransport(tmp_path / "remote")
    _patch_local_transport(monkeypatch, transport)
    cold = _plan(context)
    _cache_upstream_with(context, cold.steps[0], {"CONTCAR": contcar})
    # 重新规划一次：命中标记是**规划期**的产物，先落的计划不会有它
    plan = _plan(context, request_id=cold.request_id)
    upstream, downstream = plan.steps[0], plan.steps[-1]
    assert upstream.cache_hit and not downstream.cache_hit
    plan_path = tmp_path / "warm.plan.json"
    plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

    assert _run_submit(context, _console(), dry_run=False, plan_path=str(plan_path)) == 0
    assert len(transport.submits) == 1, "上游命中且有产物 ⇒ 只提交下游"

    job = context.store.load_job(plan.request_id, downstream.id)
    assert job is not None and job.remote_dir
    down_dir = transport._resolve(str(job.remote_dir))
    assert (down_dir / "POSCAR").read_text(encoding="utf-8") == contcar, (
        "POSCAR 必须来自上游 CONTCAR"
    )

    script = (down_dir / "run.sh").read_text(encoding="utf-8")
    assert "assayer_stage_from_cache" in script
    assert "assayer_stage_product" not in script, "没有需要等待的上游，不该生成等待函数"
    assert f"../{step_dir_name(upstream.id)}/.assayer_status" not in script
    # 可选产物（WAVECAR）不在缓存里：不等待、不失败，只留一条记录
    assert f"STAGING_SKIPPED={step_dir_name(upstream.id)}:WAVECAR" in script

    audits = [
        json.loads(line)
        for line in context.audit_log.read_text(encoding="utf-8").splitlines()
        if line
    ]
    replay = [item for item in audits if item["action"] == "product_replay"]
    assert replay and replay[0]["satisfied"] == [f"{step_dir_name(upstream.id)}:CONTCAR"]
    assert replay[0]["products"][0]["local_name"] == "POSCAR"
    assert replay[0]["products"][0]["bytes"] == len(contcar.encode("utf-8"))


def test_cached_products_report_missing_instead_of_pretending(context):
    """必需产物缺失时必须报出来（调用方 fail-closed），不能静默少上传一个文件。"""
    from assayer.cli.commands.submit import cached_products_for

    cold = _plan(context)
    upstream, downstream = cold.steps[0], cold.steps[-1]
    _cache_upstream_with(context, upstream, {})  # 只有 result.json，没有产物
    upstream.cache_hit = True

    files, satisfied, skipped, problems = cached_products_for(downstream, cold, context.cache)

    assert files == {} and satisfied == []
    assert any("CONTCAR" in item for item in problems)
    # WAVECAR 是可选项：缺它不算问题
    assert (step_dir_name(upstream.id), "WAVECAR") in skipped


def test_replay_rejects_tampered_cached_product(context):
    """缓存里的产物被改过（哈希对不上）→ 当作没有，绝不喂给 ``ICHARG=11``。"""
    from assayer.cli.commands.submit import cached_products_for

    cold = _plan(context)
    upstream, downstream = cold.steps[0], cold.steps[-1]
    _cache_upstream_with(context, upstream, {"CONTCAR": "good contcar\n"})
    entry = context.cache.entry(upstream.cache_key)
    (entry.path / "outputs" / "CONTCAR").write_text("tampered!\n", encoding="utf-8")
    upstream.cache_hit = True

    files, satisfied, _skipped, problems = cached_products_for(downstream, cold, context.cache)

    assert files == {} and satisfied == []
    assert any("CONTCAR" in item for item in problems)


def test_oversize_product_is_not_cached_but_result_stays(context):
    """超上限的产物不入库（但结果照样命中）：下游走"重算上游"而不是被拖死。"""
    from assayer.state.cache import DEFAULT_MAX_PRODUCT_BYTES

    cold = _plan(context)
    upstream = cold.steps[0]
    _cache_upstream_with(context, upstream, {})
    manifest = context.cache.merge_outputs(
        upstream.cache_key,
        {"CHGCAR": b"x" * (DEFAULT_MAX_PRODUCT_BYTES + 1)},
    )
    assert manifest["CHGCAR"]["skipped"] == "too_large"
    entry = context.cache.entry(upstream.cache_key)
    assert entry.product_bytes("CHGCAR") is None
    assert not (entry.path / "outputs" / "CHGCAR").exists()
    assert context.cache.has(upstream.cache_key), "产物没缓存不影响结果命中"
