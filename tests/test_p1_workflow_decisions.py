"""C-1（P1 缺陷批次）：阶段判定必须看 drive 记录，别把"没提交"报成"结果丢了"。

缺陷（代码审查 C-1 / T16）：``drive_entries`` 记录的 ``blocked``/``deferred``/
``skipped``/``failed`` 没有传给 ``_evaluate_stage``，这些条目一律被拿去 fetch，
拿不到产物后落成 ``no_result``，理由还写"远端产物可能已被清理"；``_workflow_counts``
对同一材料同时计 blocked 与 no_result（``upgraded`` 在 3 阶段工作流里还会重复计）。

这里逐条钉住四类"没提交/失败"的判定与理由，以及计数的去重口径。全部走 CLI
（``CliRunner`` + 内置 ``high_throughput`` 工作流 + 假远端），不直接测私有函数。

另外钉住 M1（独立复核）：**CAS 命中**（``status=cached``，作业全被缓存跳过）不能
报成 ``no_result``——用 CAS 里的收敛结果判定，并把结构产物回放到本运行让升级继续。
"""

from __future__ import annotations

import csv
import io
import json
import shutil
from pathlib import Path

from assayer.cli.main import app
from test_p1_workflow_support import (
    DEFAULT_ENTRIES,
    SLURM,
    CompletingTransport,
    FetchSpy,
    batch_file,
    decision_by_entry,
    load_report,
    patch_transport,
    run_workflow,
    runner,
    three_stage_workflow,
)

#: 四类"没提交/失败"的判定词（C-1 新增）
UNSUBMITTED_DECISIONS = ("blocked", "deferred", "skipped", "failed")


def _decisions_by_entry(report: dict) -> dict[str, list[str]]:
    """一条材料在所有阶段里拿到的判定（按阶段顺序）。"""
    collected: dict[str, list[str]] = {}
    for stage in report["stages"]:
        for decision in stage.get("decisions") or []:
            collected.setdefault(str(decision["entry_id"]), []).append(str(decision["decision"]))
    return collected


def _assert_no_entry_double_counted(report: dict) -> None:
    """同一条材料不许既"没提交"又"没结果"（C-1c 的核心断言）。"""
    for entry_id, decisions in _decisions_by_entry(report).items():
        unsubmitted = [item for item in decisions if item in UNSUBMITTED_DECISIONS]
        assert not (unsubmitted and "no_result" in decisions), (
            f"{entry_id} 同时被判 {unsubmitted} 与 no_result：{decisions}"
        )


def _assert_counts_match_stages(report: dict) -> None:
    """报告 counts.decisions 必须等于各阶段判定表的合计（不多数、不漏数）。"""
    totals = dict.fromkeys(report["counts"]["decisions"], 0)
    for stage in report["stages"]:
        for kind, value in (stage["counts"]["decisions"] or {}).items():
            totals[kind] = totals.get(kind, 0) + int(value)
    assert report["counts"]["decisions"] == totals
    for kind in ("passed", "rejected", "no_result", "pending"):
        assert report["counts"][kind] == totals[kind]


# ---------------------------------------------------------------------------
# 1) blocked：计划有阻断诊断 → 判定 blocked，不 fetch、不落 no_result
# ---------------------------------------------------------------------------


def test_blocked_entry_becomes_blocked_not_no_result(tmp_path: Path, context, monkeypatch) -> None:
    """Fe 未声明磁序（既有阻断夹具）+ 一条正常：blocked 条目不 fetch、不落 no_result。"""
    patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=1100))
    spy = FetchSpy(monkeypatch)
    # Fe1 没给 properties ⇒ 计划里有 magnetic_init_all_zero 阻断诊断
    batch = batch_file(
        tmp_path,
        entries=[
            ("Fe1.POSCAR", "iron", {}),
            ("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"}),
        ],
    )
    report_path = tmp_path / "run.json"

    result = run_workflow(batch, report_path)

    assert result.exit_code == 1, result.output
    report = load_report(report_path)
    coarse, upgrade = report["stages"]
    assert coarse["id"] == "coarse" and upgrade["id"] == "upgrade"

    iron = decision_by_entry(coarse, "iron")
    assert iron["decision"] == "blocked"
    assert "magnetic_init_all_zero" in iron["reason"], iron["reason"]
    assert {check["rule"] for check in iron["checks"]} >= {
        "submit:blocked",
        "blocking_diagnostics",
    }
    # 这条材料**从未提交**：提交状态 blocked，且没有被 fetch 过
    iron_run_id = next(
        entry["run_id"] for entry in coarse["entries"] if entry["entry_id"] == "iron"
    )
    assert iron_run_id not in spy.calls, "blocked 条目不该进 fetch"
    assert decision_by_entry(coarse, "silicon")["decision"] == "passed"

    # 计数：blocked 只出现一次（status 与 decision 两个口径各记一次是既有语义），
    # 同一材料的 no_result 必须为 0
    assert report["counts"]["blocked"] == 1
    assert report["counts"]["decisions"]["blocked"] == 1
    assert report["counts"]["no_result"] == 0
    assert report["counts"]["decisions"]["no_result"] == 0
    _assert_no_entry_double_counted(report)
    _assert_counts_match_stages(report)

    # 阶段 2 只升级通过的那条；blocked 那条以 not_passed 出现在 skipped 清单里
    assert [entry["entry_id"] for entry in upgrade["entries"]] == ["silicon"]
    assert {skip["entry_id"] for skip in upgrade["skipped"]} == {"iron"}
    assert report["counts"]["upgraded"] == 1


# ---------------------------------------------------------------------------
# 2) skipped：on_error=stop 之后不再提交 → 判定 skipped（不是 no_result）
# ---------------------------------------------------------------------------


def test_skipped_entry_becomes_skipped_not_no_result(tmp_path: Path, context, monkeypatch) -> None:
    patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=1200))
    spy = FetchSpy(monkeypatch)
    batch = batch_file(
        tmp_path,
        entries=[
            ("Fe1.POSCAR", "iron", {}),
            ("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"}),
        ],
        policy={"max_parallel_jobs": 8, "on_error": "stop"},
    )
    report_path = tmp_path / "run.json"

    result = run_workflow(batch, report_path)

    assert result.exit_code == 1, result.output
    report = load_report(report_path)
    coarse = report["stages"][0]
    silicon = decision_by_entry(coarse, "silicon")
    assert silicon["decision"] == "skipped"
    assert "on_error=stop" in silicon["reason"]
    assert decision_by_entry(coarse, "iron")["decision"] == "blocked"
    assert report["counts"]["decisions"]["skipped"] == 1
    assert report["counts"]["skipped_by_policy"] == 1
    assert report["counts"]["no_result"] == 0
    assert spy.calls == [], "被跳过的条目不该进 fetch"
    _assert_no_entry_double_counted(report)
    _assert_counts_match_stages(report)


# ---------------------------------------------------------------------------
# 3) deferred：配额不够且 --no-wait → 判定 deferred（不 fetch、不落 no_result）
# ---------------------------------------------------------------------------


def test_deferred_entry_becomes_deferred_not_no_result(
    tmp_path: Path, context, monkeypatch
) -> None:
    patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=1300))
    spy = FetchSpy(monkeypatch)
    # 每条材料都是 2 个作业；配额 1 且 --no-wait：第一条整条提交（原子单位），
    # 第二条没槽位 → deferred
    batch = batch_file(tmp_path, policy={"max_parallel_jobs": 1, "on_error": "continue"})
    report_path = tmp_path / "run.json"

    result = run_workflow(batch, report_path, "--no-wait")

    assert result.exit_code == 1, result.output
    report = load_report(report_path)
    coarse = report["stages"][0]
    assert decision_by_entry(coarse, "silicon")["decision"] == "pending"
    deferred = decision_by_entry(coarse, "aluminium")
    assert deferred["decision"] == "deferred"
    assert "配额" in deferred["reason"] and "没有提交" in deferred["reason"], deferred["reason"]
    assert report["counts"]["decisions"]["deferred"] == 1
    assert report["counts"]["deferred"] == 1
    assert report["counts"]["no_result"] == 0
    assert spy.calls == [], "deferred 条目不该进 fetch"
    _assert_no_entry_double_counted(report)
    _assert_counts_match_stages(report)


# ---------------------------------------------------------------------------
# 4) failed：提交失败 → 判定 failed（不是 no_result）
# ---------------------------------------------------------------------------


def test_failed_submit_becomes_failed_not_no_result(tmp_path: Path, context, monkeypatch) -> None:
    import assayer.cli.commands.batch_run as batch_run

    patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=1400))
    spy = FetchSpy(monkeypatch)
    # 故障注入：submit 返回非零（drive_entries 记 status=failed / submit_failed）
    monkeypatch.setattr(batch_run, "run_submit", lambda *args, **kwargs: 1)
    batch = batch_file(
        tmp_path, entries=[("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"})]
    )
    report_path = tmp_path / "run.json"

    result = run_workflow(batch, report_path)

    assert result.exit_code == 1, result.output
    report = load_report(report_path)
    coarse = report["stages"][0]
    decision = decision_by_entry(coarse, "silicon")
    assert decision["decision"] == "failed"
    assert "assayer submit 返回 1" in decision["reason"], decision["reason"]
    assert "可能已被清理" not in decision["reason"]
    assert report["counts"]["decisions"]["failed"] == 1
    assert report["counts"]["failed"] == 1  # 提交状态口径
    assert report["counts"]["no_result"] == 0
    assert spy.calls == [], "提交失败的条目不该进 fetch"


# ---------------------------------------------------------------------------
# 5) 三阶段：upgraded 按材料去重（C-1c），不再按"每阶段 entries"累加
# ---------------------------------------------------------------------------


def test_three_stage_workflow_counts_upgraded_once_per_entry(
    tmp_path: Path, context, monkeypatch
) -> None:
    patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=1500))
    workflow = three_stage_workflow(tmp_path)
    batch = batch_file(tmp_path, workflow=workflow)
    report_path = tmp_path / "run.json"

    result = run_workflow(batch, report_path)

    assert result.exit_code == 0, result.output
    report = load_report(report_path)
    assert [stage["id"] for stage in report["stages"]] == ["coarse", "medium", "upgrade"]
    # 两条材料都走到最后：每阶段各 2 条判定（per-stage 合计 = 6）
    assert report["counts"]["decisions"]["passed"] == 6
    assert [stage["counts"]["decisions"]["passed"] for stage in report["stages"]] == [2, 2, 2]
    # 但"升级"只按材料计一次：2 条，而不是 medium 2 + upgrade 2 = 4
    assert report["counts"]["upgraded"] == 2
    # 与汇总表口径一致（表是报告的视图）
    from assayer.cli.workflow import summary_document

    summary = summary_document(report)
    assert summary["counts"]["upgraded"] == report["counts"]["upgraded"] == 2
    assert summary["counts"]["passed"] == 6
    _assert_no_entry_double_counted(report)
    _assert_counts_match_stages(report)


# ---------------------------------------------------------------------------
# 6) 正常两阶段：per-stage 判定与 counts 一致、没有重复计数
# ---------------------------------------------------------------------------


def test_normal_two_stage_counts_are_consistent(tmp_path: Path, context, monkeypatch) -> None:
    patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=1600))
    batch = batch_file(tmp_path)
    report_path = tmp_path / "run.json"

    result = run_workflow(batch, report_path)

    assert result.exit_code == 0, result.output
    report = load_report(report_path)
    coarse, upgrade = report["stages"]
    assert [item["decision"] for item in coarse["decisions"]] == ["passed", "passed"]
    assert [item["decision"] for item in upgrade["decisions"]] == ["passed", "passed"]
    assert report["counts"]["decisions"]["passed"] == 4
    assert report["counts"]["upgraded"] == 2
    assert report["counts"]["blocked"] == 0
    assert report["counts"]["decisions"]["blocked"] == 0
    assert report["counts"]["no_result"] == 0
    # 决策词表：新增四类即使在报告里为 0 也出现（看板取值时"0 条"≠"没统计"）
    assert set(report["counts"]["decisions"]) >= set(UNSUBMITTED_DECISIONS)
    _assert_no_entry_double_counted(report)
    _assert_counts_match_stages(report)
    # 默认批次确实是两阶段（避免上面的断言在夹具变化后变成空转）
    assert len(DEFAULT_ENTRIES) == 2
    assert SLURM


# ---------------------------------------------------------------------------
# 7) M1（独立复核）：CAS 命中 → cached 判定 + 从 CAS 回放结构继续升级
# ---------------------------------------------------------------------------


def _batch_copy(source: Path, target: Path) -> Path:
    """同内容、**不同批次文件名**：``batch_id`` 前缀变 ⇒ run_id 变、cache_key 不变。"""
    shutil.copyfile(source, target)
    return target


def _drop_stage_cache(context, report: dict, stage_index: int) -> None:
    """删掉某阶段各步骤的 CAS 条目（让该阶段在下一轮真的重新提交）。"""
    for entry in report["stages"][stage_index]["entries"]:
        plan_path = context.runs(entry["run_id"]) / "plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        for step in plan.get("steps") or []:
            key = str(step.get("cache_key") or "")
            if len(key) >= 4:
                shutil.rmtree(context.cache.path_for(key), ignore_errors=True)


def _drop_cached_structure(context, report: dict, stage_index: int) -> None:
    """删掉某阶段**最终步** CAS 里的结构产物（模拟"有结果、没有可回放几何"的旧条目）。"""
    for entry in report["stages"][stage_index]["entries"]:
        plan = json.loads((context.runs(entry["run_id"]) / "plan.json").read_text(encoding="utf-8"))
        step = next(
            (item for item in plan.get("steps") or [] if item["id"] == entry["final_step"]),
            None,
        )
        if step is None:
            continue
        target = context.cache.path_for(step["cache_key"]) / "outputs" / "CONTCAR"
        if target.is_file():
            target.unlink()


def test_cached_result_continues_upgrade_and_renders(tmp_path: Path, context, monkeypatch) -> None:
    """M1：换批次名重跑（全步 CAS 命中）→ 判定 cached、结构从 CAS 回放、升级继续。"""
    transport = patch_transport(
        monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=2500)
    )
    batch = batch_file(tmp_path)
    first_report_path = tmp_path / "first.json"
    assert run_workflow(batch, first_report_path).exit_code == 0
    first_report = load_report(first_report_path)
    # 保留阶段 1 的 CAS（要测 cached 判定），删掉阶段 2 的（否则第二次也全命中，
    # 就测不到"结构回放后升级阶段真的被提交"）
    _drop_stage_cache(context, first_report, 1)

    renamed = _batch_copy(batch, tmp_path / "batch_again.yaml")
    submissions_before = len(transport.submits)
    spy = FetchSpy(monkeypatch)
    report_path = tmp_path / "second.json"

    result = run_workflow(renamed, report_path)

    assert result.exit_code == 0, result.output
    report = load_report(report_path)
    coarse, upgrade = report["stages"]
    # 阶段 1：CAS 命中 → cached（不是 no_result、也不是 passed），且不 fetch
    assert [decision["decision"] for decision in coarse["decisions"]] == ["cached", "cached"]
    stage_one_run_ids = {entry["run_id"] for entry in coarse["entries"]}
    assert not (stage_one_run_ids & set(spy.calls)), "cached 条目不 fetch"
    for decision in coarse["decisions"]:
        assert decision["cache_hit"] is True
        assert decision["screen"]["decision"] == "passed"
        assert decision["structure"]["source"] == "cache"
        path = Path(decision["structure"]["path"])
        assert path.name == "CONTCAR" and path.parent.name == "outputs"
        assert path.is_file(), "CAS 结构产物应回放到本运行 outputs/"
    assert report["counts"]["decisions"]["cached"] == 2
    assert report["counts"]["decisions"]["no_result"] == 0
    assert report["counts"]["no_result"] == 0

    # 阶段 2 真的重新提交（CAS 条目已删）：2 材料 × 2 步
    assert [entry["status"] for entry in upgrade["entries"]] == ["submitted", "submitted"]
    assert len(transport.submits) - submissions_before == 4
    assert [decision["decision"] for decision in upgrade["decisions"]] == ["passed", "passed"]
    assert report["counts"]["upgraded"] == 2
    assert report["counts"]["decisions"]["passed"] == 2

    # cached 决策词在三种渲染里都要看得见（JSON / CSV / markdown）
    json_result = runner.invoke(app, ["workflow", "summary", str(report_path), "--format", "json"])
    assert json_result.exit_code == 0, json_result.output
    payload = json.loads(json_result.output)
    assert payload["counts"]["cached"] == 2
    assert payload["counts"]["decisions"]["cached"] == 2
    assert {row["stages"][0]["decision"] for row in payload["rows"]} == {"cached"}
    assert payload["rows"][0]["final"] is not None  # 缓存结果也带能量

    csv_result = runner.invoke(app, ["workflow", "summary", str(report_path), "--format", "csv"])
    assert csv_result.exit_code == 0, csv_result.output
    rows = list(csv.DictReader(io.StringIO(csv_result.output)))
    assert {row["coarse_decision"] for row in rows} == {"cached"}
    assert {row["upgrade_decision"] for row in rows} == {"passed"}

    markdown_result = runner.invoke(
        app, ["workflow", "summary", str(report_path), "--format", "markdown"]
    )
    assert markdown_result.exit_code == 0, markdown_result.output
    assert "缓存命中" in markdown_result.output  # 漏斗表按词表补了列
    assert "缓存回放（未提交作业）" in markdown_result.output
    assert "| coarse | 原始结构 | 2 | 0 | 0 | 0 | 0 | 2 |" in markdown_result.output


def test_cached_without_structure_does_not_upgrade_but_is_not_failure(
    tmp_path: Path, context, monkeypatch
) -> None:
    """M1：CAS 有结果但没有可回放结构 → cached、不升级、exit 0（不是失败也不是 no_result）。"""
    transport = patch_transport(
        monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=2600)
    )
    batch = batch_file(tmp_path)
    first_report_path = tmp_path / "first.json"
    assert run_workflow(batch, first_report_path).exit_code == 0
    first_report = load_report(first_report_path)
    _drop_cached_structure(context, first_report, 0)

    renamed = _batch_copy(batch, tmp_path / "batch_again.yaml")
    submissions_before = len(transport.submits)
    report_path = tmp_path / "second.json"

    result = run_workflow(renamed, report_path)

    # 没有结构可回放 = 不升级，但这条**不是失败**：结果在 CAS 里，退出码 0
    assert result.exit_code == 0, result.output
    report = load_report(report_path)
    coarse, upgrade = report["stages"]
    assert [decision["decision"] for decision in coarse["decisions"]] == ["cached", "cached"]
    for decision in coarse["decisions"]:
        assert "不升级" in decision["reason"]
        assert "可能已被清理" not in decision["reason"]
        assert decision["structure"]["path"] is None
        assert {check["rule"] for check in decision["checks"]} >= {"cache_structure"}
    assert report["counts"]["decisions"]["cached"] == 2
    assert report["counts"]["decisions"]["no_result"] == 0
    assert report["counts"]["upgraded"] == 0
    assert upgrade["entries"] == []
    assert {skip["entry_id"] for skip in upgrade["skipped"]} == {"silicon", "aluminium"}
    assert len(transport.submits) == submissions_before, "cached 条目不该重新提交"
