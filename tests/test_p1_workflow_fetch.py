"""C-2/C-3（P1 缺陷批次）：产物清单来自引擎契约；fetch 不完整就重取。

C-2（代码审查 C-2 / T16）：``_fetch_outputs`` 写死 ``("OUTCAR", "CONTCAR")`` 且用
``MaterialSpec.from_poscar`` 解析"上一阶段结构"——QE 平台（``structure_optimization``
的 ``restart_from: {structure: pw.out}``）跑内置 ``high_throughput`` 时 fetch 成功也
整条 ``no_result``，永远无法升级。

C-3（代码审查 C-3）：``_fetch_outputs`` 只要文件存在就短路、``run_fetch`` 的返回码
被丢弃——一次瞬断留下的半截产物会让这条**永远**不再重取。

这里用 ``qe_local``（QE 引擎、本地调度器）+ 假远端（写真实 ``pw.out``）与
``generic_slurm``（VASP）两条链真的走一遍 ``workflow run``。
"""

from __future__ import annotations

from pathlib import Path

from test_p1_workflow_support import (
    OUTCAR,
    QE_LOCAL,
    STATUS,
    STRUCTURES,
    CompletingQETransport,
    CompletingTransport,
    FetchSpy,
    batch_file,
    decision_by_entry,
    load_report,
    outputs_dir,
    patch_transport,
    run_workflow,
    workflow_file,
)


def _setsid_submits(transport) -> list[str]:
    """本地调度器（QE）没有 ``sbatch``：提交命令是 ``setsid … bash run.sh``。"""
    return [command for command in transport.commands if "setsid" in command]


# ---------------------------------------------------------------------------
# C-2：QE 平台按引擎契约升级（结构产物是 pw.out，不是 CONTCAR）
# ---------------------------------------------------------------------------


def test_qe_platform_upgrades_both_stages(tmp_path: Path, context, monkeypatch) -> None:
    """QE 两阶段：阶段 1 passed、阶段 2 真的被提交、counts.upgraded=1、无 no_result。"""
    transport = patch_transport(
        monkeypatch, CompletingQETransport(tmp_path / "remote", job_id_start=9000)
    )
    batch = batch_file(
        tmp_path,
        entries=[("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"})],
        platform=QE_LOCAL,
        workflow=workflow_file(tmp_path),
    )
    report_path = tmp_path / "run.json"

    result = run_workflow(batch, report_path)

    assert result.exit_code == 0, result.output
    report = load_report(report_path)
    coarse, upgrade = report["stages"]

    # 阶段 1：fetch 成功 + 三源判定通过（不再因为"没有 OUTCAR/CONTCAR"落 no_result）
    silicon = decision_by_entry(coarse, "silicon")
    assert silicon["decision"] == "passed", silicon["reason"]
    assert silicon["engine"] == "qe"
    assert report["counts"]["decisions"]["no_result"] == 0
    assert report["counts"]["no_result"] == 0

    # 结构产物是引擎/配方声明的那一个：pw.out，而且真的能解析出"最后一帧"结构
    structure = silicon["structure"]
    assert structure["file"] == "pw.out"
    structure_path = Path(structure["path"])
    assert structure_path.name == "pw.out"
    assert "Begin final coordinates" in structure_path.read_text(encoding="utf-8")
    assert structure["format"] == "auto" and structure["engine"] == "qe"

    # 阶段 2 真的被提交：本地调度器（setsid）一共 2 阶段 × 2 个作业
    assert len(_setsid_submits(transport)) == 4
    assert [entry["status"] for entry in upgrade["entries"]] == ["submitted"]
    assert decision_by_entry(upgrade, "silicon")["decision"] == "passed"
    assert report["counts"]["upgraded"] == 1

    # 升级输入确实换了几何：source_path 指到 pw.out，材料指纹与原结构不同
    upgrade_entry = upgrade["entries"][0]
    assert Path(upgrade_entry["source_path"]).name == "pw.out"
    original = report["batch"]["entries"][0]
    assert upgrade_entry["material_fingerprint"] != original["fingerprint"]
    assert upgrade_entry["run_id"] != coarse["entries"][0]["run_id"]


def test_qe_unparseable_structure_degrades_to_explicit_no_result(
    tmp_path: Path, context, monkeypatch
) -> None:
    """QE 结构产物本地解析不了：明确 no_result（理由带文件名），不是"产物被清理"。"""
    from assayer.cli.commands import workflow as workflow_commands

    patch_transport(monkeypatch, CompletingQETransport(tmp_path / "remote", job_id_start=9100))
    monkeypatch.setattr(
        workflow_commands,
        "_atoms_from_generic_output",
        lambda path: (_ for _ in ()).throw(ValueError("模拟通用解析失败")),
    )
    batch = batch_file(
        tmp_path,
        entries=[("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"})],
        platform=QE_LOCAL,
        workflow=workflow_file(tmp_path),
    )
    report_path = tmp_path / "run.json"

    result = run_workflow(batch, report_path)

    assert result.exit_code == 1, result.output
    report = load_report(report_path)
    coarse, upgrade = report["stages"]
    decision = decision_by_entry(coarse, "silicon")
    assert decision["decision"] == "no_result"
    assert "本引擎的结构产物无法在本地解析" in decision["reason"]
    assert "pw.out" in decision["reason"]
    assert "可能已被清理" not in decision["reason"]
    assert decision["structure"]["path"] is None
    # 坏结构不升级，但报告照写
    assert upgrade["entries"] == []
    assert report["counts"]["upgraded"] == 0


def test_vasp_structure_artifact_is_still_contcar(tmp_path: Path, context, monkeypatch) -> None:
    """VASP 不回归：结构产物仍是 CONTCAR（格式 poscar），两阶段照常升级。"""
    patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=9200))
    batch = batch_file(tmp_path)
    report_path = tmp_path / "run.json"

    result = run_workflow(batch, report_path)

    assert result.exit_code == 0, result.output
    report = load_report(report_path)
    coarse, upgrade = report["stages"]
    for decision in coarse["decisions"]:
        assert decision["decision"] == "passed"
        assert decision["engine"] == "vasp"
        assert decision["structure"]["file"] == "CONTCAR"
        assert decision["structure"]["format"] == "poscar"
        assert Path(decision["structure"]["path"]).is_file()
    assert [item["decision"] for item in upgrade["decisions"]] == ["passed", "passed"]
    assert report["counts"]["upgraded"] == 2


# ---------------------------------------------------------------------------
# C-3：半截产物必须重取；完整产物不重复 fetch；fetch 非零要明确失败
# ---------------------------------------------------------------------------


def test_half_artifacts_are_refetched_then_complete_run_skips_fetch(
    tmp_path: Path, context, monkeypatch
) -> None:
    """半截产物（截断 OUTCAR、缺 .assayer_status）→ 重跑会再 fetch；完整后不再 fetch。"""
    patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=9300))
    batch = batch_file(
        tmp_path, entries=[("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"})]
    )

    # 第一次只提交、不等终态：本地没有任何产物
    first = run_workflow(batch, tmp_path / "first.json", "--no-wait")
    assert first.exit_code == 1, first.output
    first_report = load_report(tmp_path / "first.json")
    coarse_entry = first_report["stages"][0]["entries"][0]
    run_id = coarse_entry["run_id"]
    step_id = coarse_entry["final_step"]

    # 伪造"一次瞬断留下的半截产物"：截断 OUTCAR + 没有 .assayer_status
    target = outputs_dir(context, run_id, step_id)
    target.mkdir(parents=True, exist_ok=True)
    full_outcar = OUTCAR.read_text(encoding="utf-8")
    (target / "OUTCAR").write_text(full_outcar[:500], encoding="utf-8")
    assert not (target / ".assayer_status").exists()

    # 重跑（这次等终态）：不完整 ⇒ 必须再 fetch，拉到完整产物后才判定
    spy = FetchSpy(monkeypatch)
    second = run_workflow(batch, tmp_path / "second.json")
    assert second.exit_code == 0, second.output
    assert spy.calls, "半截产物必须触发重取"
    assert run_id in spy.calls
    second_report = load_report(tmp_path / "second.json")
    decision = decision_by_entry(second_report["stages"][0], "silicon")
    assert decision["decision"] == "passed"
    assert second_report["counts"]["no_result"] == 0
    # 截断文件被完整 OUTCAR 覆盖（重取真的发生了）
    assert (target / "OUTCAR").read_text(encoding="utf-8") == full_outcar
    assert (target / ".assayer_status").is_file()

    # 再跑一次：产物完整且已有判定 ⇒ 一次 fetch 都不该发
    quiet_spy = FetchSpy(monkeypatch)
    third = run_workflow(batch, tmp_path / "third.json")
    assert third.exit_code == 0, third.output
    assert quiet_spy.calls == [], f"完整产物不该重复 fetch：{quiet_spy.calls}"
    third_report = load_report(tmp_path / "third.json")
    assert decision_by_entry(third_report["stages"][0], "silicon")["decision"] == "passed"
    assert third_report["counts"]["upgraded"] == 1


def test_fetch_nonzero_exit_is_reported_as_failure(tmp_path: Path, context, monkeypatch) -> None:
    """``run_fetch`` 返回非零 → 判定 failed 且理由带退出码（不是 no_result「产物被清理」）。"""
    patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=9400))
    batch = batch_file(
        tmp_path, entries=[("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"})]
    )

    first = run_workflow(batch, tmp_path / "first.json", "--no-wait")
    assert first.exit_code == 1, first.output

    # 故障注入：fetch 命令返回 1（断网/传输失败），且没有落任何文件
    spy = FetchSpy(monkeypatch, return_code=1)
    second = run_workflow(batch, tmp_path / "second.json")
    assert second.exit_code == 1, second.output
    assert spy.count >= 1
    report = load_report(tmp_path / "second.json")
    decision = decision_by_entry(report["stages"][0], "silicon")
    assert decision["decision"] == "failed"
    assert "assayer fetch 返回 1" in decision["reason"]
    assert "可能已被清理" not in decision["reason"]
    assert report["counts"]["decisions"]["failed"] == 1
    assert report["counts"]["no_result"] == 0


def test_complete_files_without_conclusion_are_refetched(
    tmp_path: Path, context, monkeypatch
) -> None:
    """M1 复核建议 2：产物文件**齐全**但本地没有判定结论 → 仍要重取（`_has_conclusion`）。

    构造方式：``--no-wait`` 提交后把作业"当成已终态"（替换 ``drain_runs``/``_jobs_of``，
    避免 ``status --poll`` 顺手把结果写库），再手工补齐产物但**不写结果库**。旧实现
    （只看文件存在）会认为"已完整"；新实现要求"这一次真的完成过三源判定"。
    """
    from assayer.cli.commands import workflow as workflow_commands
    from assayer.models.state import JobState

    patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=9500))
    batch = batch_file(
        tmp_path, entries=[("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"})]
    )

    first = run_workflow(batch, tmp_path / "first.json", "--no-wait")
    assert first.exit_code == 1, first.output
    first_report = load_report(tmp_path / "first.json")
    entry = first_report["stages"][0]["entries"][0]
    target = outputs_dir(context, entry["run_id"], entry["final_step"])
    target.mkdir(parents=True, exist_ok=True)
    full_outcar = OUTCAR.read_text(encoding="utf-8")
    (target / "OUTCAR").write_text(full_outcar[:500], encoding="utf-8")  # 半截
    (target / ".assayer_status").write_text(STATUS.read_text(encoding="utf-8"), encoding="utf-8")
    (target / "CONTCAR").write_text(
        (STRUCTURES / "Si2.POSCAR").read_text(encoding="utf-8"), encoding="utf-8"
    )
    # 库里没有该作业的结果/带 convergence 证据的失败记录 ⇒ `_has_conclusion` 必为 False
    assert context.store.list_results(entry["run_id"]) == []
    assert all(
        "convergence" not in (failure.get("evidence") or "")
        for failure in context.store.list_failures(entry["run_id"])
    )

    # 让判定阶段看到"作业已终态、但没有 verdict"，而不让 drain 去轮询（轮询会写库）
    original_jobs = workflow_commands._jobs_of
    monkeypatch.setattr(
        workflow_commands,
        "_jobs_of",
        lambda ctx, run_id: [
            job.model_copy(update={"state": JobState.SUCCEEDED})
            for job in original_jobs(ctx, run_id)
        ],
    )
    monkeypatch.setattr(workflow_commands, "drain_runs", lambda *args, **kwargs: (True, 0, None))

    spy = FetchSpy(monkeypatch)
    second = run_workflow(batch, tmp_path / "second.json")

    assert second.exit_code == 0, second.output
    assert spy.calls, "文件齐全但没有判定结论时必须重取（否则结果永远补不回来）"
    assert entry["run_id"] in spy.calls
    report = load_report(tmp_path / "second.json")
    decision = decision_by_entry(report["stages"][0], "silicon")
    assert decision["decision"] == "passed"
    assert report["counts"]["no_result"] == 0
    # 重取之后本地 OUTCAR 是**完整**的那一份（不是我们放进去的截断/占位）
    assert (target / "OUTCAR").read_text(encoding="utf-8") == full_outcar


def test_force_refetches_even_when_artifacts_are_complete(
    tmp_path: Path, context, monkeypatch
) -> None:
    """M1 复核建议 2：``--force`` 即使产物完整也强制重取一次（C-3 的显式逃生口）。"""
    patch_transport(monkeypatch, CompletingTransport(tmp_path / "remote", job_id_start=9600))
    batch = batch_file(
        tmp_path, entries=[("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"})]
    )
    first = run_workflow(batch, tmp_path / "first.json")
    assert first.exit_code == 0, first.output
    first_report = load_report(tmp_path / "first.json")
    entry = first_report["stages"][0]["entries"][0]

    spy = FetchSpy(monkeypatch)
    second = run_workflow(batch, tmp_path / "second.json", "--force")

    assert second.exit_code == 0, second.output
    assert entry["run_id"] in spy.calls, "--force 必须强制重取一次"
    report = load_report(tmp_path / "second.json")
    assert decision_by_entry(report["stages"][0], "silicon")["decision"] == "passed"
    assert report["counts"]["no_result"] == 0
