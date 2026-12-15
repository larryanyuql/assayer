"""``assayer results`` / ``assayer export``（P4-03 SQLite 汇总 + 看板）的验收。

任务清单 P4-03 的判据是"结果可汇总导出；含 provenance"，这里把它切成三块：

1. **汇总**——跨运行/整批的看板由 SQLite（``runs`` / ``job_state`` / ``results`` /
   ``failures``）算出来，不连远端；作用域是单运行 / ``--batch`` 清单 / ``--all``。
2. **导出**——``export --format json``（完整文档，含 provenance、失败、批次里没跑的条目）
   与 ``--format csv``（一行一条结果，能直接进表格软件）。
3. **provenance 真的是"含"**——不是占位字段：写库时从 ``runs``/``job_state``/计划里补
   配方版本、参数、平台、远端作业号、材料指纹；本次改动之前落库的旧记录在导出时补齐。
   本书写的断言就是"旧库导出的 provenance 里 recipe_id 不再是空串"。

测试全部走临时 ``ASSAYER_*``（``conftest._isolated_state``），不碰真实状态、不连远端。
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from assayer.cli.commands.summary import collect, render, run_export, run_results
from assayer.cli.main import app
from assayer.models.records import JobRecord, ResultRecord, RunRecord
from assayer.models.result import ConvergenceReport, ParsedResult, Provenance
from assayer.models.state import JobState
from assayer.state.store import PROVENANCE_REQUIRED, merge_provenance, missing_provenance

runner = CliRunner()


# ---------------------------------------------------------------------------
# 辅助：往临时库里种一条"已收敛的运行"
# ---------------------------------------------------------------------------


def _seed(
    context,
    *,
    run_id: str = "run-1",
    material: str = "Si",
    step: str | None = None,
    platform: str = "test-host",
    remote_job_id: str | None = "1000",
    energy: float = -10.84951811,
    walltime: float = 11.032,
    cores: int = 8,
    recipe: str = "structure_optimization",
    version: str = "1.0.0",
    state: JobState = JobState.SUCCEEDED,
    provenance: dict | None = None,
    updated_at: str | None = None,
) -> str:
    """种一个运行 + 一个作业 + 一条结果（结果 provenance 默认为空 = 旧记录）。"""
    step = step or f"{material}/structure_optimization:relax_cell"
    plan = {
        "request_id": run_id,
        "material_fingerprint": f"mf-{material}",
        "platform": platform,
        "steps": [
            {
                "id": step,
                "recipe_id": recipe,
                "recipe_version": version,
                "resolved_parameters": {
                    "ENCUT": 400.0,
                    "cores_total": cores,
                    "potcar_variants": {material: material},
                    "pseudopotential_hash": f"potcar-{material}",
                },
                "resource_request": {"nodes": 1, "cores_per_node": cores},
            }
        ],
        "metadata": {
            "engine": "vasp",
            "engine_version": "unknown",
            "namespace": material,
            "recipes": [{"id": recipe, "version": version, "layer": "builtin"}],
            "node_by_id": {step: {"recipe": recipe}},
        },
    }
    context.store.save_run(
        RunRecord(
            run_id=run_id,
            platform=platform,
            material_fingerprint=f"mf-{material}",
            plan_fingerprint=f"pf-{run_id}",
            plan=plan,
            **({"updated_at": updated_at} if updated_at else {}),
        )
    )
    context.store.upsert_job(
        JobRecord(
            run_id=run_id,
            step_id=step,
            state=state,
            remote_job_id=remote_job_id,
            platform=platform,
            cache_key=f"cache-{run_id}",
        )
    )
    # 故意走私有底层原语：这里要造**老格式**记录（provenance 为空、没有收敛报告），
    # 用来验证"旧库导出的 provenance 仍能补齐"。公开入口 ``write_parsed_result``
    # 会当场补 provenance、也会要求收敛，反而造不出这种记录。
    context.store._write_result(
        ResultRecord(
            run_id=run_id,
            step_id=step,
            cache_key=f"cache-{run_id}",
            energy_ev=energy,
            walltime_seconds=walltime,
            provenance=dict(provenance or {}),
        )
    )
    return step


def _manifest(tmp_path: Path, entries: list[dict], *, batch_id: str = "batch_test") -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "schema": "assayer.batch.manifest/1",
                "batch_id": batch_id,
                "command": "batch run",
                "platform": "test-host",
                "policy": {"max_parallel_jobs": 2, "on_error": "continue"},
                "entries": entries,
                "skipped": [],
                "failures": [],
                "counts": {"entries": len(entries)},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def _text(summary, *, failed_only: bool = False) -> str:
    """用宽控制台渲染看板（80 列会把 run_id 折行，断言就没法直写在表格里）。"""
    console = Console(width=200, record=True, force_terminal=False)
    render(console, summary, failed_only=failed_only)
    return console.export_text()


def _export(context, **kwargs) -> str:
    """调用 ``run_export`` 并取回它写到 stdout 的正文。"""
    buffer = io.StringIO()
    console = Console(file=buffer, width=200, force_terminal=False)
    code = run_export(context, console=console, **kwargs)
    assert code == 0
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# provenance：写库时补全
# ---------------------------------------------------------------------------


def test_write_parsed_result_fills_provenance_from_store(context):
    """解析器不知道的那半（配方/平台/作业号/材料指纹）在写库时从持久层补上。"""
    step = _seed(context, run_id="run-provenance")
    result = ParsedResult(
        step_id=step,
        cache_key="cache-new",
        converged=True,
        energy_ev=-1.0,
        convergence=ConvergenceReport(converged=True),
        provenance=Provenance(
            recipe_id="",
            recipe_version="",
            engine="vasp",
            engine_version="6.5.0",
            pseudopotential_hash="sha256:potcar",
        ),
    )
    record = context.store.write_parsed_result("run-provenance", result)
    provenance = record.provenance
    assert provenance["recipe_id"] == "structure_optimization"
    assert provenance["recipe_version"] == "1.0.0"
    assert provenance["platform"] == "test-host"
    assert provenance["remote_job_id"] == "1000"
    assert provenance["material_fingerprint"] == "mf-Si"
    assert provenance["parameters"]["ENCUT"] == 400.0
    assert provenance["pseudopotentials"] == {"Si": "Si"}
    assert provenance["assayer_version"]
    # 引擎自己读到的版本不被计划里的 "unknown" 覆盖
    assert provenance["engine_version"] == "6.5.0"
    assert missing_provenance(provenance) == []


def test_merge_provenance_only_fills_blank_fields():
    """只补空位：引擎/解析器已有的值一律保留（不覆盖更权威的事实）。"""
    merged = merge_provenance(
        {"recipe_id": "band_structure", "engine_version": "6.5.0", "platform": ""},
        {
            "recipe_id": "structure_optimization",
            "engine_version": "unknown",
            "platform": "test-host",
            "parameters": {"ENCUT": 400.0},
        },
    )
    assert merged["recipe_id"] == "band_structure"
    assert merged["engine_version"] == "6.5.0"
    assert merged["platform"] == "test-host"
    assert merged["parameters"] == {"ENCUT": 400.0}


def test_legacy_result_is_enriched_when_exported(context):
    """改动之前落库的记录 provenance 是空的——导出时补齐，老库的看板同样可用。"""
    _seed(context, run_id="run-legacy", provenance={})
    summary = collect(context, all_runs=True)
    row = summary.rows[0]
    assert row.provenance["recipe_id"] == "structure_optimization"
    assert row.provenance["platform"] == "test-host"
    assert row.provenance["remote_job_id"] == "1000"
    assert row.provenance["pseudopotential_hash"] == "potcar-Si"
    assert row.provenance_missing == []
    assert summary.counts()["provenance_complete"] == 1


# ---------------------------------------------------------------------------
# 看板
# ---------------------------------------------------------------------------


def test_board_lists_runs_results_and_totals(context):
    _seed(context, run_id="run-si", material="Si")
    _seed(context, run_id="run-al", material="Al", energy=-3.74596808)
    text = _text(collect(context, all_runs=True))
    assert "run-si" in text and "run-al" in text
    assert "Si" in text and "Al" in text
    assert "-10.849518" in text
    assert "structure_optimization v1.0.0" in text
    assert "已完成" in text
    assert "溯源完整 2/2" in text
    assert "合计 2 个运行 / 2 条结果" in text


def test_board_defaults_to_latest_run(context):
    """不带作用域 = 最近一次运行（与 ``status`` / ``fetch`` 的口径一致）。"""
    _seed(context, run_id="run-old", material="Si")
    _seed(context, run_id="run-new", material="Al")
    newest = context.store.list_runs(limit=1)[0].run_id
    summary = collect(context)
    assert summary.scope["kind"] == "run"
    assert [run.run_id for run in summary.runs] == [newest]


def test_board_single_run_scope(context):
    _seed(context, run_id="run-a", material="Si")
    summary = collect(context, run_id="run-a")
    assert len(summary.rows) == 1
    assert summary.rows[0].run_id == "run-a"


def test_board_marks_running_and_failed_runs(context):
    """看板区分"还在跑"与"落到失败终态"，但不冒充收敛判定。"""
    _seed(context, run_id="run-running", state=JobState.RUNNING)
    _seed(context, run_id="run-failed", material="Al", state=JobState.FAILED)
    text = _text(collect(context, all_runs=True))
    assert "进行中" in text
    assert "有失败" in text


def test_core_hours_use_cores_from_plan(context):
    _seed(context, run_id="run-core", walltime=3600.0, cores=8)
    summary = collect(context, run_id="run-core")
    assert summary.rows[0].core_hours == pytest.approx(8.0)
    assert summary.counts()["core_hours"] == pytest.approx(8.0)


def test_board_reports_failures(context):
    step = _seed(context, run_id="run-fail")
    context.store.record_failure("run-fail", step, "OUTCAR 未出现 reached required accuracy")
    text = _text(collect(context, run_id="run-fail"), failed_only=True)
    assert "OUTCAR 未出现" in text
    assert "失败记录 1 条" in text


def test_board_failed_view_is_quiet_without_failures(context):
    _seed(context)
    text = _text(collect(context), failed_only=True)
    assert "没有失败记录" in text


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------


def test_export_json_has_schema_counts_and_provenance(context):
    _seed(context, run_id="run-si", material="Si")
    document = json.loads(_export(context, show_all=True, fmt="json"))
    assert document["schema"] == "assayer.summary/1"
    assert document["scope"]["kind"] == "all"
    assert document["run_id"] is None
    assert document["counts"]["runs"] == 1
    assert document["counts"]["results"] == 1
    assert document["counts"]["provenance_incomplete"] == 0
    row = document["results"][0]
    assert row["material"] == "Si"
    assert row["provenance"]["recipe_id"] == "structure_optimization"
    assert row["provenance"]["remote_job_id"] == "1000"
    assert row["provenance_missing"] == []
    assert set(PROVENANCE_REQUIRED) <= set(row["provenance"])
    assert document["jobs"][0]["state"] == "SUCCEEDED"


def test_export_single_run_keeps_run_id_field(context):
    _seed(context, run_id="run-one", material="Si")
    document = json.loads(_export(context, run_id="run-one", fmt="json"))
    assert document["scope"]["kind"] == "run"
    assert document["run_id"] == "run-one"


def test_export_csv_has_one_row_per_result(context):
    _seed(context, run_id="run-si", material="Si")
    _seed(context, run_id="run-al", material="Al", energy=-3.74596808)
    text = _export(context, show_all=True, fmt="csv")
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 2
    by_material = {row["material"]: row for row in rows}
    assert by_material["Si"]["energy_ev"] == "-10.84951811"
    assert by_material["Al"]["energy_ev"] == "-3.74596808"
    assert by_material["Si"]["recipe_id"] == "structure_optimization"
    assert by_material["Si"]["provenance_missing"] == ""
    assert json.loads(by_material["Si"]["provenance"])["platform"] == "test-host"


def test_export_batch_scope_uses_manifest(context, tmp_path):
    _seed(context, run_id="run-si", material="Si")
    _seed(context, run_id="run-al", material="Al")
    manifest = _manifest(
        tmp_path,
        [
            {"entry_id": "silicon", "formula": "Si", "run_id": "run-si", "status": "completed"},
            {"entry_id": "aluminium", "formula": "Al", "run_id": "run-al", "status": "completed"},
        ],
    )
    document = json.loads(_export(context, batch_path=manifest, fmt="json"))
    assert document["scope"]["kind"] == "batch"
    assert document["scope"]["batch"]["batch_id"] == "batch_test"
    assert document["batch"]["command"] == "batch run"
    assert document["counts"]["runs"] == 2
    assert document["pending"] == []
    assert {row["material"] for row in document["results"]} == {"Si", "Al"}


def test_export_batch_reports_materials_without_runs(context, tmp_path):
    """清单里有 run_id、库里没有 = 规划过但没跑；不能算成"结果丢了"。"""
    _seed(context, run_id="run-si", material="Si")
    manifest = _manifest(
        tmp_path,
        [
            {"entry_id": "silicon", "formula": "Si", "run_id": "run-si", "status": "completed"},
            {"entry_id": "diamond", "formula": "C", "run_id": "run-missing", "status": "deferred"},
        ],
    )
    document = json.loads(_export(context, batch_path=manifest, fmt="json"))
    assert document["counts"]["runs"] == 1
    assert len(document["pending"]) == 1
    assert document["pending"][0]["formula"] == "C"
    assert document["pending"][0]["status"] == "deferred"


def test_export_to_file_writes_utf8_csv(context, tmp_path):
    _seed(context, run_id="run-si", material="Si")
    target = tmp_path / "summary.csv"
    code = run_export(
        context,
        console=Console(file=io.StringIO(), width=200),
        show_all=True,
        fmt="csv",
        output=target,
    )
    assert code == 0
    rows = list(csv.DictReader(io.StringIO(target.read_text(encoding="utf-8-sig"))))
    assert [row["material"] for row in rows] == ["Si"]


# ---------------------------------------------------------------------------
# 命令入口：作用域、退出码、参数校验
# ---------------------------------------------------------------------------


def test_cli_results_all(context):
    _seed(context, run_id="run-si", material="Si")
    result = runner.invoke(app, ["results", "--all"])
    assert result.exit_code == 0, result.output
    assert "run-si" in result.output or "Si" in result.output


def test_cli_results_unknown_run_exits_one(context):
    result = runner.invoke(app, ["results", "no-such-run"])
    assert result.exit_code == 1
    assert "no-such-run" in result.output


def test_cli_results_empty_store_exits_one(context):
    """库是空的：默认作用域取不到"最近一次运行"，按失败报出并给提示。"""
    result = runner.invoke(app, ["results"])
    assert result.exit_code == 1
    assert "运行记录" in result.output


def test_cli_results_batch_missing_file_is_usage_error(context):
    result = runner.invoke(app, ["results", "--batch", "no-such-manifest.json"])
    assert result.exit_code == 2
    assert "批次清单不存在" in result.output


def test_cli_results_batch_rejects_non_manifest_json(context, tmp_path):
    path = tmp_path / "not-a-manifest.json"
    path.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    result = runner.invoke(app, ["results", "--batch", str(path)])
    assert result.exit_code == 2
    assert "不是批次清单" in result.output


def test_cli_export_unknown_format_is_usage_error(context):
    result = runner.invoke(app, ["export", "--format", "xml"])
    assert result.exit_code == 2
    assert "不支持的导出格式" in result.output


def test_cli_export_scope_flags_are_exclusive(context):
    result = runner.invoke(app, ["export", "--all", "--batch", "x.json"])
    assert result.exit_code == 2
    assert "只能选一个作用域" in result.output


def test_cli_export_json_stdout_is_parseable(context):
    """stdout 不走 rich 的自动折行：管道里拿到的必须是合法 JSON。"""
    _seed(context, run_id="run-cli", material="Si")
    result = runner.invoke(app, ["export", "--all", "--format", "json"])
    assert result.exit_code == 0, result.output
    document = json.loads(result.output)
    assert document["counts"]["results"] == 1


def test_cli_export_csv_stdout_is_single_header_line(context):
    _seed(context, run_id="run-cli", material="Si")
    result = runner.invoke(app, ["export", "--all", "--format", "csv"])
    assert result.exit_code == 0, result.output
    lines = [line for line in result.output.splitlines() if line.strip()]
    assert lines[0].startswith("run_id,material,step_id")
    assert len(lines) == 2  # 表头 + 1 条结果，没有折行


# ---------------------------------------------------------------------------
# 存储层：不再截断到 50 个运行
# ---------------------------------------------------------------------------


def test_store_lists_more_than_fifty_runs_when_asked(context):
    for index in range(55):
        _seed(context, run_id=f"run-{index:02d}", material="Si")
    assert len(context.store.list_runs()) == 50  # 默认仍是最多 50（既有行为）
    assert len(context.store.list_runs(limit=None)) == 55


def test_run_results_accepts_scoped_console(context):
    """``run_results`` 作用域冲突在入口就拒绝（而不是算出个四不像）。"""
    with pytest.raises(Exception) as excinfo:
        run_results(
            context,
            console=Console(file=io.StringIO(), width=200),
            run_id="run-1",
            show_all=True,
        )
    assert "只能选一个作用域" in str(excinfo.value)
