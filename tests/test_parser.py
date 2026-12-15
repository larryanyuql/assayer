"""OUTCAR 解析与三源交叉判定（任务 P0-08 / P0-10 的验收标准）。

P0-08 的验收是"三种来源的组合能区分**成功 / 未收敛 / 失败**"，
所以这里的用例按这三个场景组织，每个场景都给出三源的组合。
"""

from __future__ import annotations

import pytest

from assayer.engines.vasp.parser import (
    convergence_report_from_outputs,
    parse_assayer_status,
    parse_outcar,
    parse_vasp_outputs,
)

# ---------------------------------------------------------------------------
# 单文件解析
# ---------------------------------------------------------------------------


def test_parse_outcar_converged_fixture(outcar_converged):
    """手工合成的旧式样本：只有 ``FORCES: max atom, RMS`` 汇总行。"""
    facts = parse_outcar(outcar_converged)
    assert facts["vasp_version"] == "6.5.0"
    assert facts["accuracy_marker"] is True
    assert facts["energy_ev"] == pytest.approx(-10.84624567)
    assert facts["max_force_ev_per_ang"] == pytest.approx(0.0089012)
    assert facts["rms_force_ev_per_ang"] == pytest.approx(0.0023456)
    assert facts["elapsed_seconds"] == pytest.approx(45.632)
    assert facts["num_ionic_steps"] == 4  # 4 个 FORCES 汇总行
    assert facts["failure_markers"] == []


def test_parse_outcar_real_vasp650_total_force_block():
    """真实 vasp_std 6.5.0 的 OUTCAR（结构见 tests/fixtures/README.md）。

    这一条来自 test-host 上的实测（2026-10-01）：**band 并行分支下 OUTCAR 里没有
    ``FORCES: max atom, RMS`` 汇总行**，只有 ``TOTAL-FORCE (eV/Angst)`` 逐离子对力块。
    先前的实现只认汇总行，于是把"最大受力"解析成 None——力块必须自己算 max/RMS。
    """
    from pathlib import Path

    text = (
        Path(__file__).parent / "fixtures" / "outcar" / "Si2_vasp650_real.TOTAL-FORCE.OUTCAR"
    ).read_text(encoding="utf-8")
    facts = parse_outcar(text)
    assert facts["vasp_version"] == "6.5.0"
    assert facts["accuracy_marker"] is True
    assert facts["energy_ev"] == pytest.approx(-10.84056064)
    assert facts["max_force_ev_per_ang"] == pytest.approx(0.0, abs=1e-9)
    assert facts["rms_force_ev_per_ang"] == pytest.approx(0.0, abs=1e-9)
    assert facts["num_ionic_steps"] == 1
    assert facts["elapsed_seconds"] == pytest.approx(5.433)


def test_parse_outcar_total_force_math():
    """力块里的 max/RMS 是按三分量自己算的（拿非零力验证公式）。"""
    text = (
        " vasp.6.5.0 synthetic\n"
        " POSITION                                       TOTAL-FORCE (eV/Angst)\n"
        " -------------------------------------------------------------------\n"
        "      0.00000      0.00000      0.00000         0.300000      0.400000      0.000000\n"
        "      1.35750      1.35750      1.35750         0.000000      0.000000      0.000000\n"
        " -------------------------------------------------------------------\n"
        " reached required accuracy - stopping structural energy minimisation\n"
    )
    facts = parse_outcar(text)
    # 第一个原子 |F| = sqrt(0.3^2+0.4^2) = 0.5；第二个 0
    assert facts["max_force_ev_per_ang"] == pytest.approx(0.5)
    assert facts["rms_force_ev_per_ang"] == pytest.approx((0.5**2 / 2) ** 0.5)
    assert facts["num_ionic_steps"] == 1


def test_parse_outcar_not_converged_fixture(outcar_not_converged):
    facts = parse_outcar(outcar_not_converged)
    assert facts["accuracy_marker"] is False
    assert facts["max_force_ev_per_ang"] == pytest.approx(0.3987654)
    assert facts["energy_ev"] == pytest.approx(-10.711)


def test_parse_outcar_empty_is_not_converged():
    facts = parse_outcar("")
    assert facts["has_content"] is False
    assert facts["accuracy_marker"] is False


def test_parse_assayer_status(assayer_status_ok):
    status = parse_assayer_status(assayer_status_ok)
    assert status["exit_code"] == 0
    assert status["elapsed_seconds"] == "46"
    assert status["converged"] == "1"
    assert status["host"] == "test-host"


@pytest.mark.parametrize(
    ("marker", "expected"),
    [
        ("Error EDDDAV: Call to ZHEGV failed", True),
        ("ZBRENT: fatal error in bracketing", True),
        ("VERY BAD NEWS! internal error in subroutine", True),
    ],
)
def test_parse_outcar_detects_fatal_markers(marker, expected, outcar_converged):
    facts = parse_outcar(outcar_converged + "\n" + marker + "\n")
    assert bool(facts["failure_markers"]) is expected


# ---------------------------------------------------------------------------
# 三源交叉判定：成功 / 未收敛 / 失败
# ---------------------------------------------------------------------------


def test_three_sources_agreeing_means_converged(outcar_converged, assayer_status_ok):
    report = convergence_report_from_outputs(
        {
            "OUTCAR": outcar_converged,
            ".assayer_status": assayer_status_ok,
            "scheduler_state": "COMPLETED",
        }
    )
    assert report.converged is True
    assert report.is_cross_checked is True
    assert report.incomplete_sources == ()
    assert "三源一致" in report.reason


def test_job_successful_but_not_converged(outcar_not_converged, assayer_status_ok):
    """**最关键的一类静默失败**：调度器 COMPLETED、退出码 0，但计算没收敛。"""
    report = convergence_report_from_outputs(
        {
            "OUTCAR": outcar_not_converged,
            ".assayer_status": assayer_status_ok,
            "scheduler_state": "COMPLETED",
        }
    )
    assert report.converged is False
    assert report.is_cross_checked is True
    assert "未收敛" in report.reason or "没有收敛标记" in report.reason


def test_scheduler_failure_alone_blocks_convergence(outcar_converged, assayer_status_ok):
    report = convergence_report_from_outputs(
        {
            "OUTCAR": outcar_converged,
            ".assayer_status": assayer_status_ok,
            "scheduler_state": "TIMEOUT",
        }
    )
    assert report.converged is False
    assert "墙钟耗尽" in report.reason


def test_nonzero_exit_code_blocks_convergence(outcar_converged):
    status = "EXIT_CODE=1\nFINISHED_AT=2026-10-01T09:15:48Z\n"
    report = convergence_report_from_outputs(
        {"OUTCAR": outcar_converged, ".assayer_status": status, "scheduler_state": "COMPLETED"}
    )
    assert report.converged is False
    assert "退出码" in report.reason


def test_missing_outcar_is_recorded_as_incomplete(outcar_converged):
    report = convergence_report_from_outputs(
        {"scheduler_state": "COMPLETED", ".assayer_status": "EXIT_CODE=0\n"}
    )
    assert report.converged is False
    assert "outcar" in report.incomplete_sources
    assert report.is_cross_checked is False


def test_missing_scheduler_source_is_recorded_and_degrades_confidence(
    outcar_converged, assayer_status_ok
):
    report = convergence_report_from_outputs(
        {"OUTCAR": outcar_converged, ".assayer_status": assayer_status_ok}
    )
    assert report.converged is False  # 缺一源就不算三源一致
    assert "scheduler" in report.incomplete_sources
    assert "来源缺失" in report.reason or "缺少调度器状态" in report.reason


def test_fatal_marker_in_outcar_dominates(outcar_converged, assayer_status_ok):
    broken = outcar_converged + "\nLAPACK: Routine ZPOTRF failed\n"
    report = convergence_report_from_outputs(
        {"OUTCAR": broken, ".assayer_status": assayer_status_ok, "scheduler_state": "COMPLETED"}
    )
    assert report.converged is False
    assert "致命错误" in report.reason


# ---------------------------------------------------------------------------
# ParsedResult：全局判据 4 的输入侧
# ---------------------------------------------------------------------------


def test_parsed_result_converged_carries_values(outcar_converged, assayer_status_ok):
    result = parse_vasp_outputs(
        {
            "OUTCAR": outcar_converged,
            ".assayer_status": assayer_status_ok,
            "scheduler_state": "COMPLETED",
        },
        step_id="Si2/x",
        cache_key="deadbeef",
    )
    assert result.converged is True
    assert result.energy_ev == pytest.approx(-10.84624567)
    assert result.max_force_ev_per_ang == pytest.approx(0.0089012)
    assert result.walltime_seconds == pytest.approx(45.632)
    assert result.is_cacheable is True
    assert result.provenance is not None
    assert result.provenance.engine_version == "6.5.0"


def test_parsed_result_not_converged_hides_values_and_records_reason(
    outcar_not_converged, assayer_status_ok
):
    """未收敛时**不给出能量**（避免下游误用），只留失败原因与证据。"""
    result = parse_vasp_outputs(
        {
            "OUTCAR": outcar_not_converged,
            ".assayer_status": assayer_status_ok,
            "scheduler_state": "COMPLETED",
        },
        step_id="Si2/x",
    )
    assert result.converged is False
    assert result.energy_ev is None
    assert result.failure_reason
    assert result.is_cacheable is False
    assert result.provenance is None


def test_force_tolerance_property_is_recorded(outcar_converged, assayer_status_ok):
    result = parse_vasp_outputs(
        {
            "OUTCAR": outcar_converged,
            ".assayer_status": assayer_status_ok,
            "scheduler_state": "COMPLETED",
        },
        step_id="Si2/x",
        force_tolerance=0.02,
    )
    assert result.properties["force_within_tolerance"] is True


# ---------------------------------------------------------------------------
# 有限差分（IBRION=6）作业的收敛证据：P3-03
# ---------------------------------------------------------------------------


def _elastic_outcar() -> str:
    """真实 OUTCAR 里摘出的弹性段（三块 + 正常收尾，行宽/单位/标签都是真的）。"""
    from pathlib import Path

    return (
        Path(__file__).parent / "fixtures" / "elastic" / "Al_real_elastic_blocks.OUTCAR"
    ).read_text(encoding="utf-8")


def test_elastic_run_without_accuracy_marker_is_converged(assayer_status_ok):
    """IBRION=6 不写 'reached required accuracy'：靠"张量块完整 + 正常收尾"判完成。

    这是 P3-03 的真实缺陷：不加这条证据链，每个算完的弹性作业都会被判未收敛，
    `fetch` 之后结果库里根本没有弹性步（实测 run Al-b4032527）。
    """
    text = _elastic_outcar()
    assert "reached required accuracy" not in text  # 真的没有
    report = convergence_report_from_outputs(
        {"OUTCAR": text, ".assayer_status": assayer_status_ok, "scheduler_state": "COMPLETED"}
    )
    assert report.converged is True
    assert any("有限差分" in item.detail for item in report.evidence)


def test_truncated_elastic_block_is_negative_evidence(assayer_status_ok):
    """块不完整 ⇒ 负面证据（半截张量比没有张量更危险）。"""
    text = _elastic_outcar()
    lines = text.splitlines()
    # 保留块头与 Direction 行，砍掉最后两行数据（模拟作业在最后一个形变点被打断）
    cut = next(i for i, line in enumerate(lines) if line.strip().startswith("TOTAL ELASTIC"))
    text = "\n".join(lines[: cut + 8] + lines[cut + 10 :])
    report = convergence_report_from_outputs(
        {"OUTCAR": text, ".assayer_status": assayer_status_ok, "scheduler_state": "COMPLETED"}
    )
    assert report.converged is False


def test_elastic_block_without_normal_termination_is_not_converged(assayer_status_ok):
    """没有 'General timing'：作业被中断，不能因为"看到块头"就判完成。"""
    text = "\n".join(
        line for line in _elastic_outcar().splitlines() if "General timing" not in line
    )
    report = convergence_report_from_outputs(
        {"OUTCAR": text, ".assayer_status": assayer_status_ok, "scheduler_state": "COMPLETED"}
    )
    assert report.converged is False


def test_elastic_block_missing_total_is_negative_evidence(assayer_status_ok):
    """只有 SYMMETRIZED/IONIC 而没有 TOTAL：形变没走完，不能判完成。"""
    text = _elastic_outcar()
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith("TOTAL ELASTIC"))
    text = "\n".join(lines[:start] + lines[start + 9 :])
    assert "TOTAL ELASTIC" not in text
    report = convergence_report_from_outputs(
        {"OUTCAR": text, ".assayer_status": assayer_status_ok, "scheduler_state": "COMPLETED"}
    )
    assert report.converged is False
