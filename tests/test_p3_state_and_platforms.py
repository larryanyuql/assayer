"""P3 收口（审查报告 §五 P2 遗留项）：写入口、死公共 API、基类 ``full`` 语义。

这批只钉三件事，都是"代码根因还在、P2 只在文档里如实描述"的项：

1. 结果库的**收敛守卫**不能靠文档纪律——底层写入原语必须是私有的，公开入口只剩
   ``JobStore.write_parsed_result``（它过判据 4 的守卫）；
2. 零调用的死公共 API 删除后必须**真的没有**（防止以后有人照旧文档又接回去）：
   ``ResultCache.put_inputs`` / ``CacheEntry.inputs`` / ``PlanStep.compute_content_hash``
   / ``engines.ValidationLevel`` / ``engines.EngineVersionInfo``；
3. 基类 ``PlatformAdapter.fetch_text_files`` 必须尊重 ``full``：``full=False`` 时
   OUTCAR 只回"头部 + 关键行摘要"，口径与远端 ``head``/``grep`` 实现一致
   （以前基类忽略 ``full``、无条件下整份）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

import assayer.engines as engines
from assayer.models.plan import PlanStep
from assayer.models.result import ParsedResult
from assayer.platforms.base import (
    OUTCAR_SUMMARY_HEAD,
    PlatformAdapter,
    TransferReport,
    summarize_outcar_text,
)
from assayer.state.cache import CacheEntry, ResultCache
from assayer.state.store import JobStore, ResultNotCacheableError


def _outcar() -> str:
    """70 行头部 + 关键行 + 一段不该进摘要的尾部。"""
    lines = [f"header {index}" for index in range(70)]
    lines.append("free  energy   TOTEN  =     -10.84951811 eV")
    lines.append("TOTAL-FORCE (eV/Angst) 不该进摘要的尾部")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1. 结果库：公开写入口只能有一个（且带收敛守卫）
# ---------------------------------------------------------------------------


def test_store_has_no_public_unchecked_writer():
    """底层写入原语必须是私有的：公共 API 上不存在绕过判据 4 的入口。"""
    assert not hasattr(JobStore, "write_result")
    assert hasattr(JobStore, "_write_result")


def test_write_parsed_result_still_guards_and_records_failure(tmp_path):
    with JobStore(tmp_path / "state.db") as store:
        result = ParsedResult(step_id="s", converged=False, failure_reason="没收敛")
        with pytest.raises(ResultNotCacheableError):
            store.write_parsed_result("run-1", result)
        assert store.list_results("run-1") == []
        assert store.list_failures("run-1")[0]["reason"] == "没收敛"


# ---------------------------------------------------------------------------
# 2. 死公共 API 已删除
# ---------------------------------------------------------------------------


def test_dead_public_apis_are_gone():
    """这些符号在 P2 已如实标注"零调用/未接线"；0.2.0 开发期直接删掉。"""
    assert not hasattr(ResultCache, "put_inputs")
    assert not hasattr(CacheEntry, "inputs")
    assert not hasattr(PlanStep, "compute_content_hash")
    assert not hasattr(engines, "ValidationLevel")
    assert not hasattr(engines, "EngineVersionInfo")


# ---------------------------------------------------------------------------
# 3. fetch_text_files 的 full 语义
# ---------------------------------------------------------------------------


def test_summarize_outcar_keeps_head_and_key_lines():
    summary = summarize_outcar_text(_outcar())
    lines = summary.splitlines()
    assert lines[:OUTCAR_SUMMARY_HEAD] == [
        f"header {index}" for index in range(OUTCAR_SUMMARY_HEAD)
    ]
    assert "free  energy   TOTEN  =     -10.84951811 eV" in summary
    assert "TOTAL-FORCE" not in summary


class _StubAdapter:
    """只实现 ``collect_outputs`` 的鸭子类型 self（用未绑定方法调基类实现）。"""

    def __init__(self, files: dict[str, str]) -> None:
        self.files = files

    def collect_outputs(self, remote_dir: str, files: list[str], local_dir: str) -> TransferReport:
        target = Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        sizes: dict[str, int] = {}
        for name in files:
            payload = self.files[name]
            (target / Path(name).name).write_text(payload, encoding="utf-8")
            sizes[name] = len(payload.encode("utf-8"))
        return TransferReport(files=sizes, verified=True)


def test_base_fetch_text_files_honors_full(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    outcar = _outcar()
    stub = _StubAdapter({"OUTCAR": outcar, "INCAR": "ENCUT = 400\n"})

    summary = PlatformAdapter.fetch_text_files(stub, "remote", ["OUTCAR", "INCAR"])
    assert "TOTAL-FORCE" not in summary["OUTCAR"]
    assert "free  energy   TOTEN" in summary["OUTCAR"]
    # 非 OUTCAR 文件不摘要，原样返回
    assert summary["INCAR"] == "ENCUT = 400\n"

    full = PlatformAdapter.fetch_text_files(stub, "remote", ["OUTCAR"], full=True)
    assert full["OUTCAR"] == outcar
