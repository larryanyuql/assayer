"""S-1/ST-1 回归：缓存产物 fail-closed、清单合并写、写盘原子化。

内部审查报告（S-1、ST-1、T6）的复现脚本修前三条输出为
``bytes / bytes / None``，修后必须全是 ``None``。

断言纪律：期望值只用**独立来源**（测试自己算的 sha256、手写的磁盘现场、公开契约），
不 import 被测实现的常量/辅助函数来推导期望。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import pytest
from rich.console import Console

from assayer.models.plan import ExecutionPlan, PlanStep
from assayer.state.cache import ResultCache

KEY = "0123456789abcdef" * 4  # 64 位十六进制，形如 sha256
CHGCAR = "CHGCAR"
CONTCAR = "CONTCAR"


def _outputs_dir(cache: ResultCache) -> Path:
    return cache.path_for(KEY) / "outputs"


def _write_manifest(cache: ResultCache, products: dict[str, dict[str, object]]) -> None:
    """手写 ``manifest.json``：模拟旧版本/半截状态的真实磁盘现场（不经 put_outputs）。"""
    outputs = _outputs_dir(cache)
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "manifest.json").write_text(
        json.dumps({"schema": "assayer.cache_entry/1", "products": products}),
        encoding="utf-8",
    )


def _read_manifest(cache: ResultCache) -> dict[str, dict[str, object]]:
    text = (_outputs_dir(cache) / "manifest.json").read_text(encoding="utf-8")
    return json.loads(text)["products"]


# ---------------------------------------------------------------------------
# T6-a：没有哈希证据一律拒绝回放（S-1 的 fail-open 本体）
# ---------------------------------------------------------------------------


def test_product_without_manifest_record_is_refused(tmp_path):
    """文件在、清单没有该产物的记录 ⇒ 返回 None（半截 CHGCAR 的真实现场）。"""
    cache = ResultCache(tmp_path / "cas")
    outputs = _outputs_dir(cache)
    outputs.mkdir(parents=True)
    (outputs / CHGCAR).write_bytes(b"HALF-WRITTEN CHGCAR BYTES")

    with pytest.warns(RuntimeWarning, match="sha256"):
        assert cache.entry(KEY).product_bytes(CHGCAR) is None


def test_product_recorded_as_skipped_is_refused(tmp_path):
    """记录为 ``skipped``（超上限没入库）⇒ 返回 None，并点名 skipped 原因。"""
    cache = ResultCache(tmp_path / "cas")
    outputs = _outputs_dir(cache)
    outputs.mkdir(parents=True)
    (outputs / CHGCAR).write_bytes(b"stale leftover from an interrupted write")
    _write_manifest(cache, {CHGCAR: {"skipped": "too_large", "size": 42}})

    with pytest.warns(RuntimeWarning, match="skipped"):
        assert cache.entry(KEY).product_bytes(CHGCAR) is None


def test_skipped_product_is_refused_even_without_file(tmp_path):
    """真实 skipped 路径：put_outputs 因超上限**不写文件**，也要说明"没入库"。

    复核确认：旧实现的 warning 只在"文件在盘上且无 sha"分支里发，真实 skipped
    （盘上无文件）会走"文件不存在"早退、静默返回 None，与 docstring 承诺不符。
    """
    cache = ResultCache(tmp_path / "cas")
    cache.put_outputs(KEY, {CHGCAR: b"0123456789"}, max_bytes=4)

    assert _read_manifest(cache)[CHGCAR]["skipped"] == "too_large"
    assert not (_outputs_dir(cache) / CHGCAR).exists()
    with pytest.warns(RuntimeWarning, match="skipped"):
        assert cache.entry(KEY).product_bytes(CHGCAR) is None


def test_product_with_wrong_hash_is_refused(tmp_path):
    """清单有 sha 但内容被改过 ⇒ 返回 None（哈希由测试独立重算）。"""
    cache = ResultCache(tmp_path / "cas")
    cache.put_outputs(KEY, {CHGCAR: b"authoritative bytes"})
    entry = cache.entry(KEY)

    # 独立核对：清单记的必须是"原始字节"的 sha256
    assert (
        _read_manifest(cache)[CHGCAR]["sha256"]
        == hashlib.sha256(b"authoritative bytes").hexdigest()
    )
    assert entry.product_bytes(CHGCAR) == b"authoritative bytes"

    (_outputs_dir(cache) / CHGCAR).write_bytes(b"authoritative bytez")  # 改一个字节
    assert entry.product_bytes(CHGCAR) is None


def test_corrupt_manifest_is_treated_as_missing_evidence(tmp_path):
    """清单半截/损坏 ⇒ 与"没有记录"同义：拒绝回放，而不是带栈崩掉规划/提交。"""
    cache = ResultCache(tmp_path / "cas")
    outputs = _outputs_dir(cache)
    outputs.mkdir(parents=True)
    (outputs / CHGCAR).write_bytes(b"some bytes")
    (outputs / "manifest.json").write_text('{"products": {"CHGCAR": {"sha2', encoding="utf-8")

    with pytest.warns(RuntimeWarning):
        assert cache.entry(KEY).product_bytes(CHGCAR) is None


def test_truncated_result_json_counts_as_cache_miss(tmp_path):
    """半截 result.json 同样是"没有证据"：``has()`` 返回 False 触发重算而不是崩。"""
    cache = ResultCache(tmp_path / "cas")
    target = cache.path_for(KEY)
    target.mkdir(parents=True)
    (target / "result.json").write_text('{"converged": tr', encoding="utf-8")

    assert cache.has(KEY) is False


# ---------------------------------------------------------------------------
# T6-b：写盘中断后旧产物/旧清单仍完整
# ---------------------------------------------------------------------------


def test_interrupted_product_write_keeps_previous_product_and_manifest(tmp_path, monkeypatch):
    """产物写入在 ``os.replace`` 处失败 ⇒ 旧产物与旧清单一字节不动。"""
    cache = ResultCache(tmp_path / "cas")
    cache.put_outputs(KEY, {CHGCAR: b"old-chgcar"})
    before = _read_manifest(cache)
    real_replace = os.replace

    def failing_replace(src, dst):
        if Path(dst).name == CHGCAR:
            raise OSError(5, "Access denied (simulated)")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError):
        cache.put_outputs(KEY, {CHGCAR: b"new-chgcar"})
    monkeypatch.undo()

    assert (_outputs_dir(cache) / CHGCAR).read_bytes() == b"old-chgcar"
    assert _read_manifest(cache) == before
    assert cache.entry(KEY).product_bytes(CHGCAR) == b"old-chgcar"


def test_interrupted_manifest_write_keeps_old_manifest(tmp_path, monkeypatch):
    """清单写入失败 ⇒ 旧清单原样；没有记录的新产物读出来是"缺产物"而不是半截字节。"""
    cache = ResultCache(tmp_path / "cas")
    cache.put_outputs(KEY, {CHGCAR: b"old-chgcar"})
    before = _read_manifest(cache)
    real_replace = os.replace

    def failing_replace(src, dst):
        if Path(dst).name == "manifest.json":
            raise OSError(28, "No space left on device (simulated)")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError):
        cache.merge_outputs(KEY, {CONTCAR: b"new-contcar"})
    monkeypatch.undo()

    assert _read_manifest(cache) == before
    assert (_outputs_dir(cache) / CHGCAR).read_bytes() == b"old-chgcar"
    # 新产物文件已在盘上但没有清单记录 ⇒ fail-closed 判缺产物
    with pytest.warns(RuntimeWarning):
        assert cache.entry(KEY).product_bytes(CONTCAR) is None


def test_failed_second_product_in_batch_keeps_previous_products_readable(tmp_path, monkeypatch):
    """方案 a 验收：同批第二个产物**临时写**失败时，此前产物与哈希证据原样可用。

    旧实现逐个 ``write_bytes`` 覆盖：本批第一个产物已被换成新字节、随后失败且清单
    没写，会让先前可用的同名产物变成"哈希不符"不可用。两阶段后，失败发生在改名
    之前，旧产物与旧清单一字节不动。
    """
    from assayer.state import cache as cache_module

    cache = ResultCache(tmp_path / "cas")
    cache.put_outputs(KEY, {CHGCAR: b"chgcar-v1"})
    before = _read_manifest(cache)
    real_stage = cache_module._stage_bytes

    def failing_stage(path, payload):
        if Path(path).name == CONTCAR:
            raise OSError(28, "No space left on device (simulated)")
        return real_stage(path, payload)

    monkeypatch.setattr(cache_module, "_stage_bytes", failing_stage)
    with pytest.raises(OSError):
        cache.put_outputs(KEY, {CHGCAR: b"chgcar-v2", CONTCAR: b"contcar-v1"})
    monkeypatch.undo()

    assert _read_manifest(cache) == before
    assert (_outputs_dir(cache) / CHGCAR).read_bytes() == b"chgcar-v1"
    assert cache.entry(KEY).product_bytes(CHGCAR) == b"chgcar-v1"
    assert [path.name for path in _outputs_dir(cache).glob("*.tmp")] == []


def test_replace_failure_midway_is_fail_closed_not_wrong_bytes(tmp_path, monkeypatch):
    """残余窗口（已在 docstring 如实写明）：改名阶段第二个产物失败时只 fail-closed。

    已改名的产物是新字节、清单仍是旧记录 ⇒ 哈希对不上 ⇒ ``None``（重算），
    绝不返回错字节。
    """
    cache = ResultCache(tmp_path / "cas")
    cache.put_outputs(KEY, {CHGCAR: b"chgcar-v1"})
    before = _read_manifest(cache)
    real_replace = os.replace

    def failing_replace(src, dst):
        if Path(dst).name == CONTCAR:
            raise OSError(5, "Access denied (simulated)")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError):
        cache.put_outputs(KEY, {CHGCAR: b"chgcar-v2", CONTCAR: b"contcar-v1"})
    monkeypatch.undo()

    assert _read_manifest(cache) == before
    assert cache.entry(KEY).product_bytes(CHGCAR) is None


# ---------------------------------------------------------------------------
# T6-c：ST-1 —— 清单合并写（旧记录不丢、只替换一次）
# ---------------------------------------------------------------------------


def test_put_outputs_keeps_previous_manifest_entries(tmp_path):
    """第二次 ``put_outputs`` 不得用"只含新文件"的清单覆盖旧记录。"""
    cache = ResultCache(tmp_path / "cas")
    cache.put_outputs(KEY, {CHGCAR: b"chgcar-v1"})
    cache.put_outputs(KEY, {CONTCAR: b"contcar-v1"})

    products = _read_manifest(cache)
    assert set(products) == {CHGCAR, CONTCAR}
    assert products[CHGCAR]["sha256"] == hashlib.sha256(b"chgcar-v1").hexdigest()
    assert cache.entry(KEY).product_bytes(CHGCAR) == b"chgcar-v1"
    assert cache.entry(KEY).product_bytes(CONTCAR) == b"contcar-v1"


def test_concurrent_manifest_write_loses_record_but_stays_fail_closed(tmp_path):
    """并发边界（未加锁）如实说明：交错写只可能丢清单记录，后果是重算而非错数据。

    模拟进程 A 写完产物+记录后，进程 B 用自己读到的旧清单覆盖（最后写者赢）：
    A 的文件还在盘上但清单里没有记录 ⇒ ``product_bytes`` fail-closed 返回 None。
    """
    cache = ResultCache(tmp_path / "cas")
    cache.put_outputs(KEY, {CHGCAR: b"process-a-bytes"})
    _write_manifest(cache, {})  # 进程 B 的 stale 覆盖

    with pytest.warns(RuntimeWarning, match="sha256"):
        assert cache.entry(KEY).product_bytes(CHGCAR) is None


def test_merge_outputs_replaces_manifest_exactly_once(tmp_path, monkeypatch):
    """合并清单只做**一次**原子替换：旧实现的两步写会替换两次并留下崩溃窗口。"""
    cache = ResultCache(tmp_path / "cas")
    cache.put_outputs(KEY, {CHGCAR: b"old"})
    real_replace = os.replace
    replaced: list[str] = []

    def counting_replace(src, dst):
        replaced.append(Path(dst).name)
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", counting_replace)
    merged = cache.merge_outputs(KEY, {CONTCAR: b"new"})
    monkeypatch.undo()

    assert set(merged) == {CHGCAR, CONTCAR}
    assert replaced.count("manifest.json") == 1, "merge_outputs 必须一次写完整清单"
    assert _read_manifest(cache) == merged


# ---------------------------------------------------------------------------
# T6-d：临时文件并发安全（固定 <name>.tmp 名会互相踩）
# ---------------------------------------------------------------------------


def test_atomic_writes_use_unique_temporary_names(tmp_path, monkeypatch):
    """连续两次写同一路径用到的临时名必须不同（固定 .tmp 名会重复）。"""
    cache = ResultCache(tmp_path / "cas")
    cache.put_outputs(KEY, {CHGCAR: b"v0"})
    real_replace = os.replace
    sources: list[str] = []

    def recording_replace(src, dst):
        sources.append(Path(src).name)
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", recording_replace)
    cache.put_outputs(KEY, {CHGCAR: b"v1"})
    cache.put_outputs(KEY, {CHGCAR: b"v2"})
    monkeypatch.undo()

    assert len(sources) >= 4  # 每次写：产物文件 + 清单文件
    assert all(name.endswith(".tmp") for name in sources)
    assert len(set(sources)) == len(sources), f"临时名撞名：{sources}"
    assert CHGCAR + ".tmp" not in sources
    assert "manifest.json.tmp" not in sources


# ---------------------------------------------------------------------------
# T6-e：下游 submit 不得把半截/未校验产物当合法上游产物（ICHARG=11）
# ---------------------------------------------------------------------------


def _plan_with_staged_chgcar() -> tuple[ExecutionPlan, PlanStep, PlanStep]:
    upstream = PlanStep(
        id="Si/relax_ions",
        recipe_id="structure_optimization",
        recipe_version="1.0.0",
        step_name="relax_ions",
        engine="vasp",
        cache_key="a" * 64,
        cache_hit=True,
    )
    downstream = PlanStep(
        id="Si/static",
        recipe_id="static",
        recipe_version="1.0.0",
        step_name="static",
        engine="vasp",
        inputs_from={"chgcar": ["Si/relax_ions:CHGCAR"]},
    )
    plan = ExecutionPlan(
        request_id="run-s1",
        material_fingerprint="mf",
        platform="local",
        steps=[upstream, downstream],
    )
    return plan, upstream, downstream


def test_downstream_submit_refuses_half_written_chgcar(tmp_path):
    """写盘中断留下半截 CHGCAR（无清单记录）⇒ submit 判 problems，不预置任何文件。"""
    from assayer.cli.commands.submit import cached_products_for

    plan, upstream, downstream = _plan_with_staged_chgcar()
    cache = ResultCache(tmp_path / "cas")
    outputs = cache.path_for(upstream.cache_key) / "outputs"
    outputs.mkdir(parents=True)
    (outputs / CHGCAR).write_bytes(b"HALF-WRITTEN CHGCAR BYTES")

    with pytest.warns(RuntimeWarning):
        files, satisfied, _skipped, problems = cached_products_for(downstream, plan, cache)

    assert files == {}, "未校验的 CHGCAR 绝不能进上传文件集"
    assert satisfied == []
    assert problems == [f"{upstream.id}:CHGCAR"]


def test_submit_restores_upstream_instead_of_using_half_written_product(context):
    """半截 CHGCAR ⇒ submit 不回放，把上游重新纳入本次提交并留审计（用户可见诊断）。"""
    from assayer.cli.commands.submit import _restore_required_upstreams

    plan, upstream, downstream = _plan_with_staged_chgcar()
    outputs = context.cache.path_for(upstream.cache_key) / "outputs"
    outputs.mkdir(parents=True)
    (outputs / CHGCAR).write_bytes(b"HALF-WRITTEN CHGCAR BYTES")

    with pytest.warns(RuntimeWarning):
        restored = _restore_required_upstreams(
            context, plan, [downstream], console=Console(file=io.StringIO())
        )

    assert {step.id for step in restored} == {upstream.id, downstream.id}
    assert upstream.cache_hit is False, "产物不可用的上游不能继续算作命中"
    audits = [
        json.loads(line)
        for line in context.audit_log.read_text(encoding="utf-8").splitlines()
        if line
    ]
    fallback = [item for item in audits if item["action"] == "product_replay_fallback"]
    assert fallback and fallback[0]["product"] == CHGCAR


def test_downstream_submit_accepts_verified_cached_chgcar(tmp_path):
    """对照组：哈希证据齐全的产物照常回放（证明上一条不是"永远拒绝"）。"""
    from assayer.cli.commands.submit import cached_products_for

    plan, upstream, downstream = _plan_with_staged_chgcar()
    cache = ResultCache(tmp_path / "cas")
    cache.put_outputs(upstream.cache_key, {CHGCAR: b"verified chgcar bytes"})

    files, satisfied, _skipped, problems = cached_products_for(downstream, plan, cache)

    assert files == {CHGCAR: b"verified chgcar bytes"}
    assert [product for _upstream, product in satisfied] == [CHGCAR]
    assert problems == []
