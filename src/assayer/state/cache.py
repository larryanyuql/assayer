"""CAS 内容寻址缓存（设计文档 §3.6、§10.1）。

目录结构：``~/.assayer/cache/<sha256[:2]>/<sha256>/``，内含：

* ``outputs/``：拉回来的关键输出（OUTCAR/DOSCAR/EIGENVAL…）与产物清单 ``manifest.json``；
* ``result.json``：:class:`~assayer.models.result.ParsedResult`；
* ``provenance.json``：配方版本/参数/赝势哈希/引擎版本/远端 job_id。

**全局判据 4 在写入口强制**：:meth:`ResultCache.put_result` 只接受
``converged=True``（过 :func:`assayer.state.guards.require_converged`），非收敛
结果不会写 ``result.json``，因此也不会被 :meth:`ResultCache.has` 命中。

CAS 只缓存"远端算出来的产物"（:meth:`ResultCache.put_outputs`）；渲染好的输入
（INCAR/POSCAR/…）不进 CAS——它们小、可由配方确定性重算，缓存一份反而多一条要
维护的失效路径（旧的 ``put_inputs`` 死 API 已在 0.2.0 开发期删除）。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import warnings
from collections.abc import Iterable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from assayer.models.records import utc_now
from assayer.models.result import ParsedResult
from assayer.state.guards import require_converged

CACHE_ENTRY_SCHEMA = "assayer.cache_entry/1"

#: 产物清单文件名（放在 ``outputs/`` 里，与产物同目录）。
PRODUCT_MANIFEST = "manifest.json"

#: 单个产物的入缓存上限（字节）。CHGCAR 在 100+ 原子体系可达 GB 级，无脑入库会把
#: 缓存目录撑爆；超限的文件**不缓存**，代价只是"该上游不能被复用产物回放"。
DEFAULT_MAX_PRODUCT_BYTES = 64 * 1024 * 1024


class CacheEntry:
    """一次缓存命中的内容（只读视图 + 原始目录）。"""

    def __init__(self, key: str, path: Path) -> None:
        self.key = key
        self.path = path

    # ------------------------------------------------------------------ 读取

    @property
    def exists(self) -> bool:
        return self.path.is_dir()

    def _read_json(self, name: str) -> dict[str, Any]:
        target = self.path / name
        if not target.is_file():
            return {}
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # 半截/损坏的 JSON（写盘被打断、磁盘故障、手工改坏）与"没有记录"同义：
            # fail-closed 地当作空，让 has() 判未命中、product_bytes() 判无哈希证据。
            # 不能在这里抛栈——那会把"宁可重算"变成"整条规划/提交命令崩溃"。
            return {}
        return dict(payload) if isinstance(payload, dict) else {}

    @property
    def result(self) -> dict[str, Any]:
        return self._read_json("result.json")

    @property
    def provenance(self) -> dict[str, Any]:
        return self._read_json("provenance.json")

    @property
    def plan(self) -> dict[str, Any]:
        return self._read_json("plan.json")

    def outputs(self) -> dict[str, str]:
        return _read_dir_text(self.path / "outputs")

    def products(self) -> dict[str, dict[str, Any]]:
        """产物清单（:meth:`ResultCache.put_outputs` 写的 ``manifest.json``）。

        键是文件名，值是 ``{"size": 字节, "sha256": ...}``；被体积上限挡掉的文件
        记成 ``{"skipped": "too_large", "size": ...}``——"没缓存"和"缓存了但超大"
        是两回事，事后排查要看得出区别。
        """
        manifest = self._read_json(f"outputs/{PRODUCT_MANIFEST}")
        entries = manifest.get("products") if isinstance(manifest, dict) else None
        return dict(entries) if isinstance(entries, dict) else {}

    def product_sha256(self, name: str) -> str | None:
        record = self.products().get(Path(name).name) or {}
        digest = record.get("sha256")
        return str(digest) if digest else None

    def product_bytes(self, name: str) -> bytes | None:
        """取产物字节；**没有哈希证据**/哈希对不上/文件不存在或为空都返回 ``None``。

        这里**校验哈希**而不是"存在就用"：CAS 目录可能被人手改过，或者写了一半被
        打断。回放的产物要喂给 ``ICHARG=11``，拿错一个字节的 CHGCAR 比没有更危险。
        所以证据要求是严格的 fail-closed：``manifest.json`` 里**必须有该文件的
        sha256 记录**才回放。具体三类拒绝：

        * 记录为 ``skipped``（超上限根本没入库）：**无条件**拒绝并留
          :class:`RuntimeWarning`（不管盘上有没有残留文件，原因都是"没入库"）；
        * 没有任何 sha256 记录（旧条目、或产物写完但清单还没写就被打断）：文件在盘上
          时拒绝并留 :class:`RuntimeWarning`；文件不在盘上属正常"没缓存"，直接 ``None``；
        * 文件/清单都在但哈希对不上：静默 ``None``（这是被拒绝的篡改/半截，不是异常）。

        绝不会把未校验字节当合法产物返回（S-1）。
        """
        filename = Path(name).name
        record = self.products().get(filename) or {}
        skipped = record.get("skipped")
        if skipped:
            warnings.warn(
                f"缓存产物 {filename}（cache {self.key[:12]}）清单记录为 skipped={skipped}，"
                "该产物未入库 → 拒绝回放（fail-closed）",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
        target = self.path / "outputs" / filename
        if not target.is_file():
            return None
        payload = target.read_bytes()
        if not payload:
            return None
        expected = record.get("sha256")
        if not expected:
            warnings.warn(
                f"缓存产物 {filename}（cache {self.key[:12]}）清单里没有该产物的 sha256 "
                "记录，判为未校验 → 拒绝回放（fail-closed）",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
        if hashlib.sha256(payload).hexdigest() != str(expected):
            return None
        return payload

    def describe(self) -> str:
        result = self.result
        return (
            f"cache {self.key[:12]}：{self.path}；"
            f"能量 {result.get('energy_ev')} eV，"
            f"收敛 {result.get('converged')}"
        )


class ResultCache:
    """内容寻址缓存。"""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    # ------------------------------------------------------------------ 路径

    def path_for(self, cache_key: str) -> Path:
        if len(cache_key) < 4:
            raise ValueError(f"cache_key 太短，不是 sha256：{cache_key!r}")
        return self.root / cache_key[:2] / cache_key

    def entry(self, cache_key: str) -> CacheEntry:
        return CacheEntry(cache_key, self.path_for(cache_key))

    def has(self, cache_key: str) -> bool:
        """命中判据：``result.json`` 存在**且**记录为已收敛。

        未收敛结果从不落盘（见 :meth:`put_result`），所以这里的第二重检查
        是防"手工放进去的半成品"——宁可重算，不可错用。
        """
        entry = self.entry(cache_key)
        if not entry.exists:
            return False
        result = entry.result
        return bool(result) and bool(result.get("converged"))

    def get(self, cache_key: str) -> CacheEntry | None:
        return self.entry(cache_key) if self.has(cache_key) else None

    # ------------------------------------------------------------------ 写入

    def put_result(
        self,
        cache_key: str,
        result: ParsedResult,
        *,
        provenance: dict[str, Any] | None = None,
        plan: dict[str, Any] | None = None,
    ) -> Path:
        """写入结果。**非收敛结果直接抛异常**（全局判据 4）。"""
        require_converged(result, where="state.cache.put_result")
        target = self.path_for(cache_key)
        target.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(target / "result.json", result.model_dump(mode="json"))
        _atomic_write_json(
            target / "provenance.json",
            {
                "schema": CACHE_ENTRY_SCHEMA,
                "cached_at": utc_now(),
                **(provenance or {}),
            },
        )
        if plan is not None:
            _atomic_write_json(target / "plan.json", plan)
        return target

    def put_outputs(
        self,
        cache_key: str,
        files: Mapping[str, str | bytes],
        *,
        max_bytes: int = DEFAULT_MAX_PRODUCT_BYTES,
    ) -> dict[str, dict[str, Any]]:
        """缓存"下游要用的产物"（CONTCAR/CHGCAR），并写 ``manifest.json``。

        返回**本次**入库清单：``{name: {size, sha256}}``；
        超过 ``max_bytes`` 的文件记 ``{"skipped": "too_large", "size": n}`` 且**不写盘**。
        为什么要有上限：这套东西的用途是"上游命中 CAS 时，下游还能拿到断点文件"，
        而 GB 级 CHGCAR 复制一份到缓存会把 ``~/.assayer`` 撑爆——那时宁可重算上游。

        CAS 只缓存这一类"远端算出来的产物"；渲染好的输入（INCAR/POSCAR/…）
        很小、可由配方确定性重算，不进 CAS（见模块 docstring）。

        **清单是合并写的，产物是两阶段提交的**（ST-1）：

        1. 先读旧 ``manifest.json``，与本次条目合成一份；
        2. 本批所有产物先写成唯一临时文件（**全部成功**才进入下一步）；
        3. 逐个 ``os.replace`` 改名；
        4. **一次**原子写完整清单（旧记录 + 本次条目）。

        因此"本批写到一半失败"（临时写失败 / 清单写失败）时旧产物与旧清单原样保留，
        不会出现"旧记录被只含新文件的清单覆盖"的窗口。本批同名产物在步骤 3 之前不会
        动到旧文件，所以一次失败的覆盖不会把此前可用的产物变成"哈希不符"。

        **并发边界（如实）**：这里没有跨进程锁。两个进程同时写同一 cache 键时，
        读-合并-写仍是"最后写者赢"——对方的清单记录可能丢（文件还在盘上、清单里没有
        记录）。后果是 :meth:`product_bytes` fail-closed 判缺产物（重算上游），
        **不会**回放未校验字节；跨进程互斥不在本方法职责内。

        **残余窗口（如实）**：若步骤 3 本身中途失败（如第二个产物改名时磁盘/权限
        出错），已改名的产物是新字节、清单仍是旧记录 → 该文件哈希对不上，
        :meth:`product_bytes` 判缺产物（fail-closed，重算），不会返回错字节。
        """
        target = self.path_for(cache_key) / "outputs"
        target.mkdir(parents=True, exist_ok=True)
        previous = self.entry(cache_key).products()
        manifest: dict[str, dict[str, Any]] = {}
        staged: list[tuple[Path, str, bytes]] = []
        try:
            # 阶段 1：本批所有产物先写成唯一临时文件；任一失败就整体放弃（旧产物不动）
            for name, content in files.items():
                filename = Path(name).name
                payload = content if isinstance(content, bytes) else content.encode("utf-8")
                if len(payload) > max_bytes:
                    manifest[filename] = {"skipped": "too_large", "size": len(payload)}
                    continue
                staged.append((_stage_bytes(target / filename, payload), filename, payload))
            # 阶段 2：全部临时文件就绪后才改名；中途失败时旧文件保留、清单不写
            for temporary, filename, payload in staged:
                os.replace(temporary, target / filename)
                manifest[filename] = {
                    "size": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
        except BaseException:
            _discard_temporaries(staged)
            raise
        _atomic_write_json(
            target / PRODUCT_MANIFEST,
            {
                "schema": CACHE_ENTRY_SCHEMA,
                "written_at": utc_now(),
                "products": {**previous, **manifest},
            },
        )
        return manifest

    def merge_outputs(
        self,
        cache_key: str,
        files: Mapping[str, str | bytes],
        *,
        max_bytes: int = DEFAULT_MAX_PRODUCT_BYTES,
    ) -> dict[str, dict[str, Any]]:
        """（保留的历史名字）补写产物，返回**合并后**的完整清单。

        实现与 :meth:`put_outputs` 是同一份（两者都合并旧记录、只写一次清单），
        区别只在返回值：这里返回整份清单，``put_outputs`` 返回本次条目。
        """
        self.put_outputs(cache_key, files, max_bytes=max_bytes)
        return self.entry(cache_key).products()

    # ------------------------------------------------------------------ 维护

    def invalidate(self, cache_key: str) -> bool:
        target = self.path_for(cache_key)
        if target.is_dir():
            shutil.rmtree(target)
            return True
        return False

    def keys(self) -> list[str]:
        keys: list[str] = []
        if not self.root.is_dir():
            return keys
        for shard in sorted(self.root.iterdir()):
            if not shard.is_dir():
                continue
            for entry in sorted(shard.iterdir()):
                if entry.is_dir():
                    keys.append(entry.name)
        return keys

    def stats(self) -> dict[str, Any]:
        keys = self.keys()
        total_bytes = sum(
            path.stat().st_size
            for key in keys
            for path in self.path_for(key).rglob("*")
            if path.is_file()
        )
        return {
            "root": str(self.root),
            "entries": len(keys),
            "bytes": total_bytes,
            "megabytes": round(total_bytes / 1024 / 1024, 3),
        }


def cache_key_for_payload(payload: Any) -> str:
    """辅助：对任意 JSON 可序列化负载算内容键（测试与排查用）。"""
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_dir_text(directory: Path) -> dict[str, str]:
    if not directory.is_dir():
        return {}
    return {
        path.name: path.read_text(encoding="utf-8", errors="replace")
        for path in sorted(directory.iterdir())
        if path.is_file()
    }


def _temporary_path(path: Path) -> Path:
    """在目标目录内占一个**唯一**临时文件名（并发写同一路径时不互相踩）。"""
    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(descriptor)
    return Path(name)


def _stage_bytes(path: Path, payload: bytes) -> Path:
    """把 payload 写进目标目录里的唯一临时文件，返回**尚未改名**的临时路径。

    只落临时文件、不碰目标文件：调用方可以等"本批全部临时文件写成功"之后再统一
    ``os.replace``，这样一次失败的覆盖不会把此前可用的产物变成半截/哈希不符。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(path)
    try:
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        with suppress(OSError):
            temporary.unlink()
        raise
    return temporary


def _discard_temporaries(staged: Iterable[tuple[Path, str, bytes]]) -> None:
    """清理本批还留在盘上的临时文件（已改名的临时文件不存在，忽略即可）。"""
    for temporary, _filename, _payload in staged:
        with suppress(OSError):
            temporary.unlink()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """先写唯一临时文件，再 ``os.replace`` 改名（同盘原子）：绝不留下半截目标文件。

    临时名由 :func:`_temporary_path` 生成（pid/随机串），**不能用固定的 ``<name>.tmp``**：
    并发写同一 cache 条目时固定名会互相覆盖。中途失败只清理临时文件，旧文件原样保留。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _stage_bytes(path, payload)
    try:
        os.replace(temporary, path)
    except BaseException:
        with suppress(OSError):
            temporary.unlink()
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    """原子写 JSON：先写临时文件再替换，避免半截 JSON 被下次命中。"""
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    _atomic_write_bytes(path, text.encode("utf-8"))
