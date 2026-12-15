"""SQLite 持久层（设计文档 §3.6、§6、§10.1）。

**被动持久层**：只提供 save/load/query，不反向 import 业务包，也不做业务判断
（设计文档 §2.1 推论 3）。状态转移的合法性由 :mod:`assayer.state.machine` 检查，
调用方（``cli/`` 的控制器）负责把两者接起来。

表结构（幂等建表，可直接用 DB 浏览器看）：

* ``schema_info``：表结构版本等元信息（``SCHEMA_VERSION``）；
* ``runs``：一次运行（一份计划的执行）的元信息 + **整份计划 JSON**
  —— 这是"``plan()`` 与 ``submit()`` 分离"的落地凭据：提交时读的是当初落盘的计划；
* ``job_state``：每个作业的当前状态（含 ``attempt`` / ``remote_job_id`` / ``last_poll`` / ``evidence``）；
* ``job_state_events``：每次转移一行（审计轨迹，只追加不修改）；
* ``results``：结构化结果。收敛守卫只在**公开**入口 :meth:`JobStore.write_parsed_result`
  （过 :func:`assayer.state.guards.require_converged`）；底层写入原语
  :meth:`JobStore._write_result` 是私有的，业务代码与外部调用方都不得直接用它
  （它只查"这条记录有没有内容"）；
* ``failures``：被拒/失败记录（未收敛结果的去向，含原因与证据）；
* ``controller_leases``：控制器租约（同一 run 同时只有一个控制器在推进作业）。
"""

from __future__ import annotations

import getpass
import json
import os
import socket
import sqlite3
import sys
import warnings
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from assayer.models.records import (
    JobRecord,
    ResultRecord,
    RunRecord,
    StateEvent,
    utc_now,
)
from assayer.models.result import ParsedResult
from assayer.models.state import JobState
from assayer.state.guards import ConvergenceGuardError, require_converged

SCHEMA_VERSION = 1

#: 长期审计日志（``~/.assayer/audit.log``）的字段版本；一行一个 JSON 事件（P2-04）。
AUDIT_SCHEMA = "assayer.audit/1"

#: 一条结果的 provenance 里**必须能指认**的字段（P4-03「含 provenance」的判定口径）。
#: ``remote_job_id`` 不在此列：CAS 命中/本地回放的结果本来就没有远端作业号。
PROVENANCE_REQUIRED = (
    "recipe_id",
    "recipe_version",
    "engine",
    "engine_version",
    "pseudopotential_hash",
    "platform",
    "material_fingerprint",
)


def _iso_after(seconds: float) -> str:
    """``utc_now() + seconds``（租约过期时间；与 ``utc_now`` 同格式，可直接字符串比较）。"""
    moment = datetime.now(timezone.utc) + timedelta(seconds=float(seconds))
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def audit_identity() -> dict[str, Any]:
    """审计记录里的"谁 / 在哪 / 哪条命令"。

    * ``actor`` 取 OS 登录用户；共享账号 / CI 可用环境变量 ``ASSAYER_ACTOR`` 覆盖
      ——"跑在谁的账号下"不等于"谁批准的这次提交"，覆盖项把这件事说清楚；
    * 主机、进程号、工作目录、命令行一起记，事后能还原"是谁在哪个目录下执行的"。
    """
    actor = os.environ.get("ASSAYER_ACTOR") or _safe_user()
    command = " ".join(str(part) for part in sys.argv[1:])[:2000]
    return {
        "actor": actor,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "cwd": str(Path.cwd()),
        "command": command,
    }


def _safe_user() -> str:
    try:
        return str(getpass.getuser())
    except Exception:  # pragma: no cover - 极端环境（无 passwd 条目 / 无 USERNAME）
        return "unknown"


def _filled(value: Any) -> bool:
    """字段是否**已经有值**（``None`` / 空串 / 空容器都算"没有"）。

    解析器只填它在 VASP 输出里读得到的事实，其余字段会是空串或空字典——
    "有键但没值"和"没有键"对溯源是一回事。
    """
    return value is not None and value != "" and value != {} and value != []


def merge_provenance(base: dict[str, Any] | None, facts: dict[str, Any] | None) -> dict[str, Any]:
    """把持久层知道的事实**补进空位**，已有值一律保留（不覆盖引擎自己读到的事实）。

    单条结果的可追溯信息来自两处：解析器（引擎/版本/赝势哈希/起止时间）与持久层
    （配方与版本、参数、平台、远端作业号、材料指纹、assayer 版本）。两处合并的口径
    只有这一个函数，写库与导出都走它，免得两条路径长出两套 provenance。
    """
    merged = dict(base or {})
    for key, value in (facts or {}).items():
        if not _filled(merged.get(key)) and _filled(value):
            merged[key] = value
    return merged


def missing_provenance(provenance: dict[str, Any] | None) -> list[str]:
    """还缺哪些必需字段（空列表 = 这条结果可以复现）。"""
    payload = provenance or {}
    return [key for key in PROVENANCE_REQUIRED if not _filled(payload.get(key))]


def _assayer_version() -> str:
    from assayer import __version__

    return __version__


_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_info (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id               TEXT PRIMARY KEY,
    platform             TEXT NOT NULL,
    material_fingerprint TEXT NOT NULL,
    plan_fingerprint     TEXT NOT NULL DEFAULT '',
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL,
    request_path         TEXT,
    local_dir            TEXT,
    notes                TEXT,
    metadata             TEXT NOT NULL DEFAULT '{}',
    plan                 TEXT
);

CREATE TABLE IF NOT EXISTS job_state (
    run_id        TEXT NOT NULL,
    step_id       TEXT NOT NULL,
    state         TEXT NOT NULL,
    attempt       INTEGER NOT NULL DEFAULT 1,
    remote_job_id TEXT,
    remote_dir    TEXT,
    cache_key     TEXT,
    platform      TEXT,
    last_poll     TEXT,
    started_at    TEXT,
    finished_at   TEXT,
    evidence      TEXT NOT NULL DEFAULT '{}',
    diagnostics   TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (run_id, step_id)
);

CREATE TABLE IF NOT EXISTS job_state_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL,
    step_id     TEXT NOT NULL,
    from_state  TEXT,
    to_state    TEXT NOT NULL,
    attempt     INTEGER NOT NULL DEFAULT 1,
    reason      TEXT NOT NULL DEFAULT '',
    evidence    TEXT NOT NULL DEFAULT '{}',
    actor       TEXT NOT NULL DEFAULT 'assayer',
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_run ON job_state_events (run_id, step_id, id);
-- 看板/`status --all` 按 updated_at 倒序取全部运行：有索引就不必对大行（含 plan）排序
CREATE INDEX IF NOT EXISTS idx_runs_updated ON runs (updated_at DESC);

CREATE TABLE IF NOT EXISTS results (
    run_id             TEXT NOT NULL,
    step_id            TEXT NOT NULL,
    cache_key          TEXT NOT NULL,
    energy_ev          REAL,
    band_gap_ev        REAL,
    max_force_ev_per_ang REAL,
    walltime_seconds   REAL,
    properties         TEXT NOT NULL DEFAULT '{}',
    provenance         TEXT NOT NULL DEFAULT '{}',
    convergence        TEXT NOT NULL DEFAULT '{}',
    recorded_at        TEXT NOT NULL,
    PRIMARY KEY (run_id, step_id)
);

CREATE TABLE IF NOT EXISTS failures (
    run_id      TEXT NOT NULL,
    step_id     TEXT NOT NULL,
    reason      TEXT NOT NULL,
    evidence    TEXT NOT NULL DEFAULT '{}',
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (run_id, step_id, recorded_at)
);

CREATE TABLE IF NOT EXISTS controller_leases (
    run_id      TEXT PRIMARY KEY,
    owner       TEXT NOT NULL,
    acquired_at TEXT NOT NULL,
    expires_at  TEXT NOT NULL
);
"""


class ResultNotCacheableError(ValueError):
    """试图写入未收敛的结果（全局判据 4 的运行时守卫）。"""


class JobStore:
    """SQLite 持久层。``path`` 为 ``None`` 时用内存库（测试友好）。

    ``audit_path``：长期审计日志（JSONL）落点，由组合根注入 ``~/.assayer/audit.log``；
    ``None`` 表示只写 SQLite（内存库 / 单元测试的默认）。
    """

    def __init__(
        self, path: str | Path | None = None, *, audit_path: str | Path | None = None
    ) -> None:
        self.path = ":memory:" if path is None else str(path)
        self.audit_path: Path | None = Path(audit_path) if audit_path is not None else None
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        # 排序/去重**不落磁盘临时文件**：`SELECT * FROM runs ORDER BY updated_at DESC`
        # 在 100 结构规模（200+ 个运行、每个 plan 几十 KB）会溢出到临时文件，而受限环境
        # （沙箱、只读 TEMP）里建不了那个文件，报出来的却是误导性的
        # "unable to open database file"（P4-05 验收踩到）。
        self._connection.execute("PRAGMA temp_store = MEMORY")
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._init_schema()

    # ------------------------------------------------------------------ 生命周期

    def _init_schema(self) -> None:
        with self.transaction() as cursor:
            cursor.executescript(_SCHEMA)
            cursor.execute(
                "INSERT OR REPLACE INTO schema_info (key, value) VALUES ('version', ?)",
                (str(SCHEMA_VERSION),),
            )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Cursor]:
        cursor = self._connection.cursor()
        try:
            yield cursor
            self._connection.commit()
        except Exception:
            self._connection.rollback()
            raise
        finally:
            cursor.close()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> JobStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ runs

    def save_run(self, run: RunRecord) -> None:
        run.updated_at = utc_now()
        with self.transaction() as cursor:
            cursor.execute(
                """
                INSERT INTO runs (run_id, platform, material_fingerprint, plan_fingerprint,
                                  created_at, updated_at, request_path, local_dir, notes,
                                  metadata, plan)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(run_id) DO UPDATE SET
                    platform=excluded.platform,
                    material_fingerprint=excluded.material_fingerprint,
                    plan_fingerprint=excluded.plan_fingerprint,
                    updated_at=excluded.updated_at,
                    request_path=excluded.request_path,
                    local_dir=excluded.local_dir,
                    notes=excluded.notes,
                    metadata=excluded.metadata,
                    plan=excluded.plan
                """,
                (
                    run.run_id,
                    run.platform,
                    run.material_fingerprint,
                    run.plan_fingerprint,
                    run.created_at,
                    run.updated_at,
                    run.request_path,
                    run.local_dir,
                    run.notes,
                    json.dumps(run.metadata, ensure_ascii=False),
                    json.dumps(run.plan, ensure_ascii=False) if run.plan is not None else None,
                ),
            )

    def load_run(self, run_id: str) -> RunRecord | None:
        row = self._connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return _run_from_row(row) if row else None

    def list_runs(self, limit: int | None = 50) -> list[RunRecord]:
        """最近的运行（按 ``updated_at`` 倒序）。

        ``limit=None`` 表示**不截断**：看板与 ``status --all`` 要看到全部运行——
        100 个结构的高通量筛选如果只显示 50 行，看到的"进度"是假的（P4-03）。
        """
        if limit is None:
            rows = self._connection.execute(
                "SELECT * FROM runs ORDER BY updated_at DESC"
            ).fetchall()
        else:
            rows = self._connection.execute(
                "SELECT * FROM runs ORDER BY updated_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [_run_from_row(row) for row in rows]

    # ------------------------------------------------------------------ jobs

    def upsert_job(self, record: JobRecord) -> None:
        """无条件写入作业当前状态（"最后写入者赢"）。

        与 :meth:`update_job` 的分工：那边给 ``expected_state`` 时做**条件更新**
        （P2-07 乐观并发，状态已被别人改过就返回 ``False``）；这里是**整行覆盖**，
        不检查旧状态。所以它只用于"这次写入无需与别人竞争"的场合——状态机登记与
        转移（``state/machine.py``）走这里，落库顺序即事实顺序。
        """
        with self.transaction() as cursor:
            cursor.execute(
                """
                INSERT INTO job_state (run_id, step_id, state, attempt, remote_job_id, remote_dir,
                                       cache_key, platform, last_poll, started_at, finished_at,
                                       evidence, diagnostics)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(run_id, step_id) DO UPDATE SET
                    state=excluded.state,
                    attempt=excluded.attempt,
                    remote_job_id=excluded.remote_job_id,
                    remote_dir=excluded.remote_dir,
                    cache_key=excluded.cache_key,
                    platform=excluded.platform,
                    last_poll=excluded.last_poll,
                    started_at=excluded.started_at,
                    finished_at=excluded.finished_at,
                    evidence=excluded.evidence,
                    diagnostics=excluded.diagnostics
                """,
                (
                    record.run_id,
                    record.step_id,
                    record.state.value,
                    record.attempt,
                    record.remote_job_id,
                    record.remote_dir,
                    record.cache_key,
                    record.platform,
                    record.last_poll,
                    record.started_at,
                    record.finished_at,
                    json.dumps(record.evidence, ensure_ascii=False),
                    json.dumps(record.diagnostics, ensure_ascii=False),
                ),
            )

    def update_job(self, record: JobRecord, *, expected_state: JobState | None = None) -> bool:
        """写入作业当前状态；``expected_state`` 给定时做**条件更新**（P2-07 乐观并发）。

        返回 ``False`` 表示这行已经被别人改过（状态不再是我们读到的那份）。状态机走这里，
        避免两个控制器同时把同一个作业推进两次；普通登记/证据合并仍可用
        :meth:`upsert_job`（那是"最后写入者赢"的语义，适合幂等数据）。
        """
        parameters: list[Any] = [
            record.state.value,
            record.attempt,
            record.remote_job_id,
            record.remote_dir,
            record.cache_key,
            record.platform,
            record.last_poll,
            record.started_at,
            record.finished_at,
            json.dumps(record.evidence, ensure_ascii=False),
            json.dumps(record.diagnostics, ensure_ascii=False),
            record.run_id,
            record.step_id,
        ]
        sql = """
            UPDATE job_state SET state=?, attempt=?, remote_job_id=?, remote_dir=?,
                   cache_key=?, platform=?, last_poll=?, started_at=?, finished_at=?,
                   evidence=?, diagnostics=?
            WHERE run_id=? AND step_id=?
        """
        if expected_state is not None:
            sql += " AND state=?"
            parameters.append(expected_state.value)
        with self.transaction() as cursor:
            cursor.execute(sql, parameters)
            return cursor.rowcount > 0

    def load_job(self, run_id: str, step_id: str) -> JobRecord | None:
        row = self._connection.execute(
            "SELECT * FROM job_state WHERE run_id = ? AND step_id = ?", (run_id, step_id)
        ).fetchone()
        return _job_from_row(row) if row else None

    def load_jobs(self, run_id: str) -> list[JobRecord]:
        rows = self._connection.execute(
            "SELECT * FROM job_state WHERE run_id = ? ORDER BY step_id", (run_id,)
        ).fetchall()
        return [_job_from_row(row) for row in rows]

    def load_all_jobs(self, *, exclude_terminal: bool = False) -> list[JobRecord]:
        """跨运行列出作业（``status --all`` 与崩溃恢复用它）。"""
        query = "SELECT * FROM job_state"
        parameters: tuple[Any, ...] = ()
        if exclude_terminal:
            from assayer.models.state import TERMINAL_STATES

            placeholders = ",".join("?" for _ in TERMINAL_STATES)
            query += f" WHERE state NOT IN ({placeholders})"
            parameters = tuple(state.value for state in TERMINAL_STATES)
        query += " ORDER BY run_id, step_id"
        rows = self._connection.execute(query, parameters).fetchall()
        return [_job_from_row(row) for row in rows]

    # ------------------------------------------------------------------ 事件

    def append_event(self, event: StateEvent) -> int:
        with self.transaction() as cursor:
            cursor.execute(
                """
                INSERT INTO job_state_events (run_id, step_id, from_state, to_state, attempt,
                                              reason, evidence, actor, recorded_at)
                VALUES (?,?,?,?,?,?,?,?,?)
                """,
                (
                    event.run_id,
                    event.step_id,
                    event.from_state.value if event.from_state else None,
                    event.to_state.value,
                    event.attempt,
                    event.reason,
                    json.dumps(event.evidence, ensure_ascii=False),
                    event.actor,
                    event.recorded_at,
                ),
            )
            return int(cursor.lastrowid or 0)

    def events(self, run_id: str, step_id: str | None = None) -> list[StateEvent]:
        if step_id:
            rows = self._connection.execute(
                "SELECT * FROM job_state_events WHERE run_id = ? AND step_id = ? ORDER BY id",
                (run_id, step_id),
            ).fetchall()
        else:
            rows = self._connection.execute(
                "SELECT * FROM job_state_events WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
        return [_event_from_row(row) for row in rows]

    # ------------------------------------------------------------------ 结果

    def provenance_facts(self, run_id: str, step_id: str) -> dict[str, Any]:
        """这条结果在持久层里可查到的溯源事实（配方版本 / 参数 / 平台 / 作业号 / 材料指纹）。

        引擎侧解析器只填它在输出里读到的东西（VASP 版本、赝势哈希、起止时间）；
        配方与版本、解析后的参数、平台名、远端作业号、材料指纹分别在
        ``runs.plan``、``runs``、``job_state`` 里。P4-03 起这两半在**写库时**合并
        （:meth:`write_parsed_result`）；本次改动之前落库的旧记录也能用同一个方法
        在导出时补齐，所以看板对老库同样成立。

        查不到的就**不填**（返回空 dict 的那个键），由
        :func:`missing_provenance` 如实报出来——不编造"看起来完整"的溯源。
        """
        facts: dict[str, Any] = {}
        job = self.load_job(run_id, step_id)
        if job is not None:
            if job.platform:
                facts["platform"] = job.platform
            if job.remote_job_id:
                facts["remote_job_id"] = str(job.remote_job_id)
        run = self.load_run(run_id)
        if run is None:
            return facts
        if not facts.get("platform"):
            facts["platform"] = run.platform
        if run.material_fingerprint:
            facts["material_fingerprint"] = run.material_fingerprint
        # P5-03：容器事实是**运行级**的（一次 run 用一个镜像），提交时探测后写进
        # ``runs.metadata``；这里把它补进每条结果的溯源。没有就**不填**——
        # "这条结果没用容器"与"容器信息丢了"必须能分开看。
        run_metadata = dict(run.metadata or {})
        container = run_metadata.get("container")
        if isinstance(container, dict) and container:
            facts["container"] = {str(key): str(value) for key, value in container.items()}

        plan = run.plan or {}
        metadata = dict(plan.get("metadata") or {})
        steps = {str(step.get("id")): step for step in plan.get("steps") or []}
        step = steps.get(step_id) or {}

        recipe_id = str(step.get("recipe_id") or "")
        if not recipe_id:
            node = (metadata.get("node_by_id") or {}).get(step_id) or {}
            recipe_id = str(node.get("recipe") or "")
        if not recipe_id and job is not None:
            # 计划没落下来时的退路：作业证据里记的是 ``<recipe>@<version>``
            recipe_id = str(job.evidence.get("recipe") or "").split("@", 1)[0]
        if recipe_id:
            facts["recipe_id"] = recipe_id
            version = str(step.get("recipe_version") or "")
            if not version:
                for entry in metadata.get("recipes") or []:
                    if entry.get("id") == recipe_id and entry.get("version"):
                        version = str(entry["version"])
                        break
            if version:
                facts["recipe_version"] = version

        parameters = dict(step.get("resolved_parameters") or {})
        if parameters:
            facts["parameters"] = parameters
            variants = parameters.get("potcar_variants")
            if isinstance(variants, dict) and variants:
                facts["pseudopotentials"] = {
                    str(element): str(name) for element, name in variants.items()
                }
            potcar_hash = parameters.get("pseudopotential_hash")
            if potcar_hash:
                facts["pseudopotential_hash"] = str(potcar_hash)
        if metadata.get("engine"):
            facts["engine"] = str(metadata["engine"])
        if metadata.get("engine_version"):
            facts["engine_version"] = str(metadata["engine_version"])
        facts["assayer_version"] = _assayer_version()
        return facts

    def _write_result(self, record: ResultRecord) -> None:
        """写结果库的**底层原语**——私有，公开入口只有 :meth:`write_parsed_result`。

        为什么私有：本方法不做收敛校验（全局判据 4）。旧实现把它做成公共 API，
        并在 docstring 里写"直接调它，判据 4 由调用方自行承担"——那等于留了一个
        可以静默绕过守卫的后门（审查报告 §五 列为 P2 遗留项）。现在它只供
        :meth:`write_parsed_result`（以及需要构造老格式记录的测试）使用；**业务代码
        一律走 :meth:`write_parsed_result`**。

        这里只做最低限度的完整性检查：能量与 ``properties`` 不能同时为空
        （否则这条记录等于什么都没记）。
        """
        if record.energy_ev is None and not record.properties:
            raise ValueError("结果记录既没有能量也没有任何性质，拒绝写入")
        with self.transaction() as cursor:
            cursor.execute(
                """
                INSERT INTO results (run_id, step_id, cache_key, energy_ev, band_gap_ev,
                                     max_force_ev_per_ang, walltime_seconds, properties,
                                     provenance, convergence, recorded_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(run_id, step_id) DO UPDATE SET
                    cache_key=excluded.cache_key,
                    energy_ev=excluded.energy_ev,
                    band_gap_ev=excluded.band_gap_ev,
                    max_force_ev_per_ang=excluded.max_force_ev_per_ang,
                    walltime_seconds=excluded.walltime_seconds,
                    properties=excluded.properties,
                    provenance=excluded.provenance,
                    convergence=excluded.convergence,
                    recorded_at=excluded.recorded_at
                """,
                (
                    record.run_id,
                    record.step_id,
                    record.cache_key,
                    record.energy_ev,
                    record.band_gap_ev,
                    record.max_force_ev_per_ang,
                    record.walltime_seconds,
                    json.dumps(record.properties, ensure_ascii=False),
                    json.dumps(record.provenance, ensure_ascii=False),
                    json.dumps(record.convergence, ensure_ascii=False),
                    record.recorded_at,
                ),
            )

    def write_parsed_result(self, run_id: str, result: ParsedResult) -> ResultRecord:
        """从 :class:`ParsedResult` 写库；**非收敛结果抛 :class:`ResultNotCacheableError`**。

        这是结果库**唯一的收敛守卫入口**（全局判据 4），也是**唯一公开**的结果写入口：
        底层写入原语 :meth:`_write_result` 是私有的，绕过本方法就等于绕过判据 4。
        收敛检查走 :func:`assayer.state.guards.require_converged`——与
        ``state.cache.put_result`` 是**同一个守卫**；拒绝时先把失败原因记入
        ``failures`` 表再抛错。

        写库前用 :meth:`provenance_facts` 把持久层知道的那半溯源补进空位（P4-03）：
        只靠解析器的话，结果里的 ``recipe_id``/``platform``/``remote_job_id`` 永远是空的，
        "含 provenance"就只是占位符。
        """
        try:
            require_converged(result, where="state.store.write_parsed_result")
        except ConvergenceGuardError as exc:
            self.record_failure(run_id, result.step_id, result.failure_reason or "未收敛")
            raise ResultNotCacheableError(f"{exc}（失败原因已记入 failures 表）") from exc
        record = ResultRecord.from_parsed(result, run_id=run_id)
        record.provenance = merge_provenance(
            record.provenance, self.provenance_facts(run_id, result.step_id)
        )
        self._write_result(record)
        return record

    def record_failure(
        self, run_id: str, step_id: str, reason: str, evidence: dict[str, Any] | None = None
    ) -> None:
        with self.transaction() as cursor:
            cursor.execute(
                """
                INSERT OR REPLACE INTO failures (run_id, step_id, reason, evidence, recorded_at)
                VALUES (?,?,?,?,?)
                """,
                (
                    run_id,
                    step_id,
                    reason,
                    json.dumps(evidence or {}, ensure_ascii=False),
                    utc_now(),
                ),
            )

    def list_results(self, run_id: str | None = None) -> list[ResultRecord]:
        if run_id:
            rows = self._connection.execute(
                "SELECT * FROM results WHERE run_id = ? ORDER BY step_id", (run_id,)
            ).fetchall()
        else:
            rows = self._connection.execute(
                "SELECT * FROM results ORDER BY run_id, step_id"
            ).fetchall()
        return [_result_from_row(row) for row in rows]

    def list_failures(self, run_id: str | None = None) -> list[dict[str, Any]]:
        if run_id:
            rows = self._connection.execute(
                "SELECT * FROM failures WHERE run_id = ? ORDER BY recorded_at", (run_id,)
            ).fetchall()
        else:
            rows = self._connection.execute(
                "SELECT * FROM failures ORDER BY run_id, recorded_at"
            ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------ 审计

    def append_audit(self, action: str, payload: dict[str, Any]) -> None:
        """审计事件（谁 / 何时 / 哪个平台 / 哪个作业 / 参数指纹）。

        两处落盘（P2-04）：

        * SQLite ``job_state_events``——随项目走，``status --all`` 能直接回看；
        * 用户级 ``~/.assayer/audit.log``（JSONL，跨项目长期保留）——路径由组合根
          在装配 :class:`~assayer.cli.context.AppContext` 时注入（``audit_path``）。

        写文件失败**不把提交带崩**（审计是旁路，不是业务前置条件），但会发
        ``RuntimeWarning`` 让调用方/测试看得见——静默丢审计比没有审计更糟。
        """
        entry: dict[str, Any] = {
            "schema": AUDIT_SCHEMA,
            "at": utc_now(),
            **audit_identity(),
            "action": action,
            **{key: value for key, value in payload.items() if key != "actor"},
        }
        actor = str(payload.get("actor") or entry["actor"])
        self.append_event(
            StateEvent(
                run_id=str(payload.get("run_id") or "-"),
                step_id=str(payload.get("step_id") or "-"),
                to_state=JobState(payload.get("state") or JobState.CREATED.value),
                reason=f"{action}: {payload.get('detail', '')}",
                evidence=entry,
                actor=actor,
            )
        )
        self._write_audit_line(entry)

    def _write_audit_line(self, entry: dict[str, Any]) -> None:
        """把审计事件追加到 JSONL 文件（append-only，一行一个事件）。"""
        if self.audit_path is None:
            return
        try:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(entry, ensure_ascii=False, sort_keys=True)
            with self.audit_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError as exc:
            warnings.warn(
                f"审计日志写入失败（{self.audit_path}）：{exc}",
                RuntimeWarning,
                stacklevel=2,
            )

    def counts_by_state(self) -> dict[str, int]:
        rows = self._connection.execute(
            "SELECT state, COUNT(*) AS n FROM job_state GROUP BY state"
        ).fetchall()
        return {str(row["state"]): int(row["n"]) for row in rows}

    # ------------------------------------------------------------------ 租约

    def acquire_lease(self, run_id: str, *, owner: str, ttl_seconds: float = 1800) -> bool:
        """取得某个运行的**控制器租约**（P2-07 并发互斥）。

        一个运行同一时刻只该有一个控制器在轮询/续算：两个进程同时接管会把同一作业
        各提交一次（重复计算）。租约是"带过期时间的抢占式锁"——持有者崩溃后自然过期，
        下一个控制器接手，不需要人工清锁。

        返回 ``False`` 表示另一个活着的控制器持有租约，本轮应跳过这个运行。
        """
        now = utc_now()
        expires = _iso_after(ttl_seconds)
        with self.transaction() as cursor:
            cursor.execute(
                """
                INSERT INTO controller_leases (run_id, owner, acquired_at, expires_at)
                VALUES (?,?,?,?)
                ON CONFLICT(run_id) DO UPDATE SET
                    owner=excluded.owner,
                    acquired_at=excluded.acquired_at,
                    expires_at=excluded.expires_at
                WHERE controller_leases.expires_at <= ? OR controller_leases.owner = excluded.owner
                """,
                (run_id, owner, now, expires, now),
            )
            return cursor.rowcount > 0

    def release_lease(self, run_id: str, *, owner: str) -> None:
        """释放自己持有的租约（不属于自己的租约不动，避免误删别人的锁）。"""
        with self.transaction() as cursor:
            cursor.execute(
                "DELETE FROM controller_leases WHERE run_id = ? AND owner = ?", (run_id, owner)
            )

    def lease_owner(self, run_id: str) -> str | None:
        row = self._connection.execute(
            "SELECT owner FROM controller_leases WHERE run_id = ? AND expires_at > ?",
            (run_id, utc_now()),
        ).fetchone()
        return str(row["owner"]) if row else None


# ---------------------------------------------------------------------------
# 行 → 模型
# ---------------------------------------------------------------------------


def _run_from_row(row: sqlite3.Row) -> RunRecord:
    return RunRecord(
        run_id=row["run_id"],
        platform=row["platform"],
        material_fingerprint=row["material_fingerprint"],
        plan_fingerprint=row["plan_fingerprint"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        request_path=row["request_path"],
        local_dir=row["local_dir"],
        notes=row["notes"],
        metadata=json.loads(row["metadata"] or "{}"),
        plan=json.loads(row["plan"]) if row["plan"] else None,
    )


def _job_from_row(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        run_id=row["run_id"],
        step_id=row["step_id"],
        state=JobState(row["state"]),
        attempt=int(row["attempt"]),
        remote_job_id=row["remote_job_id"],
        remote_dir=row["remote_dir"],
        cache_key=row["cache_key"],
        platform=row["platform"],
        last_poll=row["last_poll"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        evidence=json.loads(row["evidence"] or "{}"),
        diagnostics=json.loads(row["diagnostics"] or "[]"),
    )


def _event_from_row(row: sqlite3.Row) -> StateEvent:
    return StateEvent(
        id=int(row["id"]),
        run_id=row["run_id"],
        step_id=row["step_id"],
        from_state=JobState(row["from_state"]) if row["from_state"] else None,
        to_state=JobState(row["to_state"]),
        attempt=int(row["attempt"]),
        reason=row["reason"],
        evidence=json.loads(row["evidence"] or "{}"),
        actor=row["actor"],
        recorded_at=row["recorded_at"],
    )


def _result_from_row(row: sqlite3.Row) -> ResultRecord:
    return ResultRecord(
        run_id=row["run_id"],
        step_id=row["step_id"],
        cache_key=row["cache_key"],
        energy_ev=row["energy_ev"],
        band_gap_ev=row["band_gap_ev"],
        max_force_ev_per_ang=row["max_force_ev_per_ang"],
        walltime_seconds=row["walltime_seconds"],
        properties=json.loads(row["properties"] or "{}"),
        provenance=json.loads(row["provenance"] or "{}"),
        convergence=json.loads(row["convergence"] or "{}"),
        recorded_at=row["recorded_at"],
    )


def iter_rows(store: JobStore, query: str, parameters: Iterable[Any] = ()) -> Iterator[sqlite3.Row]:
    """只读查询入口（诊断/导出用；不暴露 cursor，避免调用方写坏事务边界）。"""
    return iter(store._connection.execute(query, tuple(parameters)).fetchall())
