"""提交标记与"待对账"判定（P2-07 恢复闭环）。

**要解决的问题**：``sbatch`` 的副作用在远端，而作业号只能等响应回来才写进 SQLite。
崩溃恰好落在两者之间时，本地只知道"上传完了"，不知道远端有没有作业——盲着重提
就是重复计算，盲着不动就是永久卡死。

**做法**：在 ``sbatch`` **之前**往作业远端目录写一个标记文件（``.assayer_submit.json``），
里面带一个**每次尝试唯一的 token**；``sbatch`` 返回后把作业号回填进标记，再写库。
于是恢复时只需要看三件事：

1. 没有标记 → 这次尝试根本没走到 ``sbatch``，重提是安全的；
2. 有标记、有作业号，且与本地记录不一致 → 远端作业已存在，**认领**它，不要重提；
3. 有标记、没有作业号 → **无法证明**远端没有作业（响应可能丢在返回路上），
   不动手、记 ``reconcile_required``，由 ``assayer reconcile`` 人工裁决。

这个协议刻意不接受"猜"：重复提交比漏提交更贵（设计文档 §6「崩溃恢复」）。
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, replace
from typing import Any

from assayer.models.records import utc_now

#: 标记文件名（与 ``.assayer_request.json``/``.assayer_status`` 同目录）。
MARKER_NAME = ".assayer_submit.json"

#: 标记内容版本。
MARKER_SCHEMA = "assayer.submit/1"

#: 标记里的动作名（审计与展示用）。
ACTIONS = ("submit", "resume", "restart")


@dataclass(frozen=True)
class SubmitMarker:
    """一次提交尝试的远端标记（写 sbatch 前落盘，拿到作业号后回填）。"""

    token: str
    step_id: str
    run_id: str
    action: str = "submit"
    attempt: int = 1
    plan_fingerprint: str = ""
    remote_job_id: str | None = None
    at: str = ""
    #: 本次提交钉住的调度器依赖：``{上游 step_id: [作业号…]}``（P3-01 未决项 3）。
    #: 只在**真正传了** ``--dependency`` 时非空；``{}`` 表示"退回脚本内等待"。
    depends_on: dict[str, list[str]] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def confirmed(self) -> bool:
        """是否已拿到远端作业号（拿到了就不必再猜）。"""
        return bool(self.remote_job_id)

    @property
    def corrupt(self) -> bool:
        """标记文件存在但解析不了：同样按"可能已提交"处理。"""
        return self.token == "corrupt"

    def payload(self) -> dict[str, Any]:
        return {
            "schema": MARKER_SCHEMA,
            "token": self.token,
            "run_id": self.run_id,
            "step_id": self.step_id,
            "action": self.action,
            "attempt": self.attempt,
            "plan_fingerprint": self.plan_fingerprint,
            "remote_job_id": self.remote_job_id,
            "depends_on": {step: list(ids) for step, ids in self.depends_on.items()},
            "at": self.at or utc_now(),
        }

    def to_json(self) -> str:
        return json.dumps(self.payload(), ensure_ascii=False, indent=2, sort_keys=True)


def new_marker(
    *,
    run_id: str,
    step_id: str,
    action: str,
    attempt: int = 1,
    plan_fingerprint: str = "",
    depends_on: dict[str, list[str]] | None = None,
) -> SubmitMarker:
    """生成一次尝试的标记（token 唯一；同一次尝试的"写--回填"用同一个对象）。"""
    if action not in ACTIONS:
        raise ValueError(f"未知的提交动作：{action}；可选 {ACTIONS}")
    return SubmitMarker(
        token=uuid.uuid4().hex,
        step_id=step_id,
        run_id=run_id,
        action=action,
        attempt=int(attempt),
        plan_fingerprint=plan_fingerprint,
        depends_on={
            str(step): [str(item) for item in ids] for step, ids in (depends_on or {}).items()
        },
        at=utc_now(),
    )


def confirmed(marker: SubmitMarker, remote_job_id: str) -> SubmitMarker:
    """``sbatch`` 返回后回填作业号（仍是同一次尝试、同一个 token）。"""
    return replace(marker, remote_job_id=str(remote_job_id))


def write_marker(adapter: Any, remote_dir: str, marker: SubmitMarker) -> None:
    """把标记写到作业远端目录（这一步失败就**不该**继续 sbatch）。

    走适配器的 ``write_remote_text``：真实平台会带哈希校验，写失败会抛异常，
    调用方据此在提交前停下——标记没写成功就提交，等于放弃恢复能力。
    """
    writer = getattr(adapter, "write_remote_text", None)
    if callable(writer):
        writer(remote_dir, MARKER_NAME, marker.to_json())
    else:  # pragma: no cover - 只用于不继承 PlatformAdapter 的测试替身
        adapter.upload_files(remote_dir, {MARKER_NAME: marker.to_json()})


def read_marker(adapter: Any, remote_dir: str) -> SubmitMarker | None:
    """读远端标记。

    返回 ``None`` 表示**文件不存在**（可以安全重提）；文件存在但解析失败时返回
    ``corrupt`` 标记——那同样意味着"这次尝试可能已经走到 sbatch"，不能当没有。
    """
    payload = adapter.fetch_text_files(remote_dir, [MARKER_NAME], full=True)
    text = str(payload.get(MARKER_NAME) or "")
    if not text.strip():
        return None
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return SubmitMarker(
            token="corrupt",
            step_id="",
            run_id="",
            raw={"raw_text": text[:500]},
        )
    if not isinstance(data, dict):
        return SubmitMarker(token="corrupt", step_id="", run_id="", raw={"raw_text": text[:500]})
    return SubmitMarker(
        token=str(data.get("token") or "corrupt"),
        step_id=str(data.get("step_id") or ""),
        run_id=str(data.get("run_id") or ""),
        action=str(data.get("action") or "submit"),
        attempt=int(data.get("attempt") or 1),
        plan_fingerprint=str(data.get("plan_fingerprint") or ""),
        remote_job_id=str(data["remote_job_id"]) if data.get("remote_job_id") else None,
        at=str(data.get("at") or ""),
        depends_on=_read_depends_on(data.get("depends_on")),
        raw=data,
    )


def _read_depends_on(value: Any) -> dict[str, list[str]]:
    """读标记里的 ``depends_on``（P3-01 未决项 3）；老标记没有这个键 → ``{}``。

    旧标记（``6f4edaf`` 之前写的）必须仍然可读：标记是**恢复协议**的一部分，
    兼容性坏了会让"崩溃后能不能重提"这件事失去判据。
    """
    if not isinstance(value, dict):
        return {}
    result: dict[str, list[str]] = {}
    for step, ids in value.items():
        if isinstance(ids, (list, tuple)):
            result[str(step)] = [str(item) for item in ids]
        elif ids:
            result[str(step)] = [str(ids)]
    return result


def marker_conflict(marker: SubmitMarker | None, *, known_job_id: str | None) -> str:
    """这次标记与本地记录是否冲突：返回 ``""``（不冲突）/ ``"adopt"`` / ``"uncertain"``。

    * 本地已有同一个作业号 → 标记只是"已确认的那次尝试"，正常路径；
    * 标记里有**另一个**作业号 → 远端作业已存在（响应回来了但本地没写库），认领；
    * 标记里没有作业号 → 无法证明远端没有作业，必须人工裁决。
    """
    if marker is None:
        return ""
    if marker.remote_job_id:
        return "" if str(marker.remote_job_id) == str(known_job_id) else "adopt"
    return "uncertain"
