"""P2-06 故障注入的可复用夹具：在假远端上按命令注入"断网"。

`FakeTransport` 已经是"离线远端"；这一层只做两件事：

1. 允许对**匹配某个子串的远端命令**注入异常（默认 ``ConnectionError``），并支持
   "注入 N 次后恢复"——用来模拟断网/远端抖动，而不是把远端永久打断；
2. 记录注入过的命令，让测试能断言"故障确实发生在这条路径上"（否则用例可能在
   什么都没注入的情况下通过）。

真集群上的 kill 作业由调度器状态模拟（``scheduler_states`` 配 TIMEOUT/NODE_FAIL/
PREEMPTED），不需要这一层。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fake_remote import FakeTransport


@dataclass
class Fault:
    """一条注入规则：命令包含 ``match`` 时抛 ``error``，持续 ``remaining`` 次。"""

    match: str
    remaining: int = 1
    error: str = "模拟断网：Connection reset by peer"

    def matches(self, command: str) -> bool:
        return self.remaining > 0 and self.match in command


class FaultyTransport(FakeTransport):
    """可以在指定远端命令上注入"断网"的假远端（其余行为与 FakeTransport 相同）。"""

    def __init__(self, root: Path, *, faults: list[Fault] | None = None, **kwargs) -> None:
        super().__init__(root, **kwargs)
        self.faults: list[Fault] = list(faults or [])
        #: 实际注入过的命令（断言"故障确实发生"）
        self.injected: list[dict] = []

    def run(self, remote_command, options=None, *, timeout=None):  # type: ignore[override]
        for fault in self.faults:
            if fault.matches(str(remote_command)):
                fault.remaining -= 1
                self.injected.append({"match": fault.match, "command": str(remote_command)})
                raise ConnectionError(fault.error)
        return super().run(remote_command, options, timeout=timeout)

    def pending(self, match: str) -> int:
        """``match`` 还剩几次注入（测试用于确认"故障已恢复"）。"""
        return sum(fault.remaining for fault in self.faults if fault.match == match)


__all__ = ["Fault", "FaultyTransport"]
