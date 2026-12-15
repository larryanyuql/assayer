"""P3-11 前置：无调度器平台的 cancel 只杀**自己作业**的进程组。

旧实现按进程名 ``pkill -f vasp_std`` 杀，同一台机器上并行的多个作业会被一起
取消（P3-03 记录里列为待办）。现在的口径：

* ``submit`` 让作业脚本把会话首进程（= 进程组号）写进 ``.assayer.pid``；
* ``cancel`` 只对 ``-PGID`` 发 TERM/KILL，且**先用 /proc/<pid>/cmdline 核对**
  那个 pid 仍是本作业（pid 会被系统复用，拿旧 pid 文件杀新进程是真事故）；
* 没有 pid 文件的老作业才退回按进程名杀，并且这条退化要能被看到。

这里只测"拼出来的远端命令语义正确"；真实进程组是否被杀在 test-host 上单独验收
（见 reviews/P3-11 的"真实算例"）。
"""

from __future__ import annotations

from assayer.platforms.base import CommandResult
from assayer.platforms.local.adapter import PID_FILE, LocalAdapter


class RecordingTransport:
    """只记录命令、永远成功的假传输层。"""

    def __init__(self) -> None:
        self.commands: list[str] = []

    def absolute(self, path: str) -> str:
        return path if path.startswith("/") else f"/remote/{path}"

    def run(self, command: str, timeout: float | None = None) -> CommandResult:
        self.commands.append(command)
        return CommandResult(command=command, exit_code=0, stdout="", stderr="")


def _adapter(context) -> tuple[LocalAdapter, RecordingTransport]:
    transport = RecordingTransport()
    adapter = LocalAdapter(context.platform("local"), name="local", transport=transport)  # type: ignore[arg-type]
    return adapter, transport


def test_submit_writes_the_session_leader_pid(context, tmp_path):
    adapter, transport = _adapter(context)
    adapter.submit("runs/run/scf", "run.sh")

    command = transport.commands[-1]
    assert PID_FILE in command
    assert "echo $$" in command
    assert "setsid -f bash -c" in command
    # 不带 -f 的 setsid 会把 ssh 会话按在作业时长上（实测 12 秒）；
    # pid 文件由被 setsid 提为会话首进程的子 shell 自己写，-f 不影响它的值。
    assert "setsid bash -c" not in command


def test_cancel_kills_only_the_recorded_process_group(context):
    adapter, transport = _adapter(context)
    adapter.cancel("local-123", remote_dir="runs/run/scf")

    command = transport.commands[-1]
    assert command.startswith("if [ -s ")
    assert "/remote/runs/run/scf/.assayer.pid" in command
    assert 'kill -TERM -- "-$PGID"' in command
    assert 'kill -KILL -- "-$PGID"' in command
    # pid 可能被复用：必须先核对 cmdline 里还有 run.sh / vasp
    assert "/proc/$PGID/cmdline" in command
    assert "run\\.sh|vasp" in command


def test_cancel_falls_back_only_without_pid_file(context):
    adapter, transport = _adapter(context)
    adapter.cancel("local-123", remote_dir="runs/run/scf")

    command = transport.commands[-1]
    assert command.index("no-pid-file") > command.index("kill -KILL")
    assert "pkill -9 -f 'vasp[_]std'" in command
    # 有作业目录时，pkill 只能出现在 else 分支里（不能无条件执行）
    assert command.index("pkill") > command.index("else")


def test_cancel_without_remote_dir_keeps_legacy_behavior(context):
    adapter, transport = _adapter(context)
    adapter.cancel("local-123")

    command = transport.commands[-1]
    assert PID_FILE not in command
    assert "pkill -9 -f 'vasp[_]std'" in command
