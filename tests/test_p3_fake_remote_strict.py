"""假远端的**契约可证伪性**（V-10 ③）。

旧实现（``tests/fake_remote.py``）对不认识的远端命令一律返回 ``exit_code=0`` + 空输出，
于是"适配器把命令拼错/命令形状变了"在 e2e 里照样全绿——测试只能证明"我们自己的约定
自洽"，不能证明远端契约。这里把那条兜底钉死：

* 不认识的命令必须**失败**（127）、stderr 写明"未实现"、并记进 ``unimplemented_commands``；
* 认得的命令仍然成功（否则收紧兜底会误伤真实链路）；
* 真实命令的失败语义也要像（例如 ``sha256sum`` 文件缺失时 exit 1），不能靠"静默成功"。
"""

from __future__ import annotations

import hashlib

from fake_remote import FakeTransport


def _transport(tmp_path) -> FakeTransport:
    root = tmp_path / "remote"
    root.mkdir()
    return FakeTransport(root)


def test_unknown_command_fails_and_is_recorded(tmp_path):
    """不认识的远端命令必须非零 + 留证据，不能再"空输出 + exit 0"。"""
    transport = _transport(tmp_path)
    # 本用例**故意**发未建模命令：放行 conftest 的"未实现命令"teardown 断言
    # （其余用例不放行——只要某条真实链路落下未建模命令，该用例就会红）。
    transport.allow_unimplemented_commands = True
    # 注意：这里**不能**用 ``echo …`` 当"不认识的命令"的例子——``echo`` 本身是
    # 真实命令（probe_environment 用 ``echo assayer-probe``），假远端认得它。
    command = "definitely-not-a-real-remote-command --because-typoed"

    result = transport.run(command)

    assert result.exit_code != 0
    assert result.exit_code == 127, "127 是 shell 的 command not found 口径"
    assert "未实现" in result.stderr
    assert command in transport.unimplemented_commands
    # 命令本身仍进 ``commands``（诊断"到底发了什么"不受影响）
    assert command in transport.commands


def test_known_command_still_succeeds(tmp_path):
    """收紧兜底不能误伤真实命令：``sha256sum`` 对存在的文件仍然 exit 0 + 哈希。"""
    transport = _transport(tmp_path)
    (transport.root / "INCAR").write_bytes(b"ENCUT = 520\n")

    result = transport.run("sha256sum INCAR")

    assert result.exit_code == 0
    digest = hashlib.sha256(b"ENCUT = 520\n").hexdigest()
    assert digest in result.stdout
    assert transport.unimplemented_commands == []


def test_known_command_failure_semantics_are_not_silently_ok(tmp_path):
    """真实命令**自己**的失败语义要能表达：``sha256sum`` 缺文件时 exit 1。"""
    transport = _transport(tmp_path)

    result = transport.run("sha256sum no-such-file")

    assert result.exit_code == 1
    assert "No such file" in result.stderr
    assert transport.unimplemented_commands == []


def test_probe_commands_are_modelled_in_root_tree(tmp_path):
    """probe_environment 的真实命令按目录树解释（不是一个"什么都成功"的兜底）。"""
    transport = _transport(tmp_path)

    assert transport.run("echo assayer-probe").exit_code == 0
    mkdir = transport.run(
        'ASSAYER_WD=assayer_runs; mkdir -p "$ASSAYER_WD" && test -w "$ASSAYER_WD"'
    )
    assert mkdir.exit_code == 0
    assert (transport.root / "assayer_runs").is_dir()
    # 路径不存在时 ``test -r`` 必须失败（假远端不能一律绿）
    assert transport.run("test -r assayer_runs").exit_code == 0
    assert transport.run("test -r no-such-dir").exit_code == 1
