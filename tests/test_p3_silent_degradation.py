"""审查报告 §五 V-2（静默降级）三处修复的回归测试。

V-2 的 ①②③ 是同一类缺陷：**把失败当成功、当没发生**。三组用例各钉一处：

1. ``_ensure_remote_dir``：``mkdir`` 的异常不再 ``pass``/``continue``，而是先用
   ``stat`` 复核"确实已经是目录"；权限不足/只读 FS/存在但不是目录必须当场抛
   ``PlatformError``。用 stub SFTP，不连真 SSH（真协议栈由
   ``tests/test_transport_asyncssh.py`` 覆盖）。
2. ``assayer keyring``：平台配置解析失败不再静默回落硬编码的默认主机名
   （脱敏占位名 ``test-host``），而是报 ``EXIT_USAGE`` 并提示显式给索引名 / 用 ``--platform``。
3. ``stability._audit``：审计写失败不再无声——向 console 打告警，但不让整条
   命令失败（结论已经算出来了，失败的是留痕）。
"""

from __future__ import annotations

import asyncio
import os
import stat
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from assayer.cli.commands.stability import _audit
from assayer.cli.main import EXIT_USAGE, app
from assayer.platforms.base import PlatformError
from assayer.platforms.ssh.asyncssh_transport import _ensure_remote_dir

runner = CliRunner()


# ---------------------------------------------------------------------------
# 任务 1：_ensure_remote_dir 不再吞掉建目录失败
# ---------------------------------------------------------------------------


class _Attrs:
    """``sftp.stat`` 返回值的最小替身（只保留"是不是目录"要用的信息）。"""

    def __init__(self, *, directory: bool) -> None:
        # asyncssh 的 SFTPAttrs 同时带 type（v4+）与 permissions（v3），两种都填上
        self.type = 2 if directory else 1
        self.permissions = (stat.S_IFDIR if directory else stat.S_IFREG) | 0o755


class _FakeSFTP:
    """没有 ``makedirs`` 的最小 SFTP 替身（模拟旧服务器/旧客户端）。"""

    def __init__(
        self,
        *,
        mkdir_error: Exception | None = None,
        stat_result: _Attrs | None = None,
        stat_error: Exception | None = None,
    ) -> None:
        self.mkdir_calls: list[str] = []
        self.stat_calls: list[str] = []
        self._mkdir_error = mkdir_error
        self._stat_result = stat_result
        self._stat_error = stat_error

    async def mkdir(self, path: str) -> None:
        self.mkdir_calls.append(path)
        if self._mkdir_error is not None:
            raise self._mkdir_error

    async def stat(self, path: str) -> _Attrs:
        self.stat_calls.append(path)
        if self._stat_error is not None:
            raise self._stat_error
        if self._stat_result is None:  # pragma: no cover - 只防测试自身写错
            raise AssertionError("stub 没配 stat_result")
        return self._stat_result


class _FakeSFTPWithMakedirs(_FakeSFTP):
    """带 ``makedirs`` 的替身（真实 asyncssh 客户端总是有这个客户端侧方法）。"""

    def __init__(self, *, makedirs_error: Exception | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.makedirs_calls: list[tuple[str, bool]] = []
        self._makedirs_error = makedirs_error

    async def makedirs(self, path: str, *, exist_ok: bool = False) -> None:
        self.makedirs_calls.append((path, exist_ok))
        if self._makedirs_error is not None:
            raise self._makedirs_error


def test_ensure_remote_dir_prefers_makedirs() -> None:
    """a) ``makedirs`` 可用且成功：走优先路径，不再逐级 ``mkdir``。"""
    sftp = _FakeSFTPWithMakedirs()

    asyncio.run(_ensure_remote_dir(sftp, "/runs/step"))

    assert sftp.makedirs_calls == [("/runs/step", True)]
    assert sftp.mkdir_calls == []


def test_ensure_remote_dir_falls_back_when_makedirs_unavailable() -> None:
    """b) 没有 ``makedirs``：逐级 ``mkdir`` 全部成功。"""
    sftp = _FakeSFTP()

    asyncio.run(_ensure_remote_dir(sftp, "/runs/step"))

    assert sftp.mkdir_calls == ["/runs", "/runs/step"]


def test_ensure_remote_dir_falls_back_when_makedirs_raises() -> None:
    """``makedirs`` 本身失败（老服务器/权限拦截）也应退回逐级 ``mkdir``。"""
    sftp = _FakeSFTPWithMakedirs(makedirs_error=OSError("extension unsupported"))

    asyncio.run(_ensure_remote_dir(sftp, "/runs/step"))

    assert sftp.mkdir_calls == ["/runs", "/runs/step"]


def test_ensure_remote_dir_treats_existing_directory_as_success() -> None:
    """c) ``mkdir`` 报"已存在"但 ``stat`` 证明是目录 → 不抛。

    真实 asyncssh 的 SFTP 在"目录已存在"时可能报 ``code=4``（``FX_FAILURE``）而不是
    EEXIST，所以唯一可信的判据是 ``stat`` 复核，不能靠错误码。
    """
    sftp = _FakeSFTP(
        mkdir_error=OSError("Failure"),
        stat_result=_Attrs(directory=True),
    )

    asyncio.run(_ensure_remote_dir(sftp, "/runs/step"))

    assert sftp.stat_calls == ["/runs", "/runs/step"]


def test_ensure_remote_dir_raises_when_stat_also_fails() -> None:
    """d) ``mkdir`` 抛权限错、``stat`` 也抛 → 抛 ``PlatformError`` 且消息含路径。"""
    sftp = _FakeSFTPWithMakedirs(
        makedirs_error=PermissionError("permission denied"),
        mkdir_error=PermissionError("permission denied"),
        stat_error=PermissionError("permission denied"),
    )

    with pytest.raises(PlatformError) as excinfo:
        asyncio.run(_ensure_remote_dir(sftp, "/runs/step"))

    message = str(excinfo.value)
    assert "建目录失败" in message
    assert "/runs" in message
    assert "PermissionError" in message


def test_ensure_remote_dir_raises_when_path_is_not_a_directory() -> None:
    """e) 路径存在但不是目录（``stat`` 返回普通文件）→ 抛 ``PlatformError``。"""
    sftp = _FakeSFTP(
        mkdir_error=OSError("Failure"),
        stat_result=_Attrs(directory=False),
    )

    with pytest.raises(PlatformError) as excinfo:
        asyncio.run(_ensure_remote_dir(sftp, "/runs/step"))

    message = str(excinfo.value)
    assert "/runs" in message
    assert "不是目录" in message


# ---------------------------------------------------------------------------
# 任务 2：keyring 不再静默回落硬编码默认主机
# ---------------------------------------------------------------------------


def _write_home_defaults(home: Path, text: str) -> None:
    """往用户层写 ``defaults.yaml``（测试里 ASSAYER_HOME 指向临时目录）。"""
    directory = home / "config"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "defaults.yaml").write_text(text, encoding="utf-8")


def _write_project_platform(platform_yaml: str) -> None:
    """往项目层写一份平台 YAML（测试里 ASSAYER_PROJECT 指向临时目录）。"""
    directory = Path(os.environ["ASSAYER_PROJECT"]) / ".assayer" / "config" / "platforms"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "custom.yaml").write_text(platform_yaml, encoding="utf-8")


def test_keyring_refuses_to_guess_index_when_platform_unresolvable(
    _isolated_state: Path,
) -> None:
    """a) 平台解析不出且没给索引名 → 用法错误 + 提示，绝不出现硬编码默认主机名。"""
    # 用户把 default_platform 指到一个不存在的平台：这是"解析不出平台"的真实形态
    _write_home_defaults(_isolated_state, "default_platform: ghost-platform\n")

    result = runner.invoke(app, ["keyring"])

    assert result.exit_code == EXIT_USAGE, result.output
    assert "索引名" in result.output
    assert "test-host" not in result.output


def test_keyring_explicit_entry_skips_platform_resolution(
    _isolated_state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """b) 显式给了索引名：即使平台解析不出来，也照常走 status 分支。"""
    _write_home_defaults(_isolated_state, "default_platform: ghost-platform\n")
    from assayer.platforms.ssh import credentials

    seen: list[str | None] = []

    def _fake_has(entry: str | None) -> bool:
        seen.append(entry)
        return False

    monkeypatch.setattr(credentials, "has_key_passphrase", _fake_has)

    result = runner.invoke(app, ["keyring", "status", "explicit-entry"])

    assert result.exit_code == 0, result.output
    assert seen == ["explicit-entry"]
    assert "explicit-entry" in result.output
    assert "test-host" not in result.output


def test_keyring_uses_platform_keyring_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """c) ``--platform`` 指定的平台配置里有 ``keyring_entry`` → 用它。"""
    _write_project_platform(
        "name: custom\n"
        "scheduler: local\n"
        "connection:\n"
        "  host: custom.example\n"
        "  keyring_entry: custom-key\n"
    )
    from assayer.platforms.ssh import credentials

    seen: list[str | None] = []

    def _fake_has(entry: str | None) -> bool:
        seen.append(entry)
        return True

    monkeypatch.setattr(credentials, "has_key_passphrase", _fake_has)

    result = runner.invoke(app, ["keyring", "status", "--platform", "custom"])

    assert result.exit_code == 0, result.output
    assert seen == ["custom-key"]
    assert "custom-key" in result.output


# ---------------------------------------------------------------------------
# 任务 3：stability._audit 审计失败可见但不改退出码
# ---------------------------------------------------------------------------


class _ExplodingStore:
    """``append_audit`` 一定失败（模拟只读审计库）。"""

    def append_audit(self, action: str, payload: dict[str, Any]) -> None:
        raise PermissionError("审计库是只读的")


class _RecordingStore:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def append_audit(self, action: str, payload: dict[str, Any]) -> None:
        self.calls.append((action, payload))


_PAYLOAD: dict[str, Any] = {
    "schema": "assayer.stability/1",
    "kind": "hull",
    "inputs": [],
    "result": {"entries": []},
    "diagnostics": [],
}


def _console() -> tuple[Console, StringIO]:
    buffer = StringIO()
    return Console(file=buffer, width=200), buffer


def test_audit_failure_warns_without_raising() -> None:
    """审计写失败：不抛异常（结论不丢），但 console 上必须出现含 action 的告警。"""
    console, buffer = _console()
    context = SimpleNamespace(store=_ExplodingStore())

    _audit(context, "stability_hull", _PAYLOAD, console=console)  # type: ignore[arg-type]

    text = buffer.getvalue()
    assert "审计告警" in text
    assert "stability_hull" in text
    assert "PermissionError" in text


def test_audit_success_prints_no_warning() -> None:
    """正常路径不告警，且确实把结论交给了 store。"""
    console, buffer = _console()
    store = _RecordingStore()
    context = SimpleNamespace(store=store)

    _audit(context, "stability_hull", _PAYLOAD, console=console)  # type: ignore[arg-type]

    assert buffer.getvalue() == ""
    assert [call[0] for call in store.calls] == ["stability_hull"]
    assert store.calls[0][1]["schema"] == "assayer.stability/1"
