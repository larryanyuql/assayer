"""P1 缺陷批次（PL-5–PL-8）的 SSH 传输回归用例。

本机没有真集群，也不许真连 SSH/真跑 scp，所以这一层全部离线：

* **纯函数**：scp/ssh 的 argv 构造、``sha256sum`` 输出解析、下载 ``verified`` 结论、
  strict 模式下的 known_hosts 判据；
* **假连接 + 假 SFTP**：asyncssh 后端的 ``upload_files``/``download_files`` 走真实
  代码路径，只把 ``_connect()`` 换成进程内假对象；
* **monkeypatch 的远端命令/scp 进程**：系统 ssh 后端的校验链路用假的 ``run()``
  与假的 ``subprocess.run`` 验证"远端哈希失败不能报 verified=True"。

四个缺陷的"修好前会失败"的断言在各自用例注释里写明。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import asyncssh
import pytest

import assayer.platforms.ssh.transport as transport_module
from assayer.models.platform import SSHConfig
from assayer.platforms.base import CommandResult, PlatformError
from assayer.platforms.ssh.asyncssh_transport import AsyncSSHTransport, resolve_known_hosts
from assayer.platforms.ssh.transport import (
    SSHTransport,
    evaluate_download_verification,
    evaluate_upload_verification,
    parse_sha256sum_output,
    sha256sum_tool_error,
)

# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------


def make_config(**overrides: Any) -> SSHConfig:
    values: dict[str, Any] = {
        "host": "cluster.example",
        "port": 22,
        "user": "alice",
        "strict_host_key_checking": True,
    }
    values.update(overrides)
    return SSHConfig(**values)


def make_transport(**overrides: Any) -> SSHTransport:
    """系统 ssh 后端（不碰网络：只构造 argv / 用注入的假 run）。"""
    transport = SSHTransport(make_config(**overrides), ssh_binary="C:/OpenSSH/ssh.exe")
    transport.scp_binary = "C:/OpenSSH/scp.exe"
    return transport


# ---------------------------------------------------------------------------
# PL-5：scp 的端口选项必须是大写 -P，且端口值不能变成游离参数
# ---------------------------------------------------------------------------


class TestScpPortArgv:
    def test_port_2222_uses_uppercase_P_without_stray_value(self):
        """修前：argv 里留下 ``['…','2222','-P','2222',…]``，scp 把 2222 当源文件。"""
        transport = make_transport(port=2222)
        argv = transport.scp_argv("C:/local/OUTCAR", "/home/alice/runs/x/OUTCAR", direction="down")
        assert argv[0] == "C:/OpenSSH/scp.exe"
        assert "-p" not in argv, "scp 的 -p 是保留时间戳，端口必须用大写的 -P"
        port_at = argv.index("-P")
        assert argv[port_at + 1] == "2222"
        assert argv.count("2222") == 1, "端口值只能出现在 -P 之后，不能又当游离参数"
        # 完整形状：远端规格与本地路径都在，顺序是 down = 远端在前
        assert argv[-2] == "alice@cluster.example:/home/alice/runs/x/OUTCAR"
        assert argv[-1] == "C:/local/OUTCAR"
        assert argv[port_at + 2 :] == argv[-2:], "端口选项之后应紧跟两个路径参数"

    def test_port_22_omits_port_option_entirely(self):
        transport = make_transport(port=22)
        argv = transport.scp_argv("C:/local/INCAR", "/runs/x/INCAR", direction="down")
        assert "-P" not in argv
        assert "-p" not in argv
        assert "22" not in argv

    def test_up_direction_uses_the_same_construction(self):
        """up/down 只有两端顺序不同；端口构造必须共用（不要一条路修了另一条没修）。"""
        transport = make_transport(port=2222)
        argv = transport.scp_argv("C:/local/INCAR", "/runs/x/INCAR", direction="up")
        assert argv.index("-P") + 1 < len(argv)
        assert argv[argv.index("-P") + 1] == "2222"
        assert argv.count("2222") == 1
        assert argv[-2] == "C:/local/INCAR"
        assert argv[-1] == "alice@cluster.example:/runs/x/INCAR"

    def test_ssh_argv_keeps_lowercase_p_port_option(self):
        """ssh 侧仍是小写 -p；两边不能混用同一份"带端口"的选项列表。"""
        transport = make_transport(port=2222)
        argv = transport.ssh_argv("echo hi")
        assert argv.index("-p") + 1 < len(argv)
        assert argv[argv.index("-p") + 1] == "2222"
        assert "-P" not in argv
        assert argv[-1] == "echo hi"

    def test_ssh_argv_port_22_has_no_port_option(self):
        transport = make_transport(port=22)
        argv = transport.ssh_argv("echo hi")
        assert "-p" not in argv
        assert "-P" not in argv

    def test_ipv6_host_is_bracketed_in_scp_spec(self):
        """scp 的 IPv6 必须写成 ``user@[addr]:path``，否则冒号会被当成路径分隔符。"""
        transport = make_transport(host="2001:db8::1", user="alice")
        argv = transport.scp_argv("C:/local/INCAR", "/runs/x/INCAR", direction="down")
        assert argv[-2] == "alice@[2001:db8::1]:/runs/x/INCAR"
        assert argv[-1] == "C:/local/INCAR"
        # ssh 的 host 参数不需要方括号（只有 scp 的 remote spec 需要）
        assert "alice@2001:db8::1" in transport.ssh_argv("echo hi")

    def test_ipv6_host_already_bracketed_is_not_double_bracketed(self):
        transport = make_transport(host="[2001:db8::1]", user="")
        argv = transport.scp_argv("C:/local/INCAR", "/runs/x/INCAR", direction="up")
        assert argv[-1] == "[2001:db8::1]:/runs/x/INCAR"

    def test_paths_with_spaces_stay_single_argv_elements(self):
        """路径按 argv 逐项传，不拼 shell 字符串：空格不会被本层拆开。"""
        transport = make_transport()
        argv = transport.scp_argv("C:/my out/INCAR", "/runs/my job/INCAR", direction="down")
        assert argv[-2] == "alice@cluster.example:/runs/my job/INCAR"
        assert argv[-1] == "C:/my out/INCAR"


# ---------------------------------------------------------------------------
# PL-7：sha256sum 解析 / 下载 verified 结论（纯函数）
# ---------------------------------------------------------------------------


class TestSha256sumParsing:
    def test_parses_normal_and_binary_mode_with_lowercase_digest(self):
        first = hashlib.sha256(b"INCAR").hexdigest()
        second = hashlib.sha256(b"POTCAR").hexdigest()
        hashes, problems = parse_sha256sum_output(f"{first.upper()}  INCAR\n{second} *POTCAR\n")
        assert hashes == {"INCAR": first, "POTCAR": second}
        assert problems == []

    def test_filename_with_spaces_is_kept_whole(self):
        digest = hashlib.sha256(b"x").hexdigest()
        hashes, problems = parse_sha256sum_output(f"{digest}  my notes.txt\n")
        assert hashes == {"my notes.txt": digest}
        assert problems == []

    def test_noise_lines_are_reported_and_do_not_hide_real_hashes(self):
        """HPC 登录 shell 往 stdout 打的 Lmod 行等噪声：进诊断，但不影响哈希解析。"""
        digest = hashlib.sha256(b"INCAR").hexdigest()
        hashes, problems = parse_sha256sum_output(
            f"Lmod: loaded intel/2024\n{digest}  INCAR\nSHA256 (X) = not-a-gnu-format\n"
        )
        assert hashes == {"INCAR": digest}
        assert len(problems) == 2
        assert all("噪声行" in item for item in problems)
        assert "Lmod" in problems[0]

    def test_empty_output_is_not_an_error_by_itself(self):
        assert parse_sha256sum_output("") == ({}, [])


class TestDownloadVerificationConclusion:
    """``verified`` 只能由"哈希真的拿到且全部相等"推出来，不能由诊断子串推出。"""

    def test_all_hashes_match_is_verified(self):
        diagnostics, verified = evaluate_download_verification(
            {"OUTCAR": "a" * 64}, {"OUTCAR": "a" * 64}, verify=True
        )
        assert (diagnostics, verified) == ([], True)

    def test_noise_lines_do_not_block_verified(self):
        """M1：远端 stdout 混入 Lmod 噪声不能把"校验通过"变成"未校验/失败"。"""
        diagnostics, verified = evaluate_download_verification(
            {"OUTCAR": "a" * 64},
            {"OUTCAR": "a" * 64},
            verify=True,
            noise=["已忽略 sha256sum 输出中的噪声行：Lmod: loaded intel/2024"],
        )
        assert verified is True
        assert any("Lmod" in item for item in diagnostics)

    def test_hash_mismatch_is_not_verified(self):
        diagnostics, verified = evaluate_download_verification(
            {"OUTCAR": "a" * 64}, {"OUTCAR": "b" * 64}, verify=True
        )
        assert verified is False
        assert any("哈希不匹配" in item for item in diagnostics)

    def test_sha256sum_command_unavailable_is_not_verified(self):
        """修前：命令失败只写一条不含"不完整"的诊断 → verified=True（假"校验通过"）。"""
        diagnostics, verified = evaluate_download_verification(
            {"OUTCAR": "a" * 64},
            {"OUTCAR": None},
            verify=True,
            tool_error="sha256sum 命令不可用（exit=127）：command not found",
        )
        assert verified is False
        assert any("校验手段不可用" in item for item in diagnostics)

    def test_missing_remote_file_is_classified_as_missing_artifact(self):
        """文件缺失要说"产物未生成/未拉回"，不能混成"sha256sum 执行失败"。"""
        diagnostics, verified = evaluate_download_verification(
            {"OUTCAR": "a" * 64}, {}, verify=True
        )
        assert verified is False
        assert any("远端缺失" in item and "产物未生成" in item for item in diagnostics)
        assert not any("校验手段不可用" in item for item in diagnostics)
        assert not any("执行失败" in item for item in diagnostics)

    def test_download_failed_file_is_not_verified(self):
        diagnostics, verified = evaluate_download_verification({"OUTCAR": None}, {}, verify=True)
        assert verified is False
        assert any("未下载成功" in item for item in diagnostics)

    def test_partial_missing_keeps_matching_files_verified_info(self):
        """OUTCAR 哈希匹配、可选文件 CHGCAR 缺失：整批未校验，但分类要准确。"""
        diagnostics, verified = evaluate_download_verification(
            {"OUTCAR": "a" * 64, "CHGCAR": None},
            {"OUTCAR": "a" * 64},
            verify=True,
            noise=["远端 sha256sum 退出码非零（exit=1，部分文件缺失/不可读）"],
        )
        assert verified is False
        assert any("CHGCAR" in item and "产物未生成" in item for item in diagnostics)
        assert not any("校验手段不可用" in item for item in diagnostics)
        assert not any("执行失败" in item for item in diagnostics)

    def test_hash_error_reports_which_file_could_not_be_hashed(self):
        diagnostics, verified = evaluate_download_verification(
            {"OUTCAR": "a" * 64},
            {"OUTCAR": None},
            verify=True,
            hash_errors={"OUTCAR": "OSError: SFTP 读失败"},
        )
        assert verified is False
        assert any("拿不到远端哈希" in item and "OSError" in item for item in diagnostics)

    def test_verify_false_and_empty_are_never_verified(self):
        assert evaluate_download_verification({"A": "a" * 64}, {"A": "a" * 64}, verify=False) == (
            [],
            False,
        )
        assert evaluate_download_verification({}, {}, verify=True) == ([], False)


class TestUploadVerificationConclusion:
    """上传校验的失败原因：只有"不一致/缺哈希/手段不可用"三类，噪声不算。"""

    def test_noise_lines_alone_do_not_fail_upload(self):
        diagnostics, failures = evaluate_upload_verification(
            {"INCAR": "a" * 64},
            {"INCAR": "a" * 64},
            noise=["已忽略 sha256sum 输出中的噪声行：Lmod: loaded intel/2024"],
        )
        assert failures == []
        assert any("Lmod" in item for item in diagnostics)

    def test_missing_hash_is_reported_as_missing_not_mismatch(self):
        _, failures = evaluate_upload_verification({"INCAR": "a" * 64}, {})
        assert len(failures) == 1
        assert "缺哈希" in failures[0]
        assert "不一致" not in failures[0]

    def test_hash_mismatch_is_reported_as_mismatch(self):
        _, failures = evaluate_upload_verification({"INCAR": "a" * 64}, {"INCAR": "b" * 64})
        assert len(failures) == 1
        assert "哈希不一致" in failures[0]

    def test_tool_unavailable_is_its_own_category(self):
        _, failures = evaluate_upload_verification(
            {"INCAR": "a" * 64},
            {},
            tool_error="sha256sum 命令不可用（exit=127）：command not found",
        )
        assert len(failures) == 1
        assert "校验手段不可用" in failures[0]

    def test_tool_error_detection(self):
        assert sha256sum_tool_error(0, "", parsed_any=True) is None
        assert "不可用" in (
            sha256sum_tool_error(127, "sha256sum: command not found", parsed_any=False) or ""
        )
        assert "不可用" in (
            sha256sum_tool_error(1, "'sha256sum' is not recognized as a command", parsed_any=False)
            or ""
        )
        # exit=1 且没有输出 = 通常是文件缺失（不是命令不可用），返回 None 交逐文件分类
        assert sha256sum_tool_error(1, "sha256sum: INCAR: No such file", parsed_any=False) is None


# ---------------------------------------------------------------------------
# 系统 ssh 后端的下载链路（假 run + 假 scp 进程）
# ---------------------------------------------------------------------------


def _install_fake_download(
    monkeypatch: pytest.MonkeyPatch,
    transport: SSHTransport,
    *,
    remote_stdout: str = "",
    remote_exit_code: int = 0,
    remote_stderr: str = "",
    local_content: bytes | None = None,
    local_contents: dict[str, bytes] | None = None,
    missing: tuple[str, ...] = (),
    scp_exit_code: int = 0,
    scp_stderr: bytes = b"",
) -> dict[str, Any]:
    """把 remote sha256sum 与 scp 子进程都换成假的（不联网、不跑真 scp）。"""
    seen: dict[str, Any] = {}
    contents = dict(local_contents or {})
    if local_content is not None:
        contents["*"] = local_content

    def fake_run(command: str, options: Any = None, *, timeout: float | None = None) -> Any:
        seen["command"] = command
        return CommandResult(
            command=command,
            exit_code=remote_exit_code,
            stdout=remote_stdout,
            stderr=remote_stderr,
        )

    def fake_scp(argv: list[str], **kwargs: Any) -> Any:
        seen["scp_argv"] = list(argv)
        remote_spec = argv[-2]
        name = remote_spec.split(":")[-1].rsplit("/", 1)[-1]
        if name in missing:
            return SimpleNamespace(
                returncode=1,
                stderr=f"scp: {remote_spec}: No such file or directory".encode(),
            )
        if scp_exit_code != 0:
            return SimpleNamespace(returncode=scp_exit_code, stderr=scp_stderr)
        Path(argv[-1]).write_bytes(contents.get(name, contents.get("*", b"")))
        return SimpleNamespace(returncode=scp_exit_code, stderr=scp_stderr)

    transport.run = fake_run  # type: ignore[method-assign]
    monkeypatch.setattr(transport_module.subprocess, "run", fake_scp)
    return seen


class TestSystemDownloadVerification:
    def test_matching_hashes_mark_verified_and_argv_has_port(self, monkeypatch, tmp_path):
        payload = b"OUTCAR content\n"
        digest = hashlib.sha256(payload).hexdigest()
        transport = make_transport(port=2222)
        seen = _install_fake_download(
            monkeypatch,
            transport,
            remote_stdout=f"{digest}  OUTCAR\n",
            local_content=payload,
        )
        report = transport.download_files("/runs/x", ["OUTCAR"], tmp_path / "out")
        assert report.verified is True
        assert report.files == {"OUTCAR": len(payload)}
        assert report.hashes["OUTCAR"] == digest
        # PL-5：scp 实际 argv 里端口是 -P 2222，且没有游离的 2222
        argv = seen["scp_argv"]
        assert argv[argv.index("-P") + 1] == "2222"
        assert argv.count("2222") == 1

    def test_sha256sum_failure_does_not_report_verified(self, monkeypatch, tmp_path):
        """修前：远端 sha256sum 失败只写"无法校验"诊断（不含"不完整"）→ verified=True。"""
        transport = make_transport()
        _install_fake_download(
            monkeypatch,
            transport,
            remote_stdout="",
            remote_exit_code=127,
            remote_stderr="sha256sum: command not found",
            local_content=b"whatever\n",
        )
        report = transport.download_files("/runs/x", ["OUTCAR"], tmp_path / "out")
        assert report.verified is False
        assert any("校验手段不可用" in item for item in report.diagnostics)
        assert not any("执行失败" in item for item in report.diagnostics)

    def test_noise_stdout_is_ignored_not_treated_as_failure(self, monkeypatch, tmp_path):
        """M1：stdout 混入 Lmod 行时，哈希仍能解析 → verified=True，噪声只进诊断。"""
        payload = b"OUTCAR content\n"
        digest = hashlib.sha256(payload).hexdigest()
        transport = make_transport()
        _install_fake_download(
            monkeypatch,
            transport,
            remote_stdout=f"Lmod: loaded intel/2024\n{digest}  OUTCAR\n",
            local_content=payload,
        )
        report = transport.download_files("/runs/x", ["OUTCAR"], tmp_path / "out")
        assert report.verified is True
        assert any("Lmod" in item for item in report.diagnostics)

    def test_partial_missing_classified_as_artifact_not_tool_failure(self, monkeypatch, tmp_path):
        """OUTCAR 哈希匹配、可选文件 CHGCAR 缺失：诊断说"产物未生成/未拉回"，不谎报执行失败。"""
        payload = b"OUTCAR content\n"
        digest = hashlib.sha256(payload).hexdigest()
        transport = make_transport()
        _install_fake_download(
            monkeypatch,
            transport,
            remote_stdout=f"{digest}  OUTCAR\n",
            remote_exit_code=1,
            remote_stderr="sha256sum: CHGCAR: No such file or directory",
            local_contents={"OUTCAR": payload},
            missing=("CHGCAR",),
        )
        report = transport.download_files("/runs/x", ["OUTCAR", "CHGCAR"], tmp_path / "out")
        assert report.verified is False
        assert "OUTCAR" in report.files
        assert "CHGCAR" not in report.files
        assert any("CHGCAR" in item and "产物未生成" in item for item in report.diagnostics)
        assert not any("校验手段不可用" in item for item in report.diagnostics)
        assert not any("执行失败" in item for item in report.diagnostics)

    def test_hash_mismatch_does_not_report_verified(self, monkeypatch, tmp_path):
        remote_digest = hashlib.sha256(b"remote version").hexdigest()
        transport = make_transport()
        _install_fake_download(
            monkeypatch,
            transport,
            remote_stdout=f"{remote_digest}  OUTCAR\n",
            local_content=b"corrupted during transfer",
        )
        report = transport.download_files("/runs/x", ["OUTCAR"], tmp_path / "out")
        assert report.verified is False
        assert any("哈希不匹配" in item for item in report.diagnostics)

    def test_missing_remote_file_does_not_report_verified(self, monkeypatch, tmp_path):
        """修前：远端文件缺失只 append"远端不存在（跳过）"→ verified=True。"""
        transport = make_transport()
        _install_fake_download(
            monkeypatch,
            transport,
            remote_stdout="",
            scp_exit_code=1,
            scp_stderr=b"scp: /runs/x/OUTCAR: No such file or directory",
        )
        report = transport.download_files("/runs/x", ["OUTCAR"], tmp_path / "out")
        assert report.verified is False
        assert "OUTCAR" not in report.files
        assert any("远端不存在" in item for item in report.diagnostics)

    def test_unparsable_sha256sum_output_does_not_report_verified(self, monkeypatch, tmp_path):
        payload = b"OUTCAR\n"
        transport = make_transport()
        _install_fake_download(
            monkeypatch,
            transport,
            remote_stdout="SHA256 (OUTCAR) = deadbeef\n",  # BSD 格式
            local_content=payload,
        )
        report = transport.download_files("/runs/x", ["OUTCAR"], tmp_path / "out")
        assert report.verified is False
        # 噪声进诊断；整段输出没有可解析哈希 → 判"校验手段不可用"（不是"哈希不一致"）
        assert any("噪声行" in item for item in report.diagnostics)
        assert any("校验手段不可用" in item for item in report.diagnostics)
        assert not any("哈希不一致" in item for item in report.diagnostics)


# ---------------------------------------------------------------------------
# PL-8：strict_host_key_checking=true 时 known_hosts 缺失必须失败闭合
# ---------------------------------------------------------------------------


class TestStrictKnownHosts:
    def test_strict_missing_default_file_fails_closed(self, tmp_path):
        """修前：返回 None → asyncssh 静默关闭主机密钥校验（与配置语义相反）。"""
        with pytest.raises(PlatformError) as excinfo:
            resolve_known_hosts(make_config(), home=tmp_path)
        message = str(excinfo.value)
        assert "strict_host_key_checking" in message
        assert "ssh-keyscan" in message
        assert "known_hosts" in message
        # 补救命令要用**实际解析出的路径**，不能固定写 ~/.ssh/known_hosts
        assert f">> {tmp_path / '.ssh' / 'known_hosts'}" in message

    def test_strict_empty_known_hosts_file_fails_closed(self, tmp_path):
        ssh_dir = tmp_path / ".ssh"
        ssh_dir.mkdir()
        (ssh_dir / "known_hosts").write_text("\n\n", encoding="utf-8")
        with pytest.raises(PlatformError) as excinfo:
            resolve_known_hosts(make_config(), home=tmp_path)
        assert "内容为空" in str(excinfo.value)

    def test_strict_existing_configured_file_returns_path(self, tmp_path):
        known_hosts = tmp_path / "known_hosts"
        known_hosts.write_text("cluster.example ssh-rsa AAAA\n", encoding="utf-8")
        resolved = resolve_known_hosts(make_config(known_hosts=str(known_hosts)), home=tmp_path)
        assert resolved == str(known_hosts)

    def test_strict_uses_default_home_known_hosts_when_present(self, tmp_path):
        ssh_dir = tmp_path / ".ssh"
        ssh_dir.mkdir()
        known_hosts = ssh_dir / "known_hosts"
        known_hosts.write_text("cluster.example ssh-ed25519 AAAA\n", encoding="utf-8")
        assert resolve_known_hosts(make_config(), home=tmp_path) == str(known_hosts)

    def test_configured_known_hosts_missing_fails_closed(self, tmp_path):
        with pytest.raises(PlatformError) as excinfo:
            resolve_known_hosts(make_config(known_hosts=str(tmp_path / "nope")), home=tmp_path)
        assert "不存在" in str(excinfo.value)
        # 报错里给的是配置路径本身，方便直接复制补救命令
        assert f">> {tmp_path / 'nope'}" in str(excinfo.value)

    def test_configured_known_hosts_that_is_a_directory_is_reported_as_directory(self, tmp_path):
        directory = tmp_path / "known_hosts_dir"
        directory.mkdir()
        with pytest.raises(PlatformError) as excinfo:
            resolve_known_hosts(make_config(known_hosts=str(directory)), home=tmp_path)
        message = str(excinfo.value)
        assert "是目录" in message
        assert "需要指向文件" in message
        assert "不存在" not in message

    def test_relative_known_hosts_is_resolved_against_cwd(self, tmp_path, monkeypatch):
        """相对路径按**进程当前工作目录**解析（docstring 里必须写清）。"""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "known_hosts").write_text("cluster.example ssh-rsa AAAA\n", encoding="utf-8")
        assert resolve_known_hosts(make_config(known_hosts="known_hosts"), home=tmp_path) == (
            "known_hosts"
        )
        doc = resolve_known_hosts.__doc__ or ""
        assert "当前工作目录" in doc

    def test_explicitly_disabled_returns_none_and_risk_is_documented(self, tmp_path):
        """只有显式关闭才允许跳过校验；``None`` 的"关闭校验"风险必须写进 docstring。"""
        assert (
            resolve_known_hosts(make_config(strict_host_key_checking=False), home=tmp_path) is None
        )
        doc = AsyncSSHTransport._known_hosts.__doc__ or ""
        assert "中间人" in doc
        assert "关闭主机密钥校验" in doc

    def test_connect_passes_resolved_known_hosts_path(self, tmp_path, monkeypatch):
        known_hosts = tmp_path / "known_hosts"
        known_hosts.write_text("cluster.example ssh-rsa AAAA\n", encoding="utf-8")
        transport = AsyncSSHTransport(
            make_config(known_hosts=str(known_hosts)), platform_name="test"
        )
        monkeypatch.setattr(transport, "_client_keys", lambda: [])
        captured: dict[str, Any] = {}

        async def fake_connect(host: str, **kwargs: Any) -> Any:
            captured.update(kwargs)
            captured["host"] = host
            raise RuntimeError("测试里不建真连接")

        monkeypatch.setattr(asyncssh, "connect", fake_connect)
        with pytest.raises(PlatformError):
            transport.run("echo hi", timeout=5)
        assert captured["known_hosts"] == str(known_hosts)

    def test_connect_strict_without_known_hosts_raises_before_network(self, monkeypatch, tmp_path):
        # 把"家目录"指到空目录：默认的 ~/.ssh/known_hosts 一定不存在
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        transport = AsyncSSHTransport(make_config(), platform_name="test")
        monkeypatch.setattr(transport, "_client_keys", lambda: [])
        called = False

        async def fake_connect(host: str, **kwargs: Any) -> Any:
            nonlocal called
            called = True
            raise AssertionError("不允许在 known_hosts 判定失败后继续建连")

        monkeypatch.setattr(asyncssh, "connect", fake_connect)
        with pytest.raises(PlatformError) as excinfo:
            transport.run("echo hi", timeout=5)
        assert "ssh-keyscan" in str(excinfo.value)
        assert called is False

    def test_connect_explicitly_disabled_passes_none(self, monkeypatch):
        transport = AsyncSSHTransport(
            make_config(strict_host_key_checking=False), platform_name="test"
        )
        monkeypatch.setattr(transport, "_client_keys", lambda: [])
        captured: dict[str, Any] = {}

        async def fake_connect(host: str, **kwargs: Any) -> Any:
            captured.update(kwargs)
            raise RuntimeError("测试里不建真连接")

        monkeypatch.setattr(asyncssh, "connect", fake_connect)
        with pytest.raises(PlatformError):
            transport.run("echo hi", timeout=5)
        assert captured["known_hosts"] is None


# ---------------------------------------------------------------------------
# 假 SFTP：asyncssh 后端的上传/下载校验走真实代码路径，不建网络
# ---------------------------------------------------------------------------


class _WriteHandle:
    def __init__(self, sftp: _FakeSFTP, path: str) -> None:
        self._sftp = sftp
        self._path = path
        self._buffer = b""

    async def __aenter__(self) -> _WriteHandle:
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        data = bytes(reversed(self._buffer)) if self._sftp.corrupt_writes else self._buffer
        self._sftp.files[self._path] = data
        return False

    async def write(self, data: bytes) -> None:
        self._buffer += bytes(data)


class _ReadHandle:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    async def __aenter__(self) -> _ReadHandle:
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    async def read(self, size: int) -> bytes:
        chunk = self._data[self._pos : self._pos + size]
        self._pos += len(chunk)
        return chunk


class _FakeSFTP:
    """内存里的"远端文件系统"，只实现后端用到的 SFTP 子集。"""

    def __init__(
        self,
        *,
        corrupt_writes: bool = False,
        corrupt_downloads: bool = False,
        fail_hash_reads: bool = False,
    ) -> None:
        self.files: dict[str, bytes] = {}
        self.corrupt_writes = corrupt_writes
        self.corrupt_downloads = corrupt_downloads
        self.fail_hash_reads = fail_hash_reads
        self.hash_reads: list[str] = []

    async def makedirs(self, path: str, exist_ok: bool = False) -> None:
        del path, exist_ok

    def open(self, path: str, mode: str) -> Any:
        if mode.startswith("r"):
            self.hash_reads.append(path)
            if self.fail_hash_reads:
                raise OSError("SFTP 读远端失败（模拟断网）")
            if path not in self.files:
                raise FileNotFoundError(path)
            return _ReadHandle(self.files[path])
        return _WriteHandle(self, path)

    async def stat(self, path: str) -> Any:
        if path not in self.files:
            raise FileNotFoundError(path)
        return SimpleNamespace(size=len(self.files[path]))

    async def get(self, remote: str, local: str) -> None:
        if remote not in self.files:
            raise FileNotFoundError(remote)
        data = self.files[remote]
        if self.corrupt_downloads:
            data = bytes(reversed(data))
        Path(local).write_bytes(data)


class _FakeSFTPContext:
    def __init__(self, sftp: _FakeSFTP) -> None:
        self._sftp = sftp

    async def __aenter__(self) -> _FakeSFTP:
        return self._sftp

    async def __aexit__(self, *exc: Any) -> bool:
        return False


class _FakeConnection:
    def __init__(self, sftp: _FakeSFTP) -> None:
        self._sftp = sftp

    async def __aenter__(self) -> _FakeConnection:
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    def start_sftp_client(self) -> _FakeSFTPContext:
        return _FakeSFTPContext(self._sftp)


def make_asyncssh_transport(sftp: _FakeSFTP) -> AsyncSSHTransport:
    transport = AsyncSSHTransport(make_config(), platform_name="test")
    # 跳过真实的 `printf %s "$HOME"` 家目录探测（那会建连）
    transport._home = "/home/alice"

    async def fake_connect() -> _FakeConnection:
        return _FakeConnection(sftp)

    transport._connect = fake_connect  # type: ignore[method-assign]
    return transport


class TestAsyncSSHUploadHashVerify:
    def test_matching_content_hash_is_verified(self, tmp_path):
        """PL-6：修前只比字节数（同长度的损坏内容也会 verified=True）。"""
        payload = {"INCAR": "ENCUT = 400\nISMEAR = 0\n"}
        sftp = _FakeSFTP()
        transport = make_asyncssh_transport(sftp)
        report = transport.upload_files("/runs/step1", payload)
        assert report.verified is True
        assert report.hashes["INCAR"] == hashlib.sha256(payload["INCAR"].encode()).hexdigest()
        assert sftp.files["/runs/step1/INCAR"] == payload["INCAR"].encode()

    def test_same_size_different_content_raises(self, tmp_path):
        """同字节数、内容损坏（旧实现只比 size，会静默放行）→ 必须抛错。"""
        payload = {"INCAR": "ENCUT = 400\n"}
        sftp = _FakeSFTP(corrupt_writes=True)
        transport = make_asyncssh_transport(sftp)
        with pytest.raises(PlatformError) as excinfo:
            transport.upload_files("/runs/step1", payload)
        assert "哈希校验不一致" in str(excinfo.value)
        assert len(sftp.files["/runs/step1/INCAR"]) == len(payload["INCAR"].encode())

    def test_unreadable_remote_hash_is_hard_failure(self):
        """统一策略：上传后拿不到哈希证据 = 硬失败（与系统后端一致），绝不报 True。"""
        sftp = _FakeSFTP(fail_hash_reads=True)
        transport = make_asyncssh_transport(sftp)
        with pytest.raises(PlatformError) as excinfo:
            transport.upload_files("/runs/step1", {"INCAR": "ENCUT = 400\n"})
        assert "无法取得哈希证据" in str(excinfo.value)
        assert "按失败处理" in str(excinfo.value)

    def test_verify_false_skips_hash_readback(self):
        sftp = _FakeSFTP()
        transport = make_asyncssh_transport(sftp)
        report = transport.upload_files("/runs/step1", {"INCAR": "x"}, verify=False)
        assert report.verified is False
        assert sftp.hash_reads == []


class TestAsyncSSHDownloadHashVerify:
    def test_matching_content_hash_is_verified(self, tmp_path):
        sftp = _FakeSFTP()
        sftp.files["/runs/step1/OUTCAR"] = b"OUTCAR content\n"
        transport = make_asyncssh_transport(sftp)
        report = transport.download_files("/runs/step1", ["OUTCAR"], tmp_path / "out")
        assert report.verified is True
        assert (tmp_path / "out" / "OUTCAR").read_bytes() == b"OUTCAR content\n"

    def test_corrupted_download_is_not_verified(self, tmp_path):
        sftp = _FakeSFTP(corrupt_downloads=True)
        sftp.files["/runs/step1/OUTCAR"] = b"remote content\n"
        transport = make_asyncssh_transport(sftp)
        report = transport.download_files("/runs/step1", ["OUTCAR"], tmp_path / "out")
        assert report.verified is False
        assert any("哈希不匹配" in item for item in report.diagnostics)

    def test_missing_remote_file_is_not_verified(self, tmp_path):
        sftp = _FakeSFTP()
        transport = make_asyncssh_transport(sftp)
        report = transport.download_files("/runs/step1", ["OUTCAR"], tmp_path / "out")
        assert report.verified is False
        assert "OUTCAR" not in report.files
        assert any("拉取失败" in item for item in report.diagnostics)

    def test_unreadable_remote_hash_is_not_verified(self, tmp_path):
        """修前：asyncssh 根本不取远端哈希、只要拉取成功就 verified=True。"""
        sftp = _FakeSFTP(fail_hash_reads=True)
        sftp.files["/runs/step1/OUTCAR"] = b"OUTCAR content\n"
        transport = make_asyncssh_transport(sftp)
        report = transport.download_files("/runs/step1", ["OUTCAR"], tmp_path / "out")
        assert report.verified is False
        assert any("拿不到远端哈希" in item for item in report.diagnostics)

    def test_verify_false_is_never_verified(self, tmp_path):
        sftp = _FakeSFTP()
        sftp.files["/runs/step1/OUTCAR"] = b"OUTCAR content\n"
        transport = make_asyncssh_transport(sftp)
        report = transport.download_files("/runs/step1", ["OUTCAR"], tmp_path / "out", verify=False)
        assert report.verified is False
        assert sftp.hash_reads == []


# ---------------------------------------------------------------------------
# 系统 ssh 后端上传校验（假 run）：噪声容忍 + 失败分类（M1 / 统一策略）
# ---------------------------------------------------------------------------


def _install_fake_upload(
    transport: SSHTransport,
    *,
    verify_stdout: str = "",
    verify_exit: int = 0,
    verify_stderr: str = "",
) -> list[str]:
    """上传脚本永远成功；校验用的 ``sha256sum`` 命令按参数返回假结果。"""
    calls: list[str] = []

    def fake_run(command: str, options: Any = None, *, timeout: float | None = None) -> Any:
        calls.append(command)
        if command.startswith("set -e"):
            return CommandResult(command=command, exit_code=0)
        return CommandResult(
            command=command,
            exit_code=verify_exit,
            stdout=verify_stdout,
            stderr=verify_stderr,
        )

    transport.run = fake_run  # type: ignore[method-assign]
    return calls


class TestSystemUploadVerification:
    def test_noise_lines_in_sha256sum_stdout_are_tolerated(self):
        """M1：stdout 混入 ``Lmod: loaded …`` 时，全部哈希匹配仍 verified=True。"""
        digest = hashlib.sha256(b"ENCUT = 400\n").hexdigest()
        transport = make_transport()
        calls = _install_fake_upload(
            transport,
            verify_stdout=f"Lmod: loaded intel/2024\n{digest}  INCAR\n",
        )
        report = transport.upload_files("/runs/step1", {"INCAR": "ENCUT = 400\n"})
        assert report.verified is True
        assert any("Lmod" in item for item in report.diagnostics)
        assert len(calls) == 2  # 上传 + 校验

    def test_noise_plus_missing_hash_is_missing_not_mismatch(self):
        """含噪声但缺某个文件的哈希 → 失败原因写"缺哈希"，不能写"不一致"。"""
        transport = make_transport()
        _install_fake_upload(
            transport,
            verify_stdout=f"Lmod: loaded intel/2024\n{'b' * 64}  POSCAR\n",
        )
        with pytest.raises(PlatformError) as excinfo:
            transport.upload_files("/runs/step1", {"INCAR": "ENCUT = 400\n"})
        message = str(excinfo.value)
        assert "缺哈希" in message
        assert "不一致" not in message

    def test_hash_mismatch_is_reported_as_mismatch(self):
        transport = make_transport()
        _install_fake_upload(transport, verify_stdout=f"{'0' * 64}  INCAR\n")
        with pytest.raises(PlatformError) as excinfo:
            transport.upload_files("/runs/step1", {"INCAR": "ENCUT = 400\n"})
        assert "哈希不一致" in str(excinfo.value)

    def test_sha256sum_unavailable_is_tool_failure_not_mismatch(self):
        """远端没有 sha256sum：失败原因必须是"校验手段不可用"，不能谎报"不一致"。"""
        transport = make_transport()
        _install_fake_upload(
            transport,
            verify_exit=127,
            verify_stderr="sha256sum: command not found",
        )
        with pytest.raises(PlatformError) as excinfo:
            transport.upload_files("/runs/step1", {"INCAR": "ENCUT = 400\n"})
        message = str(excinfo.value)
        assert "校验手段不可用" in message
        assert "不一致" not in message

    def test_verify_false_skips_hash_command(self):
        transport = make_transport()
        calls = _install_fake_upload(transport)
        report = transport.upload_files("/runs/step1", {"INCAR": "x"}, verify=False)
        assert report.verified is False
        assert len(calls) == 1  # 只有上传，没有 sha256sum 校验


def test_upload_without_hash_evidence_is_hard_failure_on_both_backends(monkeypatch, tmp_path):
    """统一策略：上传后拿不到哈希证据 → 两条后端都硬失败（不允许标未校验继续提交）。"""
    system = make_transport()
    _install_fake_upload(system, verify_exit=127, verify_stderr="sha256sum: command not found")
    with pytest.raises(PlatformError):
        system.upload_files("/runs/step1", {"INCAR": "ENCUT = 400\n"})

    sftp = _FakeSFTP(fail_hash_reads=True)
    asyncssh_transport = make_asyncssh_transport(sftp)
    with pytest.raises(PlatformError):
        asyncssh_transport.upload_files("/runs/step1", {"INCAR": "ENCUT = 400\n"})
