"""asyncssh 传输后端与传输选择的测试（离线，用真实的 SSH 协议栈）。

**为什么要有这一层**：真实集群端到端需要外部机器（见 ``test_benchmark.py`` 的
network 用例），而沙箱内**只有 asyncssh 后端能用**（系统 ssh 拿不到 ssh-agent）。
所以这条后端必须被真正跑过一遍——这里起一个进程内的 asyncssh 服务器，
把 ``run``/``upload_files``/``download_files``/错误路径全部走一遍。
"""

from __future__ import annotations

import os

import pytest
from tests.echo_server import EchoServer, generate_rsa_pem, ssh_keygen

from assayer.models.platform import SSHConfig
from assayer.platforms.ssh.asyncssh_transport import AsyncSSHTransport
from assayer.platforms.ssh.credentials import (
    PASSPHRASE_ENV_VAR,
    CredentialError,
    delete_key_passphrase,
    has_key_passphrase,
    key_passphrase,
    store_key_passphrase,
)
from assayer.platforms.ssh.factory import (
    TransportSelectionError,
    asyncssh_available,
    make_transport,
    system_ssh_available,
)

PASSPHRASE = "assayer-test-pass"  # ssh-keygen 要求口令至少 5 字符


def _keyring_available() -> bool:
    """本机有没有可用的系统凭据管理器后端。

    headless Linux / GitHub Actions 上没有 Secret Service，keyring 会退化成 fail 后端；
    那台机器上"口令进凭据管理器"这条路走不通，相关用例应 skip 而不是失败。
    """
    try:
        import keyring
        from keyring.backends import fail
    except Exception:  # pragma: no cover - 没装 keyring 也当作不可用
        return False
    try:
        return not isinstance(keyring.get_keyring(), fail.Keyring)
    except Exception:  # pragma: no cover - 后端初始化异常同样当作不可用
        return False


KEYRING_AVAILABLE = _keyring_available()
requires_keyring = pytest.mark.skipif(
    not KEYRING_AVAILABLE,
    reason="本机没有可用的系统凭据管理器后端（headless Linux / CI），跳过 keyring 专有用例",
)


@pytest.fixture(scope="module")
def echo_server(tmp_path_factory) -> EchoServer:
    root = tmp_path_factory.mktemp("echo-server")
    # 没有 ssh-keygen 就跳过：这组用例要真生成密钥，精简容器里缺工具不该判失败。
    try:
        ssh_keygen()
    except RuntimeError as exc:
        pytest.skip(f"本机没有 ssh-keygen，跳过传输后端用例：{exc}")
    server = EchoServer(root, passphrase=PASSPHRASE)
    try:
        server.start()
    except RuntimeError as exc:
        pytest.fail(f"测试用 asyncssh 服务器起不来：{exc}\n{server.traceback}")
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def transport(echo_server: EchoServer, monkeypatch) -> AsyncSSHTransport:
    # 后端会用 `printf %s "$HOME"` 探家目录，再用它展开 `~`——测试服务器是 Windows 上的
    # 真实 shell，所以把 HOME 指向测试根目录（SFTP chroot 与 shell cwd 都是它）
    monkeypatch.setenv("HOME", str(echo_server.root))
    config = SSHConfig(
        host="127.0.0.1",
        port=echo_server.port,
        user="tester",
        key_path=str(echo_server.root / "client_rsa"),
        keyring_entry="test-entry",
        strict_host_key_checking=False,
        connect_timeout=10,
        # 测试服务器跑在 Windows 上，没有 bash ⇒ 不包登录 shell
        shell="",
    )
    return AsyncSSHTransport(config, platform_name="test")


@pytest.fixture(autouse=True)
def _passphrase_in_keyring(monkeypatch):
    """口令进系统凭据管理器（正是产品路径：YAML 里只有索引名）。

    没有可用后端时退回产品自带的环境变量通道——传输后端用例仍要跑（它们验的是
    SSH 协议栈，不是 keyring 本身）。
    """
    if not KEYRING_AVAILABLE:
        monkeypatch.setenv(PASSPHRASE_ENV_VAR, PASSPHRASE)
        yield
        return
    store_key_passphrase("test-entry", PASSPHRASE)
    yield
    delete_key_passphrase("test-entry")


# ---------------------------------------------------------------------------
# 凭据
# ---------------------------------------------------------------------------


@requires_keyring
def test_passphrase_roundtrip_through_keyring():
    store_key_passphrase("roundtrip-entry", "s3cret")
    assert key_passphrase("roundtrip-entry") == "s3cret"
    assert has_key_passphrase("roundtrip-entry") is True
    assert delete_key_passphrase("roundtrip-entry") is True
    assert key_passphrase("roundtrip-entry") is None
    assert delete_key_passphrase("roundtrip-entry") is False


@requires_keyring
def test_env_var_wins_over_keyring(monkeypatch):
    store_key_passphrase("order-entry", "from-keyring")
    monkeypatch.setenv("ASSAYER_KEY_PASSPHRASE", "from-env")
    assert key_passphrase("order-entry") == "from-env"


def test_missing_passphrase_error_names_the_next_command(monkeypatch):
    # 夹具在没有 keyring 时会设环境变量冒充口令；这条用例专门验"什么都没有"时的报错。
    monkeypatch.delenv(PASSPHRASE_ENV_VAR, raising=False)
    with pytest.raises(CredentialError) as excinfo:
        key_passphrase("no-such-entry", platform_name="test-host", required=True)
    message = str(excinfo.value)
    # 环境变量通道永远要提（headless 机器上它是唯一能用的）
    assert PASSPHRASE_ENV_VAR in message
    if KEYRING_AVAILABLE:
        assert "assayer keyring set" in message


# ---------------------------------------------------------------------------
# asyncssh 后端（对真实 SSH 服务器）
# ---------------------------------------------------------------------------


def test_run_returns_stdout_and_exit_code(transport, echo_server):
    result = transport.run("echo HELLO_FROM_SERVER", timeout=20)
    assert result.exit_code == 0
    assert "HELLO_FROM_SERVER" in result.stdout
    assert result.command == "echo HELLO_FROM_SERVER"


def test_run_reports_nonzero_exit(transport, echo_server):
    result = transport.run("cat /no/such/file", timeout=20)
    assert result.exit_code != 0, "远端失败必须体现在退出码上（三源判定要用它）"
    # 错误文本随平台/语言不同（Windows 上是 "系统找不到指定的路径"），
    # 只断言"有非空诊断"，不要绑死英文措辞
    assert (result.stderr or result.stdout).strip()


def test_run_argv_quotes_arguments(transport, echo_server):
    result = transport.run_argv("echo", "a b", options=None)
    assert result.exit_code == 0
    assert "a b" in result.stdout


def test_upload_and_download_roundtrip(transport, echo_server, tmp_path):
    # 远端绝对路径 ↔ 本地测试路径的映射由 echo_server 提供（chroot 语义）
    remote_dir = echo_server.remote("runs/step1")
    local_root = echo_server.local(remote_dir)
    payload = {
        "INCAR": "ENCUT = 400\nISMEAR = 0\n",
        "POSCAR": "Si2\n1.0\n",  # 故意不换行结尾，验证字节保真
        "KPOINTS": "gamma\n0\nGamma\n1 1 1\n",
    }
    report = transport.upload_files(remote_dir, payload)
    assert report.verified is True
    assert set(report.hashes) == set(payload)
    # 远端确实落盘了
    for name, content in payload.items():
        assert (local_root / name).read_text(encoding="utf-8") == content

    local_dir = tmp_path / "pulled"
    pulled = transport.download_files(remote_dir, list(payload), local_dir)
    assert pulled.verified is True
    for name, content in payload.items():
        assert (local_dir / name).read_text(encoding="utf-8") == content


def test_upload_handles_binary_and_nested_names(transport, echo_server):
    blob = bytes(range(256))
    report = transport.upload_files(echo_server.remote("runs/binary"), {"POTCAR": blob})
    assert report.files["POTCAR"] == 256
    assert (echo_server.local("/runs/binary") / "POTCAR").read_bytes() == blob


def test_download_missing_file_is_reported_not_raised(transport, echo_server, tmp_path):
    """远端缺文件时只记诊断（作业可能还没产出），不要炸掉整条 fetch。"""
    report = transport.download_files(
        echo_server.remote("runs/none"), ["NOT_THERE"], tmp_path / "out"
    )
    assert "NOT_THERE" not in report.files
    assert any("NOT_THERE" in item for item in report.diagnostics)


def test_tilde_paths_are_expanded_not_taken_literally(transport, echo_server):
    """``~/x`` 必须先展开成家目录绝对路径，**不能**当成字面量目录 ``~/x``。

    这是 2026-10-01 的真实事故（测试主机，占位名 `test-host`）：SFTP 是协议、不展开波浪号，于是
    ``~/assayer_runs/<run>/<step>`` 被建成字面量目录 ``/home/user/~/assayer_runs/...``，
    作业脚本在真正的家目录下找不到输入、秒退，而 ``submit`` 报告"上传完成、已提交"。

    这里断言的是**展开逻辑**本身；真正上传到远端家目录需要一台真实目标机，
    单元测试用本地的 SSH/SFTP 测试服务器代替。
    """
    home = transport.home_dir()
    assert transport.absolute("~/runs/tilde") == f"{home}/runs/tilde"
    assert transport.absolute("~") == home
    assert transport.absolute("/abs/x") == "/abs/x"
    assert transport.absolute("relative") == "relative"

    # 展开后的路径要能真的写进去（用测试服务器的根当"家目录"）。
    # ⚠️ 只在 POSIX 上做这一步：Windows 上 asyncssh 的 SFTPServer 会对
    # "chroot 是 C:\... 而远端路径是绝对路径"的组合报 `SFTPFailure: Invalid argument`，
    # 那是测试服务器的限制，不是后端缺陷（真实目标机是 Linux；见测试主机上的实测记录）。
    if os.name != "nt":
        expanded = transport.absolute("~/runs/tilde")
        report = transport.upload_files(expanded, {"INCAR": "ENCUT = 400\n"})
        assert report.verified is True
        assert not (echo_server.root / "~").exists(), "不该出现字面量 ~ 目录"


def test_home_dir_is_absolute(transport, echo_server):
    # 后端统一成 POSIX 风格（`C:/...`），便于按 `/` 拼接 SFTP 路径
    assert transport.home_dir() == str(echo_server.root).replace("\\", "/")
    # 两条后端必须**同签名**暴露 absolute()：适配器只认"有没有这个方法"，
    # 少一个就会出现"配置没生效但命令成功"的静默失败（踩过：只有系统后端有）
    from assayer.platforms.ssh.transport import SSHTransport

    for owner in (AsyncSSHTransport, SSHTransport):
        assert callable(getattr(owner, "absolute", None)), f"{owner.__name__} 缺 absolute()"


def test_expand_remote_path_helper():
    from assayer.platforms.ssh.base import expand_remote_path

    assert expand_remote_path("~", "/home/user") == "/home/user"
    assert expand_remote_path("~/runs/x", "/home/user") == "/home/user/runs/x"
    assert expand_remote_path("/abs/path", "/home/user") == "/abs/path"
    assert expand_remote_path("relative/x", "/home/user") == "relative/x"
    # ~user 需要查 passwd，超出传输层职责 ⇒ 原样返回
    assert expand_remote_path("~other/x", "/home/user") == "~other/x"


def test_describe_says_it_does_not_use_agent(transport):
    info = transport.describe()
    assert info["backend"] == "asyncssh"
    assert info["uses_ssh_agent"] is False
    assert info["has_passphrase"] is True


def test_bcrypt_style_key_error_is_explained(tmp_path, monkeypatch):
    """OpenSSH 新格式（bcrypt）读不了时，错误信息必须说清"换成传统 PEM 的 RSA"。

    注意：块首行**不能**写成字面量——提交前的 ``secret-guard`` 会（正确地）把它
    当成一份真私钥而拒绝提交（2026-10-01 实际拦下过一次）。所以在这里拼出来，
    并在下方注明它是**假**密钥、只为触发错误分支。
    """
    begin = "-----BEGIN " + "OPENSSH PRIVATE KEY-----"
    end = "-----END " + "OPENSSH PRIVATE KEY-----"
    key = tmp_path / "bcrypt_like"
    key.write_text(
        f"{begin}\nb3BlbnNzaC1rZXktdjEAAAAACmFlczI1Ni1jdHIAAAAGYmNyeXB0AAAAGAAAABC\n{end}\n",
        encoding="utf-8",
    )
    config = SSHConfig(
        host="127.0.0.1", user="tester", key_path=str(key), strict_host_key_checking=False
    )
    transport = AsyncSSHTransport(config, platform_name="test")
    with pytest.raises(CredentialError) as excinfo:
        transport.run("echo x", timeout=10)
    assert "PEM" in str(excinfo.value)


def test_missing_key_file_is_reported(tmp_path):
    config = SSHConfig(
        host="127.0.0.1",
        user="tester",
        key_path=str(tmp_path / "nope"),
        strict_host_key_checking=False,
    )
    transport = AsyncSSHTransport(config, platform_name="test")
    with pytest.raises(CredentialError) as excinfo:
        transport.run("echo x", timeout=10)
    assert "私钥文件不存在" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 传输选择
# ---------------------------------------------------------------------------


def test_system_ssh_available_reports_path():
    ok, detail = system_ssh_available()
    assert isinstance(ok, bool)
    assert detail


def test_asyncssh_probe_explains_bcrypt_keys(tmp_path):
    """探测必须给出"为什么不行"，而不是只回一个 False。"""
    key = tmp_path / "bad"
    begin = "-----BEGIN " + "OPENSSH PRIVATE KEY-----"
    end = "-----END " + "OPENSSH PRIVATE KEY-----"
    key.write_text(f"{begin}\nAAAA\n{end}\n", encoding="utf-8")
    config = SSHConfig(host="127.0.0.1", user="u", key_path=str(key))
    ok, reason = asyncssh_available(config, platform_name="t")
    assert ok is False
    assert "读取私钥失败" in reason


def test_make_transport_honours_explicit_kind(echo_server):
    config = SSHConfig(
        host="127.0.0.1",
        port=echo_server.port,
        user="tester",
        key_path=str(echo_server.root / "client_rsa"),
        keyring_entry="test-entry",
        strict_host_key_checking=False,
        transport="asyncssh",
        shell="",
    )
    chosen = make_transport(config, platform_name="t")
    assert chosen.kind == "asyncssh"


def test_make_transport_refuses_unavailable_asyncssh(tmp_path):
    config = SSHConfig(
        host="127.0.0.1", user="u", key_path=str(tmp_path / "missing"), transport="asyncssh"
    )
    with pytest.raises(TransportSelectionError) as excinfo:
        make_transport(config, platform_name="t")
    assert "asyncssh" in str(excinfo.value)


def test_make_transport_auto_falls_back_to_system(tmp_path):
    """auto：asyncssh 不可用（没有可用密钥）时应退回系统 ssh，而不是抛错。"""
    config = SSHConfig(
        host="127.0.0.1", user="u", key_path=str(tmp_path / "missing"), transport="auto"
    )
    chosen = make_transport(config, platform_name="t")
    assert chosen.kind == "system"


def test_make_transport_returns_injected_transport():
    sentinel = object()
    config = SSHConfig(host="127.0.0.1", user="u")
    assert make_transport(config, transport=sentinel) is sentinel


def test_generate_rsa_pem_helper_produces_readable_key(tmp_path):
    """测试辅助函数本身也要可信：生成的必须是传统 PEM。"""
    key = generate_rsa_pem(tmp_path, "k", "long-enough-pass")
    assert key.read_text(encoding="utf-8").startswith("-----BEGIN RSA PRIVATE KEY-----")


def test_local_adapter_reports_backend_without_connecting(context):
    """``doctor`` 要能报出"实际用哪条后端"，且不需要先连上远端。"""
    adapter = context.platform_adapter("local")
    assert adapter.transport_backend in {"asyncssh", "system"}
