"""M-5 回归：容器「镜像形态」与「运行时类型」是两个正交维度。

缺陷：``ContainerConfig.is_sif`` 名字说"镜像是不是 ``.sif`` 文件"，实现却是
``runtime in ("apptainer", "singularity")``；``container_presence_command`` 据此
对 apptainer 的**所有**镜像做 ``test -e``。于是内置文档明确支持的
``runtime: apptainer`` + ``image: docker://ubuntu:24.04`` 被当成"宿主机文件不存在"
→ ``doctor`` 报 FAIL → ``submit`` 直接拒绝（``submit.py`` 里 ``container_probe.ok``
是提交闸门）。

修法：探测按 :attr:`ContainerConfig.image_is_file` 分支（文件才 ``test -e``；URI 交给
运行时/首跑），并把"运行时类型"的语义搬到 ``apptainer_like``；``is_sif`` 按后缀
判定镜像形态。本文件钉住这三件事，以及 singularity 旧配置不回归。
"""

from __future__ import annotations

import pytest

from assayer.models.platform import ContainerConfig
from assayer.platforms.base import CommandResult
from assayer.platforms.container import (
    container_digest_command,
    container_prefix,
    container_presence_command,
    container_version_command,
)
from assayer.platforms.registry import create_adapter

#: 一个"看起来像"的 .sif 内容哈希（用例只关心形状与比较逻辑）
_DIGEST = "a" * 64


class ScriptedTransport:
    """按命令内容返回可控结果的假远端（不连任何主机，记录每条命令）。"""

    def __init__(self, handler) -> None:
        self.commands: list[str] = []
        self._handler = handler

    def absolute(self, path: str) -> str:
        return path if path.startswith("/") else f"/remote/{path}"

    def run(self, command: str, timeout: float | None = None) -> CommandResult:
        self.commands.append(command)
        return self._handler(command)


def _handler(
    *,
    runtime_version: str = "1.3.6",
    presence_ok: bool = True,
    digest: str | None = _DIGEST,
):
    """容器探测命令的答案：版本 / 存在性 / 内容哈希。"""

    def handle(command: str) -> CommandResult:
        if "echo image-ok" in command:
            return CommandResult(
                command=command,
                exit_code=0 if presence_ok else 1,
                stdout="image-ok" if presence_ok else "",
                stderr="" if presence_ok else "No such image",
            )
        if "version" in command:
            return CommandResult(command=command, exit_code=0, stdout=runtime_version)
        if command.startswith("sha256sum"):
            if digest is None:
                return CommandResult(command=command, exit_code=1, stderr="no such file")
            return CommandResult(command=command, exit_code=0, stdout=f"{digest}  image")
        return CommandResult(command=command, exit_code=0)

    return handle


def _adapter(context, container: ContainerConfig, transport):
    env = context.platform("qe_local").env.model_copy(update={"container": container})
    spec = context.platform("qe_local").model_copy(update={"env": env})
    return create_adapter(spec, transport=transport)


# ---------------------------------------------------------------------------
# 1) apptainer + docker:// URI：合法配置不能被当成"镜像不存在"
# ---------------------------------------------------------------------------


def test_apptainer_docker_uri_is_not_rejected(context):
    container = ContainerConfig(runtime="apptainer", image="docker://ubuntu:24.04")
    transport = ScriptedTransport(_handler())
    adapter = _adapter(context, container, transport)

    probe = adapter.probe_container()

    assert probe is not None
    assert probe.runtime_available is True
    assert probe.image_present is True
    assert probe.ok is True  # submit.py 的提交闸门就是它
    assert probe.errors == []
    # 没有本地文件可算哈希：如实说"不知道"，而不是编一个
    assert probe.digest is None
    assert any("取不到本地内容哈希" in item for item in probe.warnings)
    assert any("存在性未在宿主机验证" in item for item in probe.warnings)

    presence = next(command for command in transport.commands if "echo image-ok" in command)
    assert "test -e" not in presence
    assert "docker://" not in presence
    assert "command -v apptainer" in presence

    facts = adapter.container_facts()
    assert facts["runtime"] == "apptainer"
    assert facts["image"] == "docker://ubuntu:24.04"
    assert "digest" not in facts


def test_configured_digest_is_reported_as_unverified_for_an_apptainer_uri(context):
    """配置给了 image_digest 但 URI 取不到哈希：不能静默，必须留"未核对"warning。"""
    container = ContainerConfig(
        runtime="apptainer",
        image="docker://ubuntu:24.04",
        image_digest="b" * 64,
    )
    transport = ScriptedTransport(_handler())
    adapter = _adapter(context, container, transport)

    probe = adapter.probe_container()

    assert probe is not None
    assert probe.ok is True
    assert probe.digest is None
    assert probe.digest_expected == f"sha256:{'b' * 64}"
    assert any("image_digest" in item and "未核对" in item for item in probe.warnings)


def test_apptainer_uri_still_uses_the_apptainer_cli():
    """URI 只影响"怎么判存在"，不影响"怎么起容器"：仍是 apptainer exec。"""
    container = ContainerConfig(runtime="apptainer", image="docker://ubuntu:24.04")
    prefix = container_prefix(container, launcher="mpirun -np 4")

    assert prefix.startswith("mpirun -np 4 apptainer exec")
    assert prefix.endswith("docker://ubuntu:24.04")


# ---------------------------------------------------------------------------
# 2) 真正的 .sif 文件：存在性检查必须生效
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("present", [True, False])
def test_sif_path_existence_is_really_checked(context, present):
    container = ContainerConfig(runtime="apptainer", image="/opt/images/qe.sif")

    command = container_presence_command(container)
    assert "test -e /opt/images/qe.sif" in command

    adapter = _adapter(context, container, ScriptedTransport(_handler(presence_ok=present)))
    probe = adapter.probe_container()

    assert probe is not None
    assert probe.image_present is present
    if present:
        assert probe.ok is True
        assert probe.digest == f"sha256:{_DIGEST}"
    else:
        assert probe.ok is False
        assert any("镜像不存在" in item for item in probe.errors)


def test_file_image_still_hashes_the_file():
    container = ContainerConfig(runtime="apptainer", image="/opt/images/qe.sif")
    assert (container_digest_command(container) or "").startswith("sha256sum ")
    assert container.image_is_file is True
    assert container.is_sif is True


# ---------------------------------------------------------------------------
# 3) docker/podman 口径不变（回归）
# ---------------------------------------------------------------------------


def test_docker_still_uses_image_inspect():
    container = ContainerConfig(runtime="docker", image="assayer/qe:7.6")

    command = container_presence_command(container)
    assert "image inspect assayer/qe:7.6" in command
    assert "test -e" not in command
    assert "image inspect --format" in (container_digest_command(container) or "")


# ---------------------------------------------------------------------------
# 4) singularity 旧配置不回归
# ---------------------------------------------------------------------------


def test_singularity_keeps_the_apptainer_family_behavior(context):
    container = ContainerConfig(runtime="singularity", image="/opt/qe.sif")

    assert container.apptainer_like is True
    assert container.is_sif is True
    assert container_version_command(container) == "singularity --version"
    assert container_presence_command(container).startswith("command -v singularity ")
    assert (container_digest_command(container) or "").startswith("sha256sum ")

    adapter = _adapter(context, container, ScriptedTransport(_handler(runtime_version="3.11.4")))
    probe = adapter.probe_container()

    assert probe is not None and probe.ok is True
    assert probe.runtime_version == "3.11.4"
    assert probe.digest == f"sha256:{_DIGEST}"


# ---------------------------------------------------------------------------
# 5) 属性语义：is_sif 说镜像形态，apptainer_like 说运行时类型
# ---------------------------------------------------------------------------


def test_is_sif_describes_the_image_shape_not_the_runtime():
    sif = ContainerConfig(runtime="apptainer", image="/opt/images/qe.sif")
    uri = ContainerConfig(runtime="apptainer", image="docker://ubuntu:24.04")
    docker = ContainerConfig(runtime="docker", image="assayer/qe:7.6")

    assert sif.is_sif is True
    assert uri.is_sif is False  # 旧实现这里是 True（把运行时当镜像形态）
    assert docker.is_sif is False

    # 运行时类型由新属性表达（旧 is_sif 的真实语义）
    assert sif.apptainer_like is True
    assert uri.apptainer_like is True
    assert docker.apptainer_like is False
