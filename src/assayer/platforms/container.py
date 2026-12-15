"""容器化运行（P5-03）：把**引擎调用**包进容器，作业脚本留在宿主机。

## 为什么是"引擎外面套一层"

提交脚本里除了引擎，还有一堆**assayer 自己的协议**：等上游 ``.assayer_status``、
按清单拼 POTCAR、写心跳与摘要、把退出码写回 ``.assayer_status``。把这些也塞进容器，
宿主机的 ``assayer status``/``fetch`` 就看不到它们了（作业目录、pid 文件、心跳都在外面）。
而真正需要"固定下来"的，是引擎的**软件栈**——MPI、数学库、编译器运行时。那正好是镜像里的东西。

所以边界是：**宿主机跑脚本，容器跑引擎**。

## 为什么作业目录按同一路径挂进去

``pseudo_dir``、``POTCAR_ROOT``、``ASSAYER_SCRATCH`` 这些值在**规划期**就被写进输入文件
（``qe.in`` 里是绝对路径），而规划发生在本地。如果容器内路径与宿主机不同，就会出现
"计划里写 /opt/...、容器里却在 /mnt/..." 的两套口径。做法是 ``$PWD:$PWD`` +
``--pwd``/``-w``：作业目录在容器内外是同一个字符串，输入文件不需要任何改写。

## 两种启动器位置

* ``inside``：容器里跑 ``mpirun``，一个容器多个 rank。docker/podman 只能这样。
* ``outside``：宿主机跑 ``mpirun``/``srun``，**每个 rank 一个容器**。apptainer 的常规用法
  （``srun apptainer exec img vasp_std``），容器启动开销小、与调度器分配天然对齐。

``mpi: auto`` 按运行时挑默认值（docker/podman → inside，apptainer/singularity → outside）。

## 一个必须知道的坑

apptainer **默认继承宿主机的整个环境**，包括 ``source_scripts`` 设出来的
``LD_LIBRARY_PATH``。如果镜像自带引擎的库，宿主机的库路径可能把镜像里的盖掉
（表现为 ``symbol lookup error`` 或版本不符）。解药是 ``extra_args: ["--cleanenv"]``；
docker/podman 不存在这个问题（不继承环境，要什么用 ``env_passthrough`` 显式带）。
"""

from __future__ import annotations

import shlex

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.platform import ContainerConfig

#: 作业目录在**脚本里**的写法。脚本已经 ``cd`` 到作业目录，所以 ``$PWD`` 就是它。
#: 之所以不在这里展开成绝对路径：渲染是纯函数（离线、没有远端可查），
#: ``$PWD`` 由作业脚本自己在运行时展开，dry-run 与真跑渲染出的脚本因此逐字一致。
JOB_DIR = "$PWD"


class ContainerProbe(BaseModel):
    """容器运行时的探测结果（``assayer doctor`` 与提交时的溯源都用它）。"""

    model_config = ConfigDict(extra="forbid")

    runtime: str
    image: str
    runtime_available: bool = False
    runtime_version: str | None = None
    image_present: bool = False
    digest: str | None = None
    digest_expected: str | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        """运行时在、镜像在、且没有硬错误（哈希不符算硬错误）。"""
        return self.runtime_available and self.image_present and not self.errors

    def facts(self) -> dict[str, str]:
        """进溯源的字段（空值不写，避免"看起来完整"的假溯源）。

        探测**不通过**时一个都不写：写半份（有 runtime/image、没 digest）比不写更糟——
        溯源会显示"用了某个镜像"却给不出内容哈希，而那正是"可复现"的锚点。
        调用方（``submit``）在这种情况下本来就拒绝提交。
        """
        if not self.ok:
            return {}
        facts = {
            "runtime": self.runtime,
            "image": self.image,
            "digest": self.digest or "",
            "runtime_version": self.runtime_version or "",
        }
        return {key: value for key, value in facts.items() if value}


def container_prefix(container: ContainerConfig, *, launcher: str = "") -> str:
    """拼出"可执行文件之前"的完整命令前缀（启动器 + 容器）。

    返回值直接写进提交脚本的 ``ASSAYER_LAUNCH="…"``（脚本里再用
    ``$ASSAYER_LAUNCH $ASSAYER_EXEC`` 展开），所以：

    * **不要带引号**——整串已经在双引号里，里面再套引号会截断；
    * ``$PWD`` / ``$(id -u)`` 在这里**不展开**，交给脚本运行时展开；
    * 因此作业目录**不能含空白**（``$ASSAYER_LAUNCH`` 是按词展开的）。
      远端工作目录是 ``~/assayer_runs/<run_id>``，本来就不含空白。
    """
    tokens = _runtime_tokens(container)
    launcher_tokens = launcher.split() if launcher.strip() else []
    if container.launcher_inside:
        return " ".join([*tokens, *launcher_tokens])
    return " ".join([*launcher_tokens, *tokens])


def _runtime_tokens(container: ContainerConfig) -> list[str]:
    """运行时命令 + 参数 + 镜像（镜像**在最后**，其后紧跟启动器/可执行文件）。"""
    if container.apptainer_like:
        tokens = [container.runtime, "exec", "--bind", f"{JOB_DIR}:{JOB_DIR}", "--pwd", JOB_DIR]
        for bind in container.binds:
            tokens.extend(["--bind", bind])
    else:
        # ``--user`` 是必须的：不加的话容器里的 root 会在 bind 进来的作业目录里
        # 留下 root 拥有的文件，后续 resume/fetch 写不进去（而且宿主机上删不掉）。
        tokens = [
            container.runtime,
            "run",
            "--rm",
            "--user",
            "$(id -u):$(id -g)",
            "-v",
            f"{JOB_DIR}:{JOB_DIR}",
            "-w",
            JOB_DIR,
        ]
        for bind in container.binds:
            tokens.extend(["-v", bind])
        for name in container.env_passthrough:
            tokens.extend(["-e", name])
    tokens.extend(container.extra_args)
    tokens.append(container.image)
    return tokens


def container_version_command(container: ContainerConfig) -> str:
    """查运行时版本的命令。"""
    if container.apptainer_like:
        return f"{container.runtime} --version"
    return f"{container.runtime} version --format '{{{{.Server.Version}}}}'"


def container_presence_command(container: ContainerConfig) -> str:
    """查"运行时在不在 + 镜像在不在"的一条命令。

    一条而不是两条：探测是每次 ``doctor``/提交都要付的 SSH 往返。

    镜像的**形态**决定怎么判存在（M-5）：``image_is_file`` 才是"宿主机上的文件"，
    用 ``test -e``；apptainer/singularity 跑 ``docker://…`` 这类 URI 时没有本地文件
    可测（旧实现按运行时分支做 ``test -e 'docker://…'``，必然失败 → 合法配置被
    submit 直接拒绝），改为只验证运行时在，镜像存在性交给首跑/runtime 与 digest 分支
    （那里已明确"取不到内容哈希"）。docker/podman 仍用 ``image inspect``。
    """
    runtime = shlex.quote(container.runtime)
    if container.image_is_file:
        return (
            f"command -v {runtime} >/dev/null 2>&1 && "
            f"test -e {shlex.quote(container.image)} && echo image-ok"
        )
    if container.apptainer_like:
        return f"command -v {runtime} >/dev/null 2>&1 && echo image-ok"
    return (
        f"command -v {runtime} >/dev/null 2>&1 && "
        f"{runtime} image inspect {shlex.quote(container.image)} >/dev/null 2>&1 && "
        "echo image-ok"
    )


def container_digest_command(container: ContainerConfig) -> str | None:
    """取镜像内容哈希的命令；取不到便宜的哈希时返回 ``None``。

    * ``.sif`` 文件：``sha256sum``（这就是 Apptainer 的镜像身份）；
    * docker/podman：``image inspect`` 的 ``Id``；
    * apptainer 直接跑 ``docker://…``：没有本地文件可算，如实返回 ``None``
      ——"不知道"比编一个看起来像哈希的东西安全。
    """
    if container.image_is_file:
        return f"sha256sum {shlex.quote(container.image)}"
    if not container.apptainer_like:
        return (
            f"{container.runtime} image inspect --format '{{{{.Id}}}}' "
            f"{shlex.quote(container.image)}"
        )
    return None


def parse_container_digest(container: ContainerConfig, stdout: str) -> str | None:
    """把探测输出解析成 ``sha256:<hex>``（统一口径，配置里写不写前缀都认）。"""
    text = stdout.strip()
    if not text:
        return None
    head = text.split()[0]
    if container.image_is_file:
        if len(head) == 64 and all(char in "0123456789abcdef" for char in head.lower()):
            return f"sha256:{head.lower()}"
        return None
    return head if head.startswith("sha256:") else None


def normalize_digest(value: str | None) -> str | None:
    """配置里写的哈希 → 可比较形式（``sha256:`` 前缀可写可不写）。"""
    if not value:
        return None
    text = value.strip().lower()
    return text if text.startswith("sha256:") else f"sha256:{text}"


def launch_prefix(*, launcher: str, flags: str, container: ContainerConfig | None) -> str:
    """提交脚本里 ``ASSAYER_LAUNCH`` 的完整取值：启动器 + （容器）。

    四个适配器都走这一个函数：容器是**平台属性**，不该在四条路径上各拼一遍
    ——否则"SLURM 上套了容器、PBS 上忘了"这类事故只会出现在某条路径上。
    """
    base = f"{launcher} {flags}".strip()
    if container is None:
        return base
    return container_prefix(container, launcher=base)
