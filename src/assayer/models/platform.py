"""平台侧数据模型（设计文档 §4「平台」）。

平台 = 连接方式（SSH）+ 运行环境（modules / POTCAR_ROOT / scratch）+ 资源池 + 偏好。
凭据**绝不写进 YAML**（设计文档 §8.2）：这里只存 ``key_path`` 与 keyring 索引名。
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Scheduler = Literal["slurm", "pbs", "lsf", "local"]

#: 容器运行时（P5-03）。apptainer/singularity 是 HPC 侧的通用选择（无守护进程、镜像是一个
#: ``.sif`` 文件）；docker/podman 是本地/小集群侧的选择。
ContainerRuntime = Literal["apptainer", "singularity", "docker", "podman"]

#: 只能用"**一个**容器跑全部 rank"的运行时。``docker run`` 每次都是独立命名空间，
#: 想用宿主机的 ``mpirun`` 一个 rank 起一个容器，需要 ``--network host`` + 两侧 MPI 版本
#: 完全一致 + 共享 tmp，实测极脆；与其让用户在集群上踩这个坑，不如在**配置校验**时拒绝。
_SINGLE_CONTAINER_RUNTIMES = frozenset({"docker", "podman"})

#: 能安全拼进无引号 shell 命令的"词"。容器参数是按 ``--flag value`` 逐词拼的，
#: 所以这里**不放行**空白、引号、反引号与括号（``$(...)`` 这种注入面直接挡在配置层）。
_SAFE_WORD = re.compile(r"^[A-Za-z0-9_@%+=:,./$~-]+$")

#: 镜像引用更窄：``$`` / ``~`` 都不放行——镜像要么是 registry 引用，要么是绝对路径。
_SAFE_IMAGE = re.compile(r"^[A-Za-z0-9_@%+=:,./-]+$")

#: 环境变量名（``env_passthrough`` 的每一项）。
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SSHConfig(BaseModel):
    """SSH 连接参数（设计文档 §4 ``SSHConfig``）。密码走 keyring，不在此处。"""

    model_config = ConfigDict(extra="forbid")

    host: str = Field(min_length=1)
    port: int = Field(default=22, ge=1, le=65535)
    user: str = ""
    key_path: str | None = Field(default=None, description="私钥路径；优先于密码")
    keyring_entry: str | None = Field(
        default=None, description="keyring 里的索引名（密码本体不入库、不入 YAML）"
    )
    #: 远端命令用哪个登录 shell 包一层（``""`` = 不包，直接交给远端默认 shell）。
    #: 默认 ``bash`` 是有意的：集群上的环境变量常在 ``~/.bashrc``/``~/.bash_profile`` 里，
    #: 非交互 ssh 默认不会读它们（``source ~/.env/env.sh`` 这类脚本更要显式）。
    shell: str = "bash"
    shell_login: bool = True
    jump_host: str | None = Field(default=None, description="ProxyJump 跳板机")
    transport: Literal["auto", "system", "asyncssh"] = Field(
        default="auto",
        description=(
            "传输后端：system=系统 ssh（可用 ssh-agent）；asyncssh=纯 Python，"
            "进程内读私钥、不依赖 agent（受限沙箱内唯一可用）；auto=先用 asyncssh，"
            "不可用再退回 system"
        ),
    )
    remote_workdir: str = "~/assayer_runs"
    connect_timeout: float = Field(default=15.0, gt=0)
    keepalive_interval: float = Field(default=30.0, gt=0)
    known_hosts: str | None = None
    strict_host_key_checking: bool = True

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}" if self.user else self.host


class ContainerConfig(BaseModel):
    """容器化运行环境（P5-03）：把**引擎调用**包进容器，作业脚本本身留在宿主机。

    边界划在这里有两个理由：

    * 作业脚本还要在宿主机上做上游等待、POTCAR 拼装、``.assayer_status`` 心跳与摘要
      落盘——那是 assayer 自己的协议，进了容器，宿主机的 ``status``/``fetch`` 就看不到；
    * 需要固定的其实是**引擎的软件栈**（MPI、数学库、编译器运行时），那正好是镜像里的东西。

    作业目录按**同一路径** bind 进容器（``$PWD:$PWD`` + ``--pwd``/``-w``），于是
    ``pseudo_dir``、``POTCAR_ROOT`` 这些**绝对路径**在容器内外是同一个字符串，
    不需要维护两套路径口径。

    这里只声明"怎么包"，**不声明引擎**：可执行名仍由 :attr:`EnvConfig.executables`
    决定（逻辑名 → 真实名），所以换镜像不影响配方、计划与缓存键。
    """

    model_config = ConfigDict(extra="forbid")

    runtime: ContainerRuntime = Field(default="apptainer", description="容器运行时")
    image: str = Field(
        min_length=1,
        description="镜像引用：registry 名（``assayer/qe:7.6``）或 ``.sif`` 的绝对路径",
    )
    mpi: Literal["auto", "inside", "outside"] = Field(
        default="auto",
        description=(
            "启动器放哪一侧：inside=容器里跑 mpirun（一个容器多个 rank）；"
            "outside=宿主机跑 mpirun，每个 rank 一个容器（HPC 的 srun/mpirun 惯例）。"
            "auto=docker/podman 取 inside、apptainer/singularity 取 outside"
        ),
    )
    binds: list[str] = Field(
        default_factory=list,
        description="额外挂载 ``宿主:容器[:ro|:rw]``；作业目录与镜像自身的东西不用写",
    )
    env_passthrough: list[str] = Field(
        default_factory=list,
        description="要从宿主机带进容器的环境变量名（docker/podman 用 ``-e``；apptainer 默认继承整个环境）",
    )
    extra_args: list[str] = Field(
        default_factory=list,
        description=(
            "原样拼进运行时命令的额外参数，逐词给（如 ``['--nv']``、``['--cleanenv']``）。"
            "``--cleanenv`` 是 apptainer 用户遇到「宿主机 LD_LIBRARY_PATH 把镜像里的库盖掉」时的解药"
        ),
    )
    image_digest: str | None = Field(
        default=None,
        description=(
            "镜像内容哈希（docker 的 ``sha256:…``、.sif 的 sha256）。给了就**核对**，"
            "不给就在提交时探测一次；两者都进溯源，是「这条结果用的是哪个镜像」的锚点"
        ),
    )

    @field_validator("image")
    @classmethod
    def _check_image(cls, value: str) -> str:
        if not _SAFE_IMAGE.match(value):
            raise ValueError(
                f"镜像引用含不安全字符：{value!r}（只允许字母数字与 _ @ % + = : , . / -）"
            )
        return value

    @field_validator("binds")
    @classmethod
    def _check_binds(cls, value: list[str]) -> list[str]:
        for entry in value:
            parts = entry.split(":")
            if len(parts) not in (2, 3):
                raise ValueError(f"挂载项要写成 宿主:容器[:ro|:rw]：{entry!r}")
            host, inside = parts[0], parts[1]
            if len(parts) == 3 and parts[2] not in ("ro", "rw"):
                raise ValueError(f"挂载模式只能是 ro/rw：{entry!r}")
            if not (host.startswith("/") or host.startswith("$HOME/")):
                raise ValueError(
                    f"宿主侧必须是绝对路径或 $HOME/ 开头（``~`` 在双引号里不展开）：{entry!r}"
                )
            for token in (host, inside):
                if not _SAFE_WORD.match(token):
                    raise ValueError(f"挂载路径含不安全字符：{entry!r}")
        return value

    @field_validator("env_passthrough")
    @classmethod
    def _check_env(cls, value: list[str]) -> list[str]:
        for name in value:
            if not _ENV_NAME.match(name):
                raise ValueError(f"环境变量名不合法：{name!r}")
        return value

    @field_validator("extra_args")
    @classmethod
    def _check_extra(cls, value: list[str]) -> list[str]:
        for token in value:
            if not _SAFE_WORD.match(token):
                raise ValueError(f"额外参数要逐词给且不能含空白/引号：{token!r}")
        return value

    @model_validator(mode="after")
    def _check_mpi(self) -> ContainerConfig:
        if self.runtime in _SINGLE_CONTAINER_RUNTIMES and self.mpi == "outside":
            raise ValueError(
                f"{self.runtime} 不支持 mpi: outside：它每次 run 都是独立命名空间，"
                "用宿主机 mpirun 一个 rank 起一个容器要求两侧 MPI 版本完全一致且共享网络，"
                "实践中极脆。请用 mpi: inside（或换 apptainer/singularity）"
            )
        return self

    @property
    def launcher_inside(self) -> bool:
        """启动器（mpirun/srun）是否在容器**里面**跑。"""
        if self.mpi == "auto":
            return self.runtime in _SINGLE_CONTAINER_RUNTIMES
        return self.mpi == "inside"

    @property
    def apptainer_like(self) -> bool:
        """运行时是不是 apptainer / singularity 一族。

        这一位只描述**运行时类型**，不影响镜像怎么定位：决定 CLI 形态（``exec
        --bind/--pwd`` vs ``run``）、版本命令与哈希取法。M-5 之前它被错误地命名成
        :attr:`is_sif`，于是"运行时是什么"被当成"镜像是不是本地文件"用。
        """
        return self.runtime in ("apptainer", "singularity")

    @property
    def is_sif(self) -> bool:
        """镜像是不是宿主机上的一个 ``.sif`` 文件（按**后缀**判定，与运行时无关）。

        M-5 修正：旧实现返回 ``runtime in ("apptainer", "singularity")``——名字说
        "是不是 .sif 文件"，语义却是"运行时是不是 apptainer 族"，于是
        ``apptainer + docker://…`` 被当成本地文件做 ``test -e``（必然不存在）。
        现在按镜像形态判定；要问运行时类型用 :attr:`apptainer_like`，要问"是不是
        宿主机上的文件"用 :attr:`image_is_file`。

        兼容性：``is_sif`` 是公开属性，语义有变化——`apptainer + docker://` 从
        ``True`` 变成 ``False``。仓内调用方已全部改用 :attr:`apptainer_like`；外部
        若曾拿它判断"要不要套 apptainer 的 CLI 形态"，请换成 ``apptainer_like``。
        """
        return self.image_is_file and self.image.lower().endswith(".sif")

    @property
    def image_is_file(self) -> bool:
        """镜像是不是宿主机上的一个文件（``/opt/img/qe.sif``）。

        ``apptainer`` 也接受 ``docker://ubuntu:24.04`` 这种 URI——那种没有本地文件可算哈希，
        探测时如实报"取不到"而不是编一个。
        """
        return "://" not in self.image and self.image.startswith("/")


class EnvConfig(BaseModel):
    """远端运行环境声明（设计文档 §3.3.2 / §4，POTCAR_ROOT 用设计文档的命名）。"""

    model_config = ConfigDict(extra="forbid")

    modules: list[str] = Field(default_factory=list, description="module load 列表，按序加载")
    module_purge: bool = True
    env_vars: dict[str, str] = Field(default_factory=dict)
    executables: dict[str, str] = Field(
        default_factory=lambda: {"vasp": "vasp_std"},
        description="逻辑名 → 真实可执行名，如 {'vasp': 'vasp_std', 'vasp_gam': 'vasp_gam'}",
    )
    mpi_launcher: str = "srun"
    mpi_flags: list[str] = Field(default_factory=list)
    container: ContainerConfig | None = Field(
        default=None,
        description=(
            "容器化运行环境（P5-03）。``None`` = 直接在宿主机上跑引擎（默认，向后兼容）；"
            "给了就把引擎调用包进该镜像——作业脚本、心跳、上游等待仍留在宿主机"
        ),
    )
    potcar_root: str | None = Field(
        default=None,
        alias="POTCAR_ROOT",
        description="赝势库根目录；环境变量名沿用设计文档 EnvConfig.POTCAR_ROOT",
    )
    pseudo_root: str | None = Field(
        default=None,
        alias="PSEUDO_ROOT",
        description=(
            "QE 的 UPF 赝势库根目录（P5-01）。与 POTCAR_ROOT 同位不同物：UPF 是独立文件、"
            "由输入里的 pseudo_dir 直接引用，不需要像 POTCAR 那样按清单拼装。"
            "同样只维护索引与哈希，真实文件不入库"
        ),
    )
    scratch_dir: str | None = Field(default=None, description="大文件（WAVECAR/CHGCAR）落盘位置")
    source_scripts: list[str] = Field(default_factory=list)


class ResourcePool(BaseModel):
    """资源池与配额（设计文档 §4 ``ResourcePool``）。"""

    model_config = ConfigDict(extra="forbid")

    partitions: list[str] = Field(default_factory=lambda: ["compute"])
    default_partition: str = "compute"
    cores_per_node: int = Field(default=32, ge=1)
    nodes_max: int = Field(default=8, ge=1)
    memory_gb_per_node: float = Field(default=128.0, gt=0)
    walltime_max: str = Field(default="24:00:00", description="HH:MM:SS")
    max_parallel_jobs: int = Field(default=8, ge=1)
    max_cost_core_hours: float | None = Field(default=None, gt=0)
    license_tokens: int | None = Field(default=None, ge=1, description="如 VASP 许可证并发数")
    account: str | None = None
    qos: str | None = None

    @model_validator(mode="after")
    def _check_partition(self) -> ResourcePool:
        if self.default_partition not in self.partitions:
            self.partitions = [self.default_partition, *self.partitions]
        return self

    @staticmethod
    def walltime_to_seconds(value: str) -> int:
        """``HH:MM:SS`` / ``MM:SS`` / ``MM`` → 秒。

        单段数字按**分钟**解释（与 SLURM ``--time`` 的约定一致：
        ``--time=90`` 表示 90 分钟，不是 90 秒）。
        """
        parts = [p.strip() for p in str(value).split(":")]
        if not parts or any(p == "" for p in parts) or len(parts) > 3:
            raise ValueError(f"无法解析 walltime：{value!r}（应形如 HH:MM:SS / MM:SS / MM）")
        numbers = [int(p) for p in parts]
        if len(numbers) == 1:
            hours, minutes, seconds = 0, numbers[0], 0
        elif len(numbers) == 2:
            hours, minutes, seconds = 0, numbers[0], numbers[1]
        else:
            hours, minutes, seconds = numbers
        return hours * 3600 + minutes * 60 + seconds

    @property
    def walltime_seconds(self) -> int:
        return self.walltime_to_seconds(self.walltime_max)


class RetryPolicy(BaseModel):
    """失败重试与抢占重排的配额（P2-03；设计文档 §6「抢占处理」）。

    三个预算**互相独立**，因为它们的语义不同：

    * ``max_retries``：同一作业被**非抢占**原因打断（墙钟、节点故障、续算被拒……）
      后，最多自动重新提交几次；续算与降级重算都算一次。用尽后作业落 ``FAILED``
      并写失败记录，等人工介入——否则一个永远算不完的作业会无限烧机时
      （任务清单 P2-03「重试上限生效」）。
    * ``max_resume_attempts``：连续**就地续算**的上限；超过就降级为全新计算
      （P2-02 的硬编码 ``MAX_RESUME_ATTEMPTS = 3`` 到这里变成配置项）。
    * ``max_preemption_resumes``：**抢占重排**的安全阀。设计文档明确
      「抢占重排不占用重试配额」，所以它单独计数；给一个较大的默认值，只是为了
      防止作业在该队列上根本活不下来时无限重排（20 次仍被抢占 = 人工介入）。
    """

    model_config = ConfigDict(extra="forbid")

    max_retries: int = Field(default=3, ge=0, description="非抢占原因触发的自动重新提交上限")
    max_resume_attempts: int = Field(default=3, ge=0, description="连续就地续算上限")
    max_preemption_resumes: int = Field(
        default=20, ge=1, description="抢占重排安全阀（独立预算，不占重试配额）"
    )


class PreferenceConfig(BaseModel):
    """课题组/平台偏好：默认泛函、ENCUT 余量、k 密度、+U 值表（设计文档 §4、§13）。"""

    model_config = ConfigDict(extra="forbid")

    default_functional: str = "PBE"
    encut_factor: float = Field(default=1.3, ge=1.0, description="ENCUT = factor × ENMAX")
    encut_min: float = Field(default=400.0, gt=0)
    kpoint_density: float = Field(default=40.0, gt=0, description="每 Å⁻¹ 的 k 点密度")
    kpoint_density_line: float = Field(default=60.0, gt=0)
    hubbard_u_table: dict[str, float] = Field(
        default_factory=dict, description="元素 → 默认 U_eff (eV)"
    )
    ediff: float = Field(default=1e-6, gt=0)
    ediffg: float = Field(default=-0.01)
    vdw_default: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class PlatformSpec(BaseModel):
    """平台完整描述（设计文档 §4 ``PlatformSpec``）。"""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    engine: str = "vasp"
    scheduler: Scheduler = "slurm"
    connection: SSHConfig
    env: EnvConfig = Field(default_factory=EnvConfig)
    resources: ResourcePool = Field(default_factory=ResourcePool)
    preferences: PreferenceConfig = Field(default_factory=PreferenceConfig)
    retry: RetryPolicy = Field(
        default_factory=RetryPolicy, description="重试/续算/抢占重排配额（P2-03）"
    )
    description: str | None = None

    @model_validator(mode="after")
    def _check_engine(self) -> PlatformSpec:
        if not self.engine:
            raise ValueError("engine 不能为空")
        return self

    def with_overrides(self, **overrides: Any) -> PlatformSpec:
        """返回覆盖若干顶层字段后的副本（CLI 参数优先级最高，见 §10.1）。"""
        return self.model_copy(update=overrides)
