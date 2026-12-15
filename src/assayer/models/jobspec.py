"""作业运行规范（``JobSpec``）——引擎与平台之间"这一个作业怎么跑"的约定。

**为什么放在 ``models/`` 而不是 ``engines/base.py``**：``platforms/`` 不得 import
``engines/``（设计文档 §2.1），而最终执行这份规范的就是平台层。放进 ``models/``
（所有层都可以依赖的地基）之后，引擎在渲染期把它写进作业目录的
``assayer.job.json``，平台从**渲染产物**里读出来——知识跨层流动，目录依赖不动。

P5-01 之前这些事实硬编码在两个平台适配器与 SLURM 模板里：``> vasp.out``、
``grep "reached required accuracy" OUTCAR``、``INCAR`` 里的 ``NSW=0``、以及
每个作业都要跑的 POTCAR 拼装块。于是"新增一个引擎"必须改平台层——那正是
插件位的反例。现在平台只认这份规范，不认引擎名。

字段是"最小共识"，不是引擎参数表：**执行什么、产物在哪、怎么算收敛、作业结束后
什么值得留证**。引擎特有的输入格式、参数名、赝势布局一律留在 ``engines/`` 里。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: 规范文件名（落在作业目录里，随输入一起上传）
JOB_SPEC_FILENAME = "assayer.job.json"

#: 规范 schema 版本（结构不兼容变更时递增）
JOB_SPEC_SCHEMA = "assayer.job/1"

#: 作业开跑前可以要求的**前置步骤**（平台层逐个实现）：
#:
#: * ``potcar``：按 ``POTCAR.manifest.json`` 在远端拼装赝势（VASP 专有——
#:   QE 的 UPF 由 ``pseudo_dir`` 直接引用，不需要拼装）。
#: * ``geometry``：把**上游弛豫出来的结构**写回本作业的输入文件（QE 专有，P5-04）。
#:   VASP 的几何在独立文件 ``POSCAR`` 里，上游 ``CONTCAR`` 覆盖过去就生效；
#:   QE 的几何**内联**在 ``qe.in`` 的 ``ATOMIC_POSITIONS``/``CELL_PARAMETERS`` 里，
#:   拷一个文件过去 ``pw.x`` 根本不会读——这正是 P5-01 里"两步链其实没接上"的根因。
PrepareStep = Literal["potcar", "geometry"]


class GeometryPatch(BaseModel):
    """``prepare: [geometry]`` 的配套数据：一段**自包含**的 Python 程序 + 两个文件名。

    程序由引擎提供（它才知道自己的输入格式），平台只负责在跑引擎之前执行它
    ——**平台仍然不认识任何引擎名**，这是插件位的边界。

    契约：``argv[1]`` 是上游产物的本地文件名（就位块已经拷好），``argv[2]`` 是要
    就地改写的引擎输入文件；非零退出 = 这一步失败，作业必须停（不能拿没改的输入
    继续算——那会把"第二步从原始构型开跑"变成一个静默的错误结果）。
    """

    model_config = ConfigDict(extra="forbid")

    source_file: str = Field(min_length=1, description="上游产物的本地文件名")
    input_file: str = Field(min_length=1, description="要就地改写的引擎输入文件")
    program: str = Field(min_length=1, description="自包含 Python 程序（argv: 源, 输入）")


class JobSpecError(ValueError):
    """``assayer.job.json`` 缺失或不可解析。"""


def split_pattern(pattern: str) -> tuple[str, str]:
    """``"正则@文件名"`` → ``(正则, 文件名)``。

    ``@`` 是分隔符而不是文件名里的合法字符：这里选它是因为正则里极少出现裸 ``@``，
    而 ``:`` 会与文件名里的冒号、``|`` 会与 shell 管道混淆。
    """
    regex, separator, filename = str(pattern).rpartition("@")
    if not separator or not regex or not filename:
        raise JobSpecError(
            f"判定模式 {pattern!r} 不是 '正则@文件名' 形式（例：'convergence has been achieved@pw.out'）"
        )
    return regex, filename


class ConvergenceRule(BaseModel):
    """一条收敛判据：``patterns`` **全部命中**才算这一条成立。

    多条规则之间是**或**的关系（任一条成立即收敛）。这个结构直接对应两类真实需求：

    * 弛豫类：只要出现"离子步收敛"标记（VASP ``reached required accuracy``、
      QE ``bfgs converged``）；
    * 静态 SCF：没有离子步标记，电子步收敛行就够——但**必须同时**确认输入里
      ``NSW=0``（VASP）/"计算类型是 scf"，否则弛豫作业的中间离子步也会打这条行，
      拿它当收敛会放过"力还没收敛"的作业。
    """

    model_config = ConfigDict(extra="forbid")

    patterns: list[str] = Field(min_length=1, description="'正则@文件名'，全部命中")
    note: str | None = Field(default=None, description="为什么这样判（写进脚本注释）")

    @field_validator("patterns")
    @classmethod
    def _patterns_are_well_formed(cls, value: list[str]) -> list[str]:
        for pattern in value:
            split_pattern(pattern)
        return value

    @property
    def targets(self) -> list[tuple[str, str]]:
        return [split_pattern(pattern) for pattern in self.patterns]


class JobSpec(BaseModel):
    """一个作业的完整运行规范（引擎产出、平台执行）。"""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = JOB_SPEC_SCHEMA
    #: 引擎名（"vasp" / "qe"），只用于诊断与审计，平台**不得**据此分支
    engine: str = ""
    #: 可执行文件的**逻辑名**：平台按 ``env.executables`` 查真实名字
    #: （VASP 有 ``vasp_std``/``vasp_ncl``，QE 有 ``pw.x``/``hp.x``）
    executable: str = "vasp"
    #: 命令行参数（不含可执行文件与输出重定向），如 ``["-in", "qe.in"]``
    arguments: list[str] = Field(default_factory=list)
    #: 标准输出落哪个文件（按文件名取回证据，不依赖引擎名）
    stdout: str = "vasp.out"
    #: 收敛判据（多个规则之间是"或"）
    convergence: list[ConvergenceRule] = Field(default_factory=list)
    #: 版本探测：``"正则@文件名"``；作业结束时把匹配行写进 ``.assayer_status``
    #: 的 ``# VERSION:`` 注释，供 provenance 回填。探不到就留空（不猜版本）。
    version_probe: str | None = None
    #: 作业摘要要抓的行（``grep -E`` 模式），写进 ``.assayer_summary``
    summary_patterns: list[str] = Field(default_factory=list)
    #: 摘要从哪个文件里抓（``None`` = :attr:`stdout`）。VASP 的 SUMMARY 长在
    #: ``OUTCAR`` 上而不是 stdout（``vasp.out`` 只是重定向日志）。
    summary_file: str | None = None
    #: 摘要里**只留最后一行**的模式（如 ``FORCES: max atom``：数值在下一行，
    #: 整块 grep 会淹没关键信息）
    summary_tail_patterns: list[str] = Field(default_factory=list)
    #: 开跑前的前置步骤（见 :data:`PrepareStep`）
    prepare: list[PrepareStep] = Field(default_factory=list)
    #: ``prepare`` 里有 ``geometry`` 时必填：改哪个文件、从哪个文件改、怎么改
    geometry: GeometryPatch | None = None
    #: 作业结束后值得复制到 scratch 的产物（避免 home 配额被打满）
    scratch_files: list[str] = Field(default_factory=list)
    #: 生成这份规范时的说明（写进脚本头注释，方便事后解释"为什么这么跑"）
    notes: list[str] = Field(default_factory=list)

    @field_validator("version_probe")
    @classmethod
    def _version_probe_well_formed(cls, value: str | None) -> str | None:
        if value is not None:
            split_pattern(value)
        return value

    @model_validator(mode="after")
    def _geometry_matches_prepare(self) -> JobSpec:
        """``prepare`` 与 ``geometry`` 必须同进同出。

        只写 ``prepare: [geometry]`` 而没有配套数据 = 平台不知道改哪个文件；
        只给 ``geometry`` 而不列进 ``prepare`` = 那段程序根本不会被渲染。
        两种都让"上游结构写回输入"静默失效，所以在这里就拒绝。
        """
        wants = "geometry" in self.prepare
        if wants and self.geometry is None:
            raise ValueError("prepare 里有 'geometry' 但没有 geometry 段（改哪个文件/怎么改）")
        if not wants and self.geometry is not None:
            raise ValueError("给了 geometry 段但 prepare 里没有 'geometry'：那段程序不会被渲染")
        return self

    # --------------------------------------------------------------- 序列化

    def document(self) -> str:
        """落盘文本（``assayer.job.json``）。"""
        return json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"


def job_spec_from_files(files: Mapping[str, str | bytes] | None) -> JobSpec:
    """从渲染产物里取作业运行规范。

    缺失时**报错而不是猜**：以前平台层能"猜"出 VASP 的运行方式，那是因为它把
    VASP 的知识写死了；既然那份知识已经回到引擎里，平台就没有可猜的依据了。
    报错信息直接说清"谁该产出它"。
    """
    if not files:
        raise JobSpecError(
            f"没有渲染产物，取不到 {JOB_SPEC_FILENAME}：作业运行规范由**引擎**在渲染期"
            "产出（engine.render），提交路径必须带着渲染结果调用平台"
        )
    payload = files.get(JOB_SPEC_FILENAME)
    if payload is None:
        raise JobSpecError(
            f"渲染产物里缺少 {JOB_SPEC_FILENAME}：该引擎的 render() 没有产出运行规范，"
            "平台无法为它生成提交脚本"
        )
    text = payload.decode("utf-8") if isinstance(payload, bytes) else str(payload)
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:  # pragma: no cover - 渲染端不会写出坏 JSON
        raise JobSpecError(f"{JOB_SPEC_FILENAME} 不是合法 JSON：{exc}") from exc
    if not isinstance(document, dict):
        raise JobSpecError(f"{JOB_SPEC_FILENAME} 顶层必须是对象")
    return JobSpec.model_validate(document)


def job_spec_payload(spec: JobSpec) -> dict[str, Any]:
    """规范的可打印视图（``assayer submit --dry-run`` / doctor 用）。"""
    return {
        "engine": spec.engine,
        "executable": spec.executable,
        "arguments": list(spec.arguments),
        "stdout": spec.stdout,
        "prepare": list(spec.prepare),
        "convergence": [rule.model_dump(mode="json") for rule in spec.convergence],
    }


__all__ = [
    "JOB_SPEC_FILENAME",
    "JOB_SPEC_SCHEMA",
    "ConvergenceRule",
    "GeometryPatch",
    "JobSpec",
    "JobSpecError",
    "PrepareStep",
    "job_spec_from_files",
    "job_spec_payload",
    "split_pattern",
]
