"""平台适配器契约与数据形状（设计文档 §3.5 ``PlatformAdapter``）。

设计要点：**平台只管"怎么投递"**——它不知道 INCAR 是什么，也不读 SQLite。
所有远端操作都必须**幂等**（``mkdir -p``、上传前比对哈希），因为 SSH 会断、
脚本会被重跑（设计文档 §8.1）。
"""

from __future__ import annotations

import re
import shlex
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.jobspec import (
    JobSpec,
    JobSpecError,
    job_spec_from_files,
    split_pattern,
)
from assayer.models.plan import STAGED_INPUT_FILENAMES, PlanStep
from assayer.models.platform import ContainerConfig, PlatformSpec
from assayer.platforms.container import ContainerProbe

#: OUTCAR "关键行"的正则（三源判定与人工排查要的那几类行）。
#:
#: 两个使用点必须用同一份模式：有远端命令通道的适配器（``LocalAdapter`` 及其调度器
#: 子类）把它塞进远端 ``grep -E``，没有命令通道的基类实现则用它本地过滤——
#: 以前是两份手写正则，改一处漏一处。
OUTCAR_SUMMARY_PATTERN = (
    r"reached required accuracy|aborting loop because EDIFF is reached|FORCES: max atom|"
    r"free  energy   TOTEN|Elapsed time|Total CPU time used|General timing|vasp\."
)

_OUTCAR_SUMMARY_RE = re.compile(OUTCAR_SUMMARY_PATTERN)

#: 摘要保留的头部行数（OUTCAR 开头的版本/参数块）与匹配行数上限。
OUTCAR_SUMMARY_HEAD = 60
OUTCAR_SUMMARY_TAIL = 200


def summarize_outcar_text(
    text: str, *, head_lines: int = OUTCAR_SUMMARY_HEAD, tail_matches: int = OUTCAR_SUMMARY_TAIL
) -> str:
    """把整份 OUTCAR 压成"头部 + 关键行"，与远端 ``head``/``grep`` 组合同一口径。

    给**没有远端命令通道**的基类实现用：它只能先把文件拉回来再过滤（带宽没省，
    但调用方拿到的语义与 ``LocalAdapter.fetch_text_files(full=False)`` 一致）。
    有命令通道的适配器应覆写本方法对应的远端实现，直接把摘要算在远端。
    """
    lines = text.splitlines()
    matched = [line for line in lines if _OUTCAR_SUMMARY_RE.search(line)][-tail_matches:]
    return "\n".join([*lines[:head_lines], *matched])


@dataclass(frozen=True)
class StagedProduct:
    """一个需要从上游作业目录拷进来的产物。

    ``upstream_step`` 是上游作业的**目录名**（``step_dir_name(step.id)``），不是裸的
    步骤名：一个 DAG 里同名步骤很常见（两个配方各有 ``relax_ions``），按步骤名找目录
    会读到别人的产物。
    """

    upstream_step: str
    product: str
    local_name: str


def executable_for(step: PlanStep, env_config: Any) -> str:
    """按**作业**挑可执行文件：``step.resolved_parameters["executable"]`` 指定逻辑名。

    为什么不能只按平台挑一个二进制（P3-06）：一个配方里可以同时有共线 SCF 与
    非共线 SOC 两步，前者要 ``vasp_std``、后者要 ``vasp_ncl``。二进制名是**平台**的
    知识（``env.executables`` 逻辑名 → 真实名字），"这个作业要不要 SOC"是**引擎**的
    知识，所以逻辑名由引擎写在参数里、平台负责查表——两边都只做自己那一半。

    逻辑名没在平台上注册时**报错而不是回退**：回退到 ``vasp_std`` 会让非共线作业
    排上队再被 VASP 拒绝（白排队），而"以为跑了 SOC 其实没跑"更糟。

    引擎没在参数里写 ``executable`` 时取 ``step.engine``（P5-04）：这一步以前写死
    ``or "vasp"``，等于让平台层替一个引擎做默认——现在默认取自 **计划步自己的引擎**，
    VASP 步骤照样落到 ``vasp`` 这个逻辑名（平台表里通常就是 ``vasp_std``）。
    """
    parameters = step.resolved_parameters or {}
    logical = str(parameters.get("executable") or step.engine or "")
    return resolve_executable(logical, env_config)


def resolve_executable(logical: str, env_config: Any) -> str:
    """逻辑名 → 平台上的真实可执行名（P5-01：运行规范里的名字也走这条查表）。

    P5-04 删掉了这里的一句 ``if logical == "vasp": return "vasp_std"``：它既让
    **平台层**点名了一个引擎，又与上面那段 docstring 自相矛盾（"没注册就报错而不是
    回退"）。平台配置没写 ``executables`` 时，默认表由
    :attr:`assayer.models.platform.EnvConfig.executables` 提供——回退的默认值属于
    **配置 schema**，不属于平台适配器；第三引擎在这里只是"没登记就报错"。
    """
    table = getattr(env_config, "executables", None) or {}
    if logical in table:
        return str(table[logical])
    raise PlatformError(
        f"平台没有注册可执行 {logical!r}（env.executables 里只有 {sorted(table)}）："
        "作业需要它才能跑"
    )


# ---------------------------------------------------------------------------
# 作业运行规范（P5-01）：平台只认 assayer.job.json，不认引擎名
# ---------------------------------------------------------------------------


def job_spec_for(step: PlanStep, files: Mapping[str, str | bytes] | None) -> JobSpec:
    """从渲染产物里取作业运行规范；缺失时给出**能定位到人**的错误。"""
    try:
        return job_spec_from_files(files)
    except JobSpecError as exc:
        raise PlatformError(
            f"作业 {step.id}：{exc}。提交路径必须把 engine.render() 的产物"
            "（含 assayer.job.json）传给平台适配器"
        ) from exc


def convergence_lines(spec: JobSpec) -> list[str]:
    """把收敛判据渲染成 bash 片段（规则之间**或**，规则内**且**）。

    ``ASSAYER_CONVERGED=0/1`` 是提交脚本写进 ``.assayer_status`` 的辅助信号：
    它只说明"引擎自己的输出里有没有收敛标记"，**判定权仍在 ``fetch``/``status``
    的三源交叉**（调度器 + 退出码 + 输出）。分成两层是有意的：脚本里的 grep 不可能
    表达"k 点够不够、结构合不合理"，但"明显没收敛"不值得等一次完整拉回。
    """
    lines = ["ASSAYER_CONVERGED=0"]
    for index, rule in enumerate(spec.convergence, start=1):
        conditions = " && ".join(
            f"grep -Eq {shlex.quote(regex)} {shlex.quote(filename)} 2>/dev/null"
            for regex, filename in rule.targets
        )
        if not conditions:  # pragma: no cover - pydantic 已保证非空
            continue
        if rule.note:
            lines.append(f"# 判据 {index}：{rule.note}")
        lines.append(f'if [ "$ASSAYER_CONVERGED" = "0" ] && {conditions}; then')
        lines.append("  ASSAYER_CONVERGED=1")
        lines.append("fi")
    return lines


def version_probe_line(spec: JobSpec) -> str | None:
    """版本探测行（写进 ``.assayer_status`` 的注释；探不到就留空，不猜版本）。"""
    if not spec.version_probe:
        return None
    regex, filename = split_pattern(spec.version_probe)
    return (
        f"grep -m1 -E {shlex.quote(regex)} {shlex.quote(filename)} 2>/dev/null "
        "| sed 's/^/# VERSION: /' || true"
    )


def summary_lines(spec: JobSpec, *, title: str = "") -> list[str]:
    """``.assayer_summary`` 的生成片段（落证：关键行留在小文件里，避免拉回整个输出）。"""
    filename = spec.summary_file or spec.stdout
    lines = [
        "{",
        f'  echo "=== assayer 作业摘要：{title} ==="'
        if title
        else '  echo "=== assayer 作业摘要 ==="',
        '  echo "exit_code=$ASSAYER_EXIT"',
    ]
    if spec.summary_patterns:
        joined = "|".join(spec.summary_patterns)
        lines.append(
            f"  grep -E {shlex.quote(joined)} {shlex.quote(filename)} 2>/dev/null "
            "| tail -n 20 || true"
        )
    for pattern in spec.summary_tail_patterns:
        lines.append(
            f"  grep -E {shlex.quote(pattern)} {shlex.quote(filename)} 2>/dev/null "
            "| tail -n 1 || true"
        )
    lines.append("} > .assayer_summary 2>/dev/null || true")
    return lines


def step_dir_name(step_id: str) -> str:
    """作业目录名：远端工作目录与本地 ``<step>/outputs`` 用**同一套**规则。

    必须由 ``step.id``（含配方名，如 ``Si/formation_energy:static``）而不是
    ``step.step_name`` 生成：同名步骤会让两个作业写同一个目录，后提交的覆盖前一个，
    下游拿到别人的 CONTCAR，而两边都"跑成功了"（2026-11-22 在 Al 的请求上真实撞到）。
    """
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in step_id)


#: "有更好、没有也能跑"的产物：``WAVECAR`` 只在 ``LWAVE=true`` 时存在，且只是加速项
#: （读不到就从头迭代电子步，物理结果不变）。产物回放时缺它**不该**触发重算上游——
#: 那会把"复用"退化成"永远重算"（structure_optimization 的 relax_cell 就是这么声明的）。
OPTIONAL_PRODUCTS = frozenset({"WAVECAR"})


def staged_products(step: PlanStep) -> list[StagedProduct]:
    """从 ``step.inputs_from`` 取出"引擎会当输入读"的产物。

    ``inputs_from`` 的键是语义名（``poscar``/``chgcar``/``wavecar``），值是
    ``"<上游步骤 id>:<产物文件名>"``。只保留 :data:`STAGED_INPUT_FILENAMES`
    里的语义项：``OUTCAR``/``vasprun.xml`` 这类"产物"不需要在作业之间搬。
    """
    items: list[StagedProduct] = []
    for local_name, refs in (step.inputs_from or {}).items():
        filename = STAGED_INPUT_FILENAMES.get(local_name.lower())
        if not filename:
            continue
        for reference in refs:
            upstream_id, _, product = reference.rpartition(":")
            if not upstream_id or not product:
                continue
            upstream_step = step_dir_name(upstream_id)
            item = StagedProduct(upstream_step=upstream_step, product=product, local_name=filename)
            if item not in items:
                items.append(item)
    return items


def render_staging_script(
    step: PlanStep,
    *,
    timeout_seconds: int = 21600,
    satisfied: Iterable[tuple[str, str]] = (),
    skipped: Iterable[tuple[str, str]] = (),
) -> list[str]:
    """生成"等上游成功 → 把产物拷进本作业目录"的 bash 片段（无调度器/SLURM 共用）。

    为什么在**作业脚本**里等，而不是在 ``submit`` 里等：``submit`` 要能立刻返回
    （否则一次多阶段提交会把 CLI 按在作业时长上）。等待的是 bash 进程本身，不占
    计算核；上游写出 ``.assayer_status`` 的 ``EXIT_CODE`` 后本作业才启动 VASP。

    失败语义必须**明确**：上游未收敛/产物缺失时写 ``STAGING_FAILED=...`` 并以
    退出码 4 结束，而不是拿空文件继续算（``ICHARG=11`` 读到空 CHGCAR 会算出错东西
    或直接崩，两者都可能被误判成"作业成功"）。

    ``WAVECAR`` 是可选的加速项：上游 ``LWAVE=false`` 时不存在，跳过并留
    ``STAGING_SKIPPED`` 记录；``POSCAR``/``CHGCAR``/``CONTCAR`` 缺失一律失败。

    ``satisfied`` 是"已经由 CAS 产物回放预置到本目录"的 ``(上游步骤名, 产物名)``
    集合（P3-01 未决项 2）：这些文件在**本作业目录里已经存在**，上游目录压根不会
    出现（上游被 CAS 命中跳过了提交），所以**绝不能进等待循环**——那样只会等到
    超时。改走"检查本地文件非空"的分支，并在 ``.assayer_status`` 里留下
    ``STAGED=…（from-cache）`` 便于事后核对。
    """
    pairs = staged_products(step)
    if not pairs:
        return []
    satisfied_pairs = {(str(item[0]), str(item[1])) for item in satisfied}
    skipped_pairs = {(str(item[0]), str(item[1])) for item in skipped}
    skipped_pairs -= satisfied_pairs
    waiting = [
        pair
        for pair in pairs
        if (pair.upstream_step, pair.product) not in satisfied_pairs
        and (pair.upstream_step, pair.product) not in skipped_pairs
    ]
    cached = [pair for pair in pairs if (pair.upstream_step, pair.product) in satisfied_pairs]
    omitted = [pair for pair in pairs if (pair.upstream_step, pair.product) in skipped_pairs]

    lines = [
        "",
        "# ── 上游产物就位（P3-01）：等上游成功，再把 CONTCAR/CHGCAR 拷进来 ──",
    ]
    if omitted:
        lines.append("# 可选项不在缓存里（如 LWAVE=false 的 WAVECAR）：不等待、不失败，照常开跑")
        for pair in omitted:
            lines.append(
                f'echo "STAGING_SKIPPED={pair.upstream_step}:{pair.product}:'
                f'optional-absent" >> .assayer_status'
            )
    if cached:
        lines.extend(
            [
                f"# 其中 {len(cached)} 个来自 CAS 产物回放（文件已预置到本目录，不等上游）",
                "assayer_stage_from_cache() {",
                '  upstream="$1"; product="$2"; target="$3"',
                '  if [ ! -s "$target" ]; then',
                '    echo "STAGING_FAILED=$upstream:$product:cached-product-missing" '
                ">> .assayer_status",
                "    return 1",
                "  fi",
                '  echo "STAGED=$upstream:$product->$target (from-cache)" >> .assayer_status',
                "  return 0",
                "}",
            ]
        )
    if waiting:
        lines.extend(
            [
                "# 等待超时可被环境变量覆盖（秒）；默认 6 小时。",
                f'ASSAYER_STAGE_TIMEOUT="${{ASSAYER_STAGE_TIMEOUT:-{timeout_seconds}}}"',
                "assayer_stage_product() {",
                '  upstream="$1"; product="$2"; target="$3"; waited=0',
                '  while [ ! -f "../$upstream/.assayer_status" ] || '
                "! grep -q '^EXIT_CODE=' \"../$upstream/.assayer_status\" 2>/dev/null; do",
                "    sleep 5; waited=$((waited + 5))",
                '    if [ "$waited" -ge "$ASSAYER_STAGE_TIMEOUT" ]; then',
                '      echo "STAGING_FAILED=$upstream:$product:timeout" >> .assayer_status',
                "      return 1",
                "    fi",
                "  done",
                "  code=$(grep -m1 '^EXIT_CODE=' \"../$upstream/.assayer_status\" | cut -d= -f2)",
                "  conv=$(grep -m1 '^CONVERGED=' \"../$upstream/.assayer_status\" "
                "| cut -d= -f2 || true)",
                '  if [ "$code" != "0" ] || [ "${conv:-0}" != "1" ]; then',
                '    echo "STAGING_FAILED=$upstream:$product:upstream EXIT_CODE=$code '
                'CONVERGED=${conv:-0}" >> .assayer_status',
                "    return 1",
                "  fi",
                '  if [ "$product" = "WAVECAR" ] && [ ! -s "../$upstream/$product" ]; then',
                '    echo "STAGING_SKIPPED=$upstream:$product:LWAVE=false" >> .assayer_status',
                "    return 0",
                "  fi",
                '  if [ ! -s "../$upstream/$product" ]; then',
                '    echo "STAGING_FAILED=$upstream:$product:missing-or-empty" >> .assayer_status',
                "    return 1",
                "  fi",
                '  cp -f "../$upstream/$product" "$target" || { '
                'echo "STAGING_FAILED=$upstream:$product:copy" >> .assayer_status; return 1; }',
                '  echo "STAGED=$upstream:$product->$target" >> .assayer_status',
                "  return 0",
                "}",
            ]
        )
    lines.append("ASSAYER_STAGE_OK=1")
    for pair in cached:
        lines.append(
            f'assayer_stage_from_cache "{pair.upstream_step}" "{pair.product}" '
            f'"{pair.local_name}" || ASSAYER_STAGE_OK=0'
        )
    for pair in waiting:
        lines.append(
            f'assayer_stage_product "{pair.upstream_step}" "{pair.product}" '
            f'"{pair.local_name}" || ASSAYER_STAGE_OK=0'
        )
    lines.extend(
        [
            'if [ "$ASSAYER_STAGE_OK" != "1" ]; then',
            '  { echo "EXIT_CODE=4"; echo "FINISHED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)"; '
            "} >> .assayer_status",
            "  exit 4",
            "fi",
        ]
    )
    return lines


#: ``prepare: [geometry]`` 那段程序的 heredoc 结束标记
GEOMETRY_HEREDOC_TAG = "ASSAYER_GEOMETRY"


def geometry_patch_lines(spec: JobSpec) -> list[str]:
    """把 ``prepare: [geometry]`` 渲染成"跑引擎之前改输入"的块（P5-04）。

    形态与 POTCAR 拼装块一致（``python3 - ARG… <<'TAG'``）：程序由**引擎**给
    （它才知道自己的输入格式），平台只负责执行——平台仍然不认识任何引擎名。

    失败处理是硬性的（写 ``STAGING_FAILED=geometry:…`` 与 ``EXIT_CODE=4`` 并以 4 退出）：
    如果这里静默跳过，第二步就会拿**原始构型**继续算，而三源判定会觉得"算完了、也对"
    ——那正是 P5-01 里两步骤链悄悄没接上的样子。

    ``EXIT_CODE`` 必须与 ``STAGING_FAILED`` **同时**写（PL-2）：``read_heartbeat``
    只把 ``EXIT_CODE=`` 当终态，只写 ``STAGING_FAILED`` 时作业会被永远当成"仍在运行"，
    下游空等到超时（local 平台没有调度器兜底）。这里与
    :func:`render_staging_script` 的失败路径同一口径（退出码 4）。
    """
    patch = spec.geometry
    if patch is None or "geometry" not in spec.prepare:
        return []
    source = shlex.quote(patch.source_file)
    target = shlex.quote(patch.input_file)
    return [
        "",
        f"# ── 上游结构写回输入（prepare: geometry）：{patch.source_file} → {patch.input_file} ──",
        f"if [ ! -s {source} ]; then",
        '  { echo "STAGING_FAILED=geometry:missing-source"; echo "EXIT_CODE=4"; '
        'echo "FINISHED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)"; } >> .assayer_status',
        "  exit 4",
        "fi",
        f"if python3 - {source} {target} <<'{GEOMETRY_HEREDOC_TAG}'",
        patch.program.rstrip(),
        GEOMETRY_HEREDOC_TAG,
        "then",
        f'  echo "GEOMETRY_PATCHED={patch.source_file}->{patch.input_file}" >> .assayer_status',
        "else",
        '  { echo "STAGING_FAILED=geometry:patch-failed"; echo "EXIT_CODE=4"; '
        'echo "FINISHED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)"; } >> .assayer_status',
        "  exit 4",
        "fi",
    ]


def prepare_lines(
    spec: JobSpec,
    step: PlanStep,
    *,
    satisfied: Iterable[tuple[str, str]] = (),
    skipped: Iterable[tuple[str, str]] = (),
) -> list[str]:
    """作业开跑前的全部准备块：上游产物就位 + 引擎要求的前置步骤（P5-04）。

    四个平台走**同一个函数**，免得"local 上改了、SLURM 上忘了"这种只在某条路径上
    出现的漏（P5-02 的模板缺陷就是这么来的）。
    """
    return [
        *render_staging_script(step, satisfied=satisfied, skipped=skipped),
        *geometry_patch_lines(spec),
    ]


class PlatformError(RuntimeError):
    """平台层错误（连接、传输、调度器命令失败）。"""


class SchedulerState(str, Enum):
    """调度器状态原样保留（映射到作业状态由 ``models.state.map_scheduler_state`` 负责）。"""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"
    NODE_FAIL = "NODE_FAIL"
    PREEMPTED = "PREEMPTED"
    SUSPENDED = "SUSPENDED"
    UNKNOWN = "UNKNOWN"


class CommandResult(BaseModel):
    """一次远端命令的结果（保留 stdout/stderr 供审计与报错解释）。"""

    model_config = ConfigDict(extra="forbid")

    command: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0

    def raise_for_status(self, what: str = "") -> CommandResult:
        if not self.ok:
            raise PlatformError(
                f"远端命令失败（{what or self.command}）：exit={self.exit_code}\n"
                f"stdout: {self.stdout[-2000:]}\nstderr: {self.stderr[-2000:]}"
            )
        return self


class JobHandle(BaseModel):
    """提交结果。"""

    model_config = ConfigDict(extra="forbid")

    remote_job_id: str
    remote_dir: str
    submitted_at: str | None = None
    raw_output: str = ""

    @property
    def is_valid(self) -> bool:
        return bool(self.remote_job_id.strip())


class TransferReport(BaseModel):
    """一次上传/下载的结果与校验结论。

    ``verified`` 是**三态**语义（没有单独的 "attempted" 字段，用 ``diagnostics`` 区分）：

    * ``True``：校验**尝试过且全部通过**——每个请求文件都拿到了远端哈希、与本地
      sha256 相等；远端 ``sha256sum`` 输出里的无关噪声行（HPC 登录 shell 打的
      ``Lmod: loaded …`` 等）只进 ``diagnostics``，不影响本值。
    * ``False`` 且 ``diagnostics`` 非空：校验**尝试过但未通过/未完成**——哈希不一致、
      请求文件缺哈希、文件缺失、校验手段不可用等，原因逐条列在 ``diagnostics`` 里
      （"产物未生成/未拉回"与"校验手段不可用"应分开写，不要混成"执行失败"）。
    * ``False`` 且 ``diagnostics`` 为空（兜底：调用方显式 ``verify=False``）：**未尝试**
      校验。

    两条传输后端的策略：**上传**在"尝试过但失败"时抛 :class:`PlatformError`
    （内容可能是错的，不能让"已上传但未校验"静默进入提交）；**下载**失败闭合但不抛错，
    由调用方按 ``verified`` 展示"未校验"并决定是否继续（产物可能还没生成）。
    """

    model_config = ConfigDict(extra="forbid")

    files: dict[str, int] = Field(default_factory=dict, description="文件名 → 字节数")
    hashes: dict[str, str] = Field(default_factory=dict, description="文件名 → sha256")
    verified: bool = False
    method: str = "sftp"
    diagnostics: list[str] = Field(default_factory=list)


class JobDetails(BaseModel):
    """``scontrol show job`` 的关键字段（抢占检测用，P2-03）。

    调度器的列表查询（``squeue``/``sacct``）只给一个状态字符串；判断"这次打断是抢占
    还是自己超时"还需要 ``PreemptTime``/``RestartCnt`` 这类细节。这里只留控制器真正
    用到的字段，其余原样放 ``raw`` 供审计（不猜没见过的字段含义）。
    """

    model_config = ConfigDict(extra="forbid")

    job_id: str
    state: str = ""
    reason: str = ""
    #: 当前是否**正被**抢占（``JobState=PREEMPTED``，或 SLURM 以 suspend 方式抢占）。
    #: 注意与 ``preempt_time`` 区分：后者是历史记录，作业可能已被调度器重新拉起。
    preempted: bool = False
    #: 最近一次被抢占的时间（SLURM 的 ``PreemptTime``；``None`` = 从未被抢占）。
    preempt_time: str | None = None
    restart_count: int = 0
    exit_code: str | None = None
    raw: dict[str, str] = Field(default_factory=dict)

    @property
    def summary(self) -> str:
        status = self.state or "UNKNOWN"
        if self.preempted and self.preempt_time:
            return f"{status}（抢占于 {self.preempt_time}）"
        return status


class EnvProbe(BaseModel):
    """远端环境探测结果（``assayer doctor`` 与提交脚本都用它）。"""

    model_config = ConfigDict(extra="forbid")

    host: str
    reachable: bool = False
    workdir_writable: bool = False
    scratch_writable: bool = False
    potcar_root: str | None = None
    potcar_readable: bool = False
    potcar_elements_present: list[str] = Field(default_factory=list)
    modules_available: dict[str, bool] = Field(default_factory=dict)
    executables: dict[str, str] = Field(default_factory=dict)
    scheduler_available: bool = False
    scheduler_name: str | None = None
    disk_free_gb: float | None = None
    #: 容器化运行环境的探测结果（P5-03）；``None`` = 这个平台没配容器。
    container: ContainerProbe | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.reachable and self.workdir_writable and not self.errors


class PlatformAdapter(ABC):
    """平台适配器契约（设计文档 §3.5）。"""

    name: str = ""
    scheduler: str = ""
    #: 提交脚本的文件名（P5-02）。**由平台自己声明**，组合根不再写
    #: ``"job.slurm" if scheduler == "slurm" else "run.sh"``：那样每加一个调度器
    #: 都要改一次 CLI，而"新增调度器只落 ``platforms/``"是 P5-02 的验收判据。
    submit_script_name: str = "run.sh"
    #: 是否支持"调度器层面的任务依赖"（``submit(depends_on=…)`` 真会生效）。
    #: 只有真调度器平台为 ``True``；无调度器平台即便收到上游作业号也无处表达，
    #: 调用方据此决定"要不要费劲解析上游作业号"以及"要不要写进提交标记"。
    supports_dependencies: bool = False

    def __init__(self, spec: PlatformSpec) -> None:
        self.spec = spec

    # ------------------------------------------------------------------ 渲染

    @abstractmethod
    def render_submit_script(
        self,
        step: PlanStep,
        *,
        files: Mapping[str, str | bytes] | None = None,
        env: dict[str, str] | None = None,
        satisfied: Iterable[tuple[str, str]] = (),
        skipped: Iterable[tuple[str, str]] = (),
    ) -> str:
        """生成提交脚本（纯函数：同输入同输出，便于离线验收）。

        ``satisfied`` 是"已由 CAS 产物回放预置到作业目录"的 ``(上游步骤名, 产物名)``
        集合：这些产物不进等待循环（上游被 CAS 命中跳过，远端根本没有它的目录），
        见 :func:`render_staging_script`。

        ``skipped`` 是"可选项没有就算了"的同类集合（如 ``LWAVE=false`` 的 WAVECAR）：
        既不等待也不失败，只留一条 ``STAGING_SKIPPED``。

        容器化（P5-03）**不是**这里的参数：它是平台的运行环境属性
        （``spec.env.container``），由各适配器在渲染时自己套上。P0 时代这里有个
        ``use_container`` 占位参数，从来没人传过——一个"每次调用都要记得开"的开关
        迟早会被漏掉，而平台配置是声明式的、可审查的。
        """

    # ------------------------------------------------------------------ 容器

    @property
    def container(self) -> ContainerConfig | None:
        """本平台的容器配置（``None`` = 直接在宿主机上跑引擎）。"""
        return self.spec.env.container

    def probe_container(self) -> ContainerProbe | None:
        """探测容器运行时与镜像（没配容器时返回 ``None``）。"""
        return None

    def container_facts(self) -> dict[str, str]:
        """进溯源的容器事实（没配容器就是空 dict）。"""
        return {}

    # ------------------------------------------------------------------ 远端

    @abstractmethod
    def probe_environment(self) -> EnvProbe:
        """探测远端环境（doctor）。"""

    @abstractmethod
    def ensure_remote_dir(self, remote_dir: str) -> CommandResult:
        """幂等创建远端目录。"""

    @abstractmethod
    def upload_files(self, remote_dir: str, files: Mapping[str, str | bytes]) -> TransferReport:
        """上传输入文件并**校验哈希**（设计文档 §8.1）。

        契约（与 :class:`TransferReport` 的三态语义一致）：

        * 校验尝试过且全部匹配 → 返回 ``verified=True``；
        * 哈希不一致、请求文件缺哈希、或**校验手段不可用**（远端没有 ``sha256sum``、
          读回远端内容失败等）→ 必须抛 :class:`PlatformError`。上传已经发生、内容
          可能是错的，不能"标未校验后继续提交"；
        * 远端哈希输出里的无关噪声行只进 ``diagnostics``，**不参与失败判定**；
        * 调用方传 ``verify=False`` 时可不校验，此时 ``verified=False`` 且无诊断。

        两条 SSH 后端（系统 ``ssh`` / ``asyncssh``）必须实现同一策略，保证"可互换"。
        """

    def write_remote_text(self, remote_dir: str, name: str, text: str) -> None:
        """写一个远端小文件（提交标记等恢复元数据；P2-07）。

        单列一个方法而不是直接用 :meth:`upload_files`：提交标记是恢复用的元数据，
        不该混进"业务输入上传"的记录（测试要断言"续算没重传 WAVECAR/CHGCAR"，
        标记不能干扰那些断言，也不该出现在传输报表里）。
        """
        self.upload_files(remote_dir, {name: text})

    @abstractmethod
    def submit(
        self,
        remote_dir: str,
        script_name: str = "job.slurm",
        *,
        depends_on: Sequence[str] | None = None,
    ) -> JobHandle:
        """提交作业，返回 :class:`JobHandle`——作业号在 ``handle.remote_job_id``。

        返回值**不是**裸 ``job_id`` 字符串：``JobHandle`` 一起带 ``remote_dir`` /
        ``submitted_at`` / ``raw_output``，作业号在 ``remote_job_id`` 字段。四个
        适配器在调度器没返回可解析作业号时**抛 :class:`PlatformError`**，不会返回
        空号的 handle；``handle.is_valid`` 留着做防御性检查即可。

        ``depends_on`` 是**上游作业号**列表（P3-01 未决项 3）。只有带调度器的平台
        才用它（SLURM 翻成 ``--dependency=afterok:<id1>:<id2>``，让下游在调度器层面
        等上游结束，而不是占着槽位在脚本里 spin）；没有调度器的平台直接忽略——
        正确性始终由作业脚本里的"等上游 ``.assayer_status``"块保证，调度器依赖只是
        "不占槽"的优化。传 ``None``/空表示没有可钉的依赖（未提交、CAS 命中、跨 run）。
        """

    @abstractmethod
    def query(self, job_ids: list[str]) -> dict[str, SchedulerState]:
        """批量查询作业状态：作业号 → :class:`SchedulerState`（跨平台抽象）。

        **这是抽象，不绑定某个调度器**：具体命令是各适配器的事实（SLURM 查
        ``squeue``+``sacct``、PBS 查 ``qstat``、LSF 查 ``bjobs``）；``local``
        没有调度器可查，一律返回 ``UNKNOWN``（终态信号由 CLI 读作业目录里的心跳）。
        查不到的作业**不许猜"成功"**——归到 ``UNKNOWN``，由调用方按"证据缺失"
        处理（缺证据拒绝判定、不自动重提）。
        """

    def inspect_job(self, job_id: str) -> JobDetails | None:
        """读作业的详细字段（``scontrol show job``；抢占检测用，P2-03）。

        默认返回 ``None``：没有调度器、或调度器不提供这类细节的平台（``local``）
        拿不到证据。**调用方必须把 ``None`` 当成"这一路证据缺失"**——不能据此
        推断"没有被抢占"，也不能据此推断"被抢占了"。
        """
        return None

    @abstractmethod
    def cancel(self, job_id: str, *, remote_dir: str | None = None) -> None:
        """取消作业。

        ``remote_dir`` 给"没有调度器"的平台一个只杀自己作业的抓手（按作业目录里的
        pid 文件杀进程组）；调度器平台可以忽略它——``scancel`` 本来就按 job id 精确
        取消。默认实现里它是可选参数，老实现不改签名也能继续工作。
        """

    @abstractmethod
    def collect_outputs(self, remote_dir: str, files: list[str], local_dir: str) -> TransferReport:
        """拉回结果文件并校验哈希。"""

    def fetch_text_files(
        self, remote_dir: str, files: list[str], *, full: bool = False
    ) -> dict[str, str]:
        """直接读回文本文件（不落盘）。

        ``full=False``（默认）时对 OUTCAR 只返回"头部 + 关键行摘要"，与
        :func:`summarize_outcar_text` 的口径一致；``full=True`` 返回整份文件
        （``assayer fetch`` 的解析器要算最大受力与能量，摘要会丢掉最后一段
        TOTAL-FORCE 块）。

        **实现边界（如实）**：基类没有远端命令通道，只能经 :meth:`collect_outputs`
        把文件整份拉回来再本地过滤——``full`` 的**语义**被尊重了，但**带宽**没省。
        有远端 shell 的平台应覆写本方法把摘要算在远端（``LocalAdapter`` 及其
        调度器子类就是这样：``full=False`` 时远端只 ``head``/``grep``）。
        """
        from pathlib import Path

        evidence_dir = Path(".assayer") / "evidence"
        report = self.collect_outputs(remote_dir, files, str(evidence_dir))
        payload: dict[str, str] = {}
        for name in files:
            if name not in report.files and name not in report.hashes:
                continue
            path = evidence_dir / Path(name).name
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if Path(name).name == "OUTCAR" and not full:
                text = summarize_outcar_text(text)
            payload[name] = text
        return payload

    def stat_remote_files(self, remote_dir: str, files: list[str]) -> dict[str, int]:
        """探测远端文件大小（字节）：断点续算判断"断点文件是否存在且非空"。

        默认返回 ``{}``（不知道）。**不知道比猜错安全**：调用方会把"查不到"当成
        没有断点——那样只会多算一遍，不会拿半个断点去续算。
        有传输能力的适配器应覆盖它，用一次 ``stat -c '%s %n'`` 批量查完。
        """
        return {}

    # ------------------------------------------------------------------ 工具

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "scheduler": self.scheduler,
            "host": self.spec.connection.target,
            "remote_workdir": self.spec.connection.remote_workdir,
            "partition": self.spec.resources.default_partition,
            "cores_per_node": self.spec.resources.cores_per_node,
            "walltime_max": self.spec.resources.walltime_max,
        }
