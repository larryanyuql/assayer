"""OUTCAR 解析器与三源交叉判定（设计文档 §3.5、§3.6，任务 P0-08 / P0-10）。

**全局判据 3**：``converged`` 必须由三个来源联合判定——

============  ==========================  ==================================
来源          提供什么                    局限
============  ==========================  ==================================
scheduler     squeue/sacct: 完成/超时/失败  看不出 VASP 是否真的算对
exit_code     ``.assayer_status`` 的退出码  进程被杀时可能缺失
outcar        收敛证据、能量、最大受力      需要把文件拉回来
============  ==========================  ==================================

三者结合才能区分"**作业成功但计算未收敛**"——DFT 自动化里最常见的静默失败。
因此 :class:`~assayer.models.result.ConvergenceReport` 会显式记录
``incomplete_sources``：缺失来源本身就是可疑信号，不允许被忽略。

解析器只读文本、不做物理判断；容差与判据来自配方/配置，不写死在这里。
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from assayer.engines.heartbeat import parse_assayer_status as _parse_assayer_status
from assayer.engines.text import decode
from assayer.engines.vasp.doscar import DoscarFormatError, parse_doscar
from assayer.engines.vasp.eigenval import (
    EigenvalFormatError,
    parse_eigenval,
    parse_icharg_from_outcar,
)
from assayer.engines.vasp.elastic import ElasticModuliError, parse_elastic_moduli
from assayer.models.result import (
    ConvergenceEvidence,
    ConvergenceReport,
    EvidenceSource,
    ParsedResult,
    Provenance,
)

# ---------------------------------------------------------------------------
# 正则（全部锚定到 VASP 的固定行格式；匹配失败一律当作"证据缺失"而不是"通过"）
# ---------------------------------------------------------------------------

RE_VASP_VERSION = re.compile(r"vasp\.(\d+\.\d+(?:\.\d+)?)")
RE_BANNER_VERSION = re.compile(r"VASP\s+version\s*:?\s*([0-9.]+)", re.IGNORECASE)
RE_ACCURACY = re.compile(r"reached required accuracy", re.IGNORECASE)
RE_ABORT = re.compile(r"aborting loop because EDIFF is reached", re.IGNORECASE)
RE_FORCES_HEADER = re.compile(r"FORCES:\s*max atom,\s*RMS")
RE_TOTAL_FORCE_BLOCK = re.compile(r"TOTAL-FORCE \(eV/Angst\)")
#: TOTAL-FORCE 块的数据行：**6 个数**（3 坐标 + 3 力分量），没有前导序号。
#: 别写成"序号 + 6 个数"——vasp_std 的实际输出里序号根本没印出来（2026-10-01 实测）。
RE_TOTAL_FORCE_ROW = re.compile(
    r"^\s*(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+"
    r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$"
)
RE_FREE_ENERGY_TOTEN = re.compile(r"free\s+energy\s+TOTEN\s*=\s*(-?\d+\.\d+)", re.IGNORECASE)
RE_ENERGY_SIGMA0 = re.compile(r"energy\(sigma->0\)\s*=\s*(-?\d+\.\d+)", re.IGNORECASE)
RE_ENERGY_NO_ENTROPY = re.compile(
    r"energy\s*\(after\s*df\s*=\s*0\)\s*=\s*(-?\d+\.\d+)", re.IGNORECASE
)
RE_ELAPSED = re.compile(r"Elapsed time \(sec\):\s*([0-9.]+)", re.IGNORECASE)
RE_TOTAL_CPU = re.compile(r"Total CPU time used \(sec\):\s*([0-9.]+)", re.IGNORECASE)
RE_FAILURE_MARKERS = (
    re.compile(r"Error EDDDAV", re.IGNORECASE),
    re.compile(r"ZBRENT: fatal error", re.IGNORECASE),
    re.compile(r"VERY BAD NEWS", re.IGNORECASE),
    re.compile(r"LAPACK: Routine ZPOTRF failed", re.IGNORECASE),
    re.compile(r"internal error in subroutine", re.IGNORECASE),
    re.compile(r"Fatal error in PMPI", re.IGNORECASE),
)
RE_EDIFFG = re.compile(r"EDIFFG\s*=\s*(-?\d+\.\d+)", re.IGNORECASE)
#: OUTCAR 回显的 INCAR：``NSW`` 决定这是"静态计算"还是"离子弛豫"。
#: 静态（NSW=0）没有离子收敛标记，电子步的 EDIFF 收敛行就是它的证据。
RE_NSW = re.compile(r"NSW\s*=\s*(\d+)", re.IGNORECASE)
#: ── 口径回显（P3-02）── 形成能/表面能/缺陷形成能都是多个大数相减，
#: "参考相是否真的用了同一个 ENCUT/泛函/赝势/+U"必须能从**实际输出**核对，
#: 而不是相信请求里写了什么。这里只抓 VASP 回显的 INCAR 行。
#:
#: ⚠️ **必须锚定行首**：OUTCAR 里还有别的行提到这些词——
#: `EFERMI_NEDOS = 21; number of points for ismear=-14 and -15`、
#: 建议文字里的 `using a different smearing scheme ISMEAR = 1 or 2 for metals`。
#: 不锚定就会把 ISMEAR 读成 -14 / 1（真实算例上撞到过：三个作业的展宽被判成不一致）。
RE_ENCUT_ECHO = re.compile(r"^\s*ENCUT\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE | re.MULTILINE)
RE_ISMEAR_ECHO = re.compile(r"^\s*ISMEAR\s*=\s*(-?\d+)", re.IGNORECASE | re.MULTILINE)
RE_SIGMA_ECHO = re.compile(r"^\s*SIGMA\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE | re.MULTILINE)
RE_ISPIN_ECHO = re.compile(r"^\s*ISPIN\s*=\s*(\d+)", re.IGNORECASE | re.MULTILINE)
RE_NELECT_ECHO = re.compile(
    r"^\s*NELECT\s*=\s*(-?[0-9]+(?:\.[0-9]+)?)", re.IGNORECASE | re.MULTILINE
)
RE_GGA_ECHO = re.compile(r"^\s*GGA\s*=\s*([A-Za-z0-9]+)", re.MULTILINE)
RE_LDAU_ECHO = re.compile(
    r"^\s*LDAU\s*=\s*(\.TRUE\.|\.FALSE\.|[TF])\b", re.IGNORECASE | re.MULTILINE
)
#: OUTCAR 回显的 INCAR ``LORBIT``。**DOSCAR 自己不写 LORBIT**，投影列到底是
#: ``LORBIT=10``（l 分解）还是 ``LORBIT=11``（lm 分解）只有 OUTCAR/INCAR 能说清；
#: 4 列二义性（s/p_y/p_z/p_x vs s/p/d/f）就靠它消解。
#:
#: **不能锚定行首**：真实 OUTCAR 的回显可以是行尾内联（实测仓库 fixture
#: ``Si2_relaxed_converged.OUTCAR``：``ISMEAR = 0; SIGMA = 0.050 LORBIT = 11``）。
#: 用"独立的 LORBIT 记号 + 等号"匹配——负向后视挡住 ``LORBIT_XXX`` / ``MY_LORBIT``
#: 这类别的标签；``\s*=`` 保证 ``LORBIT 11``（无等号）和建议文字不会被当成参数。
RE_LORBIT_ECHO = re.compile(r"(?<![A-Za-z0-9_])LORBIT\s*=\s*(\d+)", re.IGNORECASE)

#: 调度器终态 → （是否正常结束, 说明）
SCHEDULER_TERMINAL_OK = {"COMPLETED", "CD"}
SCHEDULER_TERMINAL_BAD = {
    "FAILED": "调度器报告 FAILED",
    "TIMEOUT": "墙钟耗尽（TIMEOUT）",
    "CANCELLED": "作业被取消（CANCELLED）",
    "NODE_FAIL": "节点故障（NODE_FAIL）",
    "OUT_OF_MEMORY": "内存超限（OUT_OF_MEMORY）",
    "BOOT_FAIL": "节点启动失败（BOOT_FAIL）",
    "DEADLINE": "达到 deadline",
    "PREEMPTED": "被抢占（PREEMPTED）",
}


# ---------------------------------------------------------------------------
# 底层解析
# ---------------------------------------------------------------------------


def parse_outcar(text: str) -> dict[str, Any]:
    """把 OUTCAR 解析成结构化证据字典（不判定收敛，只收集事实）。"""
    facts: dict[str, Any] = {
        "has_content": bool(text.strip()),
        "vasp_version": None,
        "accuracy_marker": False,
        "edi_f_reached": False,
        "energy_ev": None,
        "energy_sigma0_ev": None,
        "energy_no_entropy_ev": None,
        "max_force_ev_per_ang": None,
        "rms_force_ev_per_ang": None,
        "elapsed_seconds": None,
        "cpu_seconds": None,
        "failure_markers": [],
        "edi_fg": None,
        "nsw": None,
        "num_ionic_steps": 0,
        # 口径回显（P3-02）：实际用到的 ENCUT/展宽/自旋/电子数/泛函/+U
        "encut_ev": None,
        "ismear": None,
        "sigma": None,
        "ispin": None,
        "nelect": None,
        "gga": None,
        "lda_u": None,
    }
    if not facts["has_content"]:
        return facts

    first_lines = text[:4096]
    match = RE_VASP_VERSION.search(text) or RE_BANNER_VERSION.search(first_lines)
    if match:
        facts["vasp_version"] = match.group(1)

    facts["accuracy_marker"] = bool(RE_ACCURACY.search(text))
    facts["edi_f_reached"] = bool(RE_ABORT.search(text))

    energies = [float(m.group(1)) for m in RE_FREE_ENERGY_TOTEN.finditer(text)]
    if energies:
        facts["energy_ev"] = energies[-1]
    sigma0 = [float(m.group(1)) for m in RE_ENERGY_SIGMA0.finditer(text)]
    if sigma0:
        facts["energy_sigma0_ev"] = sigma0[-1]
    no_entropy = [float(m.group(1)) for m in RE_ENERGY_NO_ENTROPY.finditer(text)]
    if no_entropy:
        facts["energy_no_entropy_ev"] = no_entropy[-1]

    (
        facts["max_force_ev_per_ang"],
        facts["rms_force_ev_per_ang"],
        facts["num_ionic_steps"],
    ) = _parse_last_forces(text)

    elapsed = RE_ELAPSED.findall(text)
    if elapsed:
        facts["elapsed_seconds"] = float(elapsed[-1])
    cpu = RE_TOTAL_CPU.findall(text)
    if cpu:
        facts["cpu_seconds"] = float(cpu[-1])

    facts["failure_markers"] = [
        pattern.pattern for pattern in RE_FAILURE_MARKERS if pattern.search(text)
    ]
    ediffg = RE_EDIFFG.findall(text)
    if ediffg:
        facts["edi_fg"] = float(ediffg[-1])
    nsw = RE_NSW.findall(text)
    if nsw:
        facts["nsw"] = int(nsw[-1])
    facts.update(_parse_incar_echo(text))
    return facts


def _parse_incar_echo(text: str) -> dict[str, Any]:
    """从 OUTCAR 的 INCAR 回显里取"这次计算实际用了什么"（P3-02 口径核对）。

    为什么不用 ``.assayer_status`` 或结果库里的参数：那些是**我们以为**发过去的；
    形成能/表面能/缺陷形成能是多个作业相减，"参考相到底用了哪个 ENCUT / 哪个泛函 /
    有没有 +U"必须从 VASP 自己的回显核对。缺一项就返回 ``None``——宁可说"不知道"，
    也不要拿默认值去比对。
    """
    # INCAR 回显在文件前部；OUTCAR 可能有几十 MB，别对整份文件跑 7 条正则
    header = text[:400_000]

    def _last_float(pattern: re.Pattern[str]) -> float | None:
        matches = pattern.findall(header)
        return float(matches[-1]) if matches else None

    def _last_int(pattern: re.Pattern[str]) -> int | None:
        matches = pattern.findall(header)
        return int(matches[-1]) if matches else None

    lda_u: bool | None = None
    ldau_matches = RE_LDAU_ECHO.findall(header)
    if ldau_matches:
        literal = ldau_matches[-1].strip().lower()
        lda_u = literal in {".true.", "t"}
    gga_matches = RE_GGA_ECHO.findall(header)
    return {
        "encut_ev": _last_float(RE_ENCUT_ECHO),
        "ismear": _last_int(RE_ISMEAR_ECHO),
        "sigma": _last_float(RE_SIGMA_ECHO),
        "ispin": _last_int(RE_ISPIN_ECHO),
        "nelect": _last_float(RE_NELECT_ECHO),
        "gga": gga_matches[-1].upper() if gga_matches else None,
        "lda_u": lda_u,
    }


#: INCAR 回显在 OUTCAR **前部**；真实 OUTCAR 常有 10²–10³ MB，不必整份读/扫。
#: 与 :func:`_parse_incar_echo` 同口径（400k 字符足够覆盖 INCAR 段）。
_LORBIT_SCAN_CHARS = 400_000


def parse_lorbit_from_outcar(text: str | None) -> int | None:
    """从 OUTCAR 回显的 INCAR 里取**原始** ``LORBIT`` 值（没回显才返回 ``None``）。

    回显既可能是独立行（``LORBIT = 11``），也可能内联在别的参数行尾
    （``ISMEAR = 0; SIGMA = 0.050 LORBIT = 11``）——真实 OUTCAR 两种都有，
    所以匹配"行内独立的 LORBIT 记号 + 等号"，而不是锚定行首。

    这里不替调用方解释档位：``LORBIT=12``（DOSCAR 布局同 11）与 ``LORBIT=2``
    （不消解 4 列二义性）必须区分开，否则会给出"OUTCAR 里没有 LORBIT 记录"这种
    与事实不符的提示。DOSCAR 解析请用 :func:`lorbit_for_doscar`。
    """
    if not text:
        return None
    matches = RE_LORBIT_ECHO.findall(text[:_LORBIT_SCAN_CHARS])
    if not matches:
        return None
    return int(matches[-1])


def lorbit_for_doscar(lorbit: int | None) -> int | None:
    """把 INCAR 的 ``LORBIT`` 归一成 ``doscar.parse_doscar(lorbit=)`` 接受的档位。

    * ``10`` / ``11``：原样返回（分别对应 l 分解 / lm 分解）；
    * ``12``：DOSCAR 投影布局与 ``11`` **相同**（VASP Wiki：12 只是让 PROCAR 额外
      带相位/虚部），所以归一到 11——4 列仍是 ``s/p_y/p_z/p_x``；
    * 其他取值（0/1/2/5…）不改变"4 列二义性"，返回 ``None`` 由解析器明确拒绝。
    """
    if lorbit in (10, 11):
        return lorbit
    if lorbit == 12:
        return 11
    return None


def describe_doscar_error(error: DoscarFormatError, lorbit: int | None) -> str:
    """给 DOSCAR 解析异常补上"LORBIT 不能消歧"时的可操作提示。

    ``lorbit`` 传 **OUTCAR 的原始回显值**（不是 :func:`lorbit_for_doscar` 的结果）：
    只有这样才能区分"文件里根本没有 LORBIT"和"有 LORBIT=2 这类不能消歧的值"——
    两者的下一步动作不同，混成一句"没有记录"会误导人。
    """
    message = str(error)
    if "二义" not in message:
        return message
    if lorbit is None:
        return (
            message + "；DOSCAR 4 列需 LORBIT=10/11（LORBIT=12 的 DOSCAR 同 11）；"
            "OUTCAR 里没有 LORBIT 记录。"
            "请把 OUTCAR 与 DOSCAR 一起拉回（`assayer fetch --files OUTCAR,DOSCAR`），"
            "或确认 INCAR 的 LORBIT 后重算；DOSCAR 本身不含 LORBIT"
        )
    if lorbit in (10, 11, 12):
        # 已归一成可用档位，正常不会因"二义"报错；防御性返回原文。
        return message
    return (
        message + f"；OUTCAR 回显 LORBIT={lorbit}，但 DOSCAR 4 列只由 LORBIT=10/11"
        "（或 12，DOSCAR 同 11）消歧；这个档位的投影布局无法从文件确定，"
        "请改用 LORBIT=10/11 重算，或显式给 orbital_scheme='lm_sp'/'l_spdf'"
    )


def _parse_last_forces(text: str) -> tuple[float | None, float | None, int]:
    """取**最后一个**离子步的 max/RMS 受力，并数出离子步数。

    两种真实的 OUTCAR 布局都要认（2026-10-01 在测试机上实测）：

    1. **逐离子对的力块**（最常见，``TOTAL-FORCE (eV/Angst)``）::

           POSITION                                       TOTAL-FORCE (eV/Angst)
           ---------------------------------------------------------------------
                 0.00000      0.00000      0.00000        -0.000000     -0.000000     -0.000000
                 1.35750      1.35750      1.35750         0.000000      0.000000      0.000000

       每行 = 序号 + 3 个坐标 + 3 个力分量。**必须**从这些分量自己算 max/RMS：
       先前的实现只找 ``FORCES: max atom, RMS`` 汇总行，在 vasp_std 的 band 并行分支下
       该行**根本不会出现**，于是"最大受力"永远是 None（而作业明明收敛了）。

    2. **汇总行**（部分 VASP 版本/并行模式下才有）::

           FORCES: max atom, RMS
             1  0.0089012  0.0023456

    离子步数按 ``TOTAL-FORCE`` 块计数（每个离子步一个块），没有块时退回汇总行计数。
    """
    max_force: float | None = None
    rms_force: float | None = None
    blocks = 0
    for block in RE_TOTAL_FORCE_BLOCK.finditer(text):
        blocks += 1
        # 块内容 = 标题行之后的一组数据行（以分隔线或下一个标题/空行为界）
        cursor = text.find("\n", block.end())
        tail = text[cursor + 1 : cursor + 1 + 200_000]
        components: list[float] = []
        for line in tail.splitlines():
            match = RE_TOTAL_FORCE_ROW.match(line)
            if match is None:
                if components:
                    break  # 该离子步的力块结束
                if line.strip().startswith("---"):
                    continue
                if line.strip():
                    break
                continue
            components.extend(float(value) for value in match.groups()[3:])
        if not components:
            continue
        per_atom = [
            math.sqrt(sum(components[i + k] ** 2 for k in range(3)))
            for i in range(0, len(components), 3)
        ]
        max_force = max(per_atom)
        rms_force = math.sqrt(sum(value**2 for value in per_atom) / len(per_atom))

    if blocks:
        return max_force, rms_force, blocks

    # 回退：老式汇总行
    steps = 0
    for match in RE_FORCES_HEADER.finditer(text):
        steps += 1
        tail = text[match.end() : match.end() + 800]
        for line in tail.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            numbers = re.findall(r"(-?\d+\.\d+)", stripped)
            if len(numbers) >= 2 and stripped[0].isdigit():
                max_force = float(numbers[0])
                rms_force = float(numbers[1])
                break
    return max_force, rms_force, steps


def parse_assayer_status(text: str) -> dict[str, Any]:
    """解析远端自检文件 ``.assayer_status``（``KEY=VALUE`` 行）。

    P5-01 起实现搬到 :mod:`assayer.engines.heartbeat`（引擎无关，QE 也要读同一份
    心跳）；这里保留同名函数只为既不打断既有 import 路径，也保持本模块"VASP 解析
    入口都在一个模块里"的阅读习惯。
    """
    return _parse_assayer_status(text)


# ---------------------------------------------------------------------------
# 三源交叉判定
# ---------------------------------------------------------------------------


def convergence_report_from_outputs(
    outputs: Mapping[str, str | bytes],
    *,
    require_sources: tuple[str, ...] = ("scheduler", "exit_code", "outcar"),
) -> ConvergenceReport:
    """三源交叉判定（全局判据 3）。

    ``outputs`` 的键约定：

    * ``OUTCAR``：OUTCAR 正文（必需，否则无法判定"算没算对"）
    * ``.assayer_status``：远端自检（退出码等）
    * ``scheduler_state``：``sacct``/``squeue`` 给出的终态字符串
    """
    evidence: list[ConvergenceEvidence] = []
    incomplete: list[str] = []
    used: list[EvidenceSource] = []

    # ── 源 1：调度器 ──
    raw_state = decode(outputs.get("scheduler_state") or outputs.get("SCHEDULER_STATE")).strip()
    scheduler_ok = False
    scheduler_reason: str | None = None
    if raw_state:
        used.append("scheduler")
        terminal = raw_state.upper()
        if terminal in SCHEDULER_TERMINAL_OK:
            scheduler_ok = True
            evidence.append(
                ConvergenceEvidence(
                    source="scheduler",
                    detail=f"调度器状态 {terminal}",
                    value=terminal,
                    positive=True,
                )
            )
        else:
            scheduler_reason = SCHEDULER_TERMINAL_BAD.get(
                terminal, f"调度器状态 {terminal} 非正常完成"
            )
            evidence.append(
                ConvergenceEvidence(
                    source="scheduler", detail=scheduler_reason, value=terminal, positive=False
                )
            )
    else:
        incomplete.append("scheduler")

    # ── 源 2：退出码 ──
    status = parse_assayer_status(decode(outputs.get(".assayer_status")))
    exit_code = status.get("exit_code")
    exit_ok = False
    if exit_code is not None:
        used.append("exit_code")
        exit_ok = int(exit_code) == 0
        evidence.append(
            ConvergenceEvidence(
                source="exit_code",
                detail=f"VASP 退出码 {exit_code}",
                value=exit_code,
                positive=exit_ok,
            )
        )
    else:
        incomplete.append("exit_code")

    # ── 源 3：OUTCAR ──
    outcar_text = decode(outputs.get("OUTCAR"))
    facts = parse_outcar(outcar_text)
    outcar_ok = False
    if facts["has_content"]:
        used.append("outcar")
        if facts["failure_markers"]:
            evidence.append(
                ConvergenceEvidence(
                    source="outcar",
                    detail=f"OUTCAR 出现致命错误标记：{facts['failure_markers']}",
                    value=facts["failure_markers"],
                    positive=False,
                )
            )
        elif facts["accuracy_marker"]:
            outcar_ok = True
            evidence.append(
                ConvergenceEvidence(
                    source="outcar",
                    detail="OUTCAR 出现 'reached required accuracy'",
                    value=True,
                    positive=True,
                )
            )
        else:
            evidence.append(
                ConvergenceEvidence(
                    source="outcar",
                    detail=(
                        "OUTCAR 没有收敛标记（'reached required accuracy'）；"
                        f"已完成 {facts['num_ionic_steps']} 个离子步，"
                        f"最终最大受力 {facts['max_force_ev_per_ang']} eV/Å"
                    ),
                    value=facts["max_force_ev_per_ang"],
                    positive=False,
                )
            )
    else:
        incomplete.append("outcar")

    # ── 源 3b：非自洽（ICHARG=11）的电子结构输出 ──
    # 能带/DOS 步本来就不做 SCF：OUTCAR 里不会有 "reached required accuracy"，
    # 它们的"算对了"体现为 EIGENVAL/DOSCAR 的结构完整（k 点数、带数、能量点数
    # 都能读全）。**只在 ICHARG=11 时启用**：否则任何静态 SCF 作业都能靠"写了
    # EIGENVAL"绕过收敛判定（全局判据 3 最怕的就是这种静默放行）。
    electronic_ok = False
    electronic_detail: str | None = None
    if not outcar_ok and not facts["failure_markers"]:
        electronic = _electronic_structure_evidence(outputs, outcar_text)
        # 有限差分（IBRION=6）的作业既不写 'reached required accuracy'（那是结构
        # 弛豫的标记），也不满足 NSW=0 的静态判据——**必须先查它**，否则每一个
        # 算完的弹性作业都会被判成"未收敛"、进不了结果库（P3-03 实测：fetch 之后
        # 结果库里没有弹性步，CLI 只能去扫产物目录）。判据是"张量块完整 + 正常收尾"，
        # 而不是别的信号：这两件事同时成立，只可能是 6 个形变方向真的走完了。
        elastic = _elastic_moduli_evidence(outcar_text) if electronic is None else None
        if elastic is not None:
            elastic_ok, elastic_detail = elastic
            evidence.append(
                ConvergenceEvidence(
                    source="outcar",
                    detail=elastic_detail,
                    value=elastic_ok,
                    positive=elastic_ok,
                )
            )
            if elastic_ok:
                electronic_ok = True
                electronic_detail = elastic_detail
        elif electronic is not None:
            electronic_ok, electronic_source, electronic_detail, electronic_positive = electronic
            used.append(electronic_source)
            evidence.append(
                ConvergenceEvidence(
                    source=electronic_source,
                    detail=electronic_detail,
                    value=electronic_positive,
                    positive=electronic_positive,
                )
            )
            if not electronic_positive:
                electronic_detail = None
        elif facts["nsw"] == 0 and facts["edi_f_reached"]:
            # 静态计算（NSW=0）没有离子收敛标记：电子步达到 EDIFF 就是它的证据。
            # 弛豫（NSW>0）不走这条——中间离子步也会打这行，会被误判成"已收敛"。
            electronic_ok = True
            electronic_detail = (
                "静态计算（NSW=0）：电子步达到 EDIFF（aborting loop because EDIFF is reached）"
            )
            evidence.append(
                ConvergenceEvidence(
                    source="outcar",
                    detail=electronic_detail,
                    value=True,
                    positive=True,
                )
            )

    sources_used = tuple(dict.fromkeys(used))  # 去重且保序
    converged = scheduler_ok and exit_ok and (outcar_ok or electronic_ok)
    reason = _describe(
        converged=converged,
        scheduler_ok=scheduler_ok,
        exit_ok=exit_ok,
        outcar_ok=outcar_ok,
        incomplete=incomplete,
        facts=facts,
        scheduler_detail=scheduler_reason,
        electronic_detail=electronic_detail if electronic_ok else None,
    )
    return ConvergenceReport(
        converged=converged,
        sources_used=sources_used,
        evidence=tuple(evidence),
        reason=reason,
        incomplete_sources=tuple(incomplete),
    )


def _elastic_moduli_evidence(outcar_text: str) -> tuple[bool, str] | None:
    """有限差分（IBRION=6）作业的完成证据：``(是否通过, 说明)``。

    只在**块存在**时给结论：

    * 块完整 + OUTCAR 正常收尾 ⇒ 正面证据（``TOTAL/SYMMETRIZED ELASTIC MODULI``
      是 IBRION=6 走完 6 个形变方向才会印的东西，本身就是"算到了"的指纹）；
    * 块存在但不完整 ⇒ 负面证据（半截张量比没有张量更危险）；
    * 没有块 ⇒ ``None``（这是普通弛豫/静态作业，走别的证据链）。
    """
    if "General timing and accounting" not in outcar_text:
        # 没正常收尾就不下结论：让上层按"缺证据"处理，而不是判成收敛。
        return None
    try:
        moduli = parse_elastic_moduli(outcar_text)
    except ElasticModuliError as exc:
        return False, f"弹性张量块不完整：{exc}"
    if moduli is None:
        return None
    if moduli.total_gpa is None:
        # 只有 SYMMETRIZED/IONIC 而没有 TOTAL：VASP 只在形变**全部走完**后才印
        # TOTAL（它是最终的总模量），缺它就说明作业在中途停了——不能因为"看到
        # 别的块"就判完成。
        return False, "OUTCAR 有弹性模量块但缺 TOTAL（只有 SYMMETRIZED/IONIC）：形变没走完"
    return (
        True,
        "IBRION=6 有限差分完成：弹性张量块完整且 OUTCAR 正常收尾"
        "（这类作业不写 'reached required accuracy'）",
    )


def _electronic_structure_evidence(
    outputs: Mapping[str, str | bytes], outcar_text: str
) -> tuple[bool, EvidenceSource, str, bool] | None:
    """非自洽电子结构步的证据：返回 ``(是否通过, 来源, 说明, 是否正面)``。

    只在 OUTCAR 回显 ``ICHARG = 11`` 时生效。EIGENVAL/DOSCAR 存在但**结构不完整**
    时给负面证据（而不是"没有证据"）——截断的本征值列表比没有文件更危险。
    """
    if parse_icharg_from_outcar(outcar_text) != 11:
        return None

    eigenval_text = decode(outputs.get("EIGENVAL"))
    if eigenval_text.strip():
        try:
            bands = parse_eigenval(eigenval_text)
        except EigenvalFormatError as exc:
            return False, "eigenval", f"ICHARG=11 但 EIGENVAL 不可解析：{exc}", False
        return (
            True,
            "eigenval",
            f"非自洽（ICHARG=11）本征值求解完成：{bands.n_kpoints} 个 k 点 × {bands.n_bands} 条带",
            True,
        )

    doscar_text = decode(outputs.get("DOSCAR"))
    if doscar_text.strip():
        # DOSCAR 不写 LORBIT：投影列含义要从同一份 OUTCAR 的 INCAR 回显取。
        # 取不到时保持 doscar 解析器的"4 列二义性拒绝"，并把可操作提示带进证据。
        lorbit_echo = parse_lorbit_from_outcar(outcar_text)
        lorbit = lorbit_for_doscar(lorbit_echo)
        try:
            dos = parse_doscar(doscar_text, lorbit=lorbit)
        except DoscarFormatError as exc:
            detail = f"ICHARG=11 但 DOSCAR 不可解析：{describe_doscar_error(exc, lorbit_echo)}"
            return False, "doscar", detail, False
        return (
            True,
            "doscar",
            f"非自洽（ICHARG=11）DOS 积分完成：{dos.nedos} 个能量点 × {dos.n_ions} 个离子",
            True,
        )
    return None


def _describe(
    *,
    converged: bool,
    scheduler_ok: bool,
    exit_ok: bool,
    outcar_ok: bool,
    incomplete: list[str],
    facts: dict[str, Any],
    scheduler_detail: str | None = None,
    electronic_detail: str | None = None,
) -> str:
    if converged:
        if incomplete:
            return (
                "三源一致判定为收敛，但有来源缺失（"
                + ", ".join(incomplete)
                + "）：结论可信度降低，请复核证据"
            )
        if not outcar_ok and electronic_detail:
            return f"三源一致：调度器正常结束、退出码 0、{electronic_detail}"
        return "三源一致：调度器正常结束、退出码 0、OUTCAR 有收敛标记"
    parts: list[str] = []
    if not scheduler_ok and "scheduler" in incomplete:
        parts.append("缺少调度器状态")
    elif not scheduler_ok:
        # 带上调度器给出的具体原因（TIMEOUT/PREEMPTED/…），这是判断"能不能续算"的依据
        parts.append(scheduler_detail or "调度器未正常结束")
    if not exit_ok:
        parts.append("退出码为 0 的证据缺失" if "exit_code" in incomplete else "退出码非 0")
    if not outcar_ok:
        parts.append(
            "OUTCAR 无收敛证据（作业成功但计算未收敛，这是最需要警惕的一类）"
            if "outcar" not in incomplete
            else "缺少 OUTCAR"
        )
    if facts.get("failure_markers"):
        parts.append(f"OUTCAR 有致命错误：{facts['failure_markers']}")
    return "；".join(parts) or "证据不足，无法判定"


# ---------------------------------------------------------------------------
# 结果解析
# ---------------------------------------------------------------------------


def parse_vasp_outputs(
    outputs: Mapping[str, str | bytes],
    *,
    step_id: str = "",
    cache_key: str = "",
    force_tolerance: float | None = None,
) -> ParsedResult:
    """把原始输出解析成 :class:`ParsedResult`（设计文档 §4、§3.6 ``outcar_vasp``）。

    **全局判据 4**：``converged=False`` 的结果只带失败原因与证据，
    绝不写结果库——因此这里不做任何"猜测性补偿"（比如强行取个能量填上）。
    """
    report = convergence_report_from_outputs(outputs)
    facts = parse_outcar(decode(outputs.get("OUTCAR")))
    status = parse_assayer_status(decode(outputs.get(".assayer_status")))

    properties: dict[str, Any] = {
        "flags": list(facts["failure_markers"]),
        "edi_f_reached": facts["edi_f_reached"],
        "ionic_steps": facts["num_ionic_steps"],
        "energy_sigma0_ev": facts["energy_sigma0_ev"],
        # 非自洽（ICHARG=11）时 OUTCAR 不会有 SCF 收敛标记，判定改用 EIGENVAL/DOSCAR；
        # 把 ICHARG 落进 properties，事后能解释"为什么这个作业算收敛了"。
        "icharg": parse_icharg_from_outcar(decode(outputs.get("OUTCAR"))),
    }
    if force_tolerance is not None:
        max_force = facts["max_force_ev_per_ang"]
        properties["force_tolerance_ev_per_ang"] = force_tolerance
        properties["force_within_tolerance"] = (
            None if max_force is None else bool(max_force <= force_tolerance + 1e-12)
        )

    walltime = facts["elapsed_seconds"]
    if walltime is None:
        walltime = status.get("elapsed_seconds")
        walltime = float(walltime) if walltime is not None else None

    provenance = Provenance(
        recipe_id="",
        recipe_version="",
        engine="vasp",
        engine_version=facts["vasp_version"] or status.get("vasp_version"),
        submitted_at=status.get("started_at"),
        finished_at=status.get("finished_at"),
        pseudopotential_hash=status.get("potcar_sha256"),
    )

    return ParsedResult(
        step_id=step_id,
        cache_key=cache_key,
        converged=report.converged,
        energy_ev=facts["energy_ev"] if report.converged else None,
        max_force_ev_per_ang=facts["max_force_ev_per_ang"] if report.converged else None,
        properties=properties,
        walltime_seconds=walltime,
        convergence=report,
        provenance=provenance if report.converged else None,
        failure_reason=None if report.converged else report.reason,
    )


def parse_float(text: str, pattern: re.Pattern[str]) -> float | None:
    """辅助：从文本里抓第一个浮点（测试与一次性排查用）。"""
    match = pattern.search(text)
    return float(match.group(1)) if match else None


#: OUTCAR 的费米能级行：``E-fermi :   0.9140     XC(G=0):  -4.9653 ...``。
#: **每个离子步都印一次**（最后一个才是终态的），所以取最后一条。
RE_FERMI = re.compile(r"E-fermi\s*:\s*(-?[0-9]+\.[0-9]+)", re.IGNORECASE)


def fermi_level(text: str) -> float | None:
    """OUTCAR 里最后一个 ``E-fermi``（eV，相对赝势零点）；没有就返回 ``None``。

    功函数 ``W = E_vac − E_F`` 的两个量必须同源：``E_vac`` 来自这次计算的 LOCPOT，
    ``E_F`` 也必须来自这次计算的 OUTCAR。跨作业取 E_F 会把 ISMEAR/网格差
    直接写成功函数差（不同展宽下 E_F 能差 0.05 eV 量级）。
    """
    matches = RE_FERMI.findall(text)
    if not matches:
        return None
    return float(matches[-1])


def is_finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)
