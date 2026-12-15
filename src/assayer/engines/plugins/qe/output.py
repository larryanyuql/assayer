"""``pw.x`` 输出的解析与三源判定 —— QE 侧的 ``outcar_vasp`` 对等物。

**为什么要自己写解析器**：QE 的权威机器可读输出是 ``data-file-schema.xml``，但它
①体积与 OUTCAR 同级（几百 KB 到几 MB），②只有 ``disk_io`` 不为 ``none`` 时才写，
③**不写"算没算完"**——收敛标记只在 ``pw.out``（标准输出）里。三源判定要的正是
"作业说自己结束了"与"引擎说自己收敛了"两件事，所以证据链落在 ``pw.out`` 上，
XML 只作为可选的补充（需要几何时从 XML 读更稳，P5-01 暂未接）。

**全局判据 3**：只看 ``pw.out`` 不够——进程被杀时它可能停在任意一行，而且
``stopping ...`` 之后还可能有能量行。判定要求三源同时成立：
调度器终态 + ``.assayer_status`` 的退出码 + ``pw.out`` 里的收敛标记。

**全局判据 4**：``converged=False`` 的结果只带失败原因与证据，绝不写结果库。

单位：QE 内部用 **Ry / bohr**。这个模块把它们换成 eV / Å / GPa，量纲写在每个常量
的注释里——P3 阶段"单位换错还看起来算对了"的事故不止一次。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from assayer.engines.heartbeat import parse_assayer_status
from assayer.engines.text import decode
from assayer.models.result import (
    ConvergenceEvidence,
    ConvergenceReport,
    EvidenceSource,
    ParsedResult,
    Provenance,
)

#: 1 Ry = 13.605693122994 eV（CODATA 2018）
RY_IN_EV = 13.605693122994

#: 1 bohr = 0.529177210903 Å
BOHR_IN_ANG = 0.529177210903

#: Ry/bohr → eV/Å（力的单位换算）
RY_PER_BOHR_IN_EV_PER_ANG = RY_IN_EV / BOHR_IN_ANG  # ≈ 25.7110

#: kbar → GPa
KBAR_IN_GPA = 0.1

#: 与 VASP 侧同口径的调度器终态集合（sacct/squeue 的状态串）
SCHEDULER_TERMINAL_OK = {"COMPLETED", "CD"}
SCHEDULER_TERMINAL_BAD = {
    "FAILED": "调度器状态 FAILED（作业失败）",
    "CANCELLED": "调度器状态 CANCELLED（被取消）",
    "TIMEOUT": "调度器状态 TIMEOUT（墙钟用尽）",
    "NODE_FAIL": "调度器状态 NODE_FAIL（节点故障）",
    "PREEMPTED": "调度器状态 PREEMPTED（被抢占）",
    "DEADLINE": "调度器状态 DEADLINE（达到时限）",
    "OUT_OF_MEMORY": "调度器状态 OUT_OF_MEMORY（内存不足）",
    "BOOT_FAIL": "调度器状态 BOOT_FAIL（启动失败）",
}

RE_VERSION = re.compile(r"Program\s+(?:PWSCF|pw\.x)\s+v\.?\s*([0-9][0-9.]*)", re.IGNORECASE)
RE_SCF_CONVERGED = re.compile(r"convergence has been achieved in\s+(\d+)\s+iterations", re.I)
RE_TOTAL_ENERGY = re.compile(r"^!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry", re.IGNORECASE | re.M)
RE_BFGS_CONVERGED = re.compile(
    r"bfgs converged in\s+(\d+)\s+scf cycles and\s+(\d+)\s+bfgs steps", re.I
)
RE_END_BFGS = re.compile(r"End of BFGS Geometry Optimization", re.IGNORECASE)
RE_FINAL_ENTHALPY = re.compile(r"Final enthalpy\s+=\s+(-?\d+\.\d+)\s+Ry", re.IGNORECASE)
RE_FORCE_LINE = re.compile(r"force\s+=\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", re.IGNORECASE)
#: ``PWSCF        :      4.50s CPU      4.84s WALL``（短作业）
#: ``PWSCF        :   3m12.14s CPU   3m35.12s WALL``（超过 1 分钟的作业，**真实 7.6 就这么印**）
#: 秒数前面可能带 ``<分钟>m`` / ``<小时>h``，所以不能只认 ``[0-9.]+s``。
RE_WALLTIME = re.compile(
    r"PWSCF\s*:\s+(?:(\d+)h\s*)?(?:(\d+)m\s*)?([0-9.]+)s\s+CPU\s+"
    r"(?:(\d+)h\s*)?(?:(\d+)m\s*)?([0-9.]+)s\s+WALL",
    re.IGNORECASE,
)
#: 离子步计数（``number of bfgs steps       =    3``）：**收敛行缺失时**用它给出"走了几步"，
#: 否则失败原因里只能写 ``已走 None 步``（真实 7.6 的未收敛输出就是这样）。
RE_BFGS_STEPS_LINE = re.compile(r"number of bfgs steps\s*=\s*(\d+)", re.IGNORECASE)
RE_NKPTS = re.compile(r"number of k points=\s*(\d+)", re.IGNORECASE)
RE_CALCULATION = re.compile(r"calculation\s*=\s*'?([a-z-]+)'?", re.IGNORECASE)
RE_JOB_DONE = re.compile(r"JOB DONE", re.IGNORECASE)
RE_STRESS_Kbar = re.compile(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)", re.IGNORECASE)
RE_TOT_CHARGE = re.compile(r"total charge\s*=\s*(-?\d+\.\d+)", re.IGNORECASE)

#: ``pw.x`` 的致命错误标记。出现任意一条就**不能**判收敛——即使同一份输出里
#: 有 ``!    total energy``（stopping 之后继续打印是 QE 的常见行为）。
RE_FAILURE_MARKERS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Error in routine\s+(\S+)", re.IGNORECASE),
    re.compile(r"convergence NOT achieved after\s+(\d+)\s+iterations", re.IGNORECASE),
    re.compile(r"Maximum number of scf cycles has been reached", re.IGNORECASE),
    re.compile(r"Maximum number of ionic steps has been reached", re.IGNORECASE),
    re.compile(r"%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%"),
    re.compile(r"stopping\s*\.\.\.", re.IGNORECASE),
)


class QEOutputFormatError(ValueError):
    """``pw.out`` 的结构不足以判定（缺关键段时抛，而不是猜）。"""


#: ``pw.x`` 的标准输出文件名（作业脚本按运行规范重定向到这里）。
#: 名字与 QE 社区习惯一致；VASP 侧对应的是 ``vasp.out`` + ``OUTCAR`` 两个文件，
#: QE 的"权威输出"就是这一份标准输出（XML 只在 ``disk_io`` 允许时才写）。
STDOUT_FILENAME = "pw.out"

#: 解析时接受的标准输出键（兼容按引擎习惯命名的其它写法）
STDOUT_KEYS = (STDOUT_FILENAME, "qe.out", "OUTPUT")

#: 输入文件名（``calculation`` 只能从这里读：pw.x 不回显 namelist）
INPUT_KEYS = ("qe.in", "INPUT")


def _first_text(outputs: Mapping[str, str | bytes], keys: tuple[str, ...]) -> str:
    for key in keys:
        if outputs.get(key):
            return decode(outputs[key])
    return ""


def _output_text(outputs: Mapping[str, str | bytes]) -> str:
    """主输出正文（兼容 ``pw.out`` / ``qe.out`` / ``OUTPUT`` 三种键）。"""
    return _first_text(outputs, STDOUT_KEYS)


def parse_pw_output(text: str) -> dict[str, Any]:
    """把 ``pw.out`` 正文解析成事实字典（**不判定**收敛，判定在下面）。"""
    facts: dict[str, Any] = {
        "has_content": bool(text.strip()),
        "version": None,
        "calculation": None,
        "completed": False,
        "scf_converged": False,
        "scf_iterations": None,
        "bfgs_converged": False,
        "bfgs_ended": False,
        "bfgs_steps": None,
        "energy_ry": None,
        "energy_ev": None,
        "final_enthalpy_ry": None,
        "max_force_ev_per_ang": None,
        "forces_count": 0,
        "stress_gpa": None,
        "walltime_seconds": None,
        "nkpts": None,
        "tot_charge": None,
        "failure_markers": [],
    }
    if not facts["has_content"]:
        return facts

    match = RE_VERSION.search(text)
    if match:
        facts["version"] = match.group(1)

    match = RE_CALCULATION.search(text)
    if match:
        facts["calculation"] = match.group(1).lower()
    facts["completed"] = bool(RE_JOB_DONE.search(text))

    match = RE_SCF_CONVERGED.search(text)
    if match:
        facts["scf_converged"] = True
        facts["scf_iterations"] = int(match.group(1))

    # 能量取**最后一条**：每个离子步/SCF 结束都会印，只有最后一条是终态。
    energies = RE_TOTAL_ENERGY.findall(text)
    if energies:
        facts["energy_ry"] = float(energies[-1])
        facts["energy_ev"] = round(float(energies[-1]) * RY_IN_EV, 8)

    match = RE_BFGS_CONVERGED.search(text)
    if match:
        facts["bfgs_converged"] = True
        facts["bfgs_steps"] = int(match.group(2))
    if facts["bfgs_steps"] is None:
        # 没有收敛行时仍要能说清"走了几步"（失败原因里要用）
        steps = RE_BFGS_STEPS_LINE.findall(text)
        if steps:
            facts["bfgs_steps"] = int(steps[-1])
    # ``End of BFGS Geometry Optimization`` **不是**收敛标记：nstep 用尽、force 没降下来
    # 时同样会印这一行。只把它当"算法跑到了头"的证据。
    facts["bfgs_ended"] = bool(RE_END_BFGS.search(text))

    match = RE_FINAL_ENTHALPY.search(text)
    if match:
        facts["final_enthalpy_ry"] = float(match.group(1))

    forces = _last_forces_block(text)
    if forces is not None:
        max_norm = 0.0
        for components in forces:
            norm = sum(component * component for component in components) ** 0.5
            max_norm = max(max_norm, norm)
        facts["max_force_ev_per_ang"] = round(max_norm * RY_PER_BOHR_IN_EV_PER_ANG, 6)
        facts["forces_count"] = len(forces)

    stress = _stress_gpa(text)
    if stress is not None:
        facts["stress_gpa"] = stress

    match = RE_WALLTIME.search(text)
    if match:
        hours, minutes, seconds = match.group(4), match.group(5), match.group(6)
        facts["walltime_seconds"] = round(
            (int(hours) if hours else 0) * 3600
            + (int(minutes) if minutes else 0) * 60
            + float(seconds),
            2,
        )

    match = RE_NKPTS.search(text)
    if match:
        facts["nkpts"] = int(match.group(1))

    match = RE_TOT_CHARGE.search(text)
    if match:
        facts["tot_charge"] = float(match.group(1))

    markers: list[str] = []
    for pattern in RE_FAILURE_MARKERS:
        found = pattern.search(text)
        if found:
            snippet = found.group(0).strip()
            if snippet not in markers:
                markers.append(snippet)
    facts["failure_markers"] = markers
    return facts


def _last_forces_block(text: str) -> list[tuple[float, float, float]] | None:
    """取**最后一个** ``Forces acting on atoms`` 块（每个离子步都会印一份）。

    ``forces_count`` 与原子数不一致是"块被截断"的信号，由调用方判断；这里只
    如实返回读到的行数，不替调用方补齐。
    """
    positions = [match.start() for match in re.finditer(r"Forces acting on atoms", text)]
    if not positions:
        return None
    block = text[positions[-1] :]
    forces: list[tuple[float, float, float]] = []
    for match in RE_FORCE_LINE.finditer(block):
        forces.append((float(match.group(1)), float(match.group(2)), float(match.group(3))))
    return forces or None


def _stress_gpa(text: str) -> list[float] | None:
    """取最后一个应力张量（QE 同时印 Ry/bohr³ 与 kbar，这里用 kbar/10 = GPa）。

    表头那一行本身带着 ``P=``，所以先跳过表头行的剩余部分再读三行数值：
    否则 ``P=`` 会被当成第一行、``parts[3:6]`` 越界，整块应力静默丢失。
    """
    matches = list(RE_STRESS_Kbar.finditer(text))
    if not matches:
        return None
    tail = text[matches[-1].end() :]
    block = tail.split("\n", 1)[-1] if "\n" in tail else ""
    lines = [line for line in block.splitlines() if line.strip()][:3]
    values: list[float] = []
    for line in lines:
        parts = line.split()
        if len(parts) < 6:
            break
        try:
            # 每行 6 个数：前 3 个 Ry/bohr³、后 3 个 kbar
            kbar = [float(part) for part in parts[3:6]]
        except ValueError:
            break
        values.extend(round(value * KBAR_IN_GPA, 6) for value in kbar)
    return values or None


# ---------------------------------------------------------------------------
# 三源交叉判定
# ---------------------------------------------------------------------------

#: 只在静态计算里存在的"电子步收敛即终态"类型
STATIC_CALCULATIONS = frozenset({"scf", "nscf", "bands"})


def convergence_report_from_outputs(
    outputs: Mapping[str, str | bytes],
) -> ConvergenceReport:
    """QE 侧的三源交叉判定（全局判据 3）。

    ``outputs`` 的键约定与 VASP 侧一致：

    * ``pw.out``：``pw.x`` 的标准输出（必需——收敛标记只在这里）；
    * ``.assayer_status``：远端自检（退出码、版本）；
    * ``scheduler_state``：``sacct``/``squeue`` 的终态串（无调度器平台由心跳代理）。

    第三源（"引擎说自己算完了"）要求**三件事同时成立**：电子步收敛、正常收尾
    （``JOB DONE``）、没有致命标记。只看 ``!    total energy`` 会被"中途被杀但已打印
    过能量"的输出骗过——那正是全局判据 3 要防的静默失败。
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
                detail=f"pw.x 退出码 {exit_code}",
                value=exit_code,
                positive=exit_ok,
            )
        )
    else:
        incomplete.append("exit_code")

    # ── 源 3：pw.out ──
    facts = parse_pw_output(_output_text(outputs))
    if facts["calculation"] is None:
        # **pw.x 不回显 namelist**，所以 `calculation` 只能从这次作业的输入文件读。
        # 这一点是构造样本时对着 PWSCF 的输出格式确认过的；读不到就**拒绝判定**
        # （"不知道这是静息还是弛豫"时，判错的方向只有一个：放过没收敛的弛豫）。
        facts["calculation"] = _calculation_from_input(outputs)
    output_ok = False
    if facts["has_content"]:
        used.append("output")
        if facts["failure_markers"]:
            evidence.append(
                ConvergenceEvidence(
                    source="output",
                    detail=f"pw.x 输出出现致命标记：{facts['failure_markers']}",
                    value=facts["failure_markers"],
                    positive=False,
                )
            )
        elif not facts["completed"]:
            evidence.append(
                ConvergenceEvidence(
                    source="output",
                    detail=(
                        "pw.x 输出没有 'JOB DONE'（作业可能被杀/被墙钟打断）："
                        f"已读到 scf_converged={facts['scf_converged']}、"
                        f"总能量 {facts['energy_ry']} Ry"
                    ),
                    value=None,
                    positive=False,
                )
            )
        elif not facts["scf_converged"]:
            evidence.append(
                ConvergenceEvidence(
                    source="output",
                    detail="pw.x 输出没有 'convergence has been achieved'（电子步未收敛）",
                    value=None,
                    positive=False,
                )
            )
        elif _is_ionic(facts["calculation"]) and not facts["bfgs_converged"]:
            evidence.append(
                ConvergenceEvidence(
                    source="output",
                    detail=(
                        f"calculation={facts['calculation']} 但没有 'bfgs converged'："
                        f"离子步未收敛（已走 {facts['bfgs_steps']} 步）"
                    ),
                    value=facts["bfgs_steps"],
                    positive=False,
                )
            )
        else:
            output_ok = True
            detail = "pw.x 正常收尾（JOB DONE）"
            if facts["scf_converged"]:
                detail += "，电子步收敛"
            if facts["bfgs_converged"]:
                detail += f"，BFGS 收敛（{facts['bfgs_steps']} 步）"
            evidence.append(
                ConvergenceEvidence(source="output", detail=detail, value=True, positive=True)
            )
    else:
        incomplete.append("output")

    sources_used = tuple(dict.fromkeys(used))
    converged = scheduler_ok and exit_ok and output_ok
    reason = _describe(
        converged=converged,
        scheduler_ok=scheduler_ok,
        exit_ok=exit_ok,
        output_ok=output_ok,
        incomplete=incomplete,
        facts=facts,
        scheduler_detail=scheduler_reason,
    )
    return ConvergenceReport(
        converged=converged,
        sources_used=sources_used,
        evidence=tuple(evidence),
        reason=reason,
        incomplete_sources=tuple(incomplete),
    )


def _is_ionic(calculation: str | None) -> bool:
    if calculation is None:
        # 没有回显、也读不到输入文件：按"可能是离子步"处理。宁可判未收敛（人工看
        # 一眼），也不要放过一个"力还没收敛"的弛豫作业。
        return True
    return calculation not in STATIC_CALCULATIONS


def _calculation_from_input(outputs: Mapping[str, str | bytes]) -> str | None:
    """从 ``qe.in`` 读 ``calculation``（pw.x 不把 namelist 回显到标准输出）。"""
    text = _first_text(outputs, INPUT_KEYS)
    if not text.strip():
        return None
    match = RE_CALCULATION.search(text)
    return match.group(1).lower() if match else None


def _describe(
    *,
    converged: bool,
    scheduler_ok: bool,
    exit_ok: bool,
    output_ok: bool,
    incomplete: list[str],
    facts: dict[str, Any],
    scheduler_detail: str | None,
) -> str:
    if converged:
        return (
            f"三源一致：调度器完成 + 退出码 0 + pw.x 收敛"
            f"（{facts['calculation'] or 'scf'}，总能 {facts['energy_ev']} eV）"
        )
    parts: list[str] = []
    if not scheduler_ok:
        parts.append(scheduler_detail or "调度器来源缺失（无 scheduler_state）")
    if not exit_ok:
        parts.append("退出码不是 0 或缺失")
    if not output_ok:
        if facts["failure_markers"]:
            parts.append(f"pw.x 报错：{facts['failure_markers']}")
        elif not facts["has_content"]:
            parts.append("pw.out 为空或缺失")
        elif not facts["completed"]:
            parts.append("pw.x 没有正常收尾（无 JOB DONE）")
        elif not facts["scf_converged"]:
            parts.append("电子步未收敛")
        else:
            steps = facts["bfgs_steps"]
            parts.append(
                "离子步未收敛（无 bfgs converged"
                + (f"，已走 {steps} 步" if steps is not None else "")
                + "）"
            )
    if incomplete:
        parts.append(f"缺失来源：{incomplete}")
    return "未通过三源判定：" + "；".join(parts)


# ---------------------------------------------------------------------------
# 结果解析
# ---------------------------------------------------------------------------


def parse_qe_outputs(
    outputs: Mapping[str, str | bytes],
    *,
    step_id: str = "",
    cache_key: str = "",
) -> ParsedResult:
    """把 ``pw.out`` 解析成 :class:`ParsedResult`（全局判据 4 在上一层执行）。"""
    report = convergence_report_from_outputs(outputs)
    facts = parse_pw_output(_output_text(outputs))
    if facts["calculation"] is None:
        facts["calculation"] = _calculation_from_input(outputs)
    status = parse_assayer_status(decode(outputs.get(".assayer_status")))

    properties: dict[str, Any] = {
        "flags": list(facts["failure_markers"]),
        "calculation": facts["calculation"],
        "scf_converged": facts["scf_converged"],
        "scf_iterations": facts["scf_iterations"],
        "bfgs_converged": facts["bfgs_converged"],
        "bfgs_steps": facts["bfgs_steps"],
        "energy_ry": facts["energy_ry"],
        "final_enthalpy_ry": facts["final_enthalpy_ry"],
        "nkpts": facts["nkpts"],
        "stress_gpa": facts["stress_gpa"],
        "forces_count": facts["forces_count"],
        "tot_charge": facts["tot_charge"],
    }
    walltime = facts["walltime_seconds"]
    if walltime is None:
        elapsed = status.get("elapsed_seconds")
        walltime = float(elapsed) if elapsed is not None else None

    provenance = Provenance(
        recipe_id="",
        recipe_version="",
        engine="qe",
        engine_version=facts["version"] or status.get("engine_version"),
        submitted_at=status.get("started_at"),
        finished_at=status.get("finished_at"),
        pseudopotential_hash=status.get("pseudopotential_hash"),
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


__all__ = [
    "BOHR_IN_ANG",
    "KBAR_IN_GPA",
    "RE_FAILURE_MARKERS",
    "RY_IN_EV",
    "RY_PER_BOHR_IN_EV_PER_ANG",
    "QEOutputFormatError",
    "convergence_report_from_outputs",
    "decode",
    "parse_pw_output",
    "parse_qe_outputs",
]
