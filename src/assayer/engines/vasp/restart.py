"""断点续算的兼容性判定（设计文档 §6「断点续算安全」，任务 P2-02）。

判据：**续算前校验 WAVECAR 与当前 NBANDS/KPOINTS/ENCUT 兼容，不兼容则拒绝续算
并降级为全新计算**。

为什么判定放在引擎层：WAVECAR/INCAR/KPOINTS 的格式知识属于 VASP（全局判据 1），
``cli`` 只负责把"上次运行的输入文件 + 本次计划的参数"交进来，拿回一个可审查的
结论。**本模块是纯函数**：不连远端、不读写文件，结论容易被单测钉住。

判定口径（为什么不是解析二进制 WAVECAR）
----------------------------------------
WAVECAR 的二进制头确实记着 NBANDS/NKPTS/ENMAX，但为了读 24 字节把头文件拉回来
要把整个文件（可到 GB 级）传一遍，代价不可接受。这里的等价做法是核对
**上次运行实际用的输入文件**（INCAR 的 NBANDS/ENCUT、KPOINTS 的网格）与
**本次计划要用的参数**：WAVECAR 是那次运行写出来的，输入一致 ⇒ 电子断点与当前
计算兼容。代价是对"同一目录里混入更老的 WAVECAR"这种脏状态无防护——而
``status`` 的续算只针对``remote_dir`` 里的本次运行产物，正常流程不会出现。
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from assayer.engines.vasp.kpoints import parse_grid_from_text

#: 断点文件。``WAVECAR`` 只有 ``LWAVE=true`` 的配方才会写；``CONTCAR`` 是几何断点。
RESTART_FILES: tuple[str, ...] = ("WAVECAR", "CHGCAR", "CONTCAR")

#: INCAR 标签的宽容解析：``NBANDS = 12`` / ``ENCUT = 400`` / ``ENCUT=400.0``。
_NBANDS_RE = re.compile(r"^\s*NBANDS\s*=\s*(\d+)", re.MULTILINE)
_ENCUT_RE = re.compile(r"^\s*ENCUT\s*=\s*([0-9.]+)", re.MULTILINE)

#: ENCUT 比较容差（eV）：INCAR 里可能写成 400 / 400.0 / 400.000000。
ENCUT_TOLERANCE_EV = 1e-3


class RestartHeader(BaseModel):
    """从一份输入文件里读出的"计算参数快照"（缺失的字段为 ``None``）。"""

    model_config = ConfigDict(extra="forbid")

    nbands: int | None = None
    encut_ev: float | None = None
    kpoints_grid: tuple[int, int, int] | None = None
    has_incar: bool = False
    has_kpoints: bool = False


class ResumeAssessment(BaseModel):
    """续算可行性结论：可直接落进作业证据，供事后审查"为什么续/为什么重算"。"""

    model_config = ConfigDict(extra="forbid")

    resumable: bool
    #: ``electronic`` = 读 WAVECAR/CHGCAR（须过兼容校验）；``geometry`` = 只从 CONTCAR
    #: 的最新几何继续（不读电子断点，因此不要求 ENCUT/NBANDS 一致）；``none`` = 无断点。
    mode: Literal["electronic", "geometry", "none"] = "none"
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    previous: RestartHeader = Field(default_factory=RestartHeader)
    current: RestartHeader = Field(default_factory=RestartHeader)
    artifacts: dict[str, int] = Field(default_factory=dict)
    checks: dict[str, Any] = Field(default_factory=dict)

    @property
    def summary(self) -> str:
        """一句话结论（进审计/终端输出）。"""
        if not self.resumable:
            return "；".join(self.reasons) or "无断点可续"
        if self.mode == "geometry":
            return "仅从 CONTCAR 续算（无电子断点）"
        bits = []
        if self.previous.nbands is not None:
            bits.append(f"NBANDS={self.previous.nbands}")
        if self.previous.encut_ev is not None:
            bits.append(f"ENCUT={self.previous.encut_ev:g} eV")
        if self.previous.kpoints_grid is not None:
            bits.append("k 网格 " + "×".join(str(item) for item in self.previous.kpoints_grid))
        return "读电子断点（WAVECAR/CHGCAR）续算：" + "，".join(bits)


def assess_resume(
    *,
    current_nbands: int | None,
    current_encut_ev: float | None,
    current_kpoints: str,
    previous_incar: str,
    previous_kpoints: str,
    artifacts: dict[str, int] | None = None,
) -> ResumeAssessment:
    """判定"能不能续算"。

    ``artifacts`` 是远端断点文件的大小（字节）；只有大小 > 0 的文件才算存在。

    判定顺序（先有断点、再谈兼容）：
    1. 没有 WAVECAR/CHGCAR → 只看 CONTCAR：有就"几何续算"，没有就拒绝（无断点）；
    2. 有电子断点 → 必须能证明 NBANDS / ENCUT / KPOINTS 与本次计划一致，
       任一缺失或不同都**拒绝续算**（无法证明兼容就不续，而不是赌一把）。
    """
    sizes = {name: _size((artifacts or {}).get(name)) for name in RESTART_FILES}
    has_wavecar = sizes.get("WAVECAR", 0) > 0
    has_chgcar = sizes.get("CHGCAR", 0) > 0
    has_contcar = sizes.get("CONTCAR", 0) > 0

    previous = RestartHeader(
        nbands=_parse_int(_NBANDS_RE, previous_incar),
        encut_ev=_parse_float(_ENCUT_RE, previous_incar),
        kpoints_grid=parse_grid_from_text(previous_kpoints) if previous_kpoints else None,
        has_incar=bool(previous_incar and previous_incar.strip()),
        has_kpoints=bool(previous_kpoints and previous_kpoints.strip()),
    )
    current = RestartHeader(
        nbands=current_nbands,
        encut_ev=current_encut_ev,
        kpoints_grid=parse_grid_from_text(current_kpoints) if current_kpoints else None,
        has_incar=True,
        has_kpoints=bool(current_kpoints and current_kpoints.strip()),
    )
    checks: dict[str, Any] = {
        "has_wavecar": has_wavecar,
        "has_chgcar": has_chgcar,
        "has_contcar": has_contcar,
        "previous_nbands": previous.nbands,
        "current_nbands": current.nbands,
        "previous_encut_ev": previous.encut_ev,
        "current_encut_ev": current.encut_ev,
        "kpoints_text_equal": _canonical(previous_kpoints) == _canonical(current_kpoints),
    }

    if not has_wavecar and not has_chgcar:
        # 没有电子断点：只剩"从最新几何接着算"这一条路
        if not has_contcar:
            return ResumeAssessment(
                resumable=False,
                mode="none",
                reasons=["远端没有可用的断点文件（WAVECAR/CHGCAR/CONTCAR 都不存在或为空）"],
                previous=previous,
                current=current,
                artifacts=sizes,
                checks=checks,
            )
        return ResumeAssessment(
            resumable=True,
            mode="geometry",
            warnings=["没有电子断点（WAVECAR/CHGCAR 均缺失），只从 CONTCAR 的最新几何续算"],
            previous=previous,
            current=current,
            artifacts=sizes,
            checks=checks,
        )

    reasons: list[str] = []
    warnings: list[str] = []
    if not previous.has_incar:
        reasons.append("上次运行的 INCAR 缺失或为空，无法核对 NBANDS/ENCUT")
    else:
        if previous.nbands is None:
            reasons.append("上次运行的 INCAR 里没有 NBANDS（无法核对）")
        elif current.nbands is None:
            reasons.append("本次计划没有解析出 NBANDS（无法核对）")
        elif previous.nbands != current.nbands:
            reasons.append(f"NBANDS 不一致：上次 {previous.nbands}，本次 {current.nbands}")
        if previous.encut_ev is None:
            reasons.append("上次运行的 INCAR 里没有 ENCUT（无法核对）")
        elif current.encut_ev is None:
            reasons.append("本次计划没有解析出 ENCUT（无法核对）")
        elif abs(previous.encut_ev - current.encut_ev) > ENCUT_TOLERANCE_EV:
            reasons.append(
                f"ENCUT 不一致：上次 {previous.encut_ev:g} eV，本次 {current.encut_ev:g} eV"
            )
    if not previous.has_kpoints:
        reasons.append("上次运行的 KPOINTS 缺失或为空，无法核对 k 点设置")
    else:
        prev_grid, cur_grid = previous.kpoints_grid, current.kpoints_grid
        if prev_grid is not None and cur_grid is not None:
            if tuple(prev_grid) != tuple(cur_grid):
                reasons.append(
                    f"KPOINTS 网格不一致：上次 {prev_grid}，本次 {cur_grid}"
                    "（WAVECAR 里的波函数是另一套 k 点算的）"
                )
            elif not checks["kpoints_text_equal"]:
                warnings.append("KPOINTS 文本有差异但网格一致：按网格判定兼容")
        elif checks["kpoints_text_equal"]:
            warnings.append("无法解析 k 网格（line 模式），按 KPOINTS 文本一致判定兼容")
        else:
            reasons.append("KPOINTS 文件不一致且无法解析网格：不能证明与断点兼容")

    checks.update(
        {
            "previous_kpoints_grid": list(previous.kpoints_grid) if previous.kpoints_grid else None,
            "current_kpoints_grid": list(current.kpoints_grid) if current.kpoints_grid else None,
        }
    )
    return ResumeAssessment(
        resumable=not reasons,
        mode="electronic",
        reasons=reasons,
        warnings=warnings,
        previous=previous,
        current=current,
        artifacts=sizes,
        checks=checks,
    )


def _parse_int(pattern: re.Pattern[str], text: str) -> int | None:
    match = pattern.search(text or "")
    return int(match.group(1)) if match else None


def _parse_float(pattern: re.Pattern[str], text: str) -> float | None:
    match = pattern.search(text or "")
    return float(match.group(1)) if match else None


def _size(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _canonical(text: str) -> str:
    """KPOINTS 文本比较口径：忽略行尾空白与首尾空行（其余逐字比较）。"""
    return "\n".join(line.rstrip() for line in (text or "").strip().splitlines())


__all__ = [
    "ENCUT_TOLERANCE_EV",
    "RESTART_FILES",
    "RestartHeader",
    "ResumeAssessment",
    "assess_resume",
]
