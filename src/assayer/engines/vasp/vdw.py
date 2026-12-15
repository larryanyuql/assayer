"""VASP 的色散设置读取（``IVDW`` / ``LUSE_VDW`` / vdW-DF 核参数）。

**为什么单独一个模块、而且 OUTCAR 优先**：``IVDW`` 与 ``LUSE_VDW`` 的实际生效值
不一定等于 INCAR 里的字符串——

* ``IVDW`` 的缺省标签（``VDW_S8``/``VDW_SR``/``VDW_A1``/``VDW_A2``）由 VASP 按泛函
  查表填进 OUTCAR 的 INCAR 回显段；只读 INCAR 看不到"到底用了哪套参数"。
* ``LUSE_VDW=.TRUE.`` 与 ``IVDW≠0`` 可以**同时**生效（实测两者都进能量），
  这种组合在 OUTCAR 里体现为 "vDW DFT" 段与 "Van der Waals corrections" 段同时存在。
* D4（``IVDW=13``）在没编 ``-DDFTD4`` 的二进制上直接 fatal，OUTCAR 里只留一行
  "The code was not compiled with DFTD4 support" —— 这一行是唯一的证据。

本模块只做"读"，判据在 :mod:`assayer.analysis.vdw`。
"""

from __future__ import annotations

import re
from typing import Any

from assayer.models.vdw import VdwSetting

#: OUTCAR 的 INCAR 回显段：``IVDW = 11`` / ``IVDW         = 11``
RE_IVDW = re.compile(r"^\s*IVDW\s*=\s*(-?\d+)\s*$", re.IGNORECASE | re.MULTILINE)
#: "Van der Waals corrections" 段里的 ``IVDW    =    11    specifies ...``
RE_IVDW_ECHO = re.compile(r"^\s*IVDW\s*=\s*(\d+)\b.*specifies", re.IGNORECASE | re.MULTILINE)
RE_LUSE_VDW = re.compile(r"^\s*LUSE_VDW\s*=\s*([TF])\b", re.IGNORECASE | re.MULTILINE)
RE_GGA_ECHO = re.compile(r"^\s*GGA\s*=\s*([A-Za-z0-9]+)\b", re.MULTILINE)
RE_PARAM = re.compile(r"^\s*PARAM([12])\s*=\s*(-?[0-9]*\.?[0-9]+)", re.MULTILINE)
RE_VDW_TAG = re.compile(
    r"^\s*(VDW_(?:S6|S8|SR|A1|A2))\s*=\s*(-?[0-9]*\.?[0-9]+)", re.IGNORECASE | re.MULTILINE
)
RE_AGGAC_ECHO = re.compile(r"^\s*AGGAC\s*=\s*(-?[0-9]*\.?[0-9]+)", re.MULTILINE)

#: 没编 DFTD4 的二进制在拿到 IVDW=13 时打出的那行
DFTD4_MISSING = "not compiled with DFTD4"

#: 真跑了 D4 才会出现的标记（能量分解里的色散项标签）
RE_DFTD4_USED = re.compile(r"DFTD4\s+V?\d", re.IGNORECASE)


def _last(matches: list[str]) -> str | None:
    return matches[-1] if matches else None


def _float(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:  # pragma: no cover - 正则已限制
        return None


def vdw_setting_from_outcar(text: str) -> VdwSetting:
    """从 OUTCAR 读出**实际生效**的色散设置。"""
    ivdw_echo = _last(RE_IVDW_ECHO.findall(text))
    ivdw_incar = _last(RE_IVDW.findall(text))
    ivdw = int(ivdw_echo or ivdw_incar or 0)
    luse = _last(RE_LUSE_VDW.findall(text)) or "F"
    params = dict(RE_PARAM.findall(text))
    vdw_tags = {name.upper(): value for name, value in RE_VDW_TAG.findall(text)}
    return VdwSetting(
        ivdw=ivdw,
        luse_vdw=luse.upper() == "T",
        gga=_last(RE_GGA_ECHO.findall(text)),
        aggac=_float(_last(RE_AGGAC_ECHO.findall(text))),
        param1=_float(params.get("1")),
        param2=_float(params.get("2")),
        vdw_s6=_float(vdw_tags.get("VDW_S6")),
        vdw_s8=_float(vdw_tags.get("VDW_S8")),
        vdw_sr=_float(vdw_tags.get("VDW_SR")),
        vdw_a1=_float(vdw_tags.get("VDW_A1")),
        vdw_a2=_float(vdw_tags.get("VDW_A2")),
        source="outcar",
    )


def vdw_setting_from_incar(tags: dict[str, str]) -> VdwSetting:
    """从 INCAR 的标签映射读出设置（OUTCAR 不在时用，证据弱一档）。"""
    upper = {key.upper(): value for key, value in tags.items()}

    def flag(name: str) -> bool:
        value = str(upper.get(name, "")).strip().upper().replace(".", "")
        return value in {"TRUE", "T", "1", "YES", "ON"}

    def number(name: str) -> float | None:
        raw = upper.get(name)
        if raw is None:
            return None
        try:
            return float(str(raw).split()[0])
        except ValueError:
            return None

    try:
        ivdw = int(number("IVDW") or 0)
    except ValueError:  # pragma: no cover - 防御
        ivdw = 0
    return VdwSetting(
        ivdw=ivdw,
        luse_vdw=flag("LUSE_VDW"),
        gga=upper.get("GGA"),
        aggac=number("AGGAC"),
        param1=number("PARAM1"),
        param2=number("PARAM2"),
        vdw_s6=number("VDW_S6"),
        vdw_s8=number("VDW_S8"),
        vdw_sr=number("VDW_SR"),
        vdw_a1=number("VDW_A1"),
        vdw_a2=number("VDW_A2"),
        source="incar",
    )


def dftd4_state(text: str) -> str | None:
    """``missing`` = 二进制没编 DFTD4；``used`` = 真跑了 D4；``None`` = 没证据。"""
    if DFTD4_MISSING.lower() in text.lower():
        return "missing"
    if RE_DFTD4_USED.search(text):
        return "used"
    return None


def vdw_evidence(text: str) -> dict[str, Any]:
    """报告用的原始证据行（谁说的、在哪一段）。"""
    evidence: dict[str, Any] = {}
    for name, pattern in (
        ("ivdw_echo", RE_IVDW_ECHO),
        ("ivdw_incar", RE_IVDW),
        ("luse_vdw", RE_LUSE_VDW),
        ("gga", RE_GGA_ECHO),
        ("params", RE_PARAM),
        ("vdw_tags", RE_VDW_TAG),
    ):
        matches = pattern.findall(text)
        if matches:
            evidence[name] = matches[-3:]
    state = dftd4_state(text)
    if state is not None:
        evidence["dftd4"] = state
    return evidence


__all__ = [
    "DFTD4_MISSING",
    "dftd4_state",
    "vdw_evidence",
    "vdw_setting_from_incar",
    "vdw_setting_from_outcar",
]
