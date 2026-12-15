"""解析 VASP 的磁学输出：总磁矩序列、逐位点磁矩表、SAXIS 参考系（P3-06）。

**VASP 6.5.0 的实测格式**（测试机，bcc Fe / hcp Co，2026-11-24）：

* 总磁矩**没有**独立的 ``total magnetization = ...`` 行，只能从每个电子步的
  ``number of electron      16.0000011 magnetization       4.5543468`` 取最后一条；
  非共线时那一行是**三个**数（``m₁ m₂ m₃``）。紧跟着的
  ``augmentation part        8.3156117 magnetization       3.7660096`` 是 PAW 球内的部分，
  与总磁矩的差就是间隙区贡献。
* **逐位点磁矩表要 ``LORBIT ≥ 1`` 才会印**（默认不印！）。格式是
  ``# of ion  s  p  d  [f]  tot`` + 每原子一行 + ``tot`` 汇总行；非共线时印三张
  （``magnetization (x)``/``(y)``/``(z)``），共线只印一张。
* 这些表**每个电子步都印一遍**，取最后一组才是收敛结果。
* 磁矩与 ``MAGMOM`` 都在**自旋子基底**里（``σ₃ ∥ SAXIS``）；OUTCAR 会直印
  ``Euler angles ALPHA= ... BETA= ...`` 与「SAXIS → cartesian」变换矩阵，
  换算优先用这张矩阵（己方公式只在 tests 里与它对照）。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from assayer.models.magnetism import (
    MagneticMoments,
    MagnetismFormatError,
    MagnetizationSeries,
    MagnetizationStep,
    MomentVector,
    SiteMomentRow,
    SiteMomentTable,
)

__all__ = [
    "MagneticMoments",
    "MagnetismFormatError",
    "MagnetizationSeries",
    "MagnetizationStep",
    "MomentVector",
    "SiteMomentRow",
    "SiteMomentTable",
    "parse_magmom_echo",
    "parse_magnetic_moments",
    "parse_magnetic_moments_file",
    "parse_nkpts",
    "parse_oszicar_magnetization",
    "parse_saxis_echo",
    "parse_transformation_matrix",
]

# ``number of electron      16.0000010 magnetization      -0.0000000      0.0000000      3.8551634``
RE_MOMENT = re.compile(
    r"^\s*number\s+of\s+electron\s+(?P<electrons>-?\d+\.\d+)"
    r"\s+magnetization\s+(?P<moments>-?\d+\.\d+(?:\s+-?\d+\.\d+){0,2})\s*$",
    re.MULTILINE,
)
RE_AUGMENTATION = re.compile(
    r"^\s*augmentation\s+part\s+(?P<electrons>-?\d+\.\d+)"
    r"\s+magnetization\s+(?P<moments>-?\d+\.\d+(?:\s+-?\d+\.\d+){0,2})\s*$",
    re.MULTILINE,
)
# ``# of ion       s       p       d       tot``
RE_TABLE_HEADER = re.compile(
    r"^#\s*of\s+ion\s+(?P<channels>[a-zA-Z]+(?:\s+[a-zA-Z]+)*)\s*$", re.MULTILINE
)
RE_TABLE_ROW = re.compile(r"^\s*(?P<ion>\d+)\s+(?P<values>-?\d+\.\d+(?:\s+-?\d+\.\d+)*)\s*$")
RE_TABLE_TOTAL = re.compile(r"^\s*tot\s+(?P<values>-?\d+\.\d+(?:\s+-?\d+\.\d+)*)\s*$")
RE_BLOCK_KIND = re.compile(r"^\s*(?P<charge>total\s+charge)\s*$", re.IGNORECASE)
RE_BLOCK_MAGNETIZATION = re.compile(r"^\s*magnetization\s*\((?P<axis>[xyz])\)\s*$", re.IGNORECASE)
RE_SAXIS = re.compile(r"^\s*\[?\s*SAXIS\s*=\s*(?P<values>[-+0-9.eE ]+)\]?\s*$", re.MULTILINE)
RE_MAGMOM = re.compile(r"^\s*\[?\s*MAGMOM\s*=\s*(?P<values>[-+0-9.eE ]+)\]?\s*$", re.MULTILINE)
RE_NONCOLLINEAR = re.compile(
    r"LNONCOLLINEAR\s*=\s*(?P<value>\.?TRUE\.?|T\b|\.?FALSE\.?|F\b)", re.IGNORECASE
)
#: ``k-points           NKPTS =    600   k-points in BZ     NKDIM =    1152``
#: k 点数是**网格口径**的唯一产物证据：判断"两个方向是不是同一套采样"靠它。
RE_NKPTS = re.compile(r"NKPTS\s*=\s*(?P<value>\d+)")


def parse_nkpts(text: str) -> int | None:
    """OUTCAR 回显的不可约 k 点数（``NKPTS``）；读不到返回 ``None``。

    MAE 对 k 采样极其敏感，``assayer magnetic`` 用它把不同网格的作业分组，
    组间的 MAE 差异就是**网格收敛误差**（与重复性噪声、等价方向零点并列的第三个误差源）。
    """
    values = [int(match.group("value")) for match in RE_NKPTS.finditer(text)]
    return values[-1] if values else None


RE_TRANSFORM_HEADER = re.compile(
    r"transformation\s+matrix\s+from\s+SAXIS\s+to\s+cartesian\s+coordinates", re.IGNORECASE
)
RE_TRANSFORM_ROW = re.compile(
    r"^\s*(?P<a>-?\d+\.\d+)\s+m_x\s+(?P<b>-?\d+\.\d+)\s+m_y\s+(?P<c>-?\d+\.\d+)\s+m_z\s*$"
)


def _floats(text: str) -> list[float]:
    return [float(token) for token in text.split()]


def parse_saxis_echo(text: str) -> tuple[float, float, float]:
    """``SAXIS`` 回显（``[   SAXIS = 0 0 1]``）；没有就按 VASP 默认 (0,0,1)。"""
    match: re.Match[str] | None = None
    for found in RE_SAXIS.finditer(text):
        match = found
    if match is None:
        return (0.0, 0.0, 1.0)
    values = _floats(match.group("values"))
    if len(values) != 3:
        raise MagnetismFormatError(f"SAXIS 回显不是三个数：{match.group(0)!r}")
    return (values[0], values[1], values[2])


def parse_magmom_echo(text: str) -> tuple[float, ...] | None:
    """``MAGMOM`` 回显；多个电子步/多次回显时取最后一处。"""
    found: tuple[float, ...] | None = None
    for match in RE_MAGMOM.finditer(text):
        found = tuple(_floats(match.group("values")))
    return found


def parse_transformation_matrix(text: str) -> tuple[tuple[float, float, float], ...] | None:
    """解析 OUTCAR 自印的「SAXIS → cartesian」3×3 变换矩阵。"""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if not RE_TRANSFORM_HEADER.search(line):
            continue
        rows: list[tuple[float, float, float]] = []
        for candidate in lines[index + 1 : index + 8]:
            match = RE_TRANSFORM_ROW.match(candidate)
            if match:
                rows.append(
                    (float(match.group("a")), float(match.group("b")), float(match.group("c")))
                )
            if len(rows) == 3:
                return (rows[0], rows[1], rows[2])
    return None


def _block_kind(
    lines: list[str], header_index: int
) -> tuple[Literal["charge", "magnetization"], str]:
    """表头往上找最近的 ``total charge`` / ``magnetization (x)`` 行。"""
    for index in range(header_index - 1, max(-1, header_index - 8), -1):
        stripped = lines[index].strip()
        if not stripped:
            continue
        charge = RE_BLOCK_KIND.match(stripped)
        if charge:
            return ("charge", "total")
        moment = RE_BLOCK_MAGNETIZATION.match(stripped)
        if moment:
            return ("magnetization", moment.group("axis").lower())
    raise MagnetismFormatError(
        f"第 {header_index + 1} 行的位点表找不到所属块（charge/magnetization）"
    )


def parse_site_tables(text: str) -> list[SiteMomentTable]:
    """解析所有位点投影表（按出现顺序；同一步的表会重复出现）。"""
    lines = text.splitlines()
    tables: list[SiteMomentTable] = []
    for index, line in enumerate(lines):
        header = RE_TABLE_HEADER.match(line)
        if not header:
            continue
        channels = tuple(header.group("channels").split())
        kind, component = _block_kind(lines, index)
        rows: list[SiteMomentRow] = []
        totals: dict[str, float] = {}
        for candidate in lines[index + 1 :]:
            if not candidate.strip() or candidate.strip().startswith("-"):
                continue
            total = RE_TABLE_TOTAL.match(candidate)
            if total:
                values = _floats(total.group("values"))
                if len(values) == len(channels):
                    totals = dict(zip(channels, values, strict=True))
                break
            row = RE_TABLE_ROW.match(candidate)
            if not row:
                break
            values = _floats(row.group("values"))
            if len(values) != len(channels):
                raise MagnetismFormatError(
                    f"位点表行 {candidate!r} 有 {len(values)} 个数，表头声明 {len(channels)} 列"
                )
            rows.append(
                SiteMomentRow(
                    ion=int(row.group("ion")),
                    values=dict(zip(channels, values, strict=True)),
                )
            )
        if rows:
            tables.append(
                SiteMomentTable(
                    kind=kind,
                    component=component,
                    channels=channels,
                    rows=tuple(rows),
                    totals=totals,
                )
            )
    return tables


def parse_magnetic_moments(text: str) -> MagneticMoments:
    """从 OUTCAR 全文解析磁学证据。"""
    steps: list[MagnetizationStep] = []
    augmentations: list[MomentVector] = []
    for match in RE_AUGMENTATION.finditer(text):
        augmentations.append(MomentVector.from_components(_floats(match.group("moments"))))
    for index, match in enumerate(RE_MOMENT.finditer(text), start=1):
        moments = _floats(match.group("moments"))
        steps.append(
            MagnetizationStep(
                index=index,
                electrons=float(match.group("electrons")),
                moment=MomentVector.from_components(moments),
                augmentation=augmentations[index - 1] if index - 1 < len(augmentations) else None,
            )
        )
    if not steps:
        raise MagnetismFormatError(
            "OUTCAR 里没有 'number of electron ... magnetization' 行："
            "要么不是自旋极化计算（ISPIN=1），要么文件被截断"
        )

    noncollinear = _is_noncollinear(text, steps)
    tables = _last_per_kind(parse_site_tables(text))
    if not noncollinear:
        # 共线计算 VASP 也把唯一的磁矩表印成 "magnetization (x)"，但那是标量
        tables = [
            table.model_copy(update={"component": "total"})
            if table.kind == "magnetization"
            else table
            for table in tables
        ]
    return MagneticMoments(
        series=MagnetizationSeries(steps=steps, spin_polarized=True),
        tables=tables,
        saxis=parse_saxis_echo(text),
        noncollinear=noncollinear,
        magmom=parse_magmom_echo(text),
        cartesian_matrix=parse_transformation_matrix(text),
    )


def parse_magnetic_moments_file(path: str | Path) -> MagneticMoments:
    return parse_magnetic_moments(Path(path).read_text(encoding="utf-8", errors="replace"))


def _is_noncollinear(text: str, steps: list[MagnetizationStep]) -> bool:
    """非共线的判定：INCAR 回显优先，回显缺失时看磁矩是否给了三个数。"""
    match = RE_NONCOLLINEAR.search(text)
    if match:
        return match.group("value").upper().lstrip(".").startswith("T")
    return len(steps[-1].moment.components) == 3 and any(
        abs(step.moment.x) + abs(step.moment.y) > 0.0 for step in steps
    )


def _last_per_kind(tables: list[SiteMomentTable]) -> list[SiteMomentTable]:
    """每个 (kind, component) 只保留最后一次出现（= 收敛的那一组）。"""
    kept: dict[tuple[str, str], SiteMomentTable] = {}
    order: list[tuple[str, str]] = []
    for table in tables:
        key = (table.kind, table.component)
        if key not in kept:
            order.append(key)
        kept[key] = table
    return [kept[key] for key in order]


RE_OSZICAR_MAG = re.compile(
    r"^\s*(?P<step>\d+)\s+F=\s*(?P<energy>-?\d*\.\d+E[+-]\d+).*?"
    r"mag\s*=\s*(?P<moments>-?\d+\.\d+(?:\s+-?\d+\.\d+){0,2})\s*$",
    re.MULTILINE,
)


def parse_oszicar_magnetization(text: str) -> list[tuple[int, float, MomentVector]]:
    """OSZICAR 的 ``mag=`` 列：``(离子步, F 能量, 磁矩)``。

    这是**第二条独立来源**：共线时只有 1 个数，非共线时 3 个。和 OUTCAR 的
    ``number of electron ... magnetization`` 对不上，说明作业被截断或混了文件。
    """
    rows: list[tuple[int, float, MomentVector]] = []
    for match in RE_OSZICAR_MAG.finditer(text):
        rows.append(
            (
                int(match.group("step")),
                float(match.group("energy")),
                MomentVector.from_components(_floats(match.group("moments"))),
            )
        )
    return rows
