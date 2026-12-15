"""COHP 的输入/输出：LOBSTER 的 ``COHPCAR.lobster`` 与 ``ICOHPLIST.lobster``。

**为什么这里读的是 LOBSTER 而不是 VASP 的输出**：VASP 6.5.0 没有 COHP。
实测（2026-11-25，``/opt/vasp/6.5.0/src`` 全树不分大小写搜 ``cohp``）：
一份命中都没有，源码里也没有写 ``COHPCAR`` 的路径；集群 ``/opt`` 里
同样没有 LOBSTER（``which lobster`` 空、集群只提供 wxDragon）。所以 COHP 这一列
**只能**在"有 LOBSTER 的机器"上产出：本模块把那份输出读成结论、并在缺文件时
拒绝判定，而不是假装 VASP 能算。

## 不按固定行号跳的原因

``COHPCAR.lobster`` 的行数随三件事变化：LOBSTER 版本（<2.2 与 ≥2.2 的标签排布不同）、
是否自旋极化（列数翻倍）、是否逐轨道分辨（同一对原子占多行）。按"第 4 行开始是数据"
读，遇到自旋极化就会把一列能量读成 COHP。这里的做法是**从文件尾部倒推**：

1. 末尾连续"列数恒定且全是数"的行 = 数据块（能量升序，列数 ``1 + 2·entries·spins``）；
2. 数据块之前的 ``No.1:Al1->O17(1.858)`` 行 = 键标签（同一对原子可能占多行）；
3. 剩下最靠前的"以整数开头"的行 = 参数行（``entries spins … efermi``）；
4. 三者**互相校验**：``entries`` 必须等于"键对去重后的对数 + 1（平均值行）"，
   列数必须等于 ``1 + 2·entries·spins``。对不上就报错并给出三个数——绝不猜。

## ICOHPLIST 的列序（按 LOBSTER 官方定义 + pymatgen ``Icohplist`` 交叉核对）

``ICOHPLIST.lobster`` 的行格式随 LOBSTER 版本变化，**首列是键编号，不是原子名**：

* LOBSTER 2.2.1（6 列）：``编号 atom1 atom2 距离 ICOHP 多重度``；第 6 列的
  "多重度"是**等价键的条数**（pymatgen 记为 ``number_of_bonds``），**不是**
  ICOHP 的倍数——本解析器把 ICOHP 原样保留在 :attr:`IcohpEntry.total`，对账时
  两边都按"每条记录一个列"的原始口径比较（``parse_cohpcar`` 没有多重度列，
  单边乘倍数只会造出假不一致）；
* LOBSTER 3.x（8 列）：``编号 atom1 atom2 距离 tx ty tz ICOHP``（自旋向下另起一段，
  段前重复一遍表头）；
* LOBSTER 5.x（非自旋 8 列 / 自旋 9 列）：同上，自旋向下的 ICOHP 直接写在第 9 列。

8/9 列的 ``atom1``/``atom2`` 在逐轨道分辨（orbital-wise）输出里带 ``_3s`` 这类后缀；
同一个键编号下**不带后缀的那一行是这对原子的总 ICOHP**，其余行是轨道分解。
本模块按"键编号"分组、取总行、把原子名归一化成 ``Al1-O2``（与
:attr:`BondLabel.pair` 同形，供 ``--icohplist`` 对账用）。

**为什么不静默跳过**：旧实现按 ``第 3 列=键长、第 4 列=多重度、其后=ICOHP`` 读
（真实文件里第 3 列是 atom2），``float()`` 撞上原子名后 ``except ValueError: continue``
把整份真实文件解析成**空列表**，``_icohp_mismatch`` 于是静默不做对账。现在任何
无法识别的行/头都抛 :class:`~assayer.models.surface.SurfaceFormatError`。

## 符号约定

LOBSTER 写出的数是 **−COHP**：成键为正、反键为负。本模块原样保留，并在结论里
显式标注（``CohpAnalysis.sign_convention``）：各家工具符号不同，读反了
"成键/反键"就正好反过来。
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from assayer.models.surface import CohpBond, SurfaceFormatError

__all__ = [
    "CohpFile",
    "IcohpEntry",
    "lobsterin_text",
    "parse_cohpcar",
    "parse_icohplist",
    "write_cohp_inputs",
]

#: 键标签行：``No.1:Al1->O17(1.858)``；逐轨道分辨时两端各带 ``[3p_x]``。
_RE_BOND = re.compile(
    r"^No\.(?P<index>\d+):\s*"
    r"(?P<left>[A-Za-z]{1,3})(?P<left_index>\d+)(?:\[(?P<left_orb>[^\]]*)\])?\s*->\s*"
    r"(?P<right>[A-Za-z]{1,3})(?P<right_index>\d+)(?:\[(?P<right_orb>[^\]]*)\])?\s*"
    r"\((?P<length>[-+0-9.eE]+)\)"
)

#: LOBSTER 不写 COHP 时留给我们的那句话（``COHPCAR.lobster`` 缺失时的提示用）。
LOBSTER_HINT = (
    "COHP 不是 VASP 的输出：需要 LOBSTER（http://www.cohp.de）读 WAVECAR + POTCAR "
    "+ vasprun.xml 做投影，产出 COHPCAR.lobster / ICOHPLIST.lobster"
)


@dataclass(frozen=True)
class BondLabel:
    """一行键标签的解析结果。"""

    index: int
    left: str
    right: str
    left_index: int
    right_index: int
    length: float
    left_orb: str | None = None
    right_orb: str | None = None

    @property
    def pair(self) -> str:
        return f"{self.left}{self.left_index}-{self.right}{self.right_index}"

    @property
    def sites(self) -> tuple[int, int]:
        return (self.left_index - 1, self.right_index - 1)


@dataclass
class CohpFile:
    """一份 ``COHPCAR.lobster`` 的内容（数组原样，不做物理解释）。"""

    energies: np.ndarray
    efermi: float
    spin_polarized: bool
    entries: int
    #: ``(标签, 长度, 端点, −COHP[spins, n], ICOHP[spins, n])``
    pairs: list[tuple[str, float, tuple[int, int], np.ndarray, np.ndarray]] = field(
        default_factory=list
    )
    #: 所有键的平均列（LOBSTER 的 "average" 行）。
    average_cohp: np.ndarray | None = None
    average_icohp: np.ndarray | None = None
    kind: str = "COHP"
    orbital_resolved: bool = False
    version: str = ""

    @property
    def n_spins(self) -> int:
        return 2 if self.spin_polarized else 1

    def bonds(self) -> list[CohpBond]:
        """折成模型层的 :class:`~assayer.models.surface.CohpBond` 列表。"""
        return [
            CohpBond(
                label=label,
                length_ang=length,
                sites=sites,
                cohp=cohp,
                icohp=icohp,
            )
            for label, length, sites, cohp, icohp in self.pairs
        ]


@dataclass(frozen=True)
class IcohpEntry:
    """``ICOHPLIST.lobster`` 的一对（或一类）键在 E_F 处的积分 −COHP。

    ``label`` 已归一化成 ``"Al1-O2"``（与 :attr:`BondLabel.pair` 同形），
    逐轨道分辨的文件里同一对原子可能因为平移矢量不同出现多条 ``label`` 相同的记录，
    用 ``bond_index``/``translation`` 区分。
    """

    label: str
    length: float
    multiplicity: float
    values: tuple[float, ...]
    bond_index: int | None = None
    atom1: str = ""
    atom2: str = ""
    translation: tuple[int, int, int] = (0, 0, 0)
    orbital_resolved: bool = False

    @property
    def total(self) -> float:
        """自旋求和后的 ICOHP（每对键）。"""
        return float(sum(self.values))


def _numeric_block(lines: Sequence[str]) -> tuple[int, np.ndarray]:
    """从尾部倒推数据块：返回 ``(起始行号, 数组)``。

    数据块的定义是"末尾连续、列数恒定、每个字段都能读成 float 的行"。
    能量列必须严格升序——不是升序就说明认错了块（例如把 augmentation 段当成数据）。
    """
    if not lines:
        raise SurfaceFormatError("COHPCAR 是空的")
    rows: list[list[float]] = []
    width: int | None = None
    for line in reversed(lines):
        tokens = line.split()
        if not tokens:
            break
        if width is None:
            width = len(tokens)
        if len(tokens) != width:
            break
        try:
            rows.append([float(token) for token in tokens])
        except ValueError:
            break
    if not rows or width is None:
        raise SurfaceFormatError("COHPCAR 里没有找到数值数据块（末尾没有纯数字行）")
    rows.reverse()
    data = np.array(rows, dtype=float)
    start = len(lines) - data.shape[0]
    energy = data[:, 0]
    if np.any(np.diff(energy) <= 0):
        raise SurfaceFormatError(
            "COHPCAR 的能量列不是严格升序：数据块起点认错了"
            f"（第一列 [0]={energy[0]:.4f}，[1]={energy[1]:.4f}）"
        )
    return start, data


def _param_line(header: Sequence[str]) -> tuple[int, float, int]:
    """参数行：``entries spins … efermi``（自旋数缺省 1，只做交叉校验用）。"""
    for offset, line in enumerate(header):
        tokens = line.split()
        if len(tokens) < 2 or not tokens[0].lstrip("-").isdigit():
            continue
        try:
            spin_token = int(tokens[1])
            efermi = float(tokens[-1])
        except ValueError:
            continue
        return offset, efermi, spin_token if spin_token in (1, 2) else 1
    raise SurfaceFormatError(
        "COHPCAR 参数行（entries spins … efermi）没找到："
        f"前 3 行是 {[line[:60] for line in header[:3]]}"
    )


def parse_cohpcar(text: str, *, efermi: float | None = None) -> CohpFile:
    """解析 ``COHPCAR.lobster``（也接受 COOP/COBI 的同族格式）。

    ``efermi`` 给了就覆盖文件里的值（LOBSTER 常把能量平移到 E_F=0，
    与 VASP 的 E_F 不在同一个零点上，做对比时要显式给）。
    """
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        raise SurfaceFormatError("COHPCAR 是空的")
    title = lines[0].strip()
    kind = "COHP"
    for candidate in ("COHP", "COOP", "COBI"):
        if candidate in title.upper():
            kind = candidate
            break

    start, data = _numeric_block(lines)
    header = lines[:start]
    if len(header) < 2:
        raise SurfaceFormatError("COHPCAR 头部不足 2 行（缺参数行）")

    labels: list[BondLabel] = []
    for line in header:
        match = _RE_BOND.match(line.strip())
        if match:
            labels.append(
                BondLabel(
                    index=int(match.group("index")),
                    left=match.group("left"),
                    right=match.group("right"),
                    left_index=int(match.group("left_index")),
                    right_index=int(match.group("right_index")),
                    length=float(match.group("length")),
                    left_orb=match.group("left_orb"),
                    right_orb=match.group("right_orb"),
                )
            )

    _, file_efermi, spins_param = _param_line(header[1:])
    n_cols = int(data.shape[1])
    if (n_cols - 1) % 2 != 0:
        raise SurfaceFormatError(
            f"COHPCAR 的列数 {n_cols} 不是 1 + 2·entries·spins 的形式：末尾的数据块可能混进了别的行"
        )
    # 用"列数 + 键标签行数"两个独立证据定 (entries, spins)：
    # entries 必须等于标签行数 + 1（平均值行），而列数 = 1 + 2·entries·spins。
    candidates: list[tuple[int, int]] = []
    expected = len(labels) + 1
    for spins in (spins_param, 1, 2):
        denominator = 2 * spins
        if (n_cols - 1) % denominator != 0:
            continue
        entries = (n_cols - 1) // denominator
        if entries == expected:
            candidates.append((entries, spins))
    if not candidates:
        raise SurfaceFormatError(
            f"COHPCAR 的列数 {n_cols} 与键标签 {len(labels)} 行对不上："
            f"按 1+2·entries·spins 反推不出 entries = {expected}（spins∈{{1,2}}）"
        )
    # 参数行与列数给出不同答案时以列数为准（列数是硬结构，参数行可能是版本差异）
    entries, spins = candidates[0]
    spin_polarized = spins == 2

    average_cohp = np.stack([data[:, 1 + 2 * spin * entries] for spin in range(spins)])
    average_icohp = np.stack([data[:, 2 + 2 * spin * entries] for spin in range(spins)])

    # 同一对原子占多行时**按列位置求和**（逐轨道分辨的 COHP 相加就是这对原子的 COHP）
    order: list[tuple[int, int]] = []
    grouped: dict[tuple[int, int], list[int]] = {}
    for position, label in enumerate(labels):
        grouped.setdefault(label.sites, []).append(position)
        if label.sites not in order:
            order.append(label.sites)

    pairs: list[tuple[str, float, tuple[int, int], np.ndarray, np.ndarray]] = []
    orbital_resolved = False
    by_sites = {label.sites: label for label in labels}
    n_energy = int(data.shape[0])
    for sites in order:
        positions = grouped[sites]
        first = by_sites[sites]
        if len(positions) > 1:
            orbital_resolved = True
        cohp = np.zeros((spins, n_energy), dtype=float)
        icohp = np.zeros((spins, n_energy), dtype=float)
        for spin in range(spins):
            base = 1 + 2 * spin * entries
            for position in positions:
                cohp[spin] += data[:, base + 2 * (position + 1)]
                icohp[spin] += data[:, base + 2 * (position + 1) + 1]
        pair_label = first.pair
        if len(positions) > 1:
            pair_label = f"{pair_label}（{len(positions)} 组轨道求和）"
        pairs.append((pair_label, first.length, first.sites, cohp, icohp))

    version = ""
    if "version" in title.lower():
        version = title.split("version", 1)[1].strip(" ()")
    return CohpFile(
        energies=data[:, 0],
        efermi=file_efermi if efermi is None else float(efermi),
        spin_polarized=spin_polarized,
        entries=entries,
        pairs=pairs,
        average_cohp=average_cohp,
        average_icohp=average_icohp,
        kind=kind,
        orbital_resolved=orbital_resolved,
        version=version,
    )


def parse_icohplist(text: str) -> list[IcohpEntry]:
    """解析 ``ICOHPLIST.lobster``：返回每个键编号在 E_F 处的积分 −COHP。

    支持 LOBSTER 2.2.1（6 列）、3.x（8 列、自旋向下另起一段）、5.x（8 列非自旋 /
    9 列自旋）。列序见模块文档；**任何无法识别的行/头都抛
    :class:`~assayer.models.surface.SurfaceFormatError`**，绝不返回空列表静默跳过。
    """
    lines = text.splitlines()
    header_lines, segments, separators = _split_icohplist(lines)
    if not segments:
        raise SurfaceFormatError(
            "ICOHPLIST 里没有数据行"
            + (
                "（只有表头：LOBSTER 没有输出任何键？确认 lobsterin 的距离窗口）"
                if header_lines
                else "（文件是空的）"
            )
        )
    if len(segments) > 2:
        raise SurfaceFormatError(
            f"ICOHPLIST 出现 {len(segments)} 段数据；只支持 1 段（非自旋）或"
            " 2 段（LOBSTER 3.x/2.2.1 把自旋向上/向下分成两段写）"
        )
    if separators and not any(
        hint in separator.lower()
        for separator in separators
        for hint in ("spin", "distance", "icohp", "atom", "cohp")
    ):
        raise SurfaceFormatError(
            f"ICOHPLIST 的数据段之间出现了无法识别的分隔行（不是 LOBSTER 的表头）：{separators!r}"
        )

    n_columns = len(segments[0][0][2])
    if n_columns not in (6, 8, 9):
        raise SurfaceFormatError(
            f"ICOHPLIST 每行 {n_columns} 列；只支持 LOBSTER 2.2.1（6 列）、"
            "3.x（8 列）与 5.x（8 列非自旋 / 9 列自旋）"
        )
    for segment in segments:
        for line_number, _line, tokens in segment:
            if len(tokens) != n_columns:
                raise SurfaceFormatError(
                    f"ICOHPLIST 第 {line_number + 1} 行有 {len(tokens)} 列，"
                    f"与首行的 {n_columns} 列不一致：{_line.strip()!r}"
                )
    if n_columns == 9 and len(segments) != 1:
        raise SurfaceFormatError(
            f"ICOHPLIST 是 9 列的 5.x 自旋布局（两个自旋在同一行），但出现了 {len(segments)} 段数据"
        )
    spin_split = len(segments) == 2

    parsed = [
        [
            _parse_icohp_row(line_number, line, tokens, n_columns)
            for line_number, line, tokens in segment
        ]
        for segment in segments
    ]
    if spin_split and len(parsed[0]) != len(parsed[1]):
        raise SurfaceFormatError(
            f"ICOHPLIST 的两段数据行数不一致（上自旋 {len(parsed[0])} 行、"
            f"下自旋 {len(parsed[1])} 行）：自旋向下的段不完整"
        )

    entries: list[IcohpEntry] = []
    down_by_index = (
        {row["bond_index"]: row for row in _group_icohp_rows(parsed[1])} if spin_split else {}
    )
    for row in _group_icohp_rows(parsed[0]):
        values = [row["icohp_up"]]
        if row["icohp_down"] is not None:
            values.append(row["icohp_down"])
        if spin_split:
            down = down_by_index.get(row["bond_index"])
            if down is None:
                raise SurfaceFormatError(
                    f"ICOHPLIST 自旋向下段缺少键编号 {row['bond_index']}（{row['atom1']}-{row['atom2']}）"
                )
            if _site_label(down["atom1"]) != _site_label(row["atom1"]) or _site_label(
                down["atom2"]
            ) != _site_label(row["atom2"]):
                raise SurfaceFormatError(
                    f"ICOHPLIST 键编号 {row['bond_index']} 在两段里的原子不同："
                    f"{_site_label(row['atom1'])}-{_site_label(row['atom2'])} vs "
                    f"{_site_label(down['atom1'])}-{_site_label(down['atom2'])}"
                )
            values.append(down["icohp_up"])
        entries.append(
            IcohpEntry(
                label=f"{_site_label(row['atom1'])}-{_site_label(row['atom2'])}",
                length=row["length"],
                multiplicity=row["multiplicity"],
                values=tuple(values),
                bond_index=row["bond_index"],
                atom1=_site_label(row["atom1"]),
                atom2=_site_label(row["atom2"]),
                translation=row["translation"],
                orbital_resolved=row["orbital_resolved"],
            )
        )
    if not entries:
        raise SurfaceFormatError("ICOHPLIST 的数据段里没有任何可识别的键")
    return entries


#: ``ICOHPLIST.lobster`` 数据行的最小可识别形态：首列是键编号（整数）。
def _icohp_data_tokens(line: str) -> list[str] | None:
    tokens = line.split()
    if len(tokens) < 6:
        return None
    try:
        int(tokens[0])
    except ValueError:
        return None
    return tokens


def _split_icohplist(
    lines: Sequence[str],
) -> tuple[list[str], list[list[tuple[int, str, list[str]]]], list[str]]:
    """把文件拆成 ``(头部行, 数据段, 段间表头)``；数据段 = 连续的、可识别的数据行。"""
    header_lines: list[str] = []
    segments: list[list[tuple[int, str, list[str]]]] = []
    separators: list[str] = []
    current: list[tuple[int, str, list[str]]] | None = None
    seen_data = False
    for offset, line in enumerate(lines):
        if not line.strip():
            continue
        tokens = _icohp_data_tokens(line)
        if tokens is not None:
            if current is None:
                current = []
                segments.append(current)
            seen_data = True
            current.append((offset, line, tokens))
            continue
        text = line.strip()
        if not seen_data:
            header_lines.append(text)
            if len(header_lines) > 3:
                raise SurfaceFormatError(
                    "ICOHPLIST 的数据行之前有超过 3 行表头：这不是可识别的"
                    f" LOBSTER ICOHPLIST（表头：{header_lines[:4]!r}）"
                )
        else:
            separators.append(text)
            current = None
    return header_lines, segments, separators


def _parse_icohp_row(
    line_number: int, line: str, tokens: Sequence[str], n_columns: int
) -> dict[str, Any]:
    """解析一行数据（列序见模块文档）；失败抛带行号的 ``SurfaceFormatError``。"""
    try:
        bond_index = int(tokens[0])
        length = float(tokens[3])
        if n_columns == 6:
            icohp_up = float(tokens[4])
            multiplicity = float(tokens[5])
            translation = (0, 0, 0)
            icohp_down: float | None = None
        else:
            translation = (int(tokens[4]), int(tokens[5]), int(tokens[6]))
            icohp_up = float(tokens[7])
            multiplicity = 1.0
            icohp_down = float(tokens[8]) if n_columns == 9 else None
    except ValueError as exc:
        raise SurfaceFormatError(
            f"ICOHPLIST 第 {line_number + 1} 行无法按 {n_columns} 列布局解析"
            f"（首列键编号、第 2/3 列原子、第 4 列距离，其后是平移矢量与 ICOHP）："
            f"{line.strip()!r}"
        ) from exc
    return {
        "bond_index": bond_index,
        "atom1": tokens[1],
        "atom2": tokens[2],
        "length": length,
        "multiplicity": multiplicity,
        "icohp_up": icohp_up,
        "icohp_down": icohp_down,
        "translation": translation,
    }


def _group_icohp_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """按键编号分组，取“这对原子的总 ICOHP”行；只有轨道分解行时按列求和。"""
    groups: dict[int, list[dict[str, Any]]] = {}
    order: list[int] = []
    for row in rows:
        index = int(row["bond_index"])
        if index not in groups:
            order.append(index)
        groups.setdefault(index, []).append(row)
    totals: list[dict[str, Any]] = []
    for index in order:
        group = groups[index]
        plain = [
            row for row in group if "_" not in str(row["atom1"]) and "_" not in str(row["atom2"])
        ]
        if len(plain) > 1:
            raise SurfaceFormatError(
                f"ICOHPLIST 键编号 {index} 有 {len(plain)} 行不带轨道后缀的总行，"
                "无法判断哪一行是总 ICOHP"
            )
        if plain:
            total = dict(plain[0])
            total["orbital_resolved"] = len(group) > 1
            totals.append(total)
            continue
        # 只有轨道分解行：同一键编号下按列相加（与 COHPCAR 的按列求和口径一致）
        first = group[0]
        base = dict(first)
        base["icohp_up"] = math.fsum(float(row["icohp_up"]) for row in group)
        if first["icohp_down"] is not None:
            base["icohp_down"] = math.fsum(float(row["icohp_down"]) for row in group)
        base["orbital_resolved"] = True
        totals.append(base)
    return totals


def _site_label(atom: str) -> str:
    """``Na1_3p_y`` → ``Na1``：去掉轨道后缀，得到与 :attr:`BondLabel.pair` 同形的位点名。"""
    return str(atom).split("_", 1)[0]


def lobsterin_text(
    *,
    elements: Sequence[str],
    start_energy: float = -15.0,
    end_energy: float = 8.0,
    basis: str = "pbeVaspFit2015",
    lower_distance: float = 1.1,
    upper_distance: float = 3.0,
) -> str:
    """生成一份 ``lobsterin``：对给定元素之间的所有近邻算 COHP。

    ``cohpGenerator`` 按元素对生成键表——比手写原子索引可靠（板层弛豫后
    近邻会变）。元素顺序不影响结果，这里保持输入顺序。
    """
    if not elements:
        raise SurfaceFormatError("lobsterin 至少要一个元素")
    lines = [
        "COHPstartEnergy  " + f"{start_energy:.5f}",
        "COHPendEnergy    " + f"{end_energy:.5f}",
        "basisSet " + basis,
        "saveProjectionToFile",
    ]
    if len(elements) == 1:
        lines.append(
            f"cohpGenerator from {lower_distance:.5f} to {upper_distance:.5f} "
            f"between element {elements[0]}"
        )
    else:
        for index in range(len(elements)):
            for other in range(index + 1, len(elements)):
                lines.append(
                    f"cohpGenerator from {lower_distance:.5f} to {upper_distance:.5f} "
                    f"between element {elements[index]} element {elements[other]}"
                )
    return "\n".join(lines) + "\n"


def write_cohp_inputs(
    directory: str | Path,
    *,
    elements: Sequence[str],
    start_energy: float = -15.0,
    end_energy: float = 8.0,
) -> Path:
    """把一个 VASP 作业目录补齐成 LOBSTER 可跑的样子：写 ``lobsterin``。

    **不复制 POTCAR/WAVECAR**：前者的许可约束由调用方自己管，后者可能有几 GB。
    本函数只写 ``lobsterin`` 与一份 ``README.lobster`` 清单，由人决定跑不跑。
    """
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    text = lobsterin_text(elements=elements, start_energy=start_energy, end_energy=end_energy)
    (target / "lobsterin").write_text(text, encoding="utf-8")
    (target / "README.lobster").write_text(
        "LOBSTER 需要的输入（同目录）:\n"
        "  WAVECAR      ← VASP 步必须 LWAVE=.TRUE.（ISYM=-1 才能拿到完整 k 集）\n"
        "  POTCAR       ← 与 VASP 同一套\n"
        "  vasprun.xml\n"
        "  POSCAR/CONTCAR\n"
        "  lobsterin    ← 本函数生成\n"
        "跑完得到 COHPCAR.lobster / ICOHPLIST.lobster，再用 `assayer cohp <目录>` 读。\n",
        encoding="utf-8",
    )
    return target / "lobsterin"
