"""VASP 有限位移（``IBRION=5``）OUTCAR 的构型/力解析器（P3-04：热学/声子）。

本模块只做一件事：**把文本变成结构化的"坐标 + 力"序列**。位移向量（坐标减参考
坐标）、力常数矩阵（Hessian）、声子频率与热力学量都属于分析层，不在这里：解析器
一旦开始"替上层算物理"，同一套位移约定就会在两层各写一遍，早晚对不上，而错位
的 Hessian 依然能被对角化成"看起来合理"的频率。

为什么不用固定列宽
------------------
OUTCAR 的数值列宽随数值本身变化：``0.01500`` 与 ``-0.189160`` 长度不同，VASP
不同版本、不同编译选项下的字段宽度也不一致（实测 6.5.0 与旧版就差一列）。按列
切片读，遇到宽度变化时不会报错，只会读出**错位的**坐标/力。所以每行只按
``split()`` 后的 token 数（恰好 6 个）与 ``float()`` 是否可读来判定。

构型块的形状
------------
::

     POSITION                                       TOTAL-FORCE (eV/Angst)
     -----------------------------------------------------------------------
          0.01500      0.00000      0.00000        -0.189160      0.000000 ...
     ...
     -----------------------------------------------------------------------
        total drift:                                0.000000      0.000000 ...

块与块之间（可能隔几行）是每个构型的能量::

     FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)
     ---------------------------------------------------
     free  energy   TOTEN  =       -66.31913561 eV

能量只在**本构型**与下一个 ``POSITION`` 块之间查找：跨块借能量会让未位移参考
构型拿到别的构型的能量，而两者数值很可能"看起来很正常"。

编号只按 OUTCAR 里出现的顺序（0 起）。第一个构型通常就是未位移参考构型，但这不是
本模块的假设——需要参考构型的上层请自己按坐标判定。
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from assayer.engines.vasp.eigenval import read_text_auto

#: 浮点数的词法（VASP 用 ``E`` 指数，个别后处理会写 ``D``）。也用于能量行与回显。
_FLOAT_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"

#: 构型块头：``POSITION`` 与 ``TOTAL-FORCE`` 同时出现才认。OUTCAR 里还有别的
#: ``POSITION`` 开头的行，单看第一个词会把它们误当块头。
_RE_FORCE_HEADER = re.compile(r"^\s*POSITION\b.*TOTAL-FORCE", re.IGNORECASE)

#: 每个构型的自由能。``free`` 与 ``energy`` 之间实测是两个空格，等号两旁空格数
#: 不定（甚至没有），版本间用词也可能大小写不同——全部用 ``\s+`` / ``IGNORECASE``。
_RE_FREE_ENERGY = re.compile(
    r"free\s+energy\s+TOTEN\s*=\s*(?P<value>\*+|" + _FLOAT_PATTERN + r")",
    re.IGNORECASE,
)

#: 一个"数值 token"：``split()`` 之后每个字段都得更像数字（或溢出星号）。
_RE_NUMERIC_TOKEN = re.compile(r"^(?:\*+|" + _FLOAT_PATTERN + r")$")

#: OUTCAR 回显的 INCAR 参数。都取**最后一次**出现：续算会在尾部重印，最后一份
#: 才对应真正跑完的那一段。
_RE_IBRION = re.compile(r"\bIBRION\s*=\s*(?P<value>[-+]?\d+)")
_RE_NFREE = re.compile(r"\bNFREE\s*=\s*(?P<value>[-+]?\d+)")
_RE_ISYM = re.compile(r"\bISYM\s*=\s*(?P<value>[-+]?\d+)")
_RE_NSW = re.compile(r"\bNSW\s*=\s*(?P<value>[-+]?\d+)")
_RE_NIONS = re.compile(r"\bNIONS\s*=\s*(?P<value>[-+]?\d+)")
_RE_POTIM = re.compile(r"\bPOTIM\s*=\s*(?P<value>" + _FLOAT_PATTERN + r")")
_RE_ENCUT = re.compile(r"\bENCUT\s*=\s*(?P<value>" + _FLOAT_PATTERN + r")")
_RE_EDIFF = re.compile(r"\bEDIFF\s*=\s*(?P<value>" + _FLOAT_PATTERN + r")")

#: 块内分隔线与跨块杂项行都以这种字符组成；它们不是数据，也不能当块结束判据。
_SEPARATOR_CHARS = frozenset("-=")

#: OUTCAR 跑完才会写的两行证据。
_TIMING_MARKER = "general timing and accounting"
_ACCURACY_MARKER = "reached required accuracy"


class ForceConfigurationError(ValueError):
    """OUTCAR 里的位移构型块读不了（截断/列数不对/原子数与 NIONS 不符）。"""


@dataclass(frozen=True)
class ForceConfiguration:
    """一个位移构型：该构型下每个原子的笛卡尔坐标与受力。

    ``positions`` 是**绝对**笛卡尔坐标（Å），不是分数坐标，也不是相对参考构型的
    位移；位移要由分析层拿"本构型坐标 − 参考构型坐标"自己算——那是物理约定，
    不同任务（有限位移/弛豫/分子动力学）对"参考"的定义并不相同。
    """

    #: 0 起的顺序号，等于该构型在 OUTCAR 里出现的次序。
    index: int
    #: shape ``(n_atoms, 3)``，笛卡尔坐标，Å。
    positions: np.ndarray
    #: shape ``(n_atoms, 3)``，力，eV/Å。
    forces: np.ndarray
    #: 该构型的 ``free  energy   TOTEN``；本构型之后找不到就是 ``None``。
    energy_ev: float | None


@dataclass(frozen=True)
class DisplacementContext:
    """OUTCAR 对有限位移作业的回显与收尾证据。

    字段全是 ``None``/``False`` 也不算异常：普通 SCF/弛豫作业本来就不回显
    ``NFREE``/``POTIM``，也不会有 ``General timing and accounting``（作业没跑完时）。
    这些值只作为"这个作业是不是有限位移、跑没跑完"的证据，不参与构型解析。
    """

    #: 回显的 ``IBRION``；读不到为 ``None``。
    ibrion: int | None
    #: 回显的 ``NFREE``（每个方向挪几步，± 位移时为 2）。
    nfree: int | None
    #: 回显的 ``POTIM``（位移幅度，Å）。
    potim: float | None
    #: 回显的 ``ISYM``；对称性开着的作业里 VASP 可能只算不可约位移。
    isym: int | None
    #: 回显 "NSW = 229  number of steps for IOM" 里的上限，不是实际构型数。
    nsw_bound: int | None
    #: 回显的 ``NIONS``；它与构型块行数的一致性由解析函数强制检查。
    nions: int | None
    #: 回显的 ``ENCUT``，eV。
    encut_ev: float | None
    #: 回显的 ``EDIFF``（电子步收敛阈值，eV）。
    ediff: float | None
    #: 是否出现 "General timing and accounting"（作业正常收尾）。
    finished: bool
    #: 是否出现 "reached required accuracy"。``IBRION=5`` 不会有这一行，留作证据。
    accuracy_marker: bool

    @property
    def is_finite_displacement(self) -> bool:
        """``IBRION=5`` 才是有限位移；回显缺失时返回 ``False``，不猜。"""
        return self.ibrion == 5


def parse_force_configurations(text: str | bytes) -> list[ForceConfiguration] | None:
    """按 OUTCAR 顺序抽取所有 ``POSITION / TOTAL-FORCE`` 构型。

    一个构型块都没有时返回 ``None``——那是"这个作业不是有限位移"的可判定正常情况，
    不是错误。反过来，只要出现了块头就说明作者想写构型，块读不通（截断/列数不对/
    行数与 ``NIONS`` 不符）一律抛 :class:`ForceConfigurationError`：半截的力表比
    没有力表更危险，它会被下游当成完整 Hessian 去算频率。
    """
    lines = _split_lines(text)
    headers = [index for index, line in enumerate(lines) if _RE_FORCE_HEADER.match(line)]
    if not headers:
        return None

    nions = _last_int(lines, _RE_NIONS)
    expected = nions
    source = f"NIONS={nions}" if nions is not None else None
    configurations: list[ForceConfiguration] = []
    for ordinal, header in enumerate(headers):
        stop = headers[ordinal + 1] if ordinal + 1 < len(headers) else len(lines)
        rows, cursor = _read_block(lines, header, stop, expected, source)
        if expected is None:
            # 回显里没有 NIONS：只能拿首块的实测行数当基准，且必须要求块已闭合，
            # 否则"读到几行算几行"会把截断的首块当成完整构型。后续块再按它核对。
            if not rows:
                raise _error(header, "位移构型块一行数据都没有，无法确定这个作业的原子数")
            expected = len(rows)
            source = "取自第一个构型块"
        energy = _find_energy(lines, cursor, stop)
        data = np.asarray(rows, dtype=float).reshape(-1, 6)
        configurations.append(
            ForceConfiguration(
                index=ordinal,
                positions=data[:, :3].copy(),
                forces=data[:, 3:].copy(),
                energy_ev=energy,
            )
        )
    return configurations


def parse_force_configuration_file(path: str | Path) -> list[ForceConfiguration] | None:
    """从文件解析；``*.gz`` 自动解压（真实运行产物入库时按 gzip 保存）。"""
    return parse_force_configurations(read_text_auto(path))


def parse_displacement_context(text: str | bytes) -> DisplacementContext:
    """读 OUTCAR 对有限位移作业的回显与收尾证据。

    这些字段是**证据**，不是结构：参数回显缺失或写成星号时对应字段为 ``None``，
    不抛错——判定"这个作业到底是不是有限位移"需要的是尽量多的旁证，而不是因为
    某一行读不到就拒绝整份 OUTCAR。
    """
    lines = _split_lines(text)
    lowered = "\n".join(lines).lower()
    return DisplacementContext(
        ibrion=_last_int(lines, _RE_IBRION),
        nfree=_last_int(lines, _RE_NFREE),
        potim=_last_float(lines, _RE_POTIM),
        isym=_last_int(lines, _RE_ISYM),
        nsw_bound=_last_int(lines, _RE_NSW),
        nions=_last_int(lines, _RE_NIONS),
        encut_ev=_last_float(lines, _RE_ENCUT),
        ediff=_last_float(lines, _RE_EDIFF),
        finished=_TIMING_MARKER in lowered,
        accuracy_marker=_ACCURACY_MARKER in lowered,
    )


# ---------------------------------------------------------------------------
# 实现细节
# ---------------------------------------------------------------------------


def _read_block(
    lines: Sequence[str],
    header: int,
    stop: int,
    expected: int | None,
    source: str | None,
) -> tuple[list[tuple[float, ...]], int]:
    """读一个构型块的原子行，返回 ``(行数据, 块结束后的游标)``。

    已知 ``expected`` 时读满即停，不强制要求闭合分隔线（文件被截尾但数据齐全的
    情况不该误报）；未知 ``expected`` 时必须靠闭合分隔线判定块结束——否则无法
    区分"首块完整"与"首块被截断"。
    """
    cursor = header + 1
    while cursor < stop and not lines[cursor].strip():
        cursor += 1
    if cursor >= stop:
        raise _truncated_error(header, 0, expected, source, stop, len(lines))
    if not _is_separator(lines[cursor]):
        raise _error(
            cursor,
            f"POSITION/TOTAL-FORCE 表头之后应为横线分隔行，实际是 {lines[cursor].strip()!r}",
        )
    cursor += 1

    rows: list[tuple[float, ...]] = []
    while True:
        if expected is not None and len(rows) == expected:
            _reject_surplus_row(lines, cursor, stop, expected, source)
            return rows, cursor
        if cursor >= stop:
            raise _truncated_error(header, len(rows), expected, source, stop, len(lines))
        line = lines[cursor]
        if not line.strip():
            cursor += 1
            continue
        if _is_separator(line):
            if expected is None:
                return rows, cursor + 1
            # 期望行数还没读满就遇到闭合横线：这个块写了一半就断了。
            raise _truncated_error(header, len(rows), expected, source, cursor, len(lines))
        if _RE_FORCE_HEADER.match(line):
            raise _truncated_error(header, len(rows), expected, source, cursor, len(lines))
        rows.append(_data_row(line, cursor))
        cursor += 1


def _reject_surplus_row(
    lines: Sequence[str],
    cursor: int,
    stop: int,
    expected: int,
    source: str | None,
) -> None:
    """读满 ``expected`` 行后，若紧跟的仍是数据行，说明块里的原子数多于声明值。"""
    probe = cursor
    while probe < stop and not lines[probe].strip():
        probe += 1
    if probe >= stop or not _looks_like_data_row(lines[probe]):
        return
    raise _error(
        probe,
        f"位移构型块已经有 {expected} 行（{source or 'NIONS'}），这里还多出一行数据；"
        "原子数与 NIONS 不符",
    )


def _find_energy(lines: Sequence[str], start: int, stop: int) -> float | None:
    """在 ``[start, stop)`` 内找第一个 ``free energy TOTEN``；不跨到下一个构型。"""
    for index in range(start, stop):
        match = _RE_FREE_ENERGY.search(lines[index])
        if match is not None:
            return _to_float(match.group("value"), index)
    return None


def _data_row(line: str, index: int) -> tuple[float, ...]:
    """解析一行"3 坐标 + 3 力"；token 数不是 6 就是格式坏了，不按列宽猜。"""
    tokens = line.split()
    if len(tokens) != 6:
        raise _error(
            index,
            "位移构型块的数据行应为 6 个浮点数（3 坐标 + 3 力），"
            f"实际 {len(tokens)} 个：{line.strip()!r}",
        )
    return tuple(_to_float(token, index) for token in tokens)


def _to_float(token: str, index: int) -> float:
    """单个字段转浮点；星号（VASP 溢出）与 ``inf``/``nan`` 都按不可读处理。"""
    if "*" in token:
        raise _error(
            index,
            f"数值 {token!r} 溢出（VASP 写成了星号），这一列没有可用的数值",
        )
    try:
        value = float(token.replace("D", "E").replace("d", "e"))
    except ValueError as exc:
        raise _error(index, f"数值 {token!r} 不是浮点数") from exc
    if not math.isfinite(value):
        raise _error(index, f"数值 {token!r} 不是有限数")
    return value


def _looks_like_data_row(line: str) -> bool:
    """判断一行是否"看起来是原子数据行"（6 个数值或星号字段）。"""
    tokens = line.split()
    if len(tokens) != 6:
        return False
    return all(_RE_NUMERIC_TOKEN.match(token) is not None for token in tokens)


def _is_separator(line: str) -> bool:
    stripped = line.strip()
    return len(stripped) >= 3 and set(stripped) <= _SEPARATOR_CHARS


def _truncated_error(
    header: int,
    actual: int,
    expected: int | None,
    source: str | None,
    stop: int,
    n_lines: int,
) -> ForceConfigurationError:
    """拼"块没读完"的错误：带块头行号、实际/期望行数，以及块断在哪里。"""
    where = _where(header)
    if expected is None:
        want = "期望的行数无法确定（OUTCAR 里没有 NIONS 回显，而这是第一个构型块，块还没闭合）"
    else:
        want = f"期望 {expected} 行（{source or 'NIONS'}）"
    tail = "文件结尾" if stop >= n_lines else f"{_where(stop)}（下一个构型块头）"
    return ForceConfigurationError(
        f"{where}的位移构型块只读到 {actual} 行，{want}；块在{tail}处结束"
    )


def _last_int(lines: Sequence[str], pattern: re.Pattern[str]) -> int | None:
    found: int | None = None
    for line in lines:
        match = pattern.search(line)
        if match is not None:
            found = int(match.group("value"))
    return found


def _last_float(lines: Sequence[str], pattern: re.Pattern[str]) -> float | None:
    found: float | None = None
    for line in lines:
        match = pattern.search(line)
        if match is None:
            continue
        value = float(match.group("value").replace("D", "E").replace("d", "e"))
        found = value if math.isfinite(value) else None
    return found


def _split_lines(text: str | bytes) -> list[str]:
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text.replace("\ufeff", "").splitlines()


def _where(index: int) -> str:
    """行号一律 1 起（按 ``splitlines()`` 计），与人看 OUTCAR 的行号一致。"""
    return f"第 {index + 1} 行"


def _error(index: int, message: str) -> ForceConfigurationError:
    return ForceConfigurationError(f"{_where(index)}: {message}")


_SECOND_DERIVATIVE_HEADER = re.compile(r"SECOND\s+DERIVATIVES", re.IGNORECASE)
_SECOND_DERIVATIVE_ROW = re.compile(r"^\s*(\d+[XYZ])\s+(.*)$")


def parse_second_derivatives(text: str | bytes) -> np.ndarray | None:
    """VASP 自己打印的 ``SECOND DERIVATIVES (NOT SYMMETRIZED)`` 矩阵。

    **符号是反的**：VASP 打印的这块等于 ``−H``（H 按 ``F = −H·d`` 定义）。实测
    2026-11-23（Si 16 原子超胞，IBRION=5）：我方最小二乘的 H 与它逐元素相等，
    只差一个整体负号；拿它当 H 用会让整条声子谱变成虚频。所以本函数**原样返回**，
    符号由调用方处理（见 ``cli/commands/phonon.py`` 的对拍）。

    返回 ``None`` 表示这个 OUTCAR 没有这块（老版本 VASP 或不含有限位移的作业）。
    行数不足/列数不一致时抛 :class:`ForceConfigurationError`——半截矩阵比没有更危险。
    """
    lines = _split_lines(text)
    start: int | None = None
    for index, line in enumerate(lines):
        if _SECOND_DERIVATIVE_HEADER.search(line):
            start = index
            break
    if start is None:
        return None

    # 头部行（"1X 1Y ... nZ"）在标题与横线之后；用它的 token 数确定列数
    columns = 0
    header_index = start
    for offset in range(1, 5):
        index = start + offset
        if index >= len(lines):
            break
        tokens = lines[index].split()
        if tokens and all(re.fullmatch(r"\d+[XYZ]", token) for token in tokens):
            columns = len(tokens)
            header_index = index
            break
    if columns == 0:
        raise _error(start, "找到 SECOND DERIVATIVES 标题，但读不到列头（矩阵宽度未知）")

    rows: list[list[float]] = []
    for index in range(header_index + 1, len(lines)):
        match = _SECOND_DERIVATIVE_ROW.match(lines[index])
        if match is None:
            break
        tokens = match.group(2).split()
        if len(tokens) != columns:
            raise _error(
                index,
                f"二阶导矩阵这一行有 {len(tokens)} 个数，列头是 {columns} 列（矩阵不完整）",
            )
        try:
            rows.append([float(token.replace("D", "E").replace("d", "e")) for token in tokens])
        except ValueError as exc:
            raise _error(index, f"二阶导矩阵这一行有非数值内容：{exc}") from exc

    if len(rows) != columns:
        raise _error(
            start,
            f"二阶导矩阵只有 {len(rows)} 行，列头是 {columns} 列（矩阵不完整；OUTCAR 可能被截断）",
        )
    return np.asarray(rows, dtype=float)
