"""VASP OUTCAR 弹性张量解析器（P3-03：力学/弹性）。

``IBRION=6``（有限差分）作业结束时，OUTCAR 会依次打印若干 6×6 模量块::

     TOTAL ELASTIC MODULI (kBar)
      Direction    XX          YY          ZZ          XY          YZ          ZX
     -----------------------------------------------------------------------------------
      XX         1.659E+03   6.390E+02   6.390E+02   0.000E+00   0.000E+00   0.000E+00
      ...

     SYMMETRIZED ELASTIC MODULI (kBar)      ← VASP 6 才有
     ELASTIC MODULI IONIC CONTR (kBar)      ← VASP 6；旧版写
                                              ``ELASTIC MODULI CONTR FROM IONIC RELAXATION``

三块含义不同，**不能互相替代**：``TOTAL`` 是最终结构的总模量，
``SYMMETRIZED`` 是同一张量按 (C_ij + C_ji)/2 对称化后的版本，``IONIC`` 是离子
弛豫对总模量的贡献（**已经包含在 TOTAL 里**，只是分解信息）。缺哪块就留
``None``——普通 SCF/弛豫作业本来就没有这些块，那**不是错误**。

三个"为什么这样读"
------------------
1. **行列都按标签定位，不按位置**。VASP 的列顺序被改过、也常被后处理脚本重排；
   按位置读，在 C12 与 C13 只差一点点时不会报错，只会静默给出另一个张量——
   而张量错了，"力学稳定"的结论照样能被算出来。行列标签允许 ``XZ``→``ZX``、
   ``YX``→``XY``、``ZY``→``YZ`` 的别名（大小写不敏感），输出恒定按
   :data:`TENSOR_LABELS` 的规范顺序。
2. **单位取自块头括号**（1 kBar = 0.1 GPa，写 ``(GPa)`` 则原样），原始单位记在
   :attr:`ElasticModuli.unit`；不认识的单位一律报错，不猜换算因子。
3. **块存在就必须完整**：少行、少列、标签不认识、出现 ``********``（Fortran 数值
   溢出）都抛 :class:`ElasticModuliError`，消息带文件行号。半截矩阵比没有矩阵更
   危险——它会被下游当成完整张量去判力学稳定性。

同名块出现多次时取**最后一次**：OUTCAR 续算会在尾部重印，最后一份才对应最终
结构（应力的 ``external pressure`` 同理，见 :func:`parse_external_pressure_kbar`）。
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from assayer.engines.vasp.eigenval import read_text_auto

#: 输出矩阵的规范顺序（行、列都用它）；与 VASP 的打印顺序巧合一致，但**不依赖**它。
TENSOR_LABELS: tuple[str, ...] = ("XX", "YY", "ZZ", "XY", "YZ", "ZX")

#: 6×6 张量的类型别名：外层是行（规范顺序），内层是列（规范顺序），单位见字段名后缀。
Tensor = tuple[tuple[float, ...], ...]

#: 反对称分量标签的别名。VASP 本身只印规范标签，但重排工具、旧版输出会混用。
_LABEL_ALIASES: dict[str, str] = {"XZ": "ZX", "YX": "XY", "ZY": "YZ"}

#: 块头单位 → 换算到 GPa 的因子。``kb`` 是 VASP 对 kBar 的另一种写法。
_UNIT_TO_GPA: dict[str, float] = {"kbar": 0.1, "kb": 0.1, "gpa": 1.0, "mbar": 100.0}

#: 块名 → 报错时给人看的名字。
_BLOCK_NAMES: dict[str, str] = {
    "total": "TOTAL",
    "symmetrized": "SYMMETRIZED",
    "ionic": "IONIC",
}

#: 块头。``(?:...)`` 里的写法要宽松：旧版印 ``CONTR FROM IONIC RELAXATION``，
#: 新版印 ``IONIC CONTR``（也有版本文档写作 ``IONIC CONTRIBUTION``）。
_HEADERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "total",
        re.compile(r"^\s*TOTAL\s+ELASTIC\s+MODULI\s*\(([^)]*)\)\s*$", re.IGNORECASE),
    ),
    (
        "symmetrized",
        re.compile(r"^\s*SYMMETRIZED\s+ELASTIC\s+MODULI\s*\(([^)]*)\)\s*$", re.IGNORECASE),
    ),
    (
        "ionic",
        re.compile(
            r"^\s*ELASTIC\s+MODULI\s+"
            r"(?:IONIC(?:\s+CONTR\w*)?|CONTR\s+FROM\s+IONIC\s+RELAXATION)\s*\(([^)]*)\)\s*$",
            re.IGNORECASE,
        ),
    ),
)

#: 应力块尾行的 ``external pressure = 1.37 kB``。值里可能出现 ``D`` 指数（Fortran 输出）。
_RE_EXTERNAL_PRESSURE = re.compile(
    r"external\s+pressure\s*=\s*"
    r"(?P<value>[-+]?\d+(?:\.\d*)?(?:[EeDd][-+]?\d+)?)"
    r"\s*(?P<unit>[A-Za-z]+)?",
    re.IGNORECASE,
)

#: 块内的纯横线分隔行（``--------``）；它不是数据，也不能当成块结束。
_SEPARATOR_CHARS = frozenset("-=")


class ElasticModuliError(ValueError):
    """弹性模量块的结构与 VASP 约定不符（消息必须带行号与缺失项）。"""


class ElasticModuli(BaseModel):
    """一份 OUTCAR 的弹性模量：单位已换算成 GPa，行列已按规范顺序排好。

    三个字段都可为 ``None``——VASP 只在 ``IBRION=6`` 且算成功的作业里印这些块，
    而且不同版本印的块数不同（VASP 6 才有 ``SYMMETRIZED``）。只要文件里存在至少
    一块就返回模型；一块都没有时解析函数返回 ``None``（普通 SCF/弛豫作业）。
    """

    model_config = ConfigDict(extra="forbid")

    #: ``TOTAL ELASTIC MODULI``，单位 GPa。
    total_gpa: Tensor | None = None
    #: ``SYMMETRIZED ELASTIC MODULI``，单位 GPa。
    symmetrized_gpa: Tensor | None = None
    #: 离子弛豫的贡献（**已包含在 TOTAL 里**，只是分解信息），单位 GPa。
    ionic_gpa: Tensor | None = None
    #: 原始单位（块头括号里的写法，如 ``kBar``）；正常情况下三块一致。
    unit: str | None = None
    #: 每块各自的原始单位；单位不一致时能看出口径差异，而不是被一个 ``unit`` 掩盖。
    block_units: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _require_complete_tensor(self) -> ElasticModuli:
        present = self.blocks
        if not present:
            raise ValueError("弹性模量模型至少要有一块（total / symmetrized / ionic）")
        n = len(TENSOR_LABELS)
        for key, matrix in present.items():
            if len(matrix) != n or any(len(row) != n for row in matrix):
                shape = tuple(len(row) for row in matrix)
                raise ValueError(f"{key} 块必须是 {n}×{n}，实际行宽 {shape}")
        return self

    @property
    def blocks(self) -> dict[str, Tensor]:
        """按块名（``total`` / ``symmetrized`` / ``ionic``）返回存在的矩阵。"""
        candidates = {
            "total": self.total_gpa,
            "symmetrized": self.symmetrized_gpa,
            "ionic": self.ionic_gpa,
        }
        return {key: matrix for key, matrix in candidates.items() if matrix is not None}

    @property
    def has_total(self) -> bool:
        """是否有 TOTAL 块——只有它是"这个结构的弹性张量"，另外两块是辅助信息。"""
        return self.total_gpa is not None

    @property
    def is_complete(self) -> bool:
        """三块是否齐全（齐全才能同时核对 TOTAL 与它的分解）。"""
        return len(self.blocks) == len(_BLOCK_NAMES)


def parse_elastic_moduli(text: str | bytes) -> ElasticModuli | None:
    """解析 OUTCAR 文本里的弹性模量块。

    没有找到任何模量块时返回 ``None``（普通 SCF/弛豫作业本来就该这样，不是错误）；
    找到块但不完整时抛 :class:`ElasticModuliError`，消息带文件行号。

    同名块出现多次时取最后一次（续算会在尾部重印），但**每一份**都必须完整：
    半截的早期块同样说明文件有问题，不能"跳过坏的取好的"。
    """
    lines = _split_lines(text)
    found: dict[str, Tensor] = {}
    units: dict[str, str] = {}
    for index, line in enumerate(lines):
        header = _match_header(line)
        if header is None:
            continue
        key, unit_raw = header
        matrix = _parse_block(lines, index, key)
        found[key] = _scale(matrix, _factor_to_gpa(unit_raw, index))
        units[key] = unit_raw.strip()
    if not found:
        return None
    return ElasticModuli(
        total_gpa=found.get("total"),
        symmetrized_gpa=found.get("symmetrized"),
        ionic_gpa=found.get("ionic"),
        unit=units.get("total", next(iter(units.values()))),
        block_units=units,
    )


def parse_elastic_moduli_file(path: str | Path) -> ElasticModuli | None:
    """从文件解析；``*.gz`` 自动解压（真实运行产物入库时按 gzip 保存）。"""
    return parse_elastic_moduli(read_text_auto(path))


def parse_external_pressure_kbar(text: str | bytes) -> float | None:
    """读最后一个应力块的 ``external pressure``，**按 kB（kBar）原样返回，不换算**。

    ``IBRION=6`` 的作业会为每个有限差分位移各印一个应力块，取最后一个是为了拿到
    最终结构（判"零应力参考态"必须用最终结构，用初始结构的压强会把参考态判错）。
    没有这一行时返回 ``None``；有这一行但数值读不出来/单位不是 kB 时抛
    :class:`ElasticModuliError`——静默返回 ``None`` 会让上层误以为"没算应力"。
    """
    lines = _split_lines(text)
    last: tuple[int, float] | None = None
    for index, line in enumerate(lines):
        if "external pressure" not in line.lower():
            continue
        match = _RE_EXTERNAL_PRESSURE.search(line)
        if match is None:
            raise _error(index, f"``external pressure`` 行里找不到数值：{line.strip()!r}")
        unit_raw = match.group("unit") or ""
        unit = unit_raw.lower()
        if unit and not unit.startswith("kb"):
            raise _error(
                index,
                f"external pressure 的单位是 {unit_raw!r}；本函数只按 kB 返回，不做单位换算",
            )
        last = (index, _to_float(match.group("value"), index))
    return None if last is None else last[1]


# ---------------------------------------------------------------------------
# 实现细节
# ---------------------------------------------------------------------------


def _parse_block(lines: Sequence[str], header_index: int, key: str) -> Tensor:
    """读一个模量块，返回**文件列序**下的 6×6 原始数值（单位尚未换算）。"""
    name = _BLOCK_NAMES[key]
    where = _where(header_index)
    cursor = header_index + 1
    while cursor < len(lines) and not lines[cursor].strip():
        cursor += 1
    if cursor >= len(lines):
        raise ElasticModuliError(f"{where}的 {name} 块在文件结尾处截断（缺少 Direction 行）")
    columns = _column_labels(lines[cursor], cursor, name)
    column_index = {label: position for position, label in enumerate(columns)}

    rows: dict[str, tuple[float, ...]] = {}
    cursor += 1
    while len(rows) < len(TENSOR_LABELS):
        if cursor >= len(lines):
            raise _truncated_error(where, name, rows, None, len(lines))
        line = lines[cursor]
        if not line.strip() or _is_separator(line):
            cursor += 1
            continue
        parsed = _data_row(line, cursor)
        if parsed is None:
            # 块在这里被别的内容打断（另一个块头、无关输出……）。这正是"块存在但
            # 不完整"的典型形态，必须报错而不是返回读到的几行。
            raise _truncated_error(where, name, rows, cursor, len(lines))
        label, values = parsed
        if label in rows:
            raise _error(cursor, f"{name} 块里方向 {label} 出现了两次（同一个方向只能有一行）")
        if len(values) != len(columns):
            raise _error(
                cursor,
                f"{name} 块方向 {label} 有 {len(values)} 个数值，"
                f"而列标签有 {len(columns)} 个（{', '.join(columns)}）",
            )
        rows[label] = tuple(values)
        cursor += 1

    return tuple(
        tuple(rows[row_label][column_index[column_label]] for column_label in TENSOR_LABELS)
        for row_label in TENSOR_LABELS
    )


def _truncated_error(
    where: str,
    name: str,
    rows: dict[str, tuple[float, ...]],
    stop: int | None,
    n_lines: int,
) -> ElasticModuliError:
    """拼"块不完整"的错误：指出缺哪些方向，以及块在文件哪一行断掉。"""
    missing = [label for label in TENSOR_LABELS if label not in rows]
    tail = f"文件结尾（全文 {n_lines} 行）" if stop is None else f"{_where(stop)}（遇到非本块内容）"
    return ElasticModuliError(
        f"{where}的 {name} 块不完整：只读到 {len(rows)} 行，"
        f"缺少方向 {', '.join(missing)}；块在{tail}处结束"
    )


def _column_labels(line: str, index: int, name: str) -> tuple[str, ...]:
    """从 ``Direction    XX  YY ...`` 行读列标签，并换成规范标签。"""
    tokens = line.split()
    if not tokens or tokens[0].lower() != "direction":
        raise _error(
            index,
            f"{name} 块的块头之后应为 ``Direction`` 列标签行，实际是 {line.strip()!r}",
        )
    raw_labels = tokens[1:]
    if len(raw_labels) != len(TENSOR_LABELS):
        raise _error(
            index,
            f"{name} 块的列标签有 {len(raw_labels)} 个（{', '.join(raw_labels) or '空'}），"
            f"{len(TENSOR_LABELS)}×{len(TENSOR_LABELS)} 张量要求 {len(TENSOR_LABELS)} 个",
        )
    labels: list[str] = []
    for raw in raw_labels:
        label = _canonical_label(raw)
        if label is None:
            raise _error(
                index,
                f"{name} 块的列标签 {raw!r} 无法识别"
                f"（只认 {'/'.join(TENSOR_LABELS)} 及别名 {'/'.join(_LABEL_ALIASES)}）",
            )
        if label in labels:
            raise _error(index, f"{name} 块的列标签 {label} 重复出现")
        labels.append(label)
    return tuple(labels)


def _data_row(line: str, index: int) -> tuple[str, list[float]] | None:
    """解析一行 ``XX  1.6E+03 ...``；首列不是方向标签时返回 ``None``（不是数据行）。"""
    tokens = line.split()
    label = _canonical_label(tokens[0])
    if label is None:
        return None
    return label, [_to_float(token, index) for token in tokens[1:]]


def _canonical_label(token: str) -> str | None:
    """把 ``xX``/``XZ`` 之类换成规范标签；不认识时返回 ``None``。"""
    upper = token.strip().upper()
    if upper in TENSOR_LABELS:
        return upper
    return _LABEL_ALIASES.get(upper)


def _is_separator(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and set(stripped) <= _SEPARATOR_CHARS


def _match_header(line: str) -> tuple[str, str] | None:
    """识别块头行，返回 ``(块名, 原始单位)``；不是块头时返回 ``None``。"""
    for key, pattern in _HEADERS:
        match = pattern.match(line)
        if match is not None:
            return key, match.group(1)
    return None


def _factor_to_gpa(unit_raw: str, index: int) -> float:
    key = re.sub(r"\s+", "", unit_raw).lower()
    try:
        return _UNIT_TO_GPA[key]
    except KeyError as exc:
        raise _error(
            index,
            f"弹性模量块头的单位 {unit_raw.strip()!r} 不认识；只支持 kBar（=0.1 GPa）、GPa、MBar",
        ) from exc


def _scale(matrix: Tensor, factor: float) -> Tensor:
    return tuple(tuple(value * factor for value in row) for row in matrix)


def _to_float(token: str, index: int) -> float:
    try:
        value = float(token.replace("D", "E").replace("d", "e"))
    except ValueError as exc:
        raise _error(
            index,
            f"数值 {token!r} 不是浮点数"
            "（VASP 数值溢出时会印成 ``********``，那说明这份张量本来就没算出来）",
        ) from exc
    if not math.isfinite(value):
        raise _error(index, f"数值 {token!r} 不是有限数")
    return value


def _split_lines(text: str | bytes) -> list[str]:
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text.replace("\ufeff", "").splitlines()


def _where(index: int) -> str:
    return f"第 {index + 1} 行"


def _error(index: int, message: str) -> ElasticModuliError:
    return ElasticModuliError(f"{_where(index)}: {message}")
