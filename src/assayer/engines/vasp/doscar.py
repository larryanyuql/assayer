"""DOSCAR 解析器（``doscar_projected``，任务 P3-01）。

把 VASP 的 ``DOSCAR``（总 DOS + 按离子/轨道投影的 PDOS）读成
:class:`~assayer.models.electronic.DosData`。格式依据 VASP Wiki 的 DOSCAR 页
（2026-02 版本）+ 实测样本：

首部 6 行::

    4    4    1    2                      ← NIONS NIONS partial NCDIJ
    0.42527283E+02 ...                    ← 体积、a/b/c、POTIM
    0.100000e-04                          ← TEBEG
    CAR
    SYSTEM 名
    15.58  4.47  11  10.03  1.0           ← E(max) E(min) NEDOS E(fermi) 1.0

随后 ``NEDOS`` 行总 DOS（非自旋 3 列：能量/总 DOS/积分 DOS；ISPIN=2 为 5 列），
再按离子各 ``NEDOS`` 行投影 DOS（每行 1 + 若干分量列）。

**为什么分量列数要显式映射、而且不确定时拒绝解析**：
投影列的物理含义完全由 ``LORBIT`` 决定（``LORBIT=10`` 是 s/p/d 三列，
``LORBIT=11`` 是 s/p_y/p_z/p_x/d_xy… 的 lm 分解），DOSCAR **本身不写 LORBIT**。
把 16 列硬当成 spdf、或把 9 列当成 s/p/d，会得到一个"元素对得上、轨道全错"的
PDOS——这种错误在图上看起来完全正常。所以这里只接受下面这张能唯一对应的表，
其余列数一律抛 :class:`DoscarFormatError`，让调用方显式给 ``orbital_scheme``。

**4 列是唯一真正二义的情形**：``LORBIT=11`` 的 s/p 体系（元素只有 s、p 投影）
也是 4 列（``s, p_y, p_z, p_x``），而 ``LORBIT=10`` 的含 f 体系同样是 4 列
（``s, p, d, f``，见 VASP wiki LORBIT：\"depending on the system, an 'f' column is
written as well\"）。两者**没有任何文件内证据可以区分**（总列数、元素块分组、数值
关系都相同），所以 ``auto`` 在这里直接拒绝，调用方必须给 ``lorbit=10/11`` 或
``orbital_scheme=\"l_spdf\"/\"lm_sp\"``。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from pathlib import Path

from assayer.models.electronic import DosData

#: 每个自旋通道的分量标签。键 = (每自旋分量数, 是否 lm 分解)。
#:
#: * 1 → s；
#: * 3 → s/p/d（LORBIT=10，l 分解，无 f 价电子的体系）；
#: * 9 → s + p + d 的 lm 分解（LORBIT=11 的 spd 体系）；
#: * 16 → s + p + d + f 的 lm 分解（LORBIT=11 且含 f 元素）。
#:
#: 4 列**不在这张表里**：它既可能是 LORBIT=11 的 s/p 体系（s, p_y, p_z, p_x），
#: 也可能是 LORBIT=10 的含 f 体系（s, p, d, f）。DOSCAR 不写 LORBIT，
#: 只能由调用方给 ``lorbit``/``orbital_scheme`` 显式消歧（见 ``_labels_for``）。
_COMPONENTS: dict[int, tuple[str, ...]] = {
    1: ("s",),
    3: ("s", "p", "d"),
    9: (
        "s",
        "p_y",
        "p_z",
        "p_x",
        "d_xy",
        "d_yz",
        "d_z2",
        "d_xz",
        "d_x2-y2",
    ),
    16: (
        "s",
        "p_y",
        "p_z",
        "p_x",
        "d_xy",
        "d_yz",
        "d_z2",
        "d_xz",
        "d_x2-y2",
        "f_y(3x2-y2)",
        "f_xyz",
        "f_yz2",
        "f_z3",
        "f_xz2",
        "f_z(x2-y2)",
        "f_x(x2-3y2)",
    ),
}

#: 每自旋 4 分量的两种含义（唯一的二义情形）。
_LM_SP: tuple[str, ...] = ("s", "p_y", "p_z", "p_x")
_L_SPDF: tuple[str, ...] = ("s", "p", "d", "f")

#: 分量标签 → 轨道壳层（PDOS 聚合口径：按元素 + 壳层）。
_ORBITAL_OF = {
    "s": "s",
    "p": "p",
    "d": "d",
    "f": "f",
}


class DoscarFormatError(ValueError):
    """DOSCAR 的结构与支持的 LORBIT 布局不符。"""


def parse_doscar(
    text: str | bytes,
    *,
    species: Sequence[str] | None = None,
    orbital_scheme: str = "auto",
    lorbit: int | None = None,
) -> DosData:
    """解析 DOSCAR 文本。

    ``species``：按 POSCAR 顺序给出的每个离子的元素符号（用于把 PDOS 聚合成
    "元素 + 轨道"）。不给时以 ``ion1``、``ion2`` 作键，仍然能读总 DOS。

    ``orbital_scheme``：``auto``（默认）按分量数查表；也可以显式给
    ``"lm_sp"`` / ``"lm_spd"`` / ``"lm_spdf"`` / ``"l_spd"`` / ``"l_spdf"`` /
    ``"s"`` 覆盖——用于 "4 列到底是 s+p_y+p_z+p_x（LORBIT=11）还是 s+p+d+f
    （LORBIT=10 含 f 体系）" 这类无法从文件本身区分的场合。

    ``lorbit``：INCAR/OUTCAR 里的 ``LORBIT``（10 或 11）。给定时用它消解 4 列
    二义性，并校验它与分量数是否自洽（例如 ``LORBIT=11`` 不会出现 3 个分量）。
    DOSCAR 本身不记录 LORBIT，所以 ``auto`` + 4 列会直接拒绝而不是猜。
    """
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if lorbit is not None and lorbit not in (10, 11):
        raise DoscarFormatError(
            f"lorbit 只能是 10 或 11（或 None），收到 {lorbit!r}；DOSCAR 不记录 LORBIT，"
            "需要调用方从 INCAR/OUTCAR 传入"
        )
    lines = text.replace("\ufeff", "").splitlines()
    if len(lines) < 7:
        raise DoscarFormatError("DOSCAR 行数不足（至少要有 6 行首部 + 1 行数据）")

    header = lines[0].split()
    if len(header) < 3:
        raise DoscarFormatError(f"DOSCAR 首行字段不足：{lines[0]!r}")
    n_ions = _to_int(header[0], "NIONS")
    partial = _to_int(header[2], "partial") != 0
    system = lines[4].strip()

    meta = lines[5].split()
    if len(meta) < 3:
        raise DoscarFormatError(f"DOSCAR 第 6 行（E(max)/E(min)/NEDOS）字段不足：{lines[5]!r}")
    e_max = _to_float(meta[0], "E(max)")
    e_min = _to_float(meta[1], "E(min)")
    nedos = _to_int(meta[2], "NEDOS")
    efermi = _to_float(meta[3], "E(fermi)") if len(meta) > 3 else None
    if nedos < 1:
        raise DoscarFormatError(f"NEDOS 非正：{nedos}")

    cursor = 6
    cursor, total_rows = _read_block(lines, cursor, nedos, "总 DOS")
    n_columns = len(total_rows[0])
    spins: tuple[str, ...]
    if n_columns == 3:
        spins = ("up",)
    elif n_columns == 5:
        spins = ("up", "down")
    else:
        raise DoscarFormatError(f"总 DOS 每行 {n_columns} 列；只支持非自旋 3 列或 ISPIN=2 的 5 列")
    energies = [row[0] for row in total_rows]
    total: dict[str, list[float]] = {}
    integrated: dict[str, list[float]] = {}
    if n_columns == 3:
        total["up"] = [row[1] for row in total_rows]
        integrated["up"] = [row[2] for row in total_rows]
    else:
        total["up"] = [row[1] for row in total_rows]
        total["down"] = [row[2] for row in total_rows]
        integrated["up"] = [row[3] for row in total_rows]
        integrated["down"] = [row[4] for row in total_rows]

    extra: dict = {"system": system, "ncdij": header[3] if len(header) > 3 else None}
    header_range_ok = e_min - 1e-3 <= min(energies) and max(energies) <= e_max + 1e-3
    if not header_range_ok:
        # LOBSTER 之类工具会改写 DOSCAR（能量整体平移），首部的 E(max)/E(fermi)
        # 与数据行不再自洽。此时相信数据行，把不可信的费米能丢掉并留痕。
        extra["header_range_mismatch"] = {
            "e_max": e_max,
            "e_min": e_min,
            "energy_min": min(energies),
            "energy_max": max(energies),
        }
        efermi = None
    if efermi is not None and not (min(energies) - 1.0 <= efermi <= max(energies) + 1.0):
        extra["efermi_out_of_range"] = efermi
        efermi = None

    projected: dict[str, dict[str, list[float]]] = {}
    orbital_labels: list[str] = []
    if partial and n_ions > 0:
        values, labels, read_ions = _parse_projections(
            lines, cursor, nedos, n_ions, spins, species, orbital_scheme, energies, lorbit
        )
        projected = values
        orbital_labels = list(labels)
        extra["projected_ions_read"] = read_ions
        if read_ions < n_ions:
            extra["projection_blocks_missing"] = n_ions - read_ions
    elif partial:
        extra["projection_blocks_missing"] = n_ions

    resolved_species = [str(symbol) for symbol in (species or [])]
    if resolved_species and len(resolved_species) != n_ions:
        extra["species_length_mismatch"] = {
            "species": len(resolved_species),
            "n_ions": n_ions,
        }

    return DosData(
        nedos=nedos,
        efermi=efermi,
        energies=energies,
        total=total,
        integrated=integrated,
        projected=projected,
        species=resolved_species,
        orbital_labels=orbital_labels,
        n_ions=n_ions,
        partial=partial and bool(projected),
        extra=extra,
    )


def parse_doscar_file(
    path: str | Path,
    *,
    species: Sequence[str] | None = None,
    orbital_scheme: str = "auto",
    lorbit: int | None = None,
) -> DosData:
    """从文件解析；``*.gz`` 自动解压（真实运行产物入库时按 gzip 保存）。"""
    target = Path(path)
    if target.suffix.lower() == ".gz":
        import gzip

        with gzip.open(target, "rt", encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    else:
        text = target.read_text(encoding="utf-8", errors="replace")
    return parse_doscar(text, species=species, orbital_scheme=orbital_scheme, lorbit=lorbit)


def species_from_poscar(text: str | None) -> list[str] | None:
    """按 POSCAR 的原子顺序取元素序列（与 DOSCAR 的离子顺序同源）。"""
    if not text or not text.strip():
        return None
    try:
        from pymatgen.io.vasp import Poscar

        structure = Poscar.from_str(text).structure
    except Exception:  # pragma: no cover - 损坏的 CONTCAR 不该让 DOS 解析失败
        return None
    return [str(site.specie) for site in structure]


# ---------------------------------------------------------------------------
# 实现细节
# ---------------------------------------------------------------------------


def _parse_projections(
    lines: Sequence[str],
    cursor: int,
    nedos: int,
    n_ions: int,
    spins: tuple[str, ...],
    species: Sequence[str] | None,
    orbital_scheme: str,
    energy_grid: Sequence[float],
    lorbit: int | None = None,
) -> tuple[dict[str, dict[str, list[float]]], tuple[str, ...], int]:
    accumulated: dict[str, dict[str, list[float]]] = {spin: {} for spin in spins}
    labels: tuple[str, ...] = ()
    read_ions = 0
    for ion in range(n_ions):
        # 真实 DOSCAR 在每个离子的投影块之前**重复一遍首部行**
        # （``22.227 -7.553 3000 5.614 1.0``）。那一行全是浮点数，光看"整行可解析"
        # 会把它当成数据行（5 列）从而整块读失败——真实样本就是这么丢掉全部 PDOS 的。
        # 用"第一列必须等于总 DOS 的能量网格起点"把它排除掉。
        block_cursor, rows = _try_read_block(
            lines, cursor, nedos, first_energy=energy_grid[0] if energy_grid else None
        )
        if rows is None:
            break  # 投影块缺失（例如并行版未算 site-projected DOS）：不当致命错误
        cursor = block_cursor
        read_ions += 1
        components = len(rows[0]) - 1
        if components < 1:
            raise DoscarFormatError(f"第 {ion + 1} 个离子的投影块没有分量列")
        per_spin = components // len(spins)
        if components % len(spins) != 0:
            raise DoscarFormatError(
                f"第 {ion + 1} 个离子的投影块有 {components} 个分量列，"
                f"无法按 {len(spins)} 个自旋通道均分"
            )
        labels = _labels_for(per_spin, orbital_scheme, lorbit)
        element = species[ion] if species is not None and ion < len(species) else f"ion{ion + 1}"
        for spin_index, spin in enumerate(spins):
            for component_index, label in enumerate(labels):
                # ⚠️ ISPIN=2 的投影块是**按分量交错**的：每个 lm 先印自旋向上、
                # 紧接着印自旋向下（``s↑ s↓ p_y↑ p_y↓ …``），而不是"9 列↑、9 列↓"。
                # 按块读会把两个通道的一半分量互换——真实 Fe 样本上表现为
                # ``ΣPDOS↓`` 比总 DOS↓ 还大一倍（物理上不可能）。
                # 单通道时这个式子退化为 ``1 + component_index``，与老行为一致。
                column = 1 + component_index * len(spins) + spin_index
                orbital = _ORBITAL_OF.get(label.split("_")[0], label.split("_")[0])
                key = f"{element}:{orbital}"
                bucket = accumulated[spin].setdefault(key, [0.0] * nedos)
                for row_index, row in enumerate(rows):
                    bucket[row_index] += row[column]
    return accumulated, labels, read_ions


def _labels_for(per_spin: int, orbital_scheme: str, lorbit: int | None = None) -> tuple[str, ...]:
    overrides = {
        "s": ("s",),
        "l_spd": ("s", "p", "d"),
        "l_spdf": _L_SPDF,
        "lm_sp": _LM_SP,
        "lm_spd": _COMPONENTS[9],
        "lm_spdf": _COMPONENTS[16],
    }
    if orbital_scheme != "auto":
        try:
            labels = overrides[orbital_scheme]
        except KeyError as exc:
            raise DoscarFormatError(
                f"未知 orbital_scheme={orbital_scheme!r}；可用：auto / {', '.join(overrides)}"
            ) from exc
        if len(labels) != per_spin:
            raise DoscarFormatError(
                f"orbital_scheme={orbital_scheme!r} 有 {len(labels)} 个分量，"
                f"但文件里每自旋有 {per_spin} 列"
            )
        return labels
    if per_spin == 4:
        if lorbit == 11:
            return _LM_SP
        if lorbit == 10:
            return _L_SPDF
        raise DoscarFormatError(
            "每自旋 4 个投影分量有二义性：LORBIT=11 的 s/p 体系是 "
            "s/p_y/p_z/p_x（lm 分解），LORBIT=10 的含 f 体系是 s/p/d/f（l 分解）；"
            "DOSCAR 本身不写 LORBIT，无法从文件区分。请给 lorbit=10/11 或 "
            "orbital_scheme='lm_sp'/'l_spdf'（不要按现有列数猜）"
        )
    try:
        labels = _COMPONENTS[per_spin]
    except KeyError as exc:
        raise DoscarFormatError(
            f"每自旋 {per_spin} 个投影分量无法唯一对应到 LORBIT 布局；"
            "请用 orbital_scheme=lm_sp / lm_spd / lm_spdf / l_spd / l_spdf 显式指定"
        ) from exc
    if lorbit is not None:
        if lorbit == 10 and per_spin not in (1, 3, 4):
            raise DoscarFormatError(
                f"每自旋 {per_spin} 个投影分量与 LORBIT=10（l 分解）不自洽："
                "LORBIT=10 只会写 1（s）、3（s/p/d）、4（s/p/d/f）个分量"
            )
        if lorbit == 11 and per_spin not in (1, 4, 9, 16):
            raise DoscarFormatError(
                f"每自旋 {per_spin} 个投影分量与 LORBIT=11（lm 分解）不自洽："
                "LORBIT=11 只会写 1（s）、4（s/p）、9（s/p/d）、16（s/p/d/f）个分量"
            )
    return labels


def _read_block(
    lines: Sequence[str], cursor: int, nedos: int, what: str
) -> tuple[int, list[list[float]]]:
    """从 ``cursor`` 起读恰好 ``nedos`` 行全浮点数据（块之间允许空行/表头）。"""
    next_cursor, result = _try_read_block(lines, cursor, nedos)
    if result is None:
        raise DoscarFormatError(f"{what}块在读完前结束（期望 {nedos} 行）")
    return next_cursor, result


def _try_read_block(
    lines: Sequence[str],
    cursor: int,
    nedos: int,
    *,
    first_energy: float | None = None,
) -> tuple[int, list[list[float]] | None]:
    """尝试读一个 ``nedos`` 行的全浮点数据块；失败返回 ``(原 cursor, None)``。

    ``first_energy`` 给出时，候选数据行的第一列必须与它一致（用总 DOS 能量网格的
    起点排除"投影块前重复的那行首部"）；不一致就前进一行再试，而不是直接放弃整块。
    """
    while cursor < len(lines):
        candidate = _numeric_row(lines[cursor])
        if candidate is None:
            cursor += 1
            continue
        if first_energy is not None and abs(candidate[0] - first_energy) > 1e-2:
            cursor += 1
            continue
        block_cursor, rows = _scan_block(lines, cursor, nedos, len(candidate))
        if rows is not None:
            return block_cursor, rows
        cursor += 1
    return cursor, None


def _scan_block(
    lines: Sequence[str], cursor: int, nedos: int, n_columns: int
) -> tuple[int, list[list[float]] | None]:
    """从 ``cursor`` 起读恰好 ``nedos`` 行、列数固定为 ``n_columns`` 的数据块。"""
    rows: list[list[float]] = []
    while len(rows) < nedos:
        while cursor < len(lines) and not lines[cursor].strip():
            cursor += 1
        if cursor >= len(lines):
            return cursor, None
        row = _numeric_row(lines[cursor])
        if row is None or len(row) != n_columns:
            return cursor, None
        rows.append(row)
        cursor += 1
    return cursor, rows


def _numeric_row(line: str) -> list[float] | None:
    """整行都是有限浮点数时返回数值列表，否则 ``None``。

    用"整行可解析"当判据，是为了把 ``1``（离子序号）、``CAR``、LOBSTER 的
    ``...; AlN; X 1a1 ...`` 这类分隔/表头行都排除掉——DOSCAR 的块之间没有统一的
    分隔符格式，只能靠数据行的形态识别。
    """
    tokens = line.split()
    if len(tokens) < 2:
        return None
    values: list[float] = []
    for token in tokens:
        try:
            value = float(token.replace("D", "E").replace("d", "e"))
        except ValueError:
            return None
        if not math.isfinite(value):
            return None
        values.append(value)
    return values


def _to_int(token: str, what: str) -> int:
    try:
        return int(float(token))
    except (TypeError, ValueError) as exc:
        raise DoscarFormatError(f"{what} 不是整数：{token!r}") from exc


def _to_float(token: str, what: str) -> float:
    try:
        return float(token.replace("D", "E").replace("d", "e"))
    except (TypeError, ValueError) as exc:
        raise DoscarFormatError(f"{what} 不是浮点数：{token!r}") from exc


def iter_projection_keys(dos: DosData) -> Iterable[str]:
    """遍历可用的 PDOS 键（出图与测试共用）。"""
    return iter(sorted(next(iter(dos.projected.values())) if dos.projected else ()))
