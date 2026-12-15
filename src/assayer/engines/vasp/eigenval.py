"""EIGENVAL 解析器（``eigenval_band``，任务 P3-01）。

输入是 VASP 线模式（``KPOINTS`` 的 ``Line-mode``）或任意 k 点集的 ``EIGENVAL``，
输出 :class:`~assayer.models.electronic.BandStructure`。**这里只做格式解析与
坐标换算，不做带隙/直接性判定**——那是 ``analysis/band.py`` 的职责（同一份数据
要能被"带隙判定"和"出图"两处以不同容差复用，物理判据不该埋在解析器里）。

EIGENVAL 的格式（VASP 5/6，``EIGENVAL`` 页与实跑输出一致）::

    4    4    1    1                  ← NIONS NIONS ISPIN NCDIJ
    0.8789870E+01 ...                 ← 体积/晶格长度/POTIM
    1.000000000000000E-004            ← TEBEG
    CAR
    Ga35B1 0 Supercell                ← SYSTEM
        16    315     12              ← NELECT NKPTS NBANDS
    （空行）
    0.0000000E+00 0.0000000E+00 0.0000000E+00 0.4115226E-02   ← k 点 + 权重
        1     -19.730026    1.000000                          ← ISPIN=1：序号 能量 占据数
        1     -19.730026   -19.700031    1.000000    0.000000  ← ISPIN=2：序号 E↑ E↓ 占据↑ 占据↓
        ...

**ISPIN=2 是 5 列，不是"3 列 + 多一列占据数"**——``E↓`` 插在 ``E↑`` 与两个占据数之间。
按 4 列读会把 ``E↓`` 当成 ``占据↑``、并让两个通道共用同一个能量，而且**不会报错**
（2026-11-22 实测：5 列样本被"成功"解析成 up/down 能量完全相同、占据数等于能量值）。
所以这里按 ISPIN 校验**精确列数**，不符就抛错：半份能带比没有更危险。

两个容易踩的点：

1. **EIGENVAL 不写费米能**。带隙判定要用 VBM/CBM，本身不需要 E-fermi；
   但出图把能量零点放在费米能级更直观，所以允许从 OUTCAR 的
   ``E-fermi :`` 行补进来（:func:`parse_efermi_from_outcar`）。
2. **k 点距离需要晶格**。分数坐标的欧氏距离只在"同一倒格基"下可比；要画成
   1/Å 的路径长度必须乘倒格矢。没有晶格时退化为分数坐标弧长，并在
   ``distance_unit`` 里如实标出，不让读者误以为是 1/Å。
"""

from __future__ import annotations

import gzip
import math
import re
from collections.abc import Iterable, Sequence
from itertools import pairwise
from pathlib import Path

from assayer.models.electronic import BandStructure, DistanceUnit

RE_EFERMI = re.compile(r"E-fermi\s*:\s*(-?\d+\.\d+(?:[EeDd][+-]?\d+)?)")
RE_ICHARG = re.compile(r"ICHARG\s*=\s*(\d+)")


class EigenvalFormatError(ValueError):
    """EIGENVAL 的结构与 VASP 约定不符（宁可报错，也不要得出半个能带）。"""


def read_text_auto(path: str | Path) -> str:
    """读文本文件；``*.gz`` 自动解压（pymatgen 的样本库里 EIGENVAL 常是 .gz）。"""
    target = Path(path)
    if target.suffix.lower() == ".gz":
        with gzip.open(target, "rt", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    return target.read_text(encoding="utf-8", errors="replace")


def parse_efermi_from_outcar(text: str | None) -> float | None:
    """从 OUTCAR 取最后一条 ``E-fermi :``（非自洽/静态计算同样会打印）。"""
    if not text:
        return None
    matches = RE_EFERMI.findall(text)
    if not matches:
        return None
    return float(matches[-1].replace("D", "E").replace("d", "e"))


def parse_icharg_from_outcar(text: str | None) -> int | None:
    """从 OUTCAR 回显的 INCAR 里取 ``ICHARG``（判断是否非自洽）。"""
    if not text:
        return None
    matches = RE_ICHARG.findall(text)
    return int(matches[-1]) if matches else None


def lattice_matrix_from_poscar(text: str | None) -> list[list[float]] | None:
    """从 POSCAR/CONTCAR 文本取晶格矩阵（Å）；失败返回 ``None``。

    几何解析交给 pymatgen（与 ``engines/vasp/poscar.py`` 写文件时的约定同源），
    这里只负责"取 3×3 矩阵"。读不出结构不是致命错误：没有晶格就用分数坐标
    路径长度出图，带隙判定本身不依赖它。
    """
    if not text or not text.strip():
        return None
    try:
        from pymatgen.io.vasp import Poscar

        structure = Poscar.from_str(text).structure
    except Exception:  # pragma: no cover - 损坏的 CONTCAR 不值得让整份结果失败
        return None
    return [[float(value) for value in row] for row in structure.lattice.matrix]


def path_distances(
    kpoints: Sequence[Sequence[float]],
    lattice: Sequence[Sequence[float]] | None = None,
) -> tuple[list[float], DistanceUnit]:
    """沿 k 路径的累计距离。

    有晶格时按倒格矢换算成 1/Å（``b_i = 2π (A^{-1})^T``）；没有晶格时用分数
    坐标的欧氏弧长，单位标注为 ``fractional``。返回 ``(距离, 单位标签)``。
    """
    if not kpoints:
        return [], "fractional"
    basis = _reciprocal_matrix(lattice) if lattice is not None else None
    distances = [0.0]
    for previous, current in pairwise(kpoints):
        delta = [float(current[i]) - float(previous[i]) for i in range(3)]
        if basis is not None:
            cartesian = [sum(delta[i] * basis[i][j] for i in range(3)) for j in range(3)]
            step = math.sqrt(sum(value * value for value in cartesian))
        else:
            step = math.sqrt(sum(value * value for value in delta))
        distances.append(distances[-1] + step)
    return distances, ("1/angstrom" if basis is not None else "fractional")


def _reciprocal_matrix(lattice: Sequence[Sequence[float]]) -> list[list[float]] | None:
    """``b_i = 2π (A^{-1})^T``；矩阵退化（体积为 0）时返回 ``None``。"""
    if len(lattice) != 3 or any(len(row) != 3 for row in lattice):
        return None
    matrix = [[float(value) for value in row] for row in lattice]
    determinant = (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )
    if abs(determinant) < 1e-12:
        return None
    inverse = _inverse(matrix, determinant)
    # (A^{-1})^T
    return [[2.0 * math.pi * inverse[j][i] for j in range(3)] for i in range(3)]


def _inverse(matrix: Sequence[Sequence[float]], determinant: float) -> list[list[float]]:
    cofactor = [
        [
            matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1],
            matrix[0][2] * matrix[2][1] - matrix[0][1] * matrix[2][2],
            matrix[0][1] * matrix[1][2] - matrix[0][2] * matrix[1][1],
        ],
        [
            matrix[1][2] * matrix[2][0] - matrix[1][0] * matrix[2][2],
            matrix[0][0] * matrix[2][2] - matrix[0][2] * matrix[2][0],
            matrix[0][2] * matrix[1][0] - matrix[0][0] * matrix[1][2],
        ],
        [
            matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0],
            matrix[0][1] * matrix[2][0] - matrix[0][0] * matrix[2][1],
            matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0],
        ],
    ]
    return [[value / determinant for value in row] for row in cofactor]


def parse_eigenval(
    text: str | bytes,
    *,
    efermi: float | None = None,
    lattice: Sequence[Sequence[float]] | None = None,
) -> BandStructure:
    """解析 EIGENVAL 文本，返回 :class:`BandStructure`。

    结构不符时抛 :class:`EigenvalFormatError` 并指出行号——半份能带比没有更危险
    （会得出一个"看起来合理"的带隙）。
    """
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if not text or not text.strip():
        raise EigenvalFormatError("EIGENVAL 是空的")

    lines = text.replace("\ufeff", "").splitlines()
    header = _split(lines[0]) if lines else []
    if len(header) < 3:
        raise EigenvalFormatError(f"EIGENVAL 首行不足 3 个字段：{lines[0]!r}")
    ispin_hint = _ispin_hint(header)

    system = lines[4].strip() if len(lines) > 4 else ""
    counts_index = _find_counts_line(lines)
    counts = _split(lines[counts_index])
    n_electrons = _to_int(counts[0], "NELECT")
    n_kpoints = _to_int(counts[1], "NKPTS")
    n_bands = _to_int(counts[2], "NBANDS")
    if n_kpoints < 1 or n_bands < 1:
        raise EigenvalFormatError(f"NKPTS/NBANDS 非正：{n_kpoints}/{n_bands}")

    kpoints: list[list[float]] = []
    weights: list[float] = []
    up: list[list[float]] = []
    down: list[list[float]] = []
    occ_up: list[list[float]] = []
    occ_down: list[list[float]] = []

    cursor = counts_index + 1
    # 列数**由数据本身决定**（ISPIN=1 → 3 列；ISPIN=2 → 5 列），首行的 ISPIN 只作提示：
    # VASP 6.5 实跑（Fe，ISPIN=2）打印的首行是 ``1 1 1 2``——第 4 字段才是 ISPIN，
    # 第 3 字段是 NCDIJ（仍然等于 1）。按第 3 字段读会把每一条真实的 ISPIN=2 文件
    # 判成"3 列"然后整份拒绝（2026-11-22 用真实 Fe 输出撞出来的）。
    #
    # 反过来，5 列数据本身就是"两个自旋通道"的铁证：即便旧版本首行写着 ISPIN=1，
    # 也按 2 个通道解析（首行字段不可信，列数可信）。
    ispin = 1
    expected_fields: int | None = None
    for ik in range(n_kpoints):
        cursor, kline = _next_data_line(lines, cursor)
        tokens = _split(kline)
        if len(tokens) < 4:
            raise EigenvalFormatError(f"第 {ik + 1} 个 k 点行字段不足 4 个：{kline!r}")
        kpoints.append(
            [_to_float(tokens[0], "kx"), _to_float(tokens[1], "ky"), _to_float(tokens[2], "kz")]
        )
        weights.append(_to_float(tokens[3], "k 权重"))
        band_up: list[float] = []
        band_down: list[float] = []
        band_occ_up: list[float] = []
        band_occ_down: list[float] = []
        for ib in range(n_bands):
            cursor, line = _next_data_line(lines, cursor)
            fields = _split(line)
            if expected_fields is None:
                ispin, expected_fields = _band_layout(
                    fields, hint=ispin_hint, where=f"第 {ik + 1} 个 k 点第 {ib + 1} 条带"
                )
            if len(fields) != expected_fields:
                raise EigenvalFormatError(
                    f"第 {ik + 1} 个 k 点、第 {ib + 1} 条带有 {len(fields)} 列，"
                    f"ISPIN={ispin} 的 EIGENVAL 应为 {expected_fields} 列"
                    f"（ISPIN=2 的列序是 '序号 E↑ E↓ 占据↑ 占据↓'）：{line!r}"
                )
            index = _to_int(fields[0], "带序号")
            if index != ib + 1:
                raise EigenvalFormatError(
                    f"第 {ik + 1} 个 k 点期望带序号 {ib + 1}，实际读到 {index}（文件可能被截断）"
                )
            band_up.append(_to_float(fields[1], "本征值（↑）"))
            if ispin == 2:
                band_down.append(_to_float(fields[2], "本征值（↓）"))
                band_occ_up.append(_to_float(fields[3], "占据数（↑）"))
                band_occ_down.append(_to_float(fields[4], "占据数（↓）"))
            else:
                band_occ_up.append(_to_float(fields[2], "占据数"))
        up.append(band_up)
        occ_up.append(band_occ_up)
        if ispin == 2:
            down.append(band_down)
            occ_down.append(band_occ_down)

    distances, unit = path_distances(kpoints, lattice)
    eigenvalues: dict[str, list[list[float]]] = {"up": up}
    occupancies: dict[str, list[list[float]]] = {"up": occ_up}
    if ispin == 2:
        eigenvalues["down"] = down
        occupancies["down"] = occ_down

    return BandStructure(
        n_kpoints=n_kpoints,
        n_bands=n_bands,
        n_electrons=n_electrons,
        system=system,
        kpoints=kpoints,
        kpoint_weights=weights,
        kpoint_distances=distances,
        distance_unit=unit,
        eigenvalues=eigenvalues,
        occupancies=occupancies,
        efermi=efermi,
    )


def _ispin_hint(header: Sequence[str]) -> int:
    """首行里的 ISPIN 提示值。

    VASP 6.5 的实跑输出（bcc Fe，``ISPIN=2``）首行是 ``1 1 1 2``：**第 4 个字段是
    ISPIN，第 3 个是 NCDIJ**（自旋极化时仍为 1）。pymatgen 直接取最后一个字段，正是
    为了绕开这个位置歧义。老样本（ISPIN=1）两个字段都是 1，所以按第 3 字段读也看不出
    错——这也是这个缺陷长期没被发现的原因。

    这里只把首行当**提示**（用来拒绝非共线/自旋轨道与明显矛盾的输入），真正的判据是
    每条带的列数（见 :func:`_band_layout`）。
    """
    index = 3 if len(header) >= 4 else len(header) - 1
    value = _to_int(header[index], "ISPIN")
    if value not in (1, 2, 4):
        raise EigenvalFormatError(f"首行第 4 个字段不是可识别的 ISPIN（读到 {value}）：{header}")
    return value


def _band_layout(fields: Sequence[str], *, hint: int, where: str) -> tuple[int, int]:
    """由**第一条带**的列数定 ISPIN 与期望列数；返回 ``(ispin, 期望列数)``。

    3 列 = 单通道（序号 能量 占据数），5 列 = 双通道（序号 E↑ E↓ 占据↑ 占据↓）。
    别的列数一律报错：4 列正是 2026-11-22 那个"把 E↓ 当占据↑"的错误契约。
    """
    columns = len(fields)
    if hint == 4:
        raise EigenvalFormatError(
            f"{where}的首行 ISPIN=4（非共线/自旋轨道）："
            "本解析器只解释标量自旋通道，不能拿这份数据算带隙"
        )
    if columns == 3:
        if hint == 2:
            raise EigenvalFormatError(
                f"{where}只有 3 列，但首行标着 ISPIN=2：缺了自旋向下通道"
                f"（文件被截断，或根本不是自旋极化输出）"
            )
        return 1, 3
    if columns == 5:
        # 首行提示 ISPIN=1 而数据是 5 列：以数据为准（见 _ispin_hint 的说明）
        return 2, 5
    raise EigenvalFormatError(
        f"{where}有 {columns} 列，不是 VASP 的 EIGENVAL 带行（应为 3 列：序号 能量 占据数；"
        f"或 5 列：序号 E↑ E↓ 占据↑ 占据↓）：{fields}"
    )


def parse_eigenval_file(
    path: str | Path,
    *,
    efermi: float | None = None,
    lattice: Sequence[Sequence[float]] | None = None,
    outcar_text: str | None = None,
    poscar_text: str | None = None,
) -> BandStructure:
    """从文件解析；``outcar_text``/``poscar_text`` 可选，用于补费米能与晶格。"""
    if efermi is None and outcar_text is not None:
        efermi = parse_efermi_from_outcar(outcar_text)
    if lattice is None and poscar_text is not None:
        lattice = lattice_matrix_from_poscar(poscar_text)
    return parse_eigenval(read_text_auto(path), efermi=efermi, lattice=lattice)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _split(line: str) -> list[str]:
    return line.split()


def _next_data_line(lines: Sequence[str], cursor: int) -> tuple[int, str]:
    """跳到下一条非空行；返回 ``(该行索引 + 1, 行内容)``。"""
    while cursor < len(lines) and not lines[cursor].strip():
        cursor += 1
    if cursor >= len(lines):
        raise EigenvalFormatError("EIGENVAL 在读完之前就结束了（文件被截断？）")
    return cursor + 1, lines[cursor]


def _find_counts_line(lines: Sequence[str]) -> int:
    """找 ``NELECT NKPTS NBANDS`` 行：从第 5 行起第一条"三个整数"的行。

    不能写死行号——不同 VASP 版本的首部行数会差一行（例如带 spin 或
    "separate spins" 输出）；用"三个整数且无小数点"的结构特征更稳。
    """
    for index in range(4, min(len(lines), 40)):
        tokens = lines[index].split()
        if len(tokens) == 3 and all(_looks_int(token) for token in tokens):
            return index
    raise EigenvalFormatError("找不到 'NELECT NKPTS NBANDS' 行（EIGENVAL 结构不符）")


def _looks_int(token: str) -> bool:
    text = token.strip()
    if not text:
        return False
    if text.startswith(("+", "-")):
        text = text[1:]
    return text.isdigit()


def _to_int(token: str, what: str) -> int:
    try:
        return int(float(token))
    except (TypeError, ValueError) as exc:
        raise EigenvalFormatError(f"{what} 不是整数：{token!r}") from exc


def _to_float(token: str, what: str) -> float:
    try:
        value = float(token.replace("D", "E").replace("d", "e"))
    except (TypeError, ValueError) as exc:
        raise EigenvalFormatError(f"{what} 不是浮点数：{token!r}") from exc
    if not math.isfinite(value):
        raise EigenvalFormatError(f"{what} 不是有限数：{token!r}")
    return value


def iter_bands(bands: BandStructure, spin: str) -> Iterable[Sequence[float]]:
    """按带遍历某自旋通道（``analysis/`` 与出图共用的小工具）。"""
    return zip(*bands.eigenvalues[spin], strict=True)
