"""VASP 原生 NEB（``chain.F``）的输入渲染与输出解析（P3-08）。

## 这份二进制里的 NEB 是什么（实测，不是抄文档）

``/opt/vasp/6.5.0`` 的源码里就有 ``chain.F``：**NEB 是 VASP 原生的**，不需要
VTST 补丁。实测（vasp 6.5.0，32 核）确认了五件事：

1. ``IMAGES = N`` 打开 NEB，镜像目录是 ``00``、``01``、…、``0(N+1)``（两位数字，
   来自 ``MAKE_DIR_APP`` 的 ``(I1,I1,'/')`` 格式）——**``00`` 与 ``0(N+1)`` 是固定的端点，
   VASP 只读它们的 POSCAR，不算它们**（目录里永远只有 POSCAR）。
2. **MPI 秩数必须 ≥ 镜像数**：每个镜像跑在一个独立的 rank 组里。``IMAGES=2`` 配
   ``mpirun -np 1`` 时，实测**只有 01 被算**，02 的 POSCAR 连读都没读
   （``left and right image 0.120000 11.922231`` 里的 11.92 Å 就是这个 bug 的指纹）。
3. 每个镜像把 **OUTCAR/OSZICAR/CONTCAR/EIGENVAL 写在它自己的目录里**，
   **顶层没有 OUTCAR**。所以解析器必须逐目录读，不能只读顶层。
4. 能量块 ``energy of chain is (eV) … for this image …`` 在 ``SPRING≤0``（经典 NEB）时
   **恒为 0**——``chain_force`` 里 ``e_image=0; e_chain=0`` 是显式重置的（弹簧能量只对
   纯弹性带有意义）。所以镜像能量必须取该镜像 OUTCAR 里的 ``free  energy   TOTEN``。
5. ``IBRION=3``（阻尼动力学）+ ``POTIM`` 是原生 NEB 的标准组合；这条路**不印**
   ``reached required accuracy``，**没有**力判据、不会自己停（``NSW`` 是唯一上限）。
   判收敛只能事后看力（见 :data:`assayer.models.catalysis.NEB_FORCE_LIMIT`）。

**没有爬坡像（climbing image）**：``LCLIMB`` 是 VTST 的标签，这份二进制里没有它的任何
字符串；写进 INCAR 会被静默忽略（OUTCAR 头部只是把 INCAR 原文抄了一遍，别把那里的
``LCLIMB = .TRUE.`` 当成"支持"）。所以鞍点位置只能靠加密镜像数来逼近。

## 为什么输入渲染也在这里

NEB 的目录结构（顶层 INCAR/KPOINTS/POTCAR + 各镜像的 POSCAR）与普通作业不同，而
``planner`` 的一次渲染只产出一个 POSCAR。这个结构性差异由引擎自己承担：几何（IDPP 插值）
在 ``analysis/`` 算好，形状由本模块落盘。
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np

from assayer.engines.vasp.incar import INCAR_ORDER, format_value, tag_spec

#: 镜像目录名（两位数字，VASP ``MAKE_DIR_APP`` 的格式）
IMAGE_PATTERN = re.compile(r"^\d{2}$")

#: 顶层 INCAR 里会被读出来做"这套设置到底跑的是什么"报告的标签
NEB_INCAR_KEYS = ("IMAGES", "SPRING", "IBRION", "POTIM", "NSW", "EDIFF", "EDIFFG", "ISYM")

_ENERGY = re.compile(r"free\s+energy\s+TOTEN\s*=\s*(?P<value>-?\d+\.\d+)")
_MAX_FORCE = re.compile(r"FORCES:\s*max atom\s*\S+\s*(?P<value>-?\d+\.\d+)")
_TANGENT = re.compile(r"tangential force \(eV/A\)\s*(?P<value>-?\d+\.\d+)")
_NEIGHBOURS = re.compile(r"left and right image\s*(?P<left>-?\d+\.\d+)\s*(?P<right>-?\d+\.\d+)\s*A")
_TAG = re.compile(r"^\s*(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<value>[^!#]+)")

#: ``POSITION  TOTAL-FORCE (eV/Angst)`` 块的表头。**NEB 镜像必须靠这个块判收敛**：
#: ``IBRION=3``（阻尼动力学）既不印 ``FORCES: max atom``（那是 IBRION=1/2 的），
#: 也没有 ``reached required accuracy``——实测探针里两者都没有。
_TOTAL_FORCE = "TOTAL-FORCE (eV/Angst)"


class NebFormatError(ValueError):
    """NEB 目录/文件不合规（镜像缺失、OUTCAR 未收尾、原子数不一致）。"""


@dataclass(frozen=True)
class ImageOutput:
    """一个镜像目录解析出来的东西。"""

    index: int
    directory: str
    energy: float
    max_force: float | None = None
    tangent_force: float | None = None
    left_distance: float | None = None
    right_distance: float | None = None
    #: 该目录里有没有 VASP 的收敛标记（端点弛豫会有，NEB 镜像不会有）
    converged: bool | None = None

    @property
    def is_endpoint(self) -> bool:
        return self.index == 0 or self.left_distance is None


# --------------------------------------------------------------------------- 渲染


def image_directory_name(index: int) -> str:
    """镜像序号 → 目录名（``0`` → ``00``）。"""
    if not 0 <= index <= 99:
        raise NebFormatError(f"镜像序号必须在 0–99 之间（VASP 的目录名是两位数字），得到 {index}")
    return f"{index:02d}"


def incar_text(tags: dict[str, object]) -> str:
    """按标签表渲染 INCAR 正文（键名与取值都过白名单校验）。

    顺序取 :data:`assayer.engines.vasp.incar.INCAR_ORDER`，未登记的键排在后面——
    固定顺序是为了让两次渲染的结果能直接 diff。
    """
    known = {key.upper(): value for key, value in tags.items()}
    lines = ["# assayer: NEB（VASP 原生 chain.F）"]
    for name in INCAR_ORDER:
        if name in known:
            lines.append(f" {name} = {format_value(tag_spec(name), known.pop(name))}")
    for name in known:  # pragma: no cover - 未登记标签由 tag_spec 抛错
        lines.append(f" {name} = {format_value(tag_spec(name), known[name])}")
    return "\n".join(lines) + "\n"


def poscar_text(
    *,
    title: str,
    lattice: np.ndarray,
    symbols: list[str],
    fractional: np.ndarray,
    selective: list[list[bool]] | None = None,
) -> str:
    """写 POSCAR（Direct 坐标）。

    物种**必须按元素分组**（VASP 的 POSCAR 格式就是这样），所以这里按"首次出现顺序"
    重排坐标与选择性标记；重排是稳定排序，同元素内部的原子顺序不变（NEB 要按原子
    对应关系插值，顺序一乱整条路径就废了）。
    """
    lattice = np.asarray(lattice, dtype=float)
    fractional = np.asarray(fractional, dtype=float)
    if fractional.shape != (len(symbols), 3):
        raise NebFormatError(f"坐标形状 {fractional.shape} 与原子数 {len(symbols)} 不符")
    if selective is not None and len(selective) != len(symbols):
        raise NebFormatError(f"选择性标记 {len(selective)} 条与原子数 {len(symbols)} 不符")

    order: list[str] = []
    for symbol in symbols:
        if symbol not in order:
            order.append(symbol)
    indices: list[int] = []
    for element in order:
        indices.extend(index for index, symbol in enumerate(symbols) if symbol == element)

    counts = [symbols.count(element) for element in order]
    lines = [title.strip() or "assayer NEB image", "1.0"]
    lines.extend(f"  {row[0]:.16f}  {row[1]:.16f}  {row[2]:.16f}" for row in lattice)
    lines.append("  ".join(order))
    lines.append("  ".join(str(count) for count in counts))
    if selective is not None:
        lines.append("Selective dynamics")
    lines.append("Direct")
    for index in indices:
        position = fractional[index]
        coordinate = f"  {position[0]:.16f}  {position[1]:.16f}  {position[2]:.16f}"
        if selective is not None:
            flags = "  ".join("T" if flag else "F" for flag in selective[index])
            coordinate = f"{coordinate}  {flags}"
        lines.append(f"{coordinate}  {symbols[index]}")
    return "\n".join(lines) + "\n"


def write_neb_inputs(
    root: Path,
    *,
    tags: dict[str, object],
    kpoints: str,
    images: list[dict[str, object]],
    potcar: str | None = None,
) -> list[Path]:
    """写一个可提交的 NEB 目录：顶层三件套 + ``00``…``0(N+1)`` 的 POSCAR。

    ``images`` 的每一项是 ``{title, lattice, symbols, fractional, selective}``，
    **长度必须是 ``IMAGES + 2``**（两个端点 + ``IMAGES`` 个可动镜像）——对不上就报错，
    因为 VASP 会静默地少读一个镜像（见模块文档第 2 条）。
    """
    root = Path(root)
    declared = tags.get("IMAGES")
    if declared is None:
        raise NebFormatError("tags 里必须有 IMAGES（镜像数）")
    expected = int(str(declared)) + 2
    if len(images) != expected:
        raise NebFormatError(
            f"IMAGES={declared} 要求 {expected} 个镜像目录（两个端点 + {declared} 个可动镜像），"
            f"得到 {len(images)} 个几何"
        )
    written: list[Path] = []
    root.mkdir(parents=True, exist_ok=True)
    (root / "INCAR").write_text(incar_text(tags), encoding="utf-8", newline="\n")
    written.append(root / "INCAR")
    (root / "KPOINTS").write_text(kpoints, encoding="utf-8", newline="\n")
    written.append(root / "KPOINTS")
    if potcar is not None:
        (root / "POTCAR").write_text(potcar, encoding="utf-8", newline="\n")
        written.append(root / "POTCAR")
    for index, geometry in enumerate(images):
        directory = root / image_directory_name(index)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "POSCAR"
        symbols = geometry.get("symbols")
        if not isinstance(symbols, list):
            raise NebFormatError(f"第 {index} 个镜像的 symbols 必须是元素符号列表")
        selective = geometry.get("selective")
        path.write_text(
            poscar_text(
                title=str(geometry.get("title") or f"image {index:02d}"),
                lattice=np.asarray(geometry["lattice"], dtype=float),
                symbols=[str(symbol) for symbol in symbols],
                fractional=np.asarray(geometry["fractional"], dtype=float),
                selective=selective if isinstance(selective, list) else None,
            ),
            encoding="utf-8",
            newline="\n",
        )
        written.append(path)
    return written


# --------------------------------------------------------------------------- 解析


def parse_incar_tags(text: str) -> dict[str, str]:
    """把 INCAR 的 ``KEY = VALUE`` 抠出来（只取值原文，不做类型转换）。"""
    tags: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "!")):
            continue
        match = _TAG.match(stripped)
        if match:
            tags[match.group("key").upper()] = match.group("value").strip()
    return tags


def read_neb_incar(root: Path) -> dict[str, str]:
    """读顶层 INCAR 的关键标签（缺文件时返回空字典）。"""
    path = Path(root) / "INCAR"
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    tags = parse_incar_tags(text)
    return {key: tags[key] for key in NEB_INCAR_KEYS if key in tags}


def max_force_from_block(text: str) -> float | None:
    """从**最后一块** ``TOTAL-FORCE (eV/Angst)`` 里取最大原子力（eV/Å）。

    块的样子（VASP 每个离子步印一次，力是逐原子的三个笛卡尔分量）::

         POSITION                                       TOTAL-FORCE (eV/Angst)
         -------------------------------------------------------------------
             0.00000    0.00000    5.00000      -0.004210   -0.004210   -0.097508
         -------------------------------------------------------------------

    取最后一块 = 最后一次离子步后的力（NEB 的收敛判据就是它）。
    """
    lines = text.splitlines()
    starts = [index for index, line in enumerate(lines) if _TOTAL_FORCE in line]
    if not starts:
        return None
    strongest = 0.0
    seen = False
    for line in lines[starts[-1] + 1 :]:
        tokens = line.split()
        if len(tokens) != 6:
            if seen:
                break
            continue
        try:
            forces = [float(value) for value in tokens[3:]]
        except ValueError:
            if seen:
                break
            continue
        seen = True
        strongest = max(strongest, float(np.linalg.norm(forces)))
    return strongest if seen else None


class _ImageOutcarRequired(TypedDict):
    """``parse_image_outcar`` 一定会给出的键。"""

    energy: float
    max_force: float | None
    tangent_force: float | None
    converged: bool


class _ImageOutcarData(_ImageOutcarRequired, total=False):
    """``parse_image_outcar`` 的返回结构（邻居距离只在文件里印了邻居行时出现）。"""

    left_distance: float
    right_distance: float


def parse_image_outcar(text: str, *, require_complete: bool = True) -> _ImageOutcarData:
    """从一个镜像的 OUTCAR 里抠出能量/力/切向力/邻居距离。

    ``require_complete`` 时要求有 ``General timing and accounting``（VASP 正常收尾的
    标记）——半成品 OUTCAR 的最后一个能量值是"跑到一半"的值，拿它算活化能是错的。
    """
    if require_complete and "General timing and accounting" not in text:
        raise NebFormatError(
            "OUTCAR 没有正常收尾（缺 'General timing and accounting'）："
            "这个镜像可能是被杀掉/还没算完的作业"
        )
    energies = _ENERGY.findall(text)
    if not energies:
        raise NebFormatError(
            "OUTCAR 里没有 'free  energy   TOTEN'：这个目录不是 VASP 作业，或没跑到 SCF"
        )
    forces = _MAX_FORCE.findall(text)
    tangents = _TANGENT.findall(text)
    neighbours = _NEIGHBOURS.findall(text)
    max_force = float(forces[-1]) if forces else max_force_from_block(text)
    data: _ImageOutcarData = {
        "energy": float(energies[-1]),
        "max_force": max_force,
        "tangent_force": float(tangents[-1]) if tangents else None,
        "converged": "reached required accuracy" in text,
    }
    if neighbours:
        left, right = neighbours[-1]
        data["left_distance"] = float(left)
        data["right_distance"] = float(right)
    return data


def image_directories(root: Path) -> list[tuple[int, Path]]:
    """列出镜像目录（按序号）。只认两位数字目录名。"""
    root = Path(root)
    found: list[tuple[int, Path]] = []
    for child in root.iterdir():
        if child.is_dir() and IMAGE_PATTERN.match(child.name):
            found.append((int(child.name), child))
    return sorted(found)


def read_neb_directory(root: Path) -> tuple[list[ImageOutput], list[str]]:
    """读一个 NEB 目录，返回 ``(镜像输出, 问题清单)``。

    问题清单非空就**不该**拿这些能量去算活化能：镜像缺号、目录里没 OUTCAR、
    OUTCAR 没正常收尾，都会变成"路径上少一段"或"用半成品的能量"。
    """
    root = Path(root)
    if not root.is_dir():
        raise NebFormatError(f"{root} 不是目录")
    directories = image_directories(root)
    problems: list[str] = []
    if len(directories) < 3:
        raise NebFormatError(
            f"{root} 下只有 {len(directories)} 个镜像目录（两位数字名），至少要有 00/01/02"
        )
    indices = [index for index, _ in directories]
    if indices != list(range(len(indices))):
        problems.append(f"镜像目录序号不连续：{indices}")
    last = indices[-1]
    outputs: list[ImageOutput] = []
    for index, directory in directories:
        path = directory / "OUTCAR"
        if not path.is_file():
            # 端点只有输入 POSCAR（VASP 不计算固定端点），没有 OUTCAR 是正常的；
            # 中间镜像没有 OUTCAR 才是"那个镜像没跑"。
            if index not in {0, last}:
                problems.append(f"{directory.name}：没有 OUTCAR（这个镜像没有被计算）")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            data = parse_image_outcar(text)
        except NebFormatError as exc:
            problems.append(f"{directory.name}：{exc}")
            continue
        outputs.append(
            ImageOutput(
                index=index,
                directory=directory.name,
                energy=float(data["energy"]),
                max_force=data["max_force"],
                tangent_force=data["tangent_force"],
                left_distance=data.get("left_distance"),
                right_distance=data.get("right_distance"),
                converged=bool(data["converged"]),
            )
        )
    return outputs, problems


def read_geometry(path: Path) -> tuple[np.ndarray, list[str], np.ndarray]:
    """读 POSCAR/CONTCAR → ``(晶格, 元素, 分数坐标)``。

    用 pymatgen 解析：它已经处理了 Direct/Cartesian、Selective dynamics 与元素行，
    自己再写一遍只会引入"哪个坑没填"的风险。
    """
    from pymatgen.io.vasp import Poscar
    from pymatgen.io.vasp.inputs import BadPoscarWarning

    text = Path(path).read_text(encoding="utf-8", errors="replace")
    # 全自由的构型也会带 "Selective dynamics" 行（我们的渲染总是写它），
    # pymatgen 会对"没有原子被固定"发一条 BadPoscarWarning——那不是问题，压掉。
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BadPoscarWarning)
        poscar = Poscar.from_str(text)
    structure = poscar.structure
    lattice = np.asarray(structure.lattice.matrix, dtype=float)
    symbols = [str(site.specie.symbol) for site in structure]
    fractional = np.asarray([site.frac_coords for site in structure], dtype=float)
    return lattice, symbols, fractional


def image_geometry_from_poscar(
    path: Path,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """单个 POSCAR/CONTCAR → ``(晶格, 元素, 分数坐标)``（:func:`read_geometry` 的别名）。"""
    return read_geometry(path)


def image_geometries(root: Path) -> tuple[list[np.ndarray], list[str], np.ndarray, list[int]]:
    """读所有镜像的几何（优先 CONTCAR：那就是 NEB 走完后的位置）。

    返回 ``(分数坐标列表, 元素, 晶格, 序号列表)``。原子数/元素顺序不一致时抛错——
    那意味着镜像目录被换过，插值出来的路径没有意义。
    """
    root = Path(root)
    lattice: np.ndarray | None = None
    symbols: list[str] | None = None
    positions: list[np.ndarray] = []
    indices: list[int] = []
    for index, directory in image_directories(root):
        path = directory / "CONTCAR"
        if not path.is_file() or path.stat().st_size < 8:
            path = directory / "POSCAR"
        if not path.is_file():
            raise NebFormatError(f"{directory}：既没有 CONTCAR 也没有 POSCAR")
        current_lattice, current_symbols, fractional = read_geometry(path)
        if lattice is None:
            lattice, symbols = current_lattice, current_symbols
        else:
            if current_symbols != symbols:
                raise NebFormatError(
                    f"{directory.name}：元素顺序与第一个镜像不同（{current_symbols} vs {symbols}）"
                )
            if fractional.shape != positions[0].shape:
                raise NebFormatError(f"{directory.name}：原子数与其他镜像不同")
        positions.append(fractional)
        indices.append(index)
    if lattice is None or symbols is None:
        raise NebFormatError(f"{root} 下没有可读的镜像几何")
    return positions, symbols, lattice, indices
