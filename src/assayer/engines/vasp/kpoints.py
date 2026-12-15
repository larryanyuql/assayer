"""VASP KPOINTS 渲染（设计文档 §3.3.2「KPOINTS」行）。

支持四种方案（配方里写 ``kpoints: {scheme: ...}``）：

* ``gamma``：Γ-only（分子/大超胞）；
* ``auto_density``：按倒格矢长度反推网格，密度单位 **Å⁻¹**（与
  ``kpoint_density`` 校验器同一口径，见设计文档 §3.4）；
* ``line``：高对称路径（``path: auto_high_symmetry`` 时用 pymatgen 的
  ``HighSymmKpath``；也接受显式路径字符串）；
* ``explicit``：直接给出网格。

**自动密度公式**（必须写清楚，否则校验器与渲染器会各说各话）::

    N_i = max(1, ceil(density × |a_i*|))          # a_i* 为倒格矢（Å⁻¹）

其中 ``|a_i*|`` 由实空间晶格求逆得到（不含 2π，VASP 的 KPOINTS 长度即如此理解）。
``density`` 的典型值：40（体相）/60（表面、线模式）。
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field

#: 网格公式与判据住在 ``engines/kpoints.py``（P5-01 起两个引擎共用一份：
#: "k 点密度"是全系统的定义，不是某个引擎的实现细节）。这里只做 re-export，
#: 既有 ``from assayer.engines.vasp.kpoints import densify_grid`` 照旧可用。
from assayer.engines.kpoints import (
    MAX_GRID,
    KpointGrid,
    KpointsValidationError,
    densify_grid,
    reciprocal_lengths,
)
from assayer.models.material import MaterialSpec
from assayer.models.plan import Diagnostic, Severity

__all__ = [
    "MAX_GRID",
    "KpointGrid",
    "KpointsRenderResult",
    "KpointsValidationError",
    "densify_grid",
    "parse_grid_from_text",
    "parse_line_mode_vertices",
    "reciprocal_lengths",
    "render_kpoints",
]


class KpointsRenderResult(BaseModel):
    """KPOINTS 渲染结果。"""

    model_config = ConfigDict(extra="forbid")

    text: str
    scheme: str
    grid: tuple[int, int, int] | None = None
    density: float | None = None
    effective_density: float | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)


def render_kpoints(
    context: dict[str, Any],
    material: MaterialSpec,
    *,
    title: str | None = None,
) -> KpointsRenderResult:
    """按配方声明的方案渲染 KPOINTS。

    ``context`` 就是 planner 放进 render_doc 的 KPOINTS 截面 payload。
    """
    scheme = str(context.get("scheme") or "auto_density")
    grid_payload = context.get("grid")
    shift = tuple(float(v) for v in (context.get("shift") or (0, 0, 0)))
    if len(shift) != 3:
        raise KpointsValidationError(f"shift 必须是三个数，得到 {shift!r}")

    header = title or f"{material.reduced_formula} k-points (scheme={scheme})"

    if scheme == "gamma":
        return KpointsRenderResult(
            text=_compose_generated(header, ["0", "Gamma", "1 1 1", "0 0 0"]),
            scheme=scheme,
            grid=(1, 1, 1),
            density=None,
        )

    if scheme == "explicit":
        if not grid_payload:
            raise KpointsValidationError("scheme=explicit 需要给出 grid，例如 [8, 8, 6]")
        values = [int(v) for v in grid_payload]
        if len(values) != 3:
            raise KpointsValidationError(f"grid 必须是三个整数，得到 {values!r}")
        return KpointsRenderResult(
            text=_compose_generated(
                header, ["0", "Gamma", " ".join(str(v) for v in values), "0 0 0"]
            ),
            scheme=scheme,
            grid=(values[0], values[1], values[2]),
            density=None,
        )

    if scheme == "line":
        return _render_line(context, material, header=header)

    if scheme == "patch":
        return _render_patch(context, material, header=header)

    if scheme == "mps":
        # 由 pymatgen 生成 MP 网格（与本文件的密度公式互为对照，用于交叉检查）
        from pymatgen.io.vasp.inputs import Kpoints

        density = context.get("density") or context.get("line_density")
        if not density:
            raise KpointsValidationError("scheme=mps 需要给出 density")
        kpoints = Kpoints.automatic_density(material.structure, int(float(density)))
        grid = (
            cast(tuple[int, int, int], tuple(int(v) for v in kpoints.kpts[0]))
            if kpoints.kpts
            else None
        )
        return KpointsRenderResult(
            text=str(kpoints),
            scheme=scheme,
            grid=grid,
            density=float(density),
            diagnostics=[
                Diagnostic(
                    code="kpoints_mps",
                    severity=Severity.INFO,
                    message=(
                        "scheme=mps 由 pymatgen 的 automatic_density 生成（其加密系数与"
                        " assayer 的 N_i=ceil(density×|a_i*|) 公式不同）；需要逐位复现请用 auto_density"
                    ),
                    context={"pymatgen_grid": grid},
                )
            ],
        )

    if scheme != "auto_density":
        raise KpointsValidationError(f"未知 kpoints scheme：{scheme!r}")

    density = context.get("density")
    if density is None:
        raise KpointsValidationError("scheme=auto_density 需要给出 density（Å⁻¹）")
    computed = densify_grid(
        material.structure,
        float(density),
        scheme=scheme,
        shift=shift,
        gamma_centered=bool(context.get("gamma_centered", True)),
        grid_override=(
            cast(tuple[int, int, int], tuple(int(v) for v in grid_payload))
            if grid_payload
            else None
        ),
    )
    shift_line = " ".join(_format_shift(v) for v in computed.shift)
    # ⚠️ 生成式 KPOINTS 是**四行**，第一行不但是注释、而且必须非空：
    #     第 1 行 注释；第 2 行 Rk=0；第 3 行 Gamma；第 4 行 网格；第 5 行 位移
    # 2026-10-01 在测试机上实测：本函数原先把 `Gamma` 与位移写成了两行额外的体
    # （于是第 4 行变成 `0`），vasp_std 直接拒绝并报
    # `Error reading KPOINTS file. The error occurred at line: 4.`。
    # 对照实验：同一台机器上被 VASP 接受过的文件就是这四行结构。
    return KpointsRenderResult(
        text=_compose_generated(
            header,
            ["0", "Gamma", " ".join(str(v) for v in computed.grid), shift_line],
        ),
        scheme=scheme,
        grid=computed.grid,
        density=computed.density,
        effective_density=computed.effective_density,
        diagnostics=list(computed.diagnostics),
    )


def _render_line(
    context: dict[str, Any], material: MaterialSpec, *, header: str
) -> KpointsRenderResult:
    """线模式（能带路径）KPOINTS。

    ⚠️ 这里踩过四个坑，前三个在 2026-10-11 用真实配方复现，第四个在 2026-11-22
    的测试机真实算例上才暴露（作业退出码 0、EIGENVAL 里 NKPTS=0、能带图全空）：

    1. ``HighSymmKpath.get_kpoints()`` 返回 ``(coords, labels)``，别写反；
    2. ``line_density=0`` 会让 pymatgen 返回**空**列表；
    3. 表头写 ``Reciprocal`` 就必须给分数（倒格子）坐标；
    4. **线模式的格式是"坐标在前、标签在后"，而且顶点要按"段"成对出现**：::

          74
          Line_mode
          Reciprocal
            0.000000 0.000000 0.000000  Gamma
            0.500000 0.000000 0.500000  X

            0.500000 0.000000 0.500000  X
            0.500000 0.250000 0.750000  W

       之后每**两行**定义一段。把标签写在坐标前面时 VASP 读不出坐标，
       会报 ``Generated 74 points on each line segment, for a total of 0 k-points``；
       只写唯一顶点、不按段成对重复时，第二段会接错点（VASP 按 (1,2)(3,4)… 配对）。
    """
    path = context.get("path") or "auto_high_symmetry"
    density = float(context.get("line_density") or context.get("density") or 60)
    points: list[tuple[list[float], str]] = []

    if isinstance(path, str) and path != "auto_high_symmetry":
        for line in path.splitlines():
            tokens = line.split()
            if len(tokens) < 3:
                continue
            try:
                coordinate = [float(value) for value in tokens[:3]]
            except ValueError:
                continue
            label = _plain_symmetry_label(" ".join(tokens[3:]))
            points.append((coordinate, label))
    else:
        from pymatgen.symmetry.bandstructure import HighSymmKpath

        kpath = HighSymmKpath(material.structure)
        labels_map = kpath.kpath["kpoints"]
        # 按 branch 展开顶点；分支衔接处（…→Γ 再接 Γ→…）去重，避免零长度段
        for branch in kpath.kpath["path"]:
            for label in branch:
                coordinate = [float(value) for value in labels_map[label]]
                if points and all(
                    abs(coordinate[axis] - points[-1][0][axis]) < 1e-6 for axis in range(3)
                ):
                    continue
                points.append((coordinate, _plain_symmetry_label(label)))

    if len(points) < 2:
        raise KpointsValidationError(
            "线模式的路径至少需要 2 个顶点；可用 path: auto_high_symmetry 或显式给出"
        )
    n_points = _points_per_segment([item[0] for item in points], material, density)
    body: list[str] = []
    for index in range(len(points) - 1):
        start, start_label = points[index]
        end, end_label = points[index + 1]
        body.append(_format_line_point(start, start_label))
        body.append(_format_line_point(end, end_label))
        if index < len(points) - 2:
            body.append("")  # 段与段之间的空行：VASP 允许，且便于人读
    diagnostics = [
        Diagnostic(
            code="kpoints_line_reciprocal",
            severity=Severity.INFO,
            message=(
                f"线模式：{len(points)} 个高对称顶点、{len(points) - 1} 段、"
                f"每段 {n_points} 点（Reciprocal 分数坐标；"
                f"总点数约 {(len(points) - 1) * n_points}，目标线密度 {density:g} Å⁻¹）"
            ),
            context={
                "vertices": len(points),
                "segments": len(points) - 1,
                "points_per_segment": n_points,
                "line_density": density,
            },
        )
    ]
    total_points = (len(points) - 1) * n_points
    if total_points > 600:
        diagnostics.append(
            Diagnostic(
                code="kpoints_line_long",
                severity=Severity.WARNING,
                message=f"线模式预计 {total_points} 个 k 点偏多，能带计算成本会线性上升",
            )
        )
    return KpointsRenderResult(
        # ⚠️ 第 3 行必须是 ``Line_mode``——VASP 靠**这一行**判定线模式（不是靠后面的
        # 点数行）。写成 "Line" 会被当成生成式网格的注释行，整个能带路径失效。
        text=f"{header}\n{n_points}\nLine_mode\nReciprocal\n" + "\n".join(body) + "\n",
        scheme="line",
        diagnostics=diagnostics,
    )


def _render_patch(
    context: dict[str, Any], material: MaterialSpec, *, header: str
) -> KpointsRenderResult:
    """带边 patch（显式 k 点列表）：以某个高对称点为中心、**按笛卡尔距离**取球。

    P3-07 的有效质量要用 ``∂²E/∂k²`` 的三维二次型，所以采样必须是三维球而不是一条线
    （沿路径的一维采样给不出横质量）。参数（配方 ``kpoints:`` 里写）：

    * ``center_point``：高对称点标签（``X``/``L``/``Gamma``…）或三个分数坐标；
    * ``center_fraction``：从 Γ 到该点的比例（Si 的 Δ 谷在 0.85 Γ→X，默认 1.0）；
    * ``spacing``：笛卡尔步长（1/Å）；``radius``：球半径（1/Å）。

    **半径按笛卡尔距离卡**：分数坐标下的"球"在非正交晶格里是个斜盒子，曲率拟合会被
    各方向不均匀的采样带偏。点数上限 2000：再密就该改用全网格 + 插值（btp2 那条路）。
    """
    import numpy as np
    from pymatgen.core import Lattice

    spacing = float(context.get("spacing") or 0.02)
    radius = float(context.get("radius") or 0.06)
    fraction = float(context.get("center_fraction", 1.0))
    if spacing <= 0.0:
        raise KpointsValidationError(f"patch 的 spacing 必须为正，得到 {spacing}")
    if radius < spacing:
        raise KpointsValidationError(
            f"patch 的 radius（{radius}）小于 spacing（{spacing}）：球里至少要有几层点"
        )
    if not 0.0 < fraction <= 1.0:
        raise KpointsValidationError(f"center_fraction 必须在 (0, 1] 内，得到 {fraction}")

    center = _patch_center(context.get("center_point"), material)
    center = [value * fraction for value in center]
    lattice = Lattice(material.structure.lattice.matrix)
    basis = np.asarray(lattice.reciprocal_lattice.matrix, dtype=float)
    anchor = np.asarray(center, dtype=float) @ basis
    steps = int(np.floor(radius / spacing + 1e-9))
    offsets = np.arange(-steps, steps + 1) * spacing
    points: list[list[float]] = []
    for dx in offsets:
        for dy in offsets:
            for dz in offsets:
                shift = np.array([dx, dy, dz])
                if float(np.linalg.norm(shift)) > radius + 1e-12:
                    continue
                cartesian = anchor + shift
                points.append([float(value) for value in cartesian @ np.linalg.inv(basis)])
    if len(points) < 12:
        raise KpointsValidationError(
            f"patch 只有 {len(points)} 个 k 点：三维二次型（10 个参数）至少需要 12 个，"
            "把 radius 放大或 spacing 缩小"
        )
    if len(points) > 2000:
        raise KpointsValidationError(
            f"patch 有 {len(points)} 个 k 点，超过上限 2000：再密请改用全网格 + 插值"
        )
    # 分数坐标排序只为可复现（VASP 不在乎顺序，回归测试在乎）
    points.sort()
    body = [f"{point[0]:.10f} {point[1]:.10f} {point[2]:.10f} 1.0" for point in points]
    return KpointsRenderResult(
        text=f"{header}\n{len(body)}\nReciprocal\n" + "\n".join(body) + "\n",
        scheme="patch",
        density=None,
        diagnostics=[
            Diagnostic(
                code="kpoints_patch",
                severity=Severity.INFO,
                message=(
                    f"带边 patch：中心 {np.round(anchor, 4).tolist()} 1/Å、"
                    f"半径 {radius:g} 1/Å、步长 {spacing:g} 1/Å、{len(body)} 个 k 点"
                ),
                context={
                    "center_cartesian": [float(value) for value in anchor],
                    "radius": radius,
                    "spacing": spacing,
                    "n_points": len(body),
                },
            )
        ],
    )


def _patch_center(spec: Any, material: MaterialSpec) -> list[float]:
    """``center_point`` → 分数坐标：接受高对称点标签，或三个浮点数。"""
    if spec is None:
        return [0.0, 0.0, 0.0]
    if isinstance(spec, str):
        text = spec.strip()
        if not text:
            return [0.0, 0.0, 0.0]
        from pymatgen.symmetry.bandstructure import HighSymmKpath

        labels = HighSymmKpath(material.structure).kpath["kpoints"]
        wanted = _plain_symmetry_label(text)
        for label, coordinate in labels.items():
            if _plain_symmetry_label(label) == wanted:
                return [float(value) for value in coordinate]
        raise KpointsValidationError(
            f"center_point {text!r} 不是本结构的高对称点；可选 "
            f"{sorted(_plain_symmetry_label(label) for label in labels)}"
        )
    try:
        values = [float(value) for value in spec]
    except (TypeError, ValueError) as exc:
        raise KpointsValidationError(
            f"center_point 必须是高对称点标签或三个分数坐标，得到 {spec!r}"
        ) from exc
    if len(values) != 3:
        raise KpointsValidationError(f"center_point 需要三个数，得到 {values!r}")
    return values


def _format_line_point(coordinate: list[float], label: str) -> str:
    """线模式的一行：**坐标在前**，标签（可选）在后。"""
    text = "  " + " ".join(f"{float(value):.6f}" for value in coordinate)
    return f"{text}  {label}" if label else text


def _points_per_segment(
    coordinates: list[list[float]], material: MaterialSpec, density: float
) -> int:
    """按"最长的那个段"定每段插值点数（VASP 只支持一个全局 N）。

    用最长段是为了**任何一段都不低于目标线密度**（短段会被过采样，这是 VASP
    线模式的固有限制，不是本函数的近似）。下限 2：单点段在 VASP 里等价于不插值。
    """
    reciprocal = material.structure.lattice.reciprocal_lattice
    longest = 0.0
    for start, end in pairwise(coordinates):
        delta = [end[axis] - start[axis] for axis in range(3)]
        cartesian = reciprocal.get_cartesian_coords(delta)
        longest = max(longest, math.sqrt(sum(float(value) ** 2 for value in cartesian)))
    return max(2, round(density * longest))


def _plain_symmetry_label(label: Any) -> str:
    """把 pymatgen 的 LaTeX 标签转成 VASP 惯用的纯文本（``\\Gamma`` → ``Gamma``）。

    2026-11-22 真实算例里 KPOINTS 写出了 ``\\Gamma 0.000000 0.000000 0.000000``：
    VASP 能跑（它把首个 token 当标签），但下游按标签识别高对称点时就成了
    ``\\Gamma`` 而不是 ``Gamma``；而且文件本身也不像"人写出来的 KPOINTS"。
    """
    text = str(label or "").strip()
    if not text:
        return ""
    # pymatgen 的常见写法：\Gamma、\Sigma、\Delta、\Lambda、\bar{X}、$...$
    macros = {
        r"\Gamma": "Gamma",
        r"\Sigma": "Sigma",
        r"\Delta": "Delta",
        r"\Lambda": "Lambda",
        r"\Omega": "Omega",
        r"\mu": "mu",
    }
    for macro, plain in macros.items():
        text = text.replace(macro, plain)
    text = text.replace(r"\bar{", "").replace(r"\overline{", "")
    text = text.replace("$", "").replace("{", "").replace("}", "")
    return text.replace("\\", "").strip()


def _compose(comment: str, header: str, body: list[str]) -> str:
    """显式列点布局：``标题 / 条数 / 第 3 行 / 其余``。

    ``comment`` 传的是**第 3 行的内容**（线模式为 ``Line_mode``），不是注释文字。
    """
    return f"{header}\n{len(body)}\n{comment}\n" + "\n".join(body) + "\n"


def _compose_generated(title: str, body: list[str]) -> str:
    """生成式 KPOINTS 的布局：``标题 / 0 / Gamma / 网格 / 位移``。

    ⚠️ 第 2 行**必须是 ``0``**（自动生成模式），**不是** k 点条数。
    :func:`_compose`（``标题 / 条数 / 注释 / …``）是给显式列表用的，两者别混。

    2026-10-01 在测试机上做了定标实验（同一台机器、同一份 INCAR/POSCAR/POTCAR，
    只改一行）：

    =========================  ============
    KPOINTS 第 2 行             vasp_std
    =========================  ============
    ``0``                      ✅ 收敛
    ``4``（k 点条数）           ❌ ``Error reading KPOINTS file ... line: 4``
    ``1``                      ❌ 同上
    =========================  ============

    所以这里既不写条数、也不插注释行。曾被 VASP 接受过的文件正是这个形状：

    .. code-block:: text

        Si2 Gamma-centred 8x8x8
        0
        Gamma
        8 8 8
        0 0 0
    """
    return f"{title}\n" + "\n".join(body) + "\n"


def _format_shift(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def parse_grid_from_text(text: str | bytes) -> tuple[int, int, int] | None:
    """从 KPOINTS 文本里读出网格（校验器用；读不出返回 ``None``）。

    只做**结构解析**，不做物理判断：``Line_mode`` 返回 ``None``。
    """
    content = text.decode("utf-8") if isinstance(text, bytes) else text
    lines = [line.rstrip() for line in content.splitlines()]
    if len(lines) < 4:
        return None
    if lines[2].strip().lower().startswith("l"):
        return None
    for line in lines[3:]:
        parts = line.split()
        if len(parts) >= 3:
            try:
                values = [int(float(p)) for p in parts[:3]]
            except ValueError:
                continue
            return (values[0], values[1], values[2])
    return None


def parse_line_mode_vertices(text: str | bytes) -> list[tuple[list[float], str]]:
    """解析线模式 KPOINTS 的**高对称顶点**，返回 ``[(分数坐标, 标签)]``。

    为什么需要它：EIGENVAL 里只有一串 k 点坐标，**没有** Γ/X/L 这些名字。能带图要
    标出高对称点，只能回到 KPOINTS 里读顶点；顶点在 EIGENVAL 里表现为路径转向处
    （相邻两段方向不同的位置），坐标是同一组分数坐标。

    格式按 VASP 的真实要求（``Line_mode`` 第 3 行、坐标在前标签在后、顶点按段
    成对重复）。两种写法**必须拒绝**，否则会静默给出半张错误路径：

    * 标签写在坐标前面（`Gamma 0.0 0.0 0.0`）——VASP 读成 0 个 k 点；
    * 第 4 行不是 ``Reciprocal``（笛卡尔坐标无法与 EIGENVAL 的分数坐标比对）。

    第 2 行的"每段点数"不解析：它只影响 VASP 生成多少点，不影响顶点坐标与名字。

    返回按路径顺序去重（相邻重复顶点只留第一次），因此 Γ→X→Γ 会得到三个顶点
    ``[Γ, X, Γ]``：这正是画图需要的标尺，不能因为标签重复就合并。
    """
    content = text.decode("utf-8") if isinstance(text, bytes) else text
    lines = [line.strip() for line in content.splitlines()]
    if len(lines) < 5:
        raise KpointsValidationError(
            "KPOINTS 太短：线模式至少要有标题、点数、Line_mode、Reciprocal 和一对顶点"
        )
    if not lines[2].lower().startswith("l"):
        raise KpointsValidationError(
            f"KPOINTS 第 3 行不是 Line_mode（读到 {lines[2]!r}）：这不是线模式文件"
        )
    if not lines[3].lower().startswith("rec"):
        raise KpointsValidationError(
            f"KPOINTS 第 4 行不是 Reciprocal（读到 {lines[3]!r}）："
            "标签对齐按分数坐标做，笛卡尔坐标的顶点无法与 EIGENVAL 比对"
        )
    vertices: list[tuple[list[float], str]] = []
    for number, line in enumerate(lines[4:], start=5):
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        parts = line.split()
        if len(parts) < 3:
            raise KpointsValidationError(f"KPOINTS 第 {number} 行少于 3 个字段：{line!r}")
        try:
            coordinate = [float(value) for value in parts[:3]]
        except ValueError:
            raise KpointsValidationError(
                f"KPOINTS 第 {number} 行前三列不是数字：{line!r}；"
                "线模式要求**坐标在前、标签在后**（标签在前时 VASP 会读成 0 个 k 点）"
            ) from None
        label = _plain_symmetry_label(" ".join(parts[3:]))
        if vertices and all(
            abs(coordinate[axis] - vertices[-1][0][axis]) < 1e-6 for axis in range(3)
        ):
            # 段与段衔接处的重复顶点：保留第一次出现的标签（可能是不同名字，例如
            # 同一坐标既是 Γ 又是某条路径的终点；VASP 自己也只按坐标走）。
            continue
        vertices.append((coordinate, label))
    if len(vertices) < 2:
        raise KpointsValidationError("KPOINTS 线模式里不足 2 个不同顶点，画不出路径")
    return vertices
