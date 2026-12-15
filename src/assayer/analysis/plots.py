"""出图（任务 P3-01）：把分析结果模型画成 PNG，公共入口共 17 个 ``plot_*``。

按输入模型（分析结果族）分组：

* **电子结构**：能带（:func:`plot_band_structure`）、DOS/PDOS（:func:`plot_dos`）、
  有效质量（:func:`plot_effective_mass`）、COHP（:func:`plot_cohp`）、
  差分电荷（:func:`plot_charge_difference`）、功函数（:func:`plot_work_function`）；
* **热力学/稳定性**：形成能凸包（:func:`plot_formation_hull`，二元二维图 /
  三元 Gibbs 三角投影）、缺陷跃迁能级（:func:`plot_defect_transition_levels`）；
* **力学**：方向杨氏模量曲面（:func:`plot_young_modulus`）；
* **晶格动力学**：声子色散三联图（:func:`plot_phonon_dispersion`）、
  热学量随温度变化（:func:`plot_phonon_thermal`）；
* **光学/输运/磁性**：介电函数三联图（:func:`plot_optics`）、
  Seebeck/σ/τ/Lorenz（:func:`plot_transport`）、磁学三联图（:func:`plot_magnetism`）；
* **表面/界面**：NEB 路径（:func:`plot_neb_path`）、层间距 E(d) 扫描
  （:func:`plot_interlayer_scan`）、各方案层间距对比（:func:`plot_spacing_comparison`）。

各图的物理口径写在对应函数 docstring 里（能量零点、轴含义、为什么不画某些量）。

两条硬约束（都在本机踩过）：

1. **必须能在无显示环境里出图**：集群/CI 上没有 ``DISPLAY``，所以固定用
   ``Agg`` 后端；不能 ``import matplotlib.pyplot`` 之后才 ``use()``。
2. **matplotlib 的缓存目录默认在用户目录**，而本仓库常在只读/受限沙箱里跑：
   ``MPLCONFIGDIR`` 不可写时 matplotlib 会刷一条 warning 并在 CWD 里建临时目录
   （把仓库弄脏）。这里在导入前把 ``MPLCONFIGDIR`` 指到系统临时目录（仅当调用方
   没设过），两个坑一次解决。

电子结构图的能量零点优先放在**费米能级**（金属必需），没有费米能时放在 VBM；
带隙用两条虚线标出 VBM/CBM，并在图上写出数值与"直接/间接"，避免看图的人自己
量像素。
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from assayer.analysis.band import BandGapResult, kpoint_sampling
from assayer.analysis.elastic import ElasticAnalysis
from assayer.analysis.stability import (
    DefectFormationEnergyResult,
    HullEntry,
    TransitionLevel,
)
from assayer.models.electronic import BandStructure, DosData

if TYPE_CHECKING:  # pragma: no cover - 仅为类型标注，运行期不导入
    from matplotlib.figure import Figure

#: 中文字体回退链（Windows 有雅黑；Linux 上通常有 Noto/文泉驿）。
_CJK_FONTS = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Zen Hei",
    "Source Han Sans SC",
    "DejaVu Sans",
]


#: 所有出图的默认存盘 DPI。带 ``dpi`` 参数的绘图函数拿它当默认值（CLI 的
#: ``--dpi`` 会覆盖这个默认）；没有 ``dpi`` 参数的图直接用它。
_DEFAULT_DPI = 150

#: 有 ``suptitle`` 的图用 ``tight_layout(rect=(0.0, 0.0, 1.0, 顶部))`` 给标题留条带。
#: 四个数**一律保持原值**：它们是逐图实测出来的标题占比（图高/面板数/右侧 twin
#: 轴都影响），合并档位会改变留白（标题被裁或绘图区变矮）——那就是改了视觉输出。
#: 所以按实测档位分名保留，不做"看起来差不多就合并"。
#:
#: 声子色散/热学（图高 4.8–5.0，标题 fontsize=11）：顶部留 4%。
_RECT_TITLE_TOP_4PCT = 0.96
#: 介电函数三联（图高 4.6）：顶部留 6%。
_RECT_TITLE_TOP_6PCT = 0.94
#: 磁学/NEB/功函数/差分电荷/COHP/层间距（图高 4.2–4.4）：顶部留 7%。
_RECT_TITLE_TOP_7PCT = 0.93
#: 有效质量/输运（图高 4.0–4.2、面板偏多）：顶部留 8%。
_RECT_TITLE_TOP_8PCT = 0.92


def _save_figure(
    figure: Figure,
    target: str | Path,
    *,
    dpi: int = _DEFAULT_DPI,
    tight: bool = True,
) -> None:
    """统一的存盘口径：``dpi`` 显式给出，``bbox_inches`` 由 ``tight`` 决定。

    为什么 ``tight`` 要**分组**而不是统一：``bbox_inches="tight"`` 会按紧包围盒
    裁掉画布边缘的留白，输出尺寸随之变化。能带/DOS/二元凸包/三元投影这四张图
    把边距当作构图的一部分（caption 贴边、坐标轴留白），从来没有用过 tight；
    其余图原本就带 tight，也不能拿掉。统一成任何一边都会改变视觉输出，所以
    逐处保持原样，用参数区分。

    ``tight=False`` 时显式传 ``bbox_inches=None``：matplotlib 对 ``None`` 与
    不传的处理完全一致（都回落到 rcParam ``savefig.bbox``），因此和旧的裸
    ``savefig`` 调用等价。
    """
    figure.savefig(target, dpi=dpi, bbox_inches="tight" if tight else None)


def plot_band_structure(
    bands: BandStructure,
    gap: BandGapResult | None,
    path: str | Path,
    *,
    title: str | None = None,
    energy_window_ev: float = 6.0,
    dpi: int = _DEFAULT_DPI,
) -> Path:
    """画能带图（横轴 k 路径距离，纵轴相对费米能/VBM 的能量）。"""
    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    reference, reference_label = _energy_reference(bands, gap)
    x_values, boundaries, x_label, is_path = _path_geometry(bands)

    figure, axes = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)
    for boundary in boundaries:
        axes.axvline(x_values[boundary], color="0.75", linewidth=0.6, zorder=0)
    colors = {"up": "#1f77b4", "down": "#d62728"}
    for spin in bands.spins:
        color = colors.get(spin, "#333333")
        label = "自旋↑" if spin == "up" else ("自旋↓" if spin == "down" else spin)
        for band_index, band in enumerate(zip(*bands.eigenvalues[spin], strict=False)):
            axes.plot(
                x_values,
                [energy - reference for energy in band],
                color=color,
                linewidth=0.8,
                alpha=0.9 if len(bands.spins) == 1 else 0.65,
                label=label if band_index == 0 else None,
            )

    axes.axhline(0.0, color="0.2", linewidth=0.8, linestyle="--", zorder=1)
    if gap is not None and gap.vbm_ev is not None and gap.cbm_ev is not None:
        _mark_gap(axes, gap=gap, distances=x_values, reference=reference)

    axes.set_xlim(0.0, x_values[-1] if x_values else 1.0)
    axes.set_ylim(-energy_window_ev, energy_window_ev)
    axes.set_xlabel(x_label)
    _apply_kpoint_labels(axes, bands=bands, distances=x_values)
    axes.set_ylabel(f"E − {reference_label} (eV)")
    axes.set_title(title or (bands.system or "能带结构"))
    if len(bands.spins) > 1:
        axes.legend(loc="upper right", fontsize=8, frameon=False)

    caption = _gap_caption(gap)
    if not is_path:
        caption = (
            (caption + "；") if caption else ""
        ) + "输入是等权 k 网格而非线模式路径，横轴为 k 序号（带隙结论仍按本征值判定）"
    if caption:
        axes.text(
            0.01,
            0.02,
            caption,
            transform=axes.transAxes,
            fontsize=8,
            va="bottom",
            ha="left",
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "alpha": 0.75,
                "edgecolor": "0.8",
            },
        )
    _save_figure(figure, target, dpi=dpi, tight=False)
    plt.close(figure)
    return target


def plot_dos(
    dos: DosData,
    path: str | Path,
    *,
    title: str | None = None,
    energy_window_ev: float = 6.0,
    projections: Iterable[str] | None = None,
    filled_total: bool = True,
    dpi: int = _DEFAULT_DPI,
) -> Path:
    """画 DOS 图：总 DOS（自旋向下取负）+ 选定的分元素/分轨道 PDOS。"""
    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if dos.efermi is None:
        raise ValueError("DOSCAR 没有可信的费米能，无法把 DOS 画到统一的能量零点上")

    reference = float(dos.efermi)
    energies = [energy - reference for energy in dos.energies]
    figure, axes = plt.subplots(figsize=(6.4, 5.0), constrained_layout=True)

    up = dos.total.get("up", [])
    down = dos.total.get("down")
    if filled_total:
        axes.fill_between(
            energies, up, 0.0, color="#8c8c8c", alpha=0.35, linewidth=0, label="总 DOS"
        )
        if down is not None:
            axes.fill_between(
                energies, [-value for value in down], 0.0, color="#8c8c8c", alpha=0.35, linewidth=0
            )
    axes.plot(energies, up, color="#333333", linewidth=1.0, label="总 DOS")
    if down is not None:
        axes.plot(energies, [-value for value in down], color="#333333", linewidth=1.0)

    keys = _select_projection_keys(dos, projections)
    for key, line_style in zip(keys, _line_styles(), strict=False):
        series = _projection_series(dos, key)
        for spin, values in series.items():
            sign = -1.0 if spin == "down" else 1.0
            axes.plot(
                energies,
                [sign * value for value in values],
                linestyle=line_style,
                linewidth=1.1,
                label=key if spin == "up" else f"{key}（↓）",
            )

    axes.axvline(0.0, color="0.2", linewidth=0.8, linestyle="--")
    axes.set_xlim(-energy_window_ev, energy_window_ev)
    axes.set_xlabel("E − E$_F$ (eV)")
    axes.set_ylabel("态密度（states/eV）")
    axes.set_title(title or (str(dos.extra.get("system") or "态密度")))
    axes.legend(loc="upper right", fontsize=8, frameon=False)

    caption = f"E$_F$ = {reference:.4f} eV；NEDOS = {dos.nedos}；离子数 = {dos.n_ions}"
    if dos.projected and not keys:
        caption += "；有投影数据但未选中（用 --pdos 指定）"
    axes.text(
        0.01,
        0.02,
        caption,
        transform=axes.transAxes,
        fontsize=8,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.75, "edgecolor": "0.8"},
    )
    _save_figure(figure, target, dpi=dpi, tight=False)
    plt.close(figure)
    return target


# ---------------------------------------------------------------------------
# 内部实现
# ---------------------------------------------------------------------------


def _load_pyplot():
    """导入并配置 matplotlib（Agg 后端 + 可写的缓存目录）。"""
    cache = _matplotlib_cache_dir()
    if cache is not None:
        os.environ["MPLCONFIGDIR"] = str(cache)
    import matplotlib

    matplotlib.use("Agg", force=True)
    matplotlib.rcParams["font.sans-serif"] = _CJK_FONTS + list(
        matplotlib.rcParams.get("font.sans-serif", [])
    )
    matplotlib.rcParams["axes.unicode_minus"] = False
    from matplotlib import pyplot as plt

    return plt


def _matplotlib_cache_dir() -> Path | None:
    """挑一个**真的能写**的 matplotlib 缓存目录。

    默认走系统临时目录；但本仓库常在只读沙箱/受限账户下跑，``%TEMP%`` 可能被拒
    （实测：``%LOCALAPPDATA%\\Temp`` 与 ``%TEMP%`` 都会 WinError 5）。逐个候选
    试写，全都失败时返回 ``None``，交回 matplotlib 自己的回退逻辑。

    ⚠️ 关键一条：**``tempfile.gettempdir()`` 可能是相对路径，甚至就是当前目录**
    （受限沙箱里见过）。若直接拿它拼缓存目录，就会在工作树里建出
    ``assayer-matplotlib/``——2026-11-22 真发生过，还被 ``git add -A`` 扫进过一次
    提交。所以临时目录必须是绝对路径、且不在当前工作树里才采用。
    """
    configured = os.environ.get("MPLCONFIGDIR")
    if configured:
        candidate = Path(configured)
        if candidate.is_absolute() and _writable(candidate):
            return candidate

    candidates: list[Path] = []
    temp_root = Path(tempfile.gettempdir())
    if temp_root.is_absolute() and not _is_within(temp_root, Path.cwd()):
        candidates.append(temp_root / "assayer-matplotlib")
    # 用户级目录：跨项目复用，且不在仓库里
    candidates.append(Path.home() / ".assayer" / "matplotlib")
    # 最后才退到项目内（``.assayer/`` 已被 .gitignore 排除）
    candidates.append(Path.cwd() / ".assayer" / "matplotlib")
    for candidate in candidates:
        if _writable(candidate):
            return candidate
    return None


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return False
    return True


def _writable(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / ".assayer-write-test"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
    except OSError:
        return False
    return True


def _energy_reference(bands: BandStructure, gap: BandGapResult | None) -> tuple[float, str]:
    if bands.efermi is not None:
        return float(bands.efermi), "E$_F$"
    if gap is not None and gap.vbm_ev is not None:
        return float(gap.vbm_ev), "E$_{VBM}$"
    return 0.0, "0"


def _path_geometry(
    bands: BandStructure,
) -> tuple[list[float], list[int], str, bool]:
    """决定能带图的横轴：线模式路径用 1/Å 距离，等权网格改用 k 序号。

    线模式的 EIGENVAL 只有少数几个高对称点处会转向；等权 k 网格（静态/DOS 步也会
    写 EIGENVAL）几乎每一步都在转向。把网格当路径画会得到"锯齿意面"——看起来像
    能带图，但横轴毫无物理意义。这里如实降级并标注，不硬把它画成路径。
    """
    boundaries = _path_boundaries(bands)
    ratio = len(boundaries) / max(bands.n_kpoints - 2, 1)
    if kpoint_sampling(bands) == "mesh" or (bands.n_kpoints > 10 and ratio > 0.5):
        return list(range(bands.n_kpoints)), [], "k 点序号（等权 k 网格）", False
    unit = "1/Å" if bands.distance_unit == "1/angstrom" else "分数坐标路径长度"
    return list(bands.kpoint_distances), boundaries, f"k 路径（{unit}）", True


def _apply_kpoint_labels(axes: Any, *, bands: BandStructure, distances: Sequence[float]) -> None:
    """把高对称点名画在横轴刻度上（没有标签时什么都不做，保留 matplotlib 默认刻度）。

    只认 ``bands.kpoint_labels``——那是 :func:`assayer.analysis.band.assign_kpoint_labels`
    按**坐标**对齐后的结果；这里不再猜"第几个转向处是哪个点"。
    """
    labels = bands.kpoint_labels
    if not labels or len(labels) != len(distances):
        return
    indices = [index for index, name in enumerate(labels) if name]
    if len(indices) < 2:
        return
    axes.set_xticks([distances[index] for index in indices])
    axes.set_xticklabels([_pretty_kpoint_label(labels[index]) for index in indices], fontsize=9)


#: pymatgen/`KPOINTS` 里的 ASCII 名 → 习惯符号。只做显示，不改数据。
_KPOINT_SYMBOLS = {
    "Gamma": "Γ",
    "Sigma": "Σ",
    "Delta": "Δ",
    "Lambda": "Λ",
    "Omega": "Ω",
    "Mu": "μ",
}


def _pretty_kpoint_label(label: str) -> str:
    return _KPOINT_SYMBOLS.get(label, label)


def _path_boundaries(bands: BandStructure) -> list[int]:
    """k 路径转向处（高对称点）的索引：相邻两段方向不同的位置。"""
    boundaries: list[int] = []
    points = bands.kpoints
    for index in range(1, len(points) - 1):
        previous = _unit_delta(points[index - 1], points[index])
        following = _unit_delta(points[index], points[index + 1])
        if previous is None or following is None:
            continue
        dot = sum(a * b for a, b in zip(previous, following, strict=True))
        if dot < 1.0 - 1e-6:
            boundaries.append(index)
    return boundaries


def _unit_delta(start: Sequence[float], end: Sequence[float]) -> tuple[float, float, float] | None:
    values = [float(end[i]) - float(start[i]) for i in range(3)]
    norm = sum(value * value for value in values) ** 0.5
    if norm <= 0:
        return None
    return (values[0] / norm, values[1] / norm, values[2] / norm)


def _mark_gap(
    axes,
    *,
    gap: BandGapResult,
    distances: Sequence[float],
    reference: float,
) -> None:
    if gap.is_metal or gap.gap_ev <= 0.0:
        return
    if gap.vbm_ev is not None:
        axes.axhline(gap.vbm_ev - reference, color="#2ca02c", linewidth=0.7, linestyle=":")
    if gap.cbm_ev is not None:
        axes.axhline(gap.cbm_ev - reference, color="#2ca02c", linewidth=0.7, linestyle=":")
    for energy, index, marker, name in (
        (gap.vbm_ev, gap.vbm_kpoint_index, "o", "VBM"),
        (gap.cbm_ev, gap.cbm_kpoint_index, "s", "CBM"),
    ):
        if energy is None or index is None or index >= len(distances):
            continue
        axes.plot(
            [distances[index]],
            [energy - reference],
            marker=marker,
            markersize=4.5,
            color="#2ca02c",
            zorder=3,
            label=name,
        )


def _gap_caption(gap: BandGapResult | None) -> str:
    if gap is None:
        return ""
    if gap.is_metal:
        return "金属：无带隙（能带穿过费米能级/存在分数占据）"
    if gap.gap_ev <= 0.0 or gap.gap_type is None:
        return f"带隙 ≈ {gap.gap_ev:.4f} eV（未判定直接/间接）"
    kind = "直接" if gap.gap_type == "direct" else "间接"
    return f"{kind}带隙 {gap.gap_ev:.4f} eV（最小直接跃迁 {gap.direct_gap_ev or 0.0:.4f} eV）"


def _select_projection_keys(dos: DosData, requested: Iterable[str] | None) -> list[str]:
    available = list(dos.projection_keys())
    if not requested:
        return []
    wanted = [str(item) for item in requested]
    keys: list[str] = []
    for item in wanted:
        matched = [key for key in available if key == item or key.startswith(f"{item}:")]
        keys.extend(matched or [item])
    return list(dict.fromkeys(keys))


def _projection_series(dos: DosData, key: str) -> dict[str, list[float]]:
    series: dict[str, list[float]] = {}
    for spin, projections in dos.projected.items():
        if key in projections:
            series[spin] = projections[key]
    return series


def _line_styles() -> list[str]:
    return ["-", "--", "-.", ":"]


# ---------------------------------------------------------------------------
# 稳定性出图（形成能凸包 / 缺陷跃迁能级）
# ---------------------------------------------------------------------------


def plot_formation_hull(
    entries: Sequence[HullEntry],
    target: str | None,
    path: str | Path,
    *,
    dpi: int = _DEFAULT_DPI,
    title: str | None = None,
) -> Path:
    """形成能凸包图：**二元在这里画，三元自动转 Gibbs 三角投影**。

    按条目里出现的元素数分派（支持范围就是这三条）：

    * 2 种元素：本函数画二维凸包——横轴成分、纵轴形成能；
    * 3 种元素：转 :func:`_plot_ternary_hull`，位置=成分三角投影、颜色=形成能；
    * 其他（1 种或 ≥4 种）：抛 :class:`ValueError`，不画"看起来是多元、其实丢了
      维度"的图。

    二元图回答的问题是：在给定元素组合下，哪些相落在凸包上（热力学稳定）、哪些
    相高于凸包多少（亚稳，可能以另一种相 + 元素/化合物分解）。稳定相按成分排序
    连线就是凸包折线；每个亚稳相到这条折线的竖直距离就是它的 E_above_hull，
    比表格里的数字更容易看出"差多少、往哪边分解"。

    **三元为什么换一种画法**：三元凸包是成分单纯形里的一个多面体，画到二维平面
    必须先选定一个截面，否则横轴无法定义；三角投影只保留"成分位置 + 形成能颜色"，
    并**不画凸包面**（投影后的面没有物理含义）。需要定量分解时用
    ``assayer stability hull`` 的表格。

    缺 ``formation_energy_per_atom_ev`` 的条目不画点，缺失数量写在图内说明里；
    ``is_stable`` 未知的条目只画点，不参与凸包连线，也不画"高于凸包"的竖线。
    """
    elements = _composition_elements(entries)
    if len(elements) == 3:
        return _plot_ternary_hull(entries, target, path, dpi=dpi, title=title)
    first, second = _binary_elements(entries)
    plt = _load_pyplot()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    stable: list[tuple[HullEntry, float, float]] = []
    unstable: list[tuple[HullEntry, float, float]] = []
    undetermined: list[tuple[HullEntry, float, float]] = []
    missing = 0
    for entry in entries:
        formation = entry.formation_energy_per_atom_ev
        if formation is None:
            missing += 1
            continue
        point = (entry, _element_fraction(entry.composition, second), float(formation))
        if entry.is_stable is True:
            stable.append(point)
        elif entry.is_stable is False:
            unstable.append(point)
        else:
            undetermined.append(point)

    # 纯元素端点的形成能定义上是 0：把它们并进凸包节点后，亚稳相的竖直距离才
    # 与 pymatgen 的 E_above_hull 同口径（否则端点外的点无处可连）。
    knots: dict[float, float] = {0.0: 0.0, 1.0: 0.0}
    for _, fraction, energy in stable:
        knots[fraction] = min(knots.get(fraction, energy), energy)
    knot_x = sorted(knots)
    knot_y = [knots[fraction] for fraction in knot_x]

    figure, axes = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)
    axes.axhline(
        0.0,
        color="0.55",
        linewidth=0.9,
        linestyle="--",
        zorder=1,
        label="元素基态（E$_f$ = 0）",
    )
    if stable:
        axes.plot(
            knot_x,
            knot_y,
            color="#1f77b4",
            linewidth=1.5,
            zorder=2,
            label="凸包（稳定相按成分连线）",
        )
        axes.plot(
            [fraction for _, fraction, _ in stable],
            [energy for _, _, energy in stable],
            "o",
            color="#1f77b4",
            markersize=7.0,
            zorder=4,
            label="稳定相（凸包顶点）",
        )

    if unstable:
        for entry, fraction, energy in unstable:
            hull_energy = _hull_energy_at(knot_x, knot_y, fraction)
            # 只有"确实知道高于凸包多少"的条目才连竖线；``is_stable`` 已判 False
            # 却没有 E_above_hull 的条目按调用方口径只画点。
            if (
                entry.energy_above_hull_ev_per_atom is not None
                and hull_energy is not None
                and energy > hull_energy + 1e-9
            ):
                axes.plot(
                    [fraction, fraction],
                    [energy, hull_energy],
                    color="#d62728",
                    linewidth=1.0,
                    linestyle="--",
                    alpha=0.75,
                    zorder=2,
                )
        axes.plot(
            [fraction for _, fraction, _ in unstable],
            [energy for _, _, energy in unstable],
            "o",
            markerfacecolor="none",
            markeredgecolor="#d62728",
            markersize=5.5,
            markeredgewidth=1.0,
            zorder=3,
            label="亚稳相（高于凸包）",
        )

    if undetermined:
        axes.plot(
            [fraction for _, fraction, _ in undetermined],
            [energy for _, _, energy in undetermined],
            "D",
            markerfacecolor="none",
            markeredgecolor="0.45",
            markersize=4.5,
            zorder=3,
            label="未判定（缺凸包信息）",
        )

    target_entry = next((entry for entry in entries if entry.label == target), None)
    if (
        target
        and target_entry is not None
        and target_entry.formation_energy_per_atom_ev is not None
    ):
        target_x = _element_fraction(target_entry.composition, second)
        axes.plot(
            [target_x],
            [float(target_entry.formation_energy_per_atom_ev)],
            "o",
            markerfacecolor="none",
            markeredgecolor="#d62728",
            markersize=12.5,
            markeredgewidth=1.6,
            zorder=5,
            label=f"目标 {target}",
        )

    for index, (entry, fraction, energy) in enumerate(sorted(stable, key=lambda item: item[1])):
        if index % 2 == 0:
            offset, vertical = (0, 9), "bottom"
        else:
            offset, vertical = (0, -9), "top"
        horizontal = "center"
        if fraction <= 0.03:
            horizontal, offset = "left", (5, offset[1])
        elif fraction >= 0.97:
            horizontal, offset = "right", (-5, offset[1])
        axes.annotate(
            entry.label,
            (fraction, energy),
            textcoords="offset points",
            xytext=offset,
            fontsize=7.5,
            color="#0b4f8a",
            ha=horizontal,
            va=vertical,
        )

    base_title = title or f"{first}–{second} 二元体系形成能凸包"
    if target:
        if target_entry is None:
            base_title += f"（目标 {target} 不在数据中）"
        else:
            above = target_entry.energy_above_hull_ev_per_atom
            detail = f"{above:.3f} eV/atom" if above is not None else "未知"
            base_title += f"（目标 {target}：E_above_hull = {detail}）"
    axes.set_title(base_title)
    axes.set_xlabel(f"{second} 分数（{first}(1-x){second}(x)）")
    axes.set_ylabel("形成能 (eV/atom)")
    axes.set_xlim(0.0, 1.0)
    axes.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])

    energies = [energy for _, _, energy in [*stable, *unstable, *undetermined]]
    low = min([*energies, *knot_y, 0.0])
    high = max([*energies, *knot_y, 0.0])
    span = high - low or 1.0
    axes.set_ylim(low - 0.12 * span, high + 0.12 * span)
    axes.legend(loc="best", fontsize=8, frameon=False)

    caption = f"共 {len(entries)} 个条目"
    if missing:
        caption += f"；{missing} 个条目缺少形成能，未画点"
    caption += f"；稳定 {len(stable)} 个、亚稳 {len(unstable)} 个"
    axes.text(
        0.01,
        0.02,
        caption,
        transform=axes.transAxes,
        fontsize=8,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.75, "edgecolor": "0.8"},
    )
    _save_figure(figure, output, dpi=dpi, tight=False)
    plt.close(figure)
    return output


def plot_defect_transition_levels(
    defects: Sequence[DefectFormationEnergyResult],
    levels: Sequence[TransitionLevel],
    path: str | Path,
    *,
    band_gap_ev: float | None = None,
    e_fermi_max_ev: float | None = None,
    dpi: int = _DEFAULT_DPI,
    title: str | None = None,
) -> Path:
    """画缺陷形成能随费米能的变化与跃迁能级：基态在哪个 E_F 切换、能级在不在带隙里。

    这张图回答的问题是：给定几个电荷态，哪个电荷态在带隙的哪一段最稳定（最低
    包络）、两两相等的跃迁能级落在哪里、有没有能级跑到带隙之外。带电缺陷的
    ``E_f(E_F) = E_f(0) + q·E_F`` 是一条直线，斜率就是电荷；所有直线的最低包络
    就是"平衡态随费米能切换"的路径。

    横轴必须知道上限：优先用 ``e_fermi_max_ev``，否则用 ``band_gap_ev``（费米能
    只能落在带隙里才有物理意义）；两者都没给就报错，而不是猜一个范围——猜错的
    横轴会让"能级在不在带隙内"这个结论完全失去意义。

    每个电荷态的取值一律调用 :meth:`DefectFormationEnergyResult.formation_energy_at`，
    不在本模块重写斜率公式：两处各写一遍，迟早会漂移。
    """
    if not defects:
        raise ValueError("没有缺陷结果可画")
    fermi_max = _fermi_axis_max(band_gap_ev, e_fermi_max_ev)
    gap = float(band_gap_ev) if band_gap_ev is not None else None

    plt = _load_pyplot()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    sample_count = 240
    fermi_values = [fermi_max * index / sample_count for index in range(sample_count + 1)]
    ordered = sorted(defects, key=lambda item: item.charge)

    figure, axes = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)
    if gap is not None and gap > 0.0:
        if gap < fermi_max:
            axes.axvspan(
                gap,
                fermi_max,
                color="0.85",
                alpha=0.55,
                zorder=0,
                label="带隙外（阴影区）",
            )
        axes.axvline(0.0, color="0.4", linestyle=":", linewidth=1.0, zorder=1)
        axes.axvline(gap, color="0.4", linestyle=":", linewidth=1.0, zorder=1)
        axes.annotate(
            "VBM",
            xy=(0.0, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(4, -6),
            textcoords="offset points",
            fontsize=8,
            color="0.3",
            ha="left",
            va="top",
        )
        if gap <= fermi_max:
            axes.annotate(
                "CBM",
                xy=(gap, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(-4, -6),
                textcoords="offset points",
                fontsize=8,
                color="0.3",
                ha="right",
                va="top",
            )

    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf"]
    formation_energies: list[float] = []
    for index, defect in enumerate(ordered):
        energies = [defect.formation_energy_at(value) for value in fermi_values]
        formation_energies.extend(energies)
        label = "q=0" if defect.charge == 0 else f"q={defect.charge:+d}"
        axes.plot(
            fermi_values,
            energies,
            color=palette[index % len(palette)],
            linewidth=1.3,
            label=label,
            zorder=3,
        )

    envelope = [min(item.formation_energy_at(value) for item in ordered) for value in fermi_values]
    formation_energies.extend(envelope)
    axes.plot(
        fermi_values,
        envelope,
        color="#111111",
        linewidth=2.6,
        label="最低包络（基态切换）",
        zorder=5,
    )

    level_colors: dict[bool | None, str] = {
        True: "#2ca02c",
        False: "#ff7f0e",
        None: "#555555",
    }
    level_labels: dict[bool | None, str] = {
        True: "跃迁能级（带隙内）",
        False: "跃迁能级（带隙外）",
        None: "跃迁能级（带隙未知）",
    }
    used_level_labels: set[bool | None] = set()
    for index, level in enumerate(levels):
        color = level_colors[level.in_gap]
        legend_label = None if level.in_gap in used_level_labels else level_labels[level.in_gap]
        used_level_labels.add(level.in_gap)
        axes.axvline(
            level.energy_ev,
            color=color,
            linestyle="--",
            linewidth=0.9,
            alpha=0.85,
            zorder=2,
            label=legend_label,
        )
        if 0.0 <= level.energy_ev <= fermi_max:
            row = index % 3
            axes.annotate(
                f"ε={level.label} = {level.energy_ev:.2f} eV",
                xy=(level.energy_ev, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(0, 4 + 11 * row),
                textcoords="offset points",
                fontsize=7.2,
                color=color,
                ha="center",
                va="bottom",
            )

    axes.set_xlim(0.0, fermi_max)
    low = min(formation_energies)
    high = max(formation_energies)
    span = high - low or 1.0
    axes.set_ylim(low - 0.08 * span, high + 0.08 * span)
    axes.set_xlabel("费米能 E$_F$（相对体相 VBM，eV）")
    axes.set_ylabel("缺陷形成能 (eV)")
    axes.set_title(
        title or f"缺陷跃迁能级（{len(defects)} 个电荷态，{len(levels)} 个能级）",
        pad=30,
    )
    axes.legend(loc="best", fontsize=8, frameon=True, framealpha=0.85)

    caption = f"E$_F$ 范围 0–{fermi_max:.2f} eV"
    if gap is not None and gap > 0.0:
        caption += f"；带隙 {gap:.2f} eV"
        caption += "；阴影区不在带隙内" if gap < fermi_max else "；带隙覆盖整个横轴"
    else:
        caption += "；未给带隙（无法判定能级是否在带隙内）"
    axes.text(
        0.01,
        0.02,
        caption,
        transform=axes.transAxes,
        fontsize=8,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.75, "edgecolor": "0.8"},
    )
    _save_figure(figure, output, dpi=dpi)
    plt.close(figure)
    return output


def plot_young_modulus(
    analysis: ElasticAnalysis,
    path: str | Path,
    *,
    title: str | None = None,
    n_theta: int = 91,
    n_phi: int = 181,
    dpi: int = _DEFAULT_DPI,
) -> Path:
    """画**方向杨氏模量曲面** ``E(n)``：左图三维曲面，右图两个极坐标截面。

    为什么值得画：C_ij 是 6×6 张量，表格里看不出"哪个方向硬"。``E(n)`` 把张量
    压成一个闭合曲面——球的形状就是完全各向同性，立方晶系会出现沿 ⟨111⟩ 的
    八个"瓣"，六方会沿 c 轴鼓起或凹下。右图的极坐标截面是同一件事的定量读法
    （xy 面内 vs xz 面内），比三维曲面更容易读出极值角度。

    单位：GPa。``E(n)`` 由 :func:`assayer.analysis.elastic.youngs_modulus_direction`
    给出（**不在本文件重复物理**）；曲面半径就是 E 本身，所以"凹进去"的方向
    就是软方向，负值意味着该方向连稳定性都不满足。

    分辨率写进标题（``n_theta×n_phi``）：不给分辨率，图上读到的极值就复现不出来。

    渲染注意（第一版图上踩到的）：径向曲面在 E(n) 的**极小值**附近会内凹，
    粗网格 + 网格线会在凹处画出深色斑块（看着像"洞"）。所以固定
    ``linewidth=0, antialiased=False``，并加 colorbar 把颜色标定成数值——
    没有 colorbar 时，人会把"深色"误读成"零"。
    """
    import numpy as np
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    from assayer.analysis.elastic import youngs_modulus_direction

    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    theta = np.linspace(0.0, np.pi, int(n_theta))
    phi = np.linspace(0.0, 2.0 * np.pi, int(n_phi))
    theta_grid, phi_grid = np.meshgrid(theta, phi, indexing="ij")
    directions = np.stack(
        [
            np.sin(theta_grid) * np.cos(phi_grid),
            np.sin(theta_grid) * np.sin(phi_grid),
            np.cos(theta_grid),
        ],
        axis=-1,
    )
    modulus = np.empty_like(theta_grid)
    for index in np.ndindex(theta_grid.shape):
        direction = directions[index]
        modulus[index] = youngs_modulus_direction(
            analysis.cij_gpa,
            (float(direction[0]), float(direction[1]), float(direction[2])),
        )

    low = float(np.min(modulus))
    high = float(np.max(modulus))
    normalizer = Normalize(vmin=low, vmax=high if high > low else low + 1.0)

    figure = plt.figure(figsize=(12.0, 5.4), constrained_layout=True)
    axes_3d = figure.add_subplot(1, 2, 1, projection="3d")
    axes_3d.plot_surface(
        modulus * directions[..., 0],
        modulus * directions[..., 1],
        modulus * directions[..., 2],
        facecolors=plt.get_cmap("viridis")(normalizer(modulus)),
        rstride=1,
        cstride=1,
        linewidth=0.0,
        antialiased=False,
        shade=False,
    )
    axes_3d.set_xlabel("x（GPa）")
    axes_3d.set_ylabel("y（GPa）")
    axes_3d.set_zlabel("z（GPa）")
    axes_3d.view_init(elev=22, azim=-58)
    axes_3d.set_title(
        f"E(n) 曲面（{int(n_theta)}×{int(n_phi)} 方向）\nE_min={low:.1f} GPa，E_max={high:.1f} GPa",
        fontsize=9,
    )
    # 深色凹陷容易被读成"空洞"：明确写出"颜色/半径 = 模量"
    axes_3d.text2D(
        0.02,
        0.02,
        "半径与颜色 = E(n)：越深越软，凹处即软方向",
        transform=axes_3d.transAxes,
        fontsize=7,
        color="0.35",
    )
    figure.colorbar(
        ScalarMappable(norm=normalizer, cmap="viridis"),
        ax=axes_3d,
        shrink=0.6,
        pad=0.10,
        label="E(n)（GPa）",
    )

    # 右图：两个截面。xy 面（θ=90°）与 xz 面（φ=0）——六方/四方的各向异性
    # 就体现在这两条曲线的差别上；立方晶系两者应当完全重合（可以当自检）。
    axes_polar = figure.add_subplot(1, 2, 2, projection="polar")

    def _section_xy(angle: np.ndarray) -> np.ndarray:
        return np.array(
            [
                youngs_modulus_direction(
                    analysis.cij_gpa, (float(np.cos(a)), float(np.sin(a)), 0.0)
                )
                for a in angle
            ]
        )

    def _section_xz(angle: np.ndarray) -> np.ndarray:
        return np.array(
            [
                youngs_modulus_direction(
                    analysis.cij_gpa, (float(np.sin(a)), 0.0, float(np.cos(a)))
                )
                for a in angle
            ]
        )

    angles = np.linspace(0.0, 2.0 * np.pi, 241)
    axes_polar.plot(angles, _section_xy(angles), color="#1f77b4", linewidth=1.5, label="xy 面内")
    axes_polar.plot(
        angles,
        _section_xz(angles),
        color="#d62728",
        linewidth=1.5,
        linestyle="--",
        label="xz 面内",
    )
    axes_polar.set_title("截面 E(θ)（半径 = 模量，GPa）", fontsize=9, pad=14)
    axes_polar.legend(loc="upper left", fontsize=7.5, bbox_to_anchor=(-0.14, 1.12))
    axes_polar.tick_params(labelsize=7)

    if title:
        figure.suptitle(title, fontsize=11)
    _save_figure(figure, target, dpi=dpi)
    plt.close(figure)
    return target


def _composition_elements(entries: Sequence[HullEntry]) -> list[str]:
    """条目里出现过的元素（按符号排序；成分里 0 的元素不算）。"""
    return sorted(
        {
            str(element)
            for entry in entries
            for element, count in entry.composition.items()
            if float(count) > 0.0
        }
    )


def _plot_ternary_hull(
    entries: Sequence[HullEntry],
    target: str | None,
    path: str | Path,
    *,
    dpi: int = _DEFAULT_DPI,
    title: str | None = None,
) -> Path:
    """三元形成能的 **Gibbs 三角投影**：顶点是三个端元，颜色是形成能。

    二维图能承载的信息到此为止，所以把口径说死在图上：

    * 位置 = 成分（三角投影，x = f_B + f_C/2，y = f_C·√3/2）；
    * 颜色 = 形成能（越负越稳定）；**不是**"高于凸包"的投影高度（那需要第三个
      维度，画出来会被误读成可加的量）；
    * 稳定相（凸包顶点）用黑边大点并标名字；目标相用红色空心圈。

    为什么不画"凸包面"：三元凸包是一个三维多面体，投影到成分三角后，面上的
    任意一点都可能与顶点重叠——画出来的"面"只是一张插值图，没有物理含义。
    需要定量分解时用 ``assayer stability hull`` 的表格（它给的是 pymatgen 的
    分解结果，不是图上量出来的）。
    """
    elements = _composition_elements(entries)
    if len(elements) != 3:
        raise ValueError(f"三元凸包图需要恰好 3 种元素，得到 {len(elements)} 种：{elements}")
    first, second, third = elements
    plt = _load_pyplot()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    missing = 0
    points: list[tuple[HullEntry, float, float, float]] = []
    for entry in entries:
        formation = entry.formation_energy_per_atom_ev
        if formation is None:
            missing += 1
            continue
        fraction_second = _element_fraction(entry.composition, second)
        fraction_third = _element_fraction(entry.composition, third)
        x = fraction_second + fraction_third / 2.0
        y = fraction_third * (3.0**0.5) / 2.0
        points.append((entry, x, y, float(formation)))
    if not points:
        raise ValueError("没有任何条目带形成能：三元凸包图画不出来")

    figure, axes = plt.subplots(figsize=(7.4, 6.6), constrained_layout=True)
    height = 3.0**0.5 / 2.0
    triangle_x = [0.0, 1.0, 0.5, 0.0]
    triangle_y = [0.0, 0.0, height, 0.0]
    axes.plot(triangle_x, triangle_y, color="0.35", linewidth=1.0, zorder=1)

    energies = [energy for _, _, _, energy in points]
    low, high = min(energies), max(energies)
    scatter = axes.scatter(
        [x for _, x, _, _ in points],
        [y for _, _, y, _ in points],
        c=energies,
        cmap="viridis_r",
        vmin=low,
        # 形成能的口径是"元素基态为 0"：色标上端钉在 0，正值（不稳定的 B2 之类）
        # 才不会被自动缩放成"看起来也还好"的颜色。
        vmax=max(high, 0.0),
        s=42,
        linewidths=0.7,
        edgecolors="0.55",
        zorder=3,
        label="相（颜色 = 形成能）",
    )
    colorbar = figure.colorbar(scatter, ax=axes, shrink=0.72, pad=0.03)
    colorbar.set_label("形成能 (eV/atom)")

    stable = [item for item in points if item[0].is_stable is True]
    if stable:
        axes.scatter(
            [x for _, x, _, _ in stable],
            [y for _, _, y, _ in stable],
            s=105,
            facecolors="none",
            edgecolors="#111111",
            linewidths=1.2,
            zorder=4,
            label="稳定相（凸包顶点）",
        )
        corners = ((0.0, 0.0), (1.0, 0.0), (0.5, height))
        for entry, x, y, _ in stable:
            # 端元的位置已经有顶点符号（Al/Ni/Ti），再标一次会叠字
            if any(abs(x - cx) < 1e-9 and abs(y - cy) < 1e-9 for cx, cy in corners):
                continue
            axes.annotate(
                entry.label,
                (x, y),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=7.5,
                color="#111111",
                zorder=5,
            )

    target_entry = next((entry for entry in entries if entry.label == target), None)
    if (
        target
        and target_entry is not None
        and target_entry.formation_energy_per_atom_ev is not None
    ):
        fraction_second = _element_fraction(target_entry.composition, second)
        fraction_third = _element_fraction(target_entry.composition, third)
        axes.scatter(
            [fraction_second + fraction_third / 2.0],
            [fraction_third * height],
            s=190,
            facecolors="none",
            edgecolors="#d62728",
            linewidths=1.6,
            zorder=6,
            label=f"目标 {target}",
        )

    axes.annotate(
        f"{first}",
        (0.0, 0.0),
        textcoords="offset points",
        xytext=(-16, -16),
        fontsize=12,
        fontweight="bold",
    )
    axes.annotate(
        f"{second}",
        (1.0, 0.0),
        textcoords="offset points",
        xytext=(10, -16),
        fontsize=12,
        fontweight="bold",
    )
    axes.annotate(
        f"{third}",
        (0.5, height),
        textcoords="offset points",
        xytext=(0, 12),
        ha="center",
        fontsize=12,
        fontweight="bold",
    )
    axes.set_xlim(-0.12, 1.12)
    axes.set_ylim(-0.20, height + 0.10)
    axes.set_aspect("equal")
    axes.axis("off")

    base_title = title or f"{first}–{second}–{third} 三元形成能（三角投影）"
    if target:
        if target_entry is None:
            base_title += f"（目标 {target} 不在数据中）"
        else:
            above = target_entry.energy_above_hull_ev_per_atom
            detail = f"{above:.3f} eV/atom" if above is not None else "未知"
            base_title += f"（目标 {target}：E_above_hull = {detail}）"
    axes.set_title(base_title, fontsize=11)

    caption = f"共 {len(entries)} 个条目、颜色 = 形成能；稳定 {len(stable)} 个"
    if missing:
        caption += f"；{missing} 个条目缺少形成能，未画点"
    compositions = [entry.composition for entry, _, _, _ in points]
    duplicated = len({tuple(sorted(comp.items())) for comp in compositions}) < len(compositions)
    if duplicated:
        caption += "；有同成分条目，三角投影上会重叠（需看表区分）"
    caption += '\n三角投影：顶点为端元；凸包在三维，图上不画"面"（定量分解看 stability hull 表）'
    axes.text(
        0.02,
        -0.02,
        caption,
        transform=axes.transAxes,
        fontsize=7.5,
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8, "edgecolor": "0.8"},
    )
    axes.legend(loc="upper right", fontsize=8, frameon=False)
    _save_figure(figure, output, dpi=dpi, tight=False)
    plt.close(figure)
    return output


def _binary_elements(entries: Sequence[HullEntry]) -> tuple[str, str]:
    """取二元体系的两种元素（按元素符号排序）；不是两种就报错。"""
    elements = _composition_elements(entries)
    if len(elements) != 2:
        raise ValueError(f"凸包图当前只支持二元/三元体系，得到 {len(elements)} 种元素：{elements}")
    first, second = elements
    return first, second


def _element_fraction(composition: dict[str, float], symbol: str) -> float:
    """某元素在成分里的原子分数（0→1）。"""
    total = sum(float(count) for count in composition.values())
    if total <= 0.0:
        raise ValueError("条目的成分总数为零：无法确定凸包图的成分轴")
    return float(composition.get(symbol, 0.0)) / total


def _hull_energy_at(
    knots_x: Sequence[float], knots_y: Sequence[float], fraction: float
) -> float | None:
    """凸包折线在给定成分处的能量（线性插值）；没有凸包节点时返回 ``None``。"""
    if not knots_x:
        return None
    if fraction <= knots_x[0]:
        return knots_y[0]
    if fraction >= knots_x[-1]:
        return knots_y[-1]
    for index in range(1, len(knots_x)):
        if fraction <= knots_x[index]:
            left_x, right_x = knots_x[index - 1], knots_x[index]
            left_y, right_y = knots_y[index - 1], knots_y[index]
            width = right_x - left_x
            if width <= 1e-12:
                return min(left_y, right_y)
            weight = (fraction - left_x) / width
            return left_y + weight * (right_y - left_y)
    return knots_y[-1]


def _fermi_axis_max(band_gap_ev: float | None, e_fermi_max_ev: float | None) -> float:
    """决定缺陷跃迁能级图的横轴上限：显式上限优先，否则用带隙。"""
    if e_fermi_max_ev is not None:
        value = float(e_fermi_max_ev)
    elif band_gap_ev is not None:
        value = float(band_gap_ev)
    else:
        raise ValueError(
            "既没有带隙（band_gap_ev）也没有 e_fermi_max_ev："
            "缺陷跃迁能级图必须知道横轴范围，否则无法判断能级是否落在带隙内"
        )
    if value <= 0.0:
        raise ValueError(f"费米能范围必须为正，得到 {value!r} eV（带隙为 0 时没有可画的窗口）")
    return value


# ---------------------------------------------------------------------------
# 声子出图（色散 / DOS / 热学）
# ---------------------------------------------------------------------------

#: 实频（正频）与虚频（负频）的颜色。虚频必须与实频**视觉上可区分**：
#: 用 ``abs()`` 把负频折成正的会掩盖"结构不稳定"这个结论。
_PHONON_REAL_COLOR = "#1f77b4"
_PHONON_IMAGINARY_COLOR = "#d62728"

#: LaTeX 写法的常见高对称点 → Unicode 希腊字母（``\\Gamma`` → ``Γ``）。
_GREEK_MARKERS = {
    "Alpha": "Α",
    "Beta": "Β",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Epsilon": "Ε",
    "Zeta": "Ζ",
    "Eta": "Η",
    "Theta": "Θ",
    "Iota": "Ι",
    "Kappa": "Κ",
    "Lambda": "Λ",
    "Mu": "Μ",
    "Nu": "Ν",
    "Xi": "Ξ",
    "Omicron": "Ο",
    "Pi": "Π",
    "Rho": "Ρ",
    "Sigma": "Σ",
    "Tau": "Τ",
    "Upsilon": "Υ",
    "Phi": "Φ",
    "Chi": "Χ",
    "Psi": "Ψ",
    "Omega": "Ω",
}


def plot_phonon_dispersion(
    path: str | Path,
    *,
    distances: Sequence[float],
    frequencies: Sequence[Sequence[float]],
    markers: Sequence[tuple[str, float]],
    title: str = "",
    dos: tuple[Sequence[float], Sequence[float]] | None = None,
    thermal: tuple[Sequence[float], Sequence[float], Sequence[float]] | None = None,
) -> Path:
    """声子色散（左）+ 可选 DOS（中）+ 可选热学（右）三联图。

    参数口径：

    * ``distances``：路径上每个 q 点的**累计距离**（Å⁻¹）。横轴用它而不是 q 序号，
      否则不同路径段的长度差会被抹平，读图的人会误判"哪里色散更陡"。
    * ``frequencies``：``(n_qpoints, n_branches)``，单位 THz；**负值表示虚频**。
      这里绝不取 ``abs()``：负频单独用红色画在 ``f = 0`` 下方，并在图例里写明
      ``imaginary modes``。把虚频折成正的等于把"结构不稳定"从图上抹掉。
    * ``markers``：``[(标签, 距离)]``；刻度放在这些距离处，标签支持 ``\\Gamma`` 这类
      LaTeX 写法（转成 ``Γ``），每个高对称点画一条细点线。
    * ``dos``：``(频率网格, dos)``；给了就并排画 DOS。DOS 面板与色散**共享纵轴**
      （频率），且只画实频（>0）部分——虚频没有态密度的物理定义。
    * ``thermal``：``(温度 K, Cv, F kJ/mol)``；给了就再并排一个热学面板：
      左轴 Cv、右轴 F，单位不同所以用 ``twinx``，不把两条线塞进同一根轴。

    返回值是写入的 ``Path``；输入为空、行数不一致等用法错误抛 ``ValueError``。
    文件扩展名不合法时让 matplotlib 自己抛（这里不 try/except，避免吞掉真实错误）。
    """
    import numpy as np

    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    q_distances = np.asarray(_nonempty_float_list(distances, "distances"), dtype=float)
    try:
        branch_frequencies = np.asarray(list(frequencies), dtype=float)
    except ValueError as error:
        raise ValueError(f"frequencies 不是规则的二维数值序列：{error}") from error
    if branch_frequencies.size == 0:
        raise ValueError("frequencies 为空：没有声子频率可画")
    if branch_frequencies.ndim != 2:
        raise ValueError(
            "frequencies 必须是 (n_qpoints, n_branches) 的二维序列，"
            f"得到 {branch_frequencies.ndim} 维"
        )
    if branch_frequencies.shape[0] != q_distances.size:
        raise ValueError(
            f"frequencies 行数（{branch_frequencies.shape[0]}）与 distances 长度"
            f"（{q_distances.size}）不一致：每个 q 点必须对应一行频率"
        )
    if branch_frequencies.shape[1] == 0:
        raise ValueError("frequencies 的每个 q 点没有任何分支（n_branches = 0）")

    marker_items = [(str(label), float(distance)) for label, distance in markers]
    if not marker_items:
        raise ValueError("markers 为空：至少需要一个高对称点的 (标签, 距离)")

    dos_curve: tuple[np.ndarray, np.ndarray] | None = None
    if dos is not None:
        dos_frequencies = np.asarray(_nonempty_float_list(dos[0], "dos 的频率网格"), dtype=float)
        dos_values = np.asarray(_nonempty_float_list(dos[1], "dos 的态密度"), dtype=float)
        if dos_frequencies.size != dos_values.size:
            raise ValueError(
                "dos 的频率网格与态密度长度必须一致，"
                f"得到 {dos_frequencies.size} 与 {dos_values.size}"
            )
        dos_curve = (dos_frequencies, dos_values)

    thermal_curves: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if thermal is not None:
        thermal_temperature = np.asarray(
            _nonempty_float_list(thermal[0], "thermal 的温度数组"), dtype=float
        )
        thermal_capacity = np.asarray(
            _nonempty_float_list(thermal[1], "thermal 的热容数组"), dtype=float
        )
        thermal_free_energy = np.asarray(
            _nonempty_float_list(thermal[2], "thermal 的自由能数组"), dtype=float
        )
        if not (thermal_temperature.size == thermal_capacity.size == thermal_free_energy.size):
            raise ValueError(
                "thermal 的温度、热容、自由能长度必须一致，得到 "
                f"{thermal_temperature.size}、{thermal_capacity.size}、"
                f"{thermal_free_energy.size}"
            )
        thermal_curves = (thermal_temperature, thermal_capacity, thermal_free_energy)

    panel_count = 1 + int(dos_curve is not None) + int(thermal_curves is not None)
    figure = plt.figure(figsize=({1: 7.6, 2: 10.8, 3: 14.0}[panel_count], 4.8))
    axes_dispersion = figure.add_subplot(1, panel_count, 1)

    # 色散：按正负号切段，过零点插值——这样红色（虚频）与蓝色（实频）在
    # f = 0 处真正接上，而不是在符号翻转处留下一个 q 间隔的空洞。
    positive_seen = False
    imaginary_seen = False
    for branch in branch_frequencies.T:
        x_values = q_distances.tolist()
        y_values = [float(value) for value in branch]
        for segment_x, segment_y, sign in _sign_segments(x_values, y_values):
            if sign < 0:
                label = None if imaginary_seen else "imaginary modes"
                imaginary_seen = True
                color = _PHONON_IMAGINARY_COLOR
            else:
                label = None if positive_seen else "real modes"
                positive_seen = True
                color = _PHONON_REAL_COLOR
            axes_dispersion.plot(
                segment_x,
                segment_y,
                color=color,
                linewidth=0.8,
                label=label,
                marker="o" if len(segment_x) == 1 else None,
                markersize=2.5,
                zorder=3,
            )

    # 零频参考线：虚频在它下方，不设 bottom=0 的硬下限。
    axes_dispersion.axhline(0.0, color="0.55", linewidth=0.8, linestyle="--", zorder=1)
    for _, distance in marker_items:
        axes_dispersion.axvline(
            distance,
            color="0.7",
            linestyle=":",
            linewidth=0.7,
            alpha=0.5,
            zorder=0,
        )
    axes_dispersion.set_xticks([distance for _, distance in marker_items])
    axes_dispersion.set_xticklabels([_marker_label(label) for label, _ in marker_items])

    marker_distances = [distance for _, distance in marker_items]
    x_low = min(float(q_distances.min()), min(marker_distances))
    x_high = max(float(q_distances.max()), max(marker_distances))
    if x_high - x_low <= 1e-12:
        x_low -= 0.5
        x_high += 0.5
    axes_dispersion.set_xlim(x_low, x_high)

    low = float(branch_frequencies.min())
    high = max(float(branch_frequencies.max()), 0.0)
    if dos_curve is not None:
        real_dos_frequencies = dos_curve[0][dos_curve[0] > 0.0]
        if real_dos_frequencies.size:
            high = max(high, float(real_dos_frequencies.max()))
    if low < 0.0:
        span = max(high - low, 1.0)
        axes_dispersion.set_ylim(low - 0.06 * span, high + 0.06 * span)
    else:
        axes_dispersion.set_ylim(0.0, max(high, 1.0) * 1.08)

    axes_dispersion.set_ylabel("Frequency (THz)")
    axes_dispersion.set_title("Phonon dispersion", fontsize=9)
    axes_dispersion.tick_params(labelsize=8)
    axes_dispersion.legend(loc="best", fontsize=8, frameon=False)

    axes_dos = None
    if dos_curve is not None:
        axes_dos = figure.add_subplot(1, panel_count, 2, sharey=axes_dispersion)  # 频率轴与色散共用
        # 只画实频：负频不是"负的态密度"，而是没有定义的振子。
        real_mask = dos_curve[0] > 0.0
        if bool(real_mask.any()):
            axes_dos.plot(
                dos_curve[1][real_mask],
                dos_curve[0][real_mask],
                color="#2ca02c",
                linewidth=1.0,
            )
        axes_dos.set_xlabel("DOS (states/THz)", fontsize=9)
        axes_dos.set_title("Phonon DOS", fontsize=9)
        axes_dos.tick_params(axis="x", labelsize=8)
        axes_dos.tick_params(axis="y", labelleft=False)

    if thermal_curves is not None:
        thermal_axis = 3 if dos_curve is not None else 2
        axes_thermal = figure.add_subplot(1, panel_count, thermal_axis)
        temperature, capacity, free_energy = thermal_curves
        capacity_line = axes_thermal.plot(
            temperature,
            capacity,
            color=_PHONON_REAL_COLOR,
            linewidth=1.4,
            marker="o",
            markersize=3.0,
            label="Cv",
        )[0]
        axes_thermal.set_xlabel("Temperature (K)", fontsize=9)
        axes_thermal.set_ylabel("Cv (J mol$^{-1}$ K$^{-1}$)", color=_PHONON_REAL_COLOR, fontsize=9)
        axes_thermal.tick_params(axis="x", labelsize=8)
        axes_thermal.tick_params(axis="y", labelsize=8, colors=_PHONON_REAL_COLOR)
        axes_thermal.set_title("Thermal properties", fontsize=9)
        axes_free_energy = axes_thermal.twinx()
        free_energy_line = axes_free_energy.plot(
            temperature,
            free_energy,
            color=_PHONON_IMAGINARY_COLOR,
            linewidth=1.4,
            linestyle="--",
            marker="s",
            markersize=3.0,
            label="F",
        )[0]
        axes_free_energy.set_ylabel("F (kJ mol$^{-1}$)", color=_PHONON_IMAGINARY_COLOR, fontsize=9)
        axes_free_energy.tick_params(axis="y", labelsize=8, colors=_PHONON_IMAGINARY_COLOR)
        axes_thermal.legend(
            handles=[capacity_line, free_energy_line],
            labels=["Cv", "F"],
            loc="best",
            fontsize=8,
            frameon=False,
        )

    if title:
        figure.suptitle(title, fontsize=11)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, _RECT_TITLE_TOP_4PCT))
    else:
        figure.tight_layout()
    _save_figure(figure, target)
    plt.close(figure)
    return target


def plot_phonon_thermal(
    path: str | Path,
    *,
    temperatures_k: Sequence[float],
    cv_j_per_mol_atom_k: Sequence[float],
    free_energy_kj_per_mol_cell: Sequence[float],
    entropy_j_per_mol_cell_k: Sequence[float] | None = None,
    title: str = "",
) -> Path:
    """热学量随温度变化：Cv（左轴）与 F/S（右轴）。

    单位口径与 :mod:`assayer.analysis.phonon_thermal` 一致：Cv 是每摩尔原子
    J/(mol·K)（高温极限 3R），F 是每摩尔原胞 kJ/mol，S 是每摩尔原胞
    J/(mol·K)。F 与 S 的单位不同，所以画在**两根独立的右轴**上（S 的轴向外
    偏移），不把两条曲线塞进同一根轴——那样刻度对谁都不准。

    ``entropy_j_per_mol_cell_k=None`` 时只画 Cv 与 F（常见用法）；给了就额外
    校验长度并画 S。单点温度也允许（用标记点显示）。
    """
    import numpy as np

    plt = _load_pyplot()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    temperature = np.asarray(_nonempty_float_list(temperatures_k, "temperatures_k"), dtype=float)
    capacity = np.asarray(
        _nonempty_float_list(cv_j_per_mol_atom_k, "cv_j_per_mol_atom_k"), dtype=float
    )
    free_energy = np.asarray(
        _nonempty_float_list(free_energy_kj_per_mol_cell, "free_energy_kj_per_mol_cell"),
        dtype=float,
    )
    if not (temperature.size == capacity.size == free_energy.size):
        raise ValueError(
            "temperatures_k、cv_j_per_mol_atom_k、free_energy_kj_per_mol_cell "
            f"的长度必须一致，得到 {temperature.size}、{capacity.size}、{free_energy.size}"
        )

    entropy: np.ndarray | None = None
    if entropy_j_per_mol_cell_k is not None:
        entropy = np.asarray(
            _nonempty_float_list(entropy_j_per_mol_cell_k, "entropy_j_per_mol_cell_k"),
            dtype=float,
        )
        if entropy.size != temperature.size:
            raise ValueError(
                "entropy_j_per_mol_cell_k 与 temperatures_k 长度必须一致，"
                f"得到 {entropy.size} 与 {temperature.size}"
            )

    figure, axes_capacity = plt.subplots(figsize=(8.2 if entropy is not None else 7.6, 5.0))
    capacity_line = axes_capacity.plot(
        temperature,
        capacity,
        color=_PHONON_REAL_COLOR,
        linewidth=1.5,
        marker="o",
        markersize=3.5,
        label="Cv",
    )[0]
    axes_capacity.set_xlabel("Temperature (K)")
    axes_capacity.set_ylabel("Cv (J mol$^{-1}$ K$^{-1}$)", color=_PHONON_REAL_COLOR)
    axes_capacity.tick_params(axis="y", colors=_PHONON_REAL_COLOR)
    axes_capacity.set_title("Phonon thermal properties", fontsize=10)

    axes_free_energy = axes_capacity.twinx()
    free_energy_line = axes_free_energy.plot(
        temperature,
        free_energy,
        color=_PHONON_IMAGINARY_COLOR,
        linewidth=1.5,
        linestyle="--",
        marker="s",
        markersize=3.5,
        label="F",
    )[0]
    axes_free_energy.set_ylabel("F (kJ mol$^{-1}$)", color=_PHONON_IMAGINARY_COLOR)
    axes_free_energy.tick_params(axis="y", colors=_PHONON_IMAGINARY_COLOR)

    handles = [capacity_line, free_energy_line]
    labels = ["Cv", "F"]
    if entropy is not None:
        axes_entropy = axes_free_energy.twinx()
        axes_entropy.spines["right"].set_position(("axes", 1.12))
        entropy_line = axes_entropy.plot(
            temperature,
            entropy,
            color="#2ca02c",
            linewidth=1.3,
            linestyle=":",
            marker="^",
            markersize=3.2,
            label="S",
        )[0]
        axes_entropy.set_ylabel("S (J mol$^{-1}$ K$^{-1}$)", color="#2ca02c")
        axes_entropy.tick_params(axis="y", colors="#2ca02c")
        handles.append(entropy_line)
        labels.append("S")

    axes_capacity.legend(handles=handles, labels=labels, loc="best", fontsize=8, frameon=False)

    if title:
        figure.suptitle(title, fontsize=11)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, _RECT_TITLE_TOP_4PCT))
    else:
        figure.tight_layout()
    _save_figure(figure, output)
    plt.close(figure)
    return output


def plot_optics(
    path: str | Path,
    *,
    energies: Sequence[float],
    eps1: Sequence[float],
    eps2: Sequence[float],
    title: str = "",
    absorption: Sequence[float] | None = None,
    refractive: Sequence[float] | None = None,
    extinction: Sequence[float] | None = None,
    reflectivity: Sequence[float] | None = None,
    scissor: tuple[float, Sequence[float], Sequence[float]] | None = None,
    gap: Sequence[tuple[str, float]] | None = None,
    onset: float | None = None,
    f_sum_target: float | None = None,
    energy_range: tuple[float, float] | None = None,
) -> Path:
    """介电函数三联图：ε₁/ε₂（左）+ n/k/R（中）+ α 与 f 求和（右）。

    参数口径：

    * ``eps1``/``eps2``：**同一口径**（density-density）的实部与虚部，单位无量纲。
      这里不取绝对值、不平移零点：ε₁ 过零是物理（等离激元附近），藏起来就读不出
      "为什么反射率在那里出现一个峰"。
    * ``scissor``：``(Δ, ε₁', ε₂')``；给了就把剪刀修正后的谱用虚线叠在同一张面板上。
      不把修正后的谱单独画一张图——要看的是"吸收边平移了多少"，这只有叠在一起才看得见。
    * ``gap``/``onset``：竖线标记（直接带隙、基本带隙、参考带隙、ε₂ 起点）。
      直接带隙与基本带隙**必须分开标**：间接带隙材料的这两条线差 1 eV 以上，
      合成一条会让人以为计算错了。
    * ``absorption``：吸收系数（cm⁻¹），**对数纵轴**——它跨 6 个数量级；线性轴上
      吸收边会被压成一条贴着零的直线。
    * ``f_sum_target``：``π/2·ω_p²``（eV²）；给了就在第三面板画累计 ∫ωε₂dω 与目标线，
      空带够不够一眼可见。
    * ``energy_range``：横轴窗口。**默认只画 0–20 eV**：VASP 的网格一直铺到 80 eV，
      全画会把所有结构压进左边十分之一的宽度里。

    返回值是写入的 ``Path``；输入长度不一致、能量不是递增等用法错误抛 ``ValueError``。
    """
    import numpy as np

    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    energy = np.asarray(_nonempty_float_list(energies, "energies"), dtype=float)
    real_part = np.asarray(_nonempty_float_list(eps1, "eps1"), dtype=float)
    imag_part = np.asarray(_nonempty_float_list(eps2, "eps2"), dtype=float)
    if not (energy.size == real_part.size == imag_part.size):
        raise ValueError(
            f"能量（{energy.size}）、ε₁（{real_part.size}）、ε₂（{imag_part.size}）长度必须一致"
        )
    if energy.size > 2 and np.any(np.diff(energy) <= 0.0):
        raise ValueError("energies 必须严格递增")

    derived: dict[str, np.ndarray] = {}
    for name, values in (
        ("absorption", absorption),
        ("refractive", refractive),
        ("extinction", extinction),
        ("reflectivity", reflectivity),
    ):
        if values is None:
            continue
        array = np.asarray(_nonempty_float_list(values, name), dtype=float)
        if array.size != energy.size:
            raise ValueError(f"{name} 有 {array.size} 个值，与能量网格 {energy.size} 不一致")
        derived[name] = array

    scissor_curve: tuple[float, np.ndarray, np.ndarray] | None = None
    if scissor is not None:
        delta, shifted_real, shifted_imag = scissor
        new_real = np.asarray(_nonempty_float_list(shifted_real, "scissor 的 ε₁"), dtype=float)
        new_imag = np.asarray(_nonempty_float_list(shifted_imag, "scissor 的 ε₂"), dtype=float)
        if new_real.size != energy.size or new_imag.size != energy.size:
            raise ValueError("剪刀修正后的 ε₁/ε₂ 必须与能量网格等长")
        scissor_curve = (float(delta), new_real, new_imag)

    markers = [(str(label), float(value)) for label, value in (gap or ())]
    if onset is not None:
        markers.append(("ε₂ 起点", float(onset)))

    figure = plt.figure(figsize=(14.4, 4.6))
    axes_eps = figure.add_subplot(1, 3, 1)
    axes_nk = figure.add_subplot(1, 3, 2)
    axes_alpha = figure.add_subplot(1, 3, 3)

    # ── 面板 1：ε₁ / ε₂ ──
    axes_eps.plot(energy, real_part, color="#1f77b4", linewidth=1.3, label=r"$\epsilon_1$ (real)")
    axes_eps.plot(energy, imag_part, color="#d62728", linewidth=1.3, label=r"$\epsilon_2$ (imag)")
    if scissor_curve is not None:
        delta, new_real, new_imag = scissor_curve
        axes_eps.plot(
            energy,
            new_real,
            color="#1f77b4",
            linewidth=1.0,
            linestyle="--",
            alpha=0.7,
            label=rf"$\epsilon_1$（剪刀 {delta:+.2f} eV）",
        )
        axes_eps.plot(
            energy,
            new_imag,
            color="#d62728",
            linewidth=1.0,
            linestyle="--",
            alpha=0.7,
            label=rf"$\epsilon_2$（剪刀 {delta:+.2f} eV）",
        )
    axes_eps.axhline(0.0, color="0.4", linewidth=0.7)
    axes_eps.set_xlabel("E (eV)")
    axes_eps.set_ylabel(r"$\epsilon$")
    axes_eps.set_title("介电函数（independent particle）")
    axes_eps.grid(alpha=0.25)

    # ── 面板 2：n / k / R ──
    if "refractive" in derived or "extinction" in derived:
        if "refractive" in derived:
            axes_nk.plot(energy, derived["refractive"], color="#2ca02c", label="n")
        if "extinction" in derived:
            axes_nk.plot(energy, derived["extinction"], color="#9467bd", label="k")
        axes_nk.set_xlabel("E (eV)")
        axes_nk.set_ylabel("n, k")
        axes_nk.set_title("折射率与消光系数")
    if "reflectivity" in derived:
        twin = axes_nk.twinx()
        twin.plot(energy, derived["reflectivity"], color="#8c564b", linewidth=1.0, label="R")
        twin.set_ylabel("R")
        twin.set_ylim(0.0, 1.0)
        lines, labels = axes_nk.get_legend_handles_labels()
        lines2, labels2 = twin.get_legend_handles_labels()
        axes_nk.legend(lines + lines2, labels + labels2, loc="upper right", fontsize=8)
    elif axes_nk.get_legend_handles_labels()[0]:
        axes_nk.legend(loc="upper right", fontsize=8)
    axes_nk.grid(alpha=0.25)

    # ── 面板 3：α（对数）+ 累计 f 求和 ──
    if "absorption" in derived:
        alpha = np.where(derived["absorption"] > 0.0, derived["absorption"], np.nan)
        axes_alpha.plot(energy, alpha, color="#ff7f0e", linewidth=1.2, label=r"$\alpha$")
        axes_alpha.set_yscale("log")
        axes_alpha.set_ylabel(r"$\alpha$ (cm$^{-1}$)")
    axes_alpha.set_xlabel("E (eV)")
    axes_alpha.set_title("吸收系数与 f 求和")
    if f_sum_target is not None:
        cumulative = np.concatenate(
            (
                [0.0],
                np.cumsum(
                    0.5
                    * (energy[1:] * imag_part[1:] + energy[:-1] * imag_part[:-1])
                    * np.diff(energy)
                ),
            )
        )
        twin_alpha = axes_alpha.twinx()
        twin_alpha.plot(
            energy, cumulative, color="#17becf", linewidth=1.1, label=r"$\int \omega\,\epsilon_2$"
        )
        twin_alpha.axhline(float(f_sum_target), color="#7f7f7f", linestyle=":", linewidth=1.0)
        twin_alpha.set_ylabel(r"$\int \omega\,\epsilon_2\,d\omega$ (eV$^2$)")
        lines, labels = axes_alpha.get_legend_handles_labels()
        lines2, labels2 = twin_alpha.get_legend_handles_labels()
        axes_alpha.legend(lines + lines2, labels + labels2, loc="upper left", fontsize=8)
    elif axes_alpha.get_legend_handles_labels()[0]:
        axes_alpha.legend(loc="upper left", fontsize=8)
    axes_alpha.grid(alpha=0.25, which="both")

    # 横轴窗口：默认 0–20 eV（VASP 的网格铺到 80 eV，全画会把结构压扁）
    low = float(energy[0])
    high = float(energy[-1])
    if energy_range is not None:
        low, high = float(energy_range[0]), float(energy_range[1])
    else:
        high = min(20.0, high)
    for axes in (axes_eps, axes_nk, axes_alpha):
        axes.set_xlim(low, high)
    # 竖线的**标签只进第一面板图例**：五条线挤在 0.5–3.5 eV 之间，
    # 旋转 90° 的文字会互相盖住（实测过），图例是唯一读得清的位置。
    for label, value in markers:
        if not low <= value <= high:
            continue
        axes_eps.axvline(
            value,
            color="0.35",
            linestyle="-.",
            linewidth=0.8,
            alpha=0.8,
            label=f"{_marker_label(label)} {value:.2f} eV",
        )
        for axes in (axes_nk, axes_alpha):
            axes.axvline(value, color="0.35", linestyle="-.", linewidth=0.8, alpha=0.8)
    axes_eps.legend(loc="upper right", fontsize=7.5, ncol=2)

    if title:
        figure.suptitle(title)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, _RECT_TITLE_TOP_6PCT))
    else:
        figure.tight_layout()
    _save_figure(figure, target)
    plt.close(figure)
    return target


def _nonempty_float_list(values: Sequence[float], name: str) -> list[float]:
    """把输入转成 ``float`` 列表；空序列报 ``ValueError`` 并指明是哪一项。"""
    items = [float(value) for value in values]
    if not items:
        raise ValueError(f"{name} 为空：需要至少一个数值")
    return items


def _marker_label(label: str) -> str:
    """高对称点/标记标签：``\\Gamma`` 与 Unicode 希腊字母/下标都转成 matplotlib 能画的写法。

    **为什么要转下标**：``ε₂`` 的 U+2082 不在中文字体（雅黑）里，直接画会变成
    方框（实测）。mathtext 走自己的字体，永远有这些字形。
    """
    text = label.strip()
    if len(text) >= 2 and text.startswith("$") and text.endswith("$"):
        text = text[1:-1]
    # 先转 Unicode 符号（ε₂ 之类），再转 \Gamma 这种 LaTeX 名字——
    # 反过来会把刚生成的 "Δ" 又包成 "$\Delta$"（实测踩过）。
    for raw, mathtext in (
        ("ε₁", r"$\epsilon_1$"),
        ("ε₂", r"$\epsilon_2$"),
        ("ε∞", r"$\epsilon_\infty$"),
        ("ε", r"$\epsilon$"),
        ("α", r"$\alpha$"),
        ("Δ", r"$\Delta$"),
        ("ω", r"$\omega$"),
        ("₂", "$_2$"),
        ("₁", "$_1$"),
    ):
        text = text.replace(raw, mathtext)
    for name, symbol in _GREEK_MARKERS.items():
        text = text.replace(f"\\{name}", symbol)
    return text


def _sign_segments(
    x_values: Sequence[float], y_values: Sequence[float]
) -> list[tuple[list[float], list[float], int]]:
    """把一条曲线按正负号切成连续段，并在过零点插值。

    返回 ``[(x 段, y 段, 符号)]``，符号 ``-1`` 表示虚频段、``1`` 表示实频段。
    在过零点插入一个 ``y = 0`` 的采样点，红色与蓝色线段才会在 ``f = 0`` 处
    接上；否则符号翻转处会少掉一个 q 间隔，看起来像"数据缺失"。
    """
    xs = [float(value) for value in x_values]
    ys = [float(value) for value in y_values]
    if not xs or len(xs) != len(ys):
        raise ValueError("色散曲线的横纵坐标长度不一致，无法按正负号切段")

    split_x = [xs[0]]
    split_y = [ys[0]]
    for index in range(1, len(xs)):
        previous, current = ys[index - 1], ys[index]
        if previous != 0.0 and current != 0.0 and (previous > 0.0) != (current > 0.0):
            weight = previous / (previous - current)
            split_x.append(xs[index - 1] + weight * (xs[index] - xs[index - 1]))
            split_y.append(0.0)
        split_x.append(xs[index])
        split_y.append(ys[index])

    # 恰好为 0 的点跟随前一段的符号，避免零值把一条曲线劈成很多碎片。
    signs: list[int] = []
    last_sign = 1
    for value in split_y:
        sign = 1 if value > 0.0 else (-1 if value < 0.0 else last_sign)
        signs.append(sign)
        last_sign = sign

    segments: list[tuple[list[float], list[float], int]] = []
    start = 0
    current_sign = signs[0]
    for index in range(1, len(signs)):
        if signs[index] != signs[index - 1]:
            # 交叉点（index - 1）同时属于前后两段，下一段从它开始才不断线。
            segments.append((split_x[start:index], split_y[start:index], current_sign))
            start = index - 1
            current_sign = signs[index]
    segments.append((split_x[start:], split_y[start:], current_sign))
    return segments


def plot_magnetism(
    path: str | Path,
    *,
    directions: Sequence[tuple[str, float, float]],
    title: str = "",
    fit: tuple[float, float | None, Sequence[float]] | None = None,
    mae_mev_per_atom: float | None = None,
    noise_mev_per_atom: float | None = None,
    site_moments: Sequence[float] | None = None,
    orbitals: dict[str, float] | None = None,
    spin_profile: tuple[Sequence[float], Sequence[float]] | None = None,
    profile_axis: int = 2,
) -> Path:
    """磁性三联图：各向异性能 E(θ) + 位点磁矩分解 + 平面平均自旋密度。

    参数口径：

    * ``directions``：``(作业名, θ 度, ΔE meV/原子)``，ΔE 相对**易轴**。
      θ 是与参考轴（默认 c 轴）的夹角——0° 不一定是易轴，Co 的易轴在 0°，
      但立方 Fe 的易轴可以是任意 ⟨100⟩；把 θ 画出来才看得出"扫描是不是真的转了"。
    * ``fit``：``(K₁, K₂, 参考轴)``，给了就叠上 ``E(θ) = K₁sin²θ + K₂sin⁴θ`` 曲线。
      两个方向只能定 K₁，此时曲线只是"两个点的插值"，别当成独立验证。
    * ``site_moments``/``orbitals``：逐位点磁矩与轨道分解（s/p/d/f 汇总）。
      两者都有时画堆叠柱，否则只画位点总量。
    * ``spin_profile``：``(坐标, 磁化密度)``，已是 μB/Å³。

    与光学那套图一样：输入不合法抛 ``ValueError``，成功返回写入的 ``Path``。
    """
    import numpy as np

    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if spin_profile is not None and (not spin_profile[0] or not spin_profile[1]):
        raise ValueError("spin_profile 给了就必须有数据（坐标与值都不能为空）")
    panels = 1 + (1 if site_moments else 0) + (1 if spin_profile else 0)
    figure = plt.figure(figsize=(5.0 * panels, 4.4))
    index = 1

    # ── 面板 1：E(θ) ──
    axes = figure.add_subplot(1, panels, index)
    index += 1
    points = [(str(label), float(theta), float(delta)) for label, theta, delta in directions]
    if points:
        thetas = np.array([point[1] for point in points], dtype=float)
        deltas = np.array([point[2] for point in points], dtype=float)
        axes.scatter(thetas, deltas, s=42, color="#d62728", zorder=3, label="计算")
        # 同一角度的重复作业（换 SAXIS 的第二条数值路径）只标一次：
        # 逐点标名字会把重叠的点标成好几层字，读出来还以为是不同的方向
        grouped: dict[float, list[str]] = {}
        for label, theta, _ in points:
            grouped.setdefault(round(theta, 1), []).append(label)
        span = float(deltas.max() - deltas.min()) or 1.0
        for theta, labels in sorted(grouped.items()):
            at = thetas == theta
            delta = float(deltas[at].mean()) if np.any(at) else 0.0
            text = labels[0] if len(labels) == 1 else f"θ={theta:g}° ×{len(labels)}"
            axes.annotate(
                text,
                (theta, delta),
                textcoords="offset points",
                xytext=(8, 6),
                fontsize=7,
                ha="left" if theta < 60 else "right",
                va="bottom",
            )
        axes.set_ylim(float(deltas.min()) - 0.25 * span, float(deltas.max()) + 0.45 * span)
        if fit is not None:
            k1, k2, _ = fit
            grid = np.linspace(0.0, 90.0, 181)
            radians = np.radians(grid)
            curve = k1 * np.sin(radians) ** 2
            if k2 is not None:
                curve = curve + k2 * np.sin(radians) ** 4
            # 数据是按"该网格的易轴 = 0"给的，而 K₁ 的定义含绝对零点 ⇒ 把曲线
            # 平移到自己的最小值。不然 K₁<0（易轴在 90°）时曲线会掉到负值，
            # 看图的人会以为算出了负的各向异性能（实测 Co 的 1152 点就是这样）。
            curve = curve - float(curve.min())
            axes.plot(grid, curve, color="#1f77b4", linewidth=1.2, label="单轴拟合")
        axes.set_xticks([0.0, 45.0, 90.0])
        axes.set_xlim(-5.0, 95.0)
        axes.axhline(0.0, color="0.6", linewidth=0.7)
    else:
        axes.text(0.5, 0.5, "只有一个方向，未做方向扫描", ha="center", va="center", fontsize=9)
        axes.set_xticks([])
        axes.set_yticks([])
    axes.set_xlabel(r"$\theta$ vs 参考轴 (°)")
    axes.set_ylabel(r"$\Delta E$ (meV/atom)")
    axes.set_title("磁晶各向异性能")
    if mae_mev_per_atom is not None:
        caption = f"MAE = {mae_mev_per_atom:.4f} meV/atom"
        if noise_mev_per_atom is not None:
            caption += f"\n噪声地板 ≈ {noise_mev_per_atom:.4f}"
        axes.text(
            0.02,
            0.98,
            caption,
            transform=axes.transAxes,
            va="top",
            fontsize=8,
            color="0.25",
        )
    axes.grid(alpha=0.25)
    if points and axes.get_legend_handles_labels()[0]:
        axes.legend(loc="lower right", fontsize=8)

    # ── 面板 2：位点磁矩（含轨道分解）──
    if site_moments:
        axes_site = figure.add_subplot(1, panels, index)
        index += 1
        sites = np.arange(1, len(site_moments) + 1)
        moments = np.array([float(value) for value in site_moments], dtype=float)
        # 只画**逐位点总量**：OUTCAR 的 s/p/d/f 只有"原胞合计"这一行，没有逐位点的
        # 分通道值。按总量比例堆叠到每个位点上会画出一张"看起来像分解、其实不是"
        # 的图（各柱一模一样），所以轨道分解改成文字标注。
        axes_site.bar(sites, moments, color="#1f77b4", width=0.66)
        axes_site.set_xlabel("离子")
        axes_site.set_ylabel(r"$m$ ($\mu_B$)")
        axes_site.set_title("位点磁矩")
        axes_site.set_xticks(sites)
        axes_site.grid(alpha=0.25, axis="y")
        axes_site.set_ylim(0.0, float(moments.max()) * 1.45 if moments.size else 1.0)
        if orbitals:
            text = "\n".join(
                f"{channel} {float(value):+.3f}" for channel, value in orbitals.items()
            )
            axes_site.text(
                0.03,
                0.97,
                "轨道分解（原胞合计，μB）\n" + text,
                transform=axes_site.transAxes,
                va="top",
                fontsize=7.5,
                color="0.25",
            )

    # ── 面板 3：平面平均自旋密度 ──
    if spin_profile is not None:
        axes_spin = figure.add_subplot(1, panels, index)
        coords = np.array([float(value) for value in spin_profile[0]], dtype=float)
        values = np.array([float(value) for value in spin_profile[1]], dtype=float)
        axes_spin.plot(coords, values, color="#9467bd", linewidth=1.3)
        axes_spin.axhline(0.0, color="0.6", linewidth=0.7)
        axes_spin.set_xlabel(f"{'xyz'[profile_axis]} (Å)")
        axes_spin.set_ylabel(r"$m$ ($\mu_B$/Å$^3$)")
        axes_spin.set_title("平面平均自旋密度")
        axes_spin.grid(alpha=0.25)

    if title:
        figure.suptitle(title)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, _RECT_TITLE_TOP_7PCT))
    else:
        figure.tight_layout()
    _save_figure(figure, target)
    plt.close(figure)
    return target


def plot_effective_mass(
    path: str | Path,
    *,
    distances: Sequence[float],
    energies: Sequence[float],
    principal: tuple[float, float, float],
    windows: Sequence[tuple[float, Sequence[float]]],
    conductivity_mass: float | None = None,
    dos_mass: float | None = None,
    title: str = "",
) -> Path:
    """有效质量双联图：带边色散 + 拟合抛物线（左）、m* 随窗口半径（右）。

    参数口径：

    * ``distances``/``energies``：patch 里**每个**点到带边的 |Δk|（1/Å）与 E - E_极值
      （meV）。散点全画出来才能看出"窗口从哪开始不是抛物线"。
    * ``principal``：三个主轴质量（m_e，升序）。两条拟合曲线分别按最小与最大主质量画
      （横/纵质量），各向同性时两条重合。
    * ``windows``：``(半径 1/Å, 三个主质量)``，就是误差棒本身——曲线随半径的漂移量。

    与磁性那套图一样：输入不合法抛 ``ValueError``，成功返回写入的 ``Path``。
    """
    import numpy as np

    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if len(distances) != len(energies):
        raise ValueError(f"distances 与 energies 长度不符：{len(distances)} vs {len(energies)}")
    if not distances:
        raise ValueError("没有 patch 数据点，画不出有效质量图")
    if len(principal) != 3 or min(principal) <= 0:
        raise ValueError(f"主轴质量必须三个正数，得到 {principal}")

    figure = plt.figure(figsize=(10.0, 4.2))
    axes = figure.add_subplot(1, 2, 1)
    radii = np.array([float(value) for value in distances], dtype=float)
    values = np.array([float(value) for value in energies], dtype=float)
    axes.scatter(radii, values, s=12, color="#1f77b4", alpha=0.6, label="DFT（patch 内全部 k 点）")
    grid = np.linspace(0.0, float(radii.max()), 200)
    light = float(principal[0])
    heavy = float(principal[-1])
    # E = ħ²k²/(2m)：用同一个常数 3.80998/m_e 换回 asym 单位
    for mass, style, name in (
        (light, "-", f"轻/横 m*={light:.3f}"),
        (heavy, "--", f"重/纵 m*={heavy:.3f}"),
    ):
        axes.plot(
            grid,
            (3.8099821 / mass) * grid**2 * 1e3,
            style,
            linewidth=1.3,
            label=name,
        )
    axes.set_xlabel(r"$|k-k_{边}|$ (1/Å)")
    axes.set_ylabel(r"$E-E_{边}$ (meV)")
    axes.set_title("带边色散（散点）与两条主轴抛物线")
    axes.grid(alpha=0.25)
    axes.legend(fontsize=7.5, loc="upper left")

    axes_mass = figure.add_subplot(1, 2, 2)
    if windows:
        window_radii = np.array([float(item[0]) for item in windows], dtype=float)
        labels = ("$m_1$", "$m_2$", "$m_3$")
        for index in range(3):
            curve = np.array([float(item[1][index]) for item in windows], dtype=float)
            axes_mass.plot(
                window_radii,
                curve,
                marker="o",
                linewidth=1.2,
                label=labels[index],
            )
        axes_mass.set_xlabel(r"拟合窗口半径 (1/Å)")
        axes_mass.set_ylabel(r"质量 ($m_e$)")
        axes_mass.grid(alpha=0.25)
        # 窗口散布按**电导质量**算（与 assayer transport 报的 spread 同口径）。
        # 逐主轴比 max/min 会把"不同主质量之间的差"当成漂移——实测会报出 368%。
        conductivities = [3.0 / sum(1.0 / float(value) for value in item[1]) for item in windows]
        spread = max(conductivities) / min(conductivities) - 1.0 if len(windows) > 1 else 0.0
        caption = f"窗口敏感性：电导质量漂移 {100 * spread:.1f}%"
        if conductivity_mass is not None and dos_mass is not None:
            caption += f"\n$m^*_{{cond}}$={conductivity_mass:.3f}  $m^*_{{DOS}}$={dos_mass:.3f}"
        axes_mass.set_title(caption, fontsize=9)
        axes_mass.legend(fontsize=7.5, loc="center right")
        axes_mass.margins(y=0.18)
    else:
        axes_mass.text(0.5, 0.5, "只有一个窗口", ha="center", va="center", fontsize=9)
        axes_mass.set_xticks([])
        axes_mass.set_yticks([])
    if title:
        figure.suptitle(title)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, _RECT_TITLE_TOP_8PCT))
    else:
        figure.tight_layout()
    _save_figure(figure, target)
    plt.close(figure)
    return target


def plot_transport(
    path: str | Path,
    *,
    temperatures: Sequence[float],
    series: Sequence[tuple[str, Sequence[float], Sequence[float], Sequence[float]]],
    title: str = "",
) -> Path:
    """输运三联图：Seebeck、σ/τ、Lorenz 比随温度。

    ``series`` 的每一项是 ``(标签, Seebeck μV/K, σ/τ S/(m·s), L/L₀)``，四列等长且与
    ``temperatures`` 对应（同一条曲线 = 同一个载流子浓度）。缺的量用空列表表示——
    面板自动跳过，不会画出一条假的零线。
    """
    import numpy as np

    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temperature_values = np.array([float(value) for value in temperatures], dtype=float)
    if temperature_values.size == 0:
        raise ValueError("没有温度点，画不出输运图")
    if not series:
        raise ValueError("没有曲线数据，画不出输运图")
    for label, seebeck, sigma, lorenz in series:
        for name, values in (("Seebeck", seebeck), ("sigma/tau", sigma), ("L/L0", lorenz)):
            if values and len(values) != temperature_values.size:
                raise ValueError(
                    f"{label} 的 {name} 有 {len(values)} 个点，温度有 {temperature_values.size} 个"
                )

    figure = plt.figure(figsize=(13.0, 4.0))
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]

    axes = figure.add_subplot(1, 3, 1)
    for index, (label, seebeck, _, _) in enumerate(series):
        if not seebeck:
            continue
        axes.plot(
            temperature_values,
            [float(value) for value in seebeck],
            marker="o",
            linewidth=1.3,
            color=palette[index % len(palette)],
            label=label,
        )
    axes.axhline(0.0, color="0.6", linewidth=0.7)
    axes.set_xlabel("T (K)")
    axes.set_ylabel(r"$S$ ($\mu$V/K)")
    axes.set_title("Seebeck 系数（负 = 电子型）")
    axes.grid(alpha=0.25)
    axes.legend(fontsize=7.0)

    axes_sigma = figure.add_subplot(1, 3, 2)
    for index, (label, _, sigma, _) in enumerate(series):
        if not sigma:
            continue
        axes_sigma.plot(
            temperature_values,
            [float(value) for value in sigma],
            marker="s",
            linewidth=1.3,
            color=palette[index % len(palette)],
            label=label,
        )
    axes_sigma.set_xlabel("T (K)")
    axes_sigma.set_ylabel(r"$\sigma/\tau$ (S m$^{-1}$ s$^{-1}$)")
    axes_sigma.set_title(r"电导率（除以 $\tau$）")
    axes_sigma.grid(alpha=0.25)

    axes_lorenz = figure.add_subplot(1, 3, 3)
    plotted = False
    for index, (label, _, _, lorenz) in enumerate(series):
        if not lorenz:
            continue
        axes_lorenz.plot(
            temperature_values,
            [float(value) for value in lorenz],
            marker="^",
            linewidth=1.3,
            color=palette[index % len(palette)],
            label=label,
        )
        plotted = True
    if plotted:
        axes_lorenz.axhline(1.0, color="#d62728", linewidth=1.0, linestyle="--")
        axes_lorenz.text(
            0.03,
            0.94,
            r"虚线 = 自由电子值 $L_0$",
            transform=axes_lorenz.transAxes,
            va="top",
            fontsize=7.5,
            color="#d62728",
        )
    else:
        axes_lorenz.text(0.5, 0.5, "没有 Lorenz 数（κ 缺失）", ha="center", va="center", fontsize=9)
        axes_lorenz.set_xticks([])
        axes_lorenz.set_yticks([])
    axes_lorenz.set_xlabel("T (K)")
    axes_lorenz.set_ylabel(r"$L/L_0$")
    axes_lorenz.set_title(r"Lorenz 数（$\tau$ 无关）")
    axes_lorenz.grid(alpha=0.25)

    if title:
        figure.suptitle(title)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, _RECT_TITLE_TOP_8PCT))
    else:
        figure.tight_layout()
    _save_figure(figure, target)
    plt.close(figure)
    return target


def plot_neb_path(
    path: str | Path,
    *,
    positions: Sequence[float],
    energies: Sequence[float],
    forces: Sequence[float | None] | None = None,
    tangent_forces: Sequence[float | None] | None = None,
    force_limit: float = 0.05,
    title: str = "",
    barrier: float | None = None,
) -> Path:
    """NEB 路径图：左 = 能量 vs 反应坐标，右 = 力 vs 反应坐标。

    能量画成**相对初态**的差（``ΔE = E − E_0``）——绝对值对读图的人没有意义，
    而且不同镜像数的绝对值本来就落在不同的零点上。
    右图把"最大原子力"与"切向力"分开：判收敛看的是前者，后者只说明弹簧与真实力
    是否平衡（它到 0 不等于收敛）。
    """
    import numpy as np

    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    x = np.array([float(value) for value in positions], dtype=float)
    y = np.array([float(value) for value in energies], dtype=float)
    if x.size != y.size:
        raise ValueError(f"路径坐标 {x.size} 个与能量 {y.size} 个对不上")
    if x.size < 3:
        raise ValueError("至少要 3 个镜像才画路径")
    figure = plt.figure(figsize=(11.0, 4.4))
    axes = figure.add_subplot(1, 2, 1)
    axes.plot(x, y, marker="o", linewidth=1.4, color="#1f77b4")
    axes.axhline(0.0, color="0.6", linewidth=0.7, linestyle=":")
    peak = int(np.argmax(y))
    axes.plot([x[peak]], [y[peak]], marker="*", markersize=14, color="#d62728")
    label = f"E_a = {y[peak]:.3f} eV" if barrier is None else f"E_a = {barrier:.3f} eV"
    axes.annotate(
        label,
        xy=(x[peak], y[peak]),
        xytext=(0.04, 0.92),
        textcoords="axes fraction",
        fontsize=9,
        color="#d62728",
    )
    axes.set_xlabel("反应坐标（累积位移，Å）")
    axes.set_ylabel(r"$\Delta E$ (eV，相对初态)")
    axes.set_title("能量剖面（★ = 鞍点镜像）")
    axes.grid(alpha=0.25)

    forces_axes = figure.add_subplot(1, 2, 2)
    plotted = False
    if forces is not None:
        values = [float("nan") if item is None else float(item) for item in forces]
        if len(values) == x.size:
            forces_axes.plot(
                x, values, marker="s", linewidth=1.3, color="#2ca02c", label="最大原子力"
            )
            plotted = True
    if tangent_forces is not None:
        values = [float("nan") if item is None else float(item) for item in tangent_forces]
        if len(values) == x.size:
            forces_axes.plot(
                x, values, marker="^", linewidth=1.0, color="#9467bd", label="切向力（NEB 块）"
            )
            plotted = True
    forces_axes.axhline(force_limit, color="#d62728", linewidth=1.0, linestyle="--")
    forces_axes.text(
        0.03,
        0.06,
        f"虚线 = 收敛门限 {force_limit:.2f} eV/Å",
        transform=forces_axes.transAxes,
        fontsize=7.5,
        color="#d62728",
    )
    if not plotted:
        forces_axes.text(0.5, 0.5, "没有力数据", ha="center", va="center", fontsize=9)
    forces_axes.set_xlabel("反应坐标（累积位移，Å）")
    forces_axes.set_ylabel(r"力 (eV/Å)")
    forces_axes.set_title("收敛判据（端点没有力）")
    forces_axes.grid(alpha=0.25)
    if plotted:
        forces_axes.legend(fontsize=8.0)

    if title:
        figure.suptitle(title)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, _RECT_TITLE_TOP_7PCT))
    else:
        figure.tight_layout()
    _save_figure(figure, target)
    plt.close(figure)
    return target


def plot_work_function(
    path: str | Path,
    *,
    positions: Sequence[float],
    values: Sequence[float],
    vacuum_center_ang: float,
    vacuum_sample_ang: float,
    fermi_ev: float,
    work_function_ev: float,
    axis_length: float | None = None,
    title: str = "",
    dpi: int = _DEFAULT_DPI,
) -> Path:
    """功函数图：左 = 沿真空方向的平面平均势（标出 E_F 与 E_vac），右 = 真空平台放大。

    横轴画**真实坐标**而不是"离表面的距离"：真空段落在哪、晶胞边界在哪一眼能看出来。
    右图先把剖面平铺成三份（x−L, x, x+L）再截窗口——板层上下两侧的真空是同一段，
    取样窗口跨边界时不平铺就会在图上断成两半（第一版就是这样，图看起来像缺了数据）。
    取样段涂成色带：那一段才是 E_vac 的来源，读图的人不必猜。
    """
    import numpy as np

    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(positions, dtype=float)
    y = np.asarray(values, dtype=float)
    if x.size != y.size:
        raise ValueError(f"平面坐标 {x.size} 个与势值 {y.size} 个对不上")
    length = float(axis_length) if axis_length else float(x[-1] + (x[1] - x[0]))

    figure = plt.figure(figsize=(11.0, 4.2))
    left = figure.add_subplot(1, 2, 1)
    left.plot(x, y, linewidth=1.2, color="#1f77b4", label="平面平均势")
    left.axhline(fermi_ev, color="#d62728", linestyle="--", linewidth=1.0, label=r"$E_F$")
    left.axhline(
        work_function_ev + fermi_ev,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.2,
        label=r"$E_{vac}$",
    )
    left.set_xlabel("沿真空方向的位置 (Å)")
    left.set_ylabel("平面平均势 (eV)")
    left.set_title(f"总静电势（LOCPOT）｜W = {work_function_ev:.2f} eV")
    left.grid(alpha=0.25)
    left.legend(fontsize=8.0, loc="best")

    right = figure.add_subplot(1, 2, 2)
    tiled_x = np.concatenate([x - length, x, x + length])
    tiled_y = np.concatenate([y, y, y]) - fermi_ev
    half = max(vacuum_sample_ang, 4.0)
    right.plot(tiled_x, tiled_y, linewidth=1.2, color="#1f77b4")
    right.axhline(0.0, color="#d62728", linestyle="--", linewidth=1.0, label=r"$E_F$")
    right.axhline(work_function_ev, color="#2ca02c", linestyle=":", linewidth=1.2)
    right.axvspan(
        vacuum_center_ang - vacuum_sample_ang / 2,
        vacuum_center_ang + vacuum_sample_ang / 2,
        color="#2ca02c",
        alpha=0.15,
        label="取样段",
    )
    right.set_ylim(work_function_ev - 1.5, work_function_ev + 1.5)
    right.set_xlim(vacuum_center_ang - half, vacuum_center_ang + half)
    right.set_xlabel("沿真空方向的位置 (Å，跨边界处已平铺)")
    right.set_ylabel(r"$V - E_F$ (eV)")
    right.set_title("真空平台放大")
    right.grid(alpha=0.25)
    right.legend(fontsize=8.0, loc="best")

    if title:
        figure.suptitle(title)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, _RECT_TITLE_TOP_7PCT))
    else:
        figure.tight_layout()
    _save_figure(figure, target, dpi=dpi)
    plt.close(figure)
    return target


def plot_charge_difference(
    path: str | Path,
    *,
    profile: Sequence[tuple[float, float]],
    layers: Sequence[tuple[str, float, float]],
    dipole_debye: float,
    title: str = "",
    dpi: int = _DEFAULT_DPI,
) -> Path:
    """差分电荷图：左 = 平面平均 Δρ(z)（逐层柱状），右 = 累积积分。

    **累积曲线**是判"电子从哪搬到哪"的硬证据：它平坦的地方表示该区间没有净转移，
    跳变的地方就是转移发生的位置；末值应当回到 0（三个中性体系相减）。
    """
    import numpy as np

    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not profile:
        raise ValueError("差分电荷剖面是空的")
    z = np.array([item[0] for item in profile], dtype=float)
    rho = np.array([item[1] for item in profile], dtype=float)

    figure = plt.figure(figsize=(11.0, 4.2))
    left = figure.add_subplot(1, 2, 1)
    left.plot(z, rho, linewidth=1.2, color="#1f77b4", label=r"$\Delta\rho(z)$")
    left.fill_between(z, rho, 0.0, where=rho > 0, color="#2ca02c", alpha=0.25)
    left.fill_between(z, rho, 0.0, where=rho < 0, color="#d62728", alpha=0.25)
    left.axhline(0.0, color="0.4", linewidth=0.8)
    for label, start, _stop in layers:
        left.axvline(start, color="0.7", linewidth=0.6, linestyle=":")
        _ = label
    left.set_xlabel("沿真空方向的位置 (Å)")
    left.set_ylabel(r"平面平均 $\Delta\rho$ (e/Å)")
    left.set_title("差分电荷（绿=累积，红=耗减）")
    left.grid(alpha=0.25)
    left.legend(fontsize=8.0)

    right = figure.add_subplot(1, 2, 2)
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(z))])
    right.plot(z, cumulative, linewidth=1.4, color="#9467bd")
    right.axhline(0.0, color="0.4", linewidth=0.8)
    right.set_xlabel("沿真空方向的位置 (Å)")
    right.set_ylabel(r"累积电荷 (e)")
    right.set_title(f"累积积分｜$\\Delta\\mu_z$ = {dipole_debye:.2f} D")
    right.grid(alpha=0.25)

    if title:
        figure.suptitle(title)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, _RECT_TITLE_TOP_7PCT))
    else:
        figure.tight_layout()
    _save_figure(figure, target, dpi=dpi)
    plt.close(figure)
    return target


def plot_cohp(
    path: str | Path,
    *,
    energies: Sequence[float],
    curves: Sequence[tuple[str, Sequence[float], Sequence[float]]],
    fermi_ev: float,
    title: str = "",
    dpi: int = _DEFAULT_DPI,
) -> Path:
    """COHP 图：左 = −COHP(E)（成键为正），右 = 积分 ICOHP(E)。

    两条竖线把"费米能级以下"与"以上"分开；左图的零线以上是成键、以下是反键。
    纵轴固化在 −COHP 符号上（LOBSTER 约定），避免把成键/反键读反。
    """
    import numpy as np

    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not curves:
        raise ValueError("没有可画的 COHP 曲线")
    x = np.asarray(energies, dtype=float)

    figure = plt.figure(figsize=(11.0, 4.2))
    left = figure.add_subplot(1, 2, 1)
    right = figure.add_subplot(1, 2, 2)
    for label, cohp, icohp in curves:
        y = np.asarray(cohp, dtype=float)
        if y.size != x.size:
            raise ValueError(f"{label}：COHP {y.size} 点与能量 {x.size} 点对不上")
        left.plot(x, y, linewidth=1.2, label=label)
        right.plot(x, np.asarray(icohp, dtype=float), linewidth=1.2, label=label)
    left.axhline(0.0, color="0.4", linewidth=0.8)
    left.axvline(fermi_ev, color="#d62728", linestyle="--", linewidth=1.0, label=r"$E_F$")
    left.set_xlabel("能量 (eV)")
    left.set_ylabel(r"$-\mathrm{COHP}$ (eV$^{-1}$)")
    left.set_title("成键（>0）/ 反键（<0）")
    left.grid(alpha=0.25)
    left.legend(fontsize=8.0, loc="best")
    right.axvline(fermi_ev, color="#d62728", linestyle="--", linewidth=1.0, label=r"$E_F$")
    right.set_xlabel("能量 (eV)")
    right.set_ylabel(r"$-\mathrm{ICOHP}$（每对键）")
    right.set_title("积分 COHP")
    right.grid(alpha=0.25)
    right.legend(fontsize=8.0, loc="best")

    if title:
        figure.suptitle(title)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, _RECT_TITLE_TOP_7PCT))
    else:
        figure.tight_layout()
    _save_figure(figure, target, dpi=dpi)
    plt.close(figure)
    return target


def plot_interlayer_scan(
    path: str | Path,
    *,
    separations: Sequence[float],
    energies: Sequence[float],
    d0_ang: float,
    depth_ev_per_atom: float | None = None,
    morse_a: float | None = None,
    asymptote_ev_per_atom: float | None = None,
    relaxed_ang: float | None = None,
    reference_ang: float | None = None,
    title: str = "",
    dpi: int = _DEFAULT_DPI,
) -> Path:
    """层间距的 E(d) 曲线：左 = 绝对能量（点 + Morse 拟合），右 = 相对渐近线的结合能。

    右图把能量零点挪到拟合出的渐近线（``E_∞``）上——"势阱有多深"在那里是直接读出来的，
    而左图的纵轴包含 DFT 总能的任意零点，深度的数值只能靠注释给。极小点、弛豫出来的
    间距、实验值各画一条竖线：三者重合才叫"层间距正确"。
    """
    import numpy as np

    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(separations, dtype=float)
    y = np.asarray(energies, dtype=float)
    if x.size != y.size or x.size < 2:
        raise ValueError(f"E(d) 需要成对的点，收到 {x.size} 个间距 / {y.size} 个能量")

    figure = plt.figure(figsize=(11.0, 4.2))
    left = figure.add_subplot(1, 2, 1)
    left.plot(x, y, "o", color="#1f77b4", markersize=5.0, label="单点能量")
    if morse_a is not None and depth_ev_per_atom is not None and asymptote_ev_per_atom is not None:
        grid = np.linspace(x.min() - 0.15, x.max() + 0.15, 260)
        basis = np.exp(-morse_a * (grid - d0_ang))
        left.plot(
            grid,
            asymptote_ev_per_atom + depth_ev_per_atom * (basis**2 - 2.0 * basis),
            "-",
            color="#ff7f0e",
            linewidth=1.3,
            label="Morse 拟合",
        )
    left.axvline(
        d0_ang, color="#2ca02c", linestyle="--", linewidth=1.0, label=f"$d_0$ = {d0_ang:.3f} Å"
    )
    if relaxed_ang is not None:
        left.axvline(
            relaxed_ang,
            color="#9467bd",
            linestyle=":",
            linewidth=1.2,
            label=f"弛豫 = {relaxed_ang:.3f} Å",
        )
    if reference_ang is not None:
        left.axvline(
            reference_ang,
            color="0.35",
            linestyle="-.",
            linewidth=1.0,
            label=f"参考 = {reference_ang:.3f} Å",
        )
    left.set_xlabel("层间距 $d$ (Å)")
    left.set_ylabel("每原子能量 (eV)")
    left.set_title("E(d)（能量零点任意）")
    left.grid(alpha=0.25)
    left.legend(fontsize=8.0, loc="best")

    right = figure.add_subplot(1, 2, 2)
    zero = asymptote_ev_per_atom if asymptote_ev_per_atom is not None else float(y.max())
    if morse_a is not None and depth_ev_per_atom is not None:
        grid = np.linspace(x.min() - 0.15, x.max() + 0.15, 260)
        basis = np.exp(-morse_a * (grid - d0_ang))
        right.plot(
            grid, depth_ev_per_atom * (basis**2 - 2.0 * basis), "-", color="#ff7f0e", linewidth=1.3
        )
    right.plot(x, y - zero, "o", color="#1f77b4", markersize=5.0)
    right.axhline(0.0, color="0.4", linewidth=0.8)
    if depth_ev_per_atom is not None:
        right.axhline(
            -depth_ev_per_atom,
            color="#d62728",
            linestyle="--",
            linewidth=1.0,
            label=f"阱深 {depth_ev_per_atom * 1000:.1f} meV/atom",
        )
    right.axvline(d0_ang, color="#2ca02c", linestyle="--", linewidth=1.0)
    right.set_xlabel("层间距 $d$ (Å)")
    right.set_ylabel(r"$E - E_\infty$ (eV/atom)")
    right.set_title("相对渐近线的结合能")
    right.grid(alpha=0.25)
    if depth_ev_per_atom is not None:
        right.legend(fontsize=8.0, loc="best")

    if title:
        figure.suptitle(title)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, _RECT_TITLE_TOP_7PCT))
    else:
        figure.tight_layout()
    _save_figure(figure, target, dpi=dpi)
    plt.close(figure)
    return target


def plot_spacing_comparison(
    path: str | Path,
    *,
    rows: Sequence[tuple[str, float]],
    reference_lines: Sequence[tuple[str, float]] = (),
    title: str = "",
    unit: str = "Å",
    dpi: int = _DEFAULT_DPI,
) -> Path:
    """各色散方案给出的层间距：横条图 + 参考竖线（实验值/块体值）。

    横条按数值排序，每根条上标数——比较层间距时"差 0.05 Å"必须在图上读得出来，
    而不是靠坐标轴目测。
    """
    import numpy as np

    plt = _load_pyplot()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("没有可比较的层间距")

    labels = [item[0] for item in rows]
    values = [float(item[1]) for item in rows]
    order = sorted(range(len(values)), key=lambda index: values[index])
    labels = [labels[index] for index in order]
    values = [values[index] for index in order]

    figure, axis = plt.subplots(figsize=(8.6, 0.55 * len(rows) + 1.9))
    positions = np.arange(len(values))
    colors = ["#1f77b4"] * len(values)
    bars = axis.barh(positions, values, color=colors, alpha=0.85, height=0.62)
    for bar, value in zip(bars, values, strict=True):
        axis.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            f" {value:.3f} {unit}",
            va="center",
            ha="left",
            fontsize=8.5,
        )
    axis.set_yticks(positions)
    axis.set_yticklabels(labels, fontsize=8.5)
    for label, value in reference_lines:
        axis.axvline(
            value,
            color="#d62728",
            linestyle="--",
            linewidth=1.0,
            label=f"{label} {value:.3f} {unit}",
        )
    span = max(values + [value for _, value in reference_lines])
    axis.set_xlim(min(values + [value for _, value in reference_lines]) * 0.94, span * 1.06)
    axis.set_xlabel(f"层间距 ({unit})")
    axis.set_title(title or "层间距比较")
    axis.grid(alpha=0.25, axis="x")
    if reference_lines:
        # 参考值走图例而不是画在顶部的文字：顶部会被标题压住（第一版就是这样）
        axis.legend(fontsize=8.0, loc="lower right", framealpha=0.9)
    figure.tight_layout()
    _save_figure(figure, target, dpi=dpi)
    plt.close(figure)
    return target
