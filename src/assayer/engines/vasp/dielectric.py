"""VASP OUTCAR 介电函数解析器（P3-05：光学）。

``LOPTICS=.TRUE.`` 的作业在 OUTCAR 尾部会打印**四张**频率依赖介电函数表::

     frequency dependent IMAGINARY DIELECTRIC FUNCTION (independent particle, no local field effects) density-density
        E(ev)      X         Y         Z        XY        YZ        ZX
     ------------------------------------------------------------------------
        0.000000    0.000000    0.000000    0.000000    0.000000    0.000000    0.000000
        ...

     frequency dependent      REAL DIELECTRIC FUNCTION (...) density-density
     frequency dependent IMAGINARY DIELECTRIC FUNCTION (...) current-current
     frequency dependent      REAL DIELECTRIC FUNCTION (...) current-current

四个"为什么这样读"
------------------
1. **两种响应口径不能混用**。``density-density`` 用密度响应（偶极矩阵元），
   ``current-current`` 用电流算符；静介电常数两者接近（实测 Si：13.517 vs
   13.474），但在 ω→0 处**只有密度口径给出 ε₂(0)=0**——电流口径的 ε₂ 在零频
   发散成有限大值（实测 Si 62.5、GaAs 70.0），因为同一条能带内部的跃迁在
   ω=0 处是 δ 函数。所以画谱、算吸收、定吸收边一律用 density 口径；
   电流口径只用来核对 f 求和规则（见 :func:`sum_rule_ratio`）。
2. **实部与虚部必须同网格、同口径配对**。半对数据（只有虚部）能算出吸收谱，
   但算不出折射率与 KK 一致性；缺一张就明确报错，不猜。
3. **列按标签定位，不按位置**。VASP 5 印 ``X Y Z XY YZ ZX``，VASP 6 还是这个
   顺序，但后处理脚本重排过；按位置读，在 ε_xy 与 ε_yz 只差一点时不会报错，
   只会静默给出另一个张量。标签行缺失时才退回规范顺序
   :data:`DIELECTRIC_COMPONENTS`。
4. **OUTCAR 的表是抽稀过的**：行数 = ``NEDOS/10``（实测 NEDOS=1000/2000/4000
   → 100/200/400 行）。所以 200 行、80 eV 的默认表步长是 0.4 eV——比
   ``CSHIFT=0.1`` 的展宽还粗 4 倍，峰顶被欠采样，KK 重构在共振区能差 15%。
   :attr:`DielectricBlock.grid_step_ev` 与 :func:`undersampling_note` 把这件事
   变成可检查的结论，而不是让下游"看着图觉得怪"。

同名同口径的块出现多次时取**最后一次**：OUTCAR 续算会在尾部重印。
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from assayer.engines.vasp.eigenval import read_text_auto
from assayer.models.dielectric import (
    DIELECTRIC_COMPONENTS,
    STATIC_TENSOR_KINDS,
    DielectricBlock,
    DielectricFormatError,
    DielectricFunctions,
    OpticsSettings,
    Tensor,
)

__all__ = [
    "DIELECTRIC_COMPONENTS",
    "STATIC_TENSOR_KINDS",
    "DielectricBlock",
    "DielectricFormatError",
    "DielectricFunctions",
    "OpticsSettings",
    "Tensor",
    "parse_dielectric",
    "parse_dielectric_file",
    "parse_optics_settings",
    "undersampling_note",
]


#: 列标签 → 分量名。VASP 用大写；``XZ``/``YX``/``ZY`` 只是同一分量的另一种写法。
_LABEL_TO_COMPONENT: dict[str, str] = {
    "X": "xx",
    "Y": "yy",
    "Z": "zz",
    "XX": "xx",
    "YY": "yy",
    "ZZ": "zz",
    "XY": "xy",
    "YX": "xy",
    "YZ": "yz",
    "ZY": "yz",
    "ZX": "zx",
    "XZ": "zx",
}

#: 头行：频率依赖介电函数（实部或虚部）。``frequency dependent`` 是必须的，
#: 否则会误中 OUTCAR 里 "the dielectric matrix" 之类的普通叙述行。
RE_BLOCK_HEADER = re.compile(
    r"frequency\s+dependent\s+(?P<kind>IMAGINARY|REAL)\s+DIELECTRIC\s+FUNCTION(?P<rest>.*)$",
    re.IGNORECASE,
)

#: 头行括号后面的口径标记（VASP 6）；VASP 5 没有，落到 ``unspecified``。
RE_VARIANT = re.compile(r"\b(?P<variant>[a-z]+-[a-z]+)\b")

#: LEPSILON 的静态张量块头（三种含义不同，见 :data:`STATIC_TENSOR_KINDS`）。
#: VASP 6.5 实测还会印 ``HEAD OF MICROSCOPIC STATIC DIELECTRIC TENSOR
#: (INDEPENDENT PARTICLE, excluding Hartree and local field effects)``——那是
#: DFPT 的独立粒子值，可以拿来交叉验证 LOPTICS 的 ε₁(0)（实测两者差 0.9%）。
RE_STATIC_TENSOR = re.compile(
    r"(?:HEAD\s+OF\s+)?(?:MACROSCOPIC|MICROSCOPIC)\s+STATIC\s+DIELECTRIC\s+TENSOR"
    r"\s*(?:\((?P<kind>[^)]*)\))?",
    re.IGNORECASE,
)

RE_PLASMA_INTERBAND = re.compile(
    r"plasma frequency squared \(from interband transitions", re.IGNORECASE
)
RE_PLASMA_INTRABAND = re.compile(
    r"plasma frequency squared \(from intraband transitions", re.IGNORECASE
)
RE_SUM_RULE = re.compile(
    r"sumrule:\s*sum of plasma frequencies squared should yield \(valence only\):\s*"
    r"(?P<value>[-+0-9.Ee]+)",
    re.IGNORECASE,
)
RE_OUTER_NODE = re.compile(
    r"outermost node in the dielectric function lies at epsilon=\s*(?P<value>[-+0-9.Ee]+)",
    re.IGNORECASE,
)


def undersampling_note(block: DielectricBlock, *, cshift_ev: float | None) -> str | None:
    """网格步长 vs 展宽的自检：打印表欠采样时返回一句可执行的建议。

    OUTCAR 的表被抽稀成 ``NEDOS/10`` 行，所以 ``NEDOS=2000``（默认）只有
    0.4 eV 步长，比 ``CSHIFT=0.1`` 的洛伦兹展宽粗 4 倍。后果不是"图难看"，
    而是峰顶被削低、KK 重构在共振区偏 10–15%（实测 Si 的 3.6 eV 处）。
    """
    if cshift_ev is None or cshift_ev <= 0.0:
        return None
    ratio = block.grid_step_ev / cshift_ev
    if ratio <= 2.05:
        return None
    # 目标：步长 ≤ 2×CSHIFT；行数 = NEDOS/10 ⇒ NEDOS ≥ 10 × E_max / (2×CSHIFT)
    recommended = int(math.ceil(10.0 * block.energy_max_ev / (2.0 * cshift_ev) / 10.0) * 10)
    return (
        f"网格步长 {block.grid_step_ev:.3f} eV 是 CSHIFT={cshift_ev:g} eV 的 {ratio:.1f} 倍："
        f"峰顶被欠采样，KK 重构在共振区会偏大。建议 NEDOS≥{recommended}"
        f"（OUTCAR 只印每 10 个点，行数 = NEDOS/10）"
    )


def parse_optics_settings(text: str) -> OpticsSettings:
    """从 OUTCAR 的 INCAR 回显里取光学参数（取最后一次出现）。

    每个键都加了 ``(?<![A-Za-z0-9_])`` 前缀断言：OUTCAR 里还有
    ``EFERMI_NEDOS = 21`` 这种复合名，裸正则会把 NEDOS 读成 21（实测踩过）。
    """

    def pattern(key: str) -> str:
        return rf"(?<![A-Za-z0-9_]){key}\s*=\s*(\S+)"

    def last_float(key: str) -> float | None:
        found = [value for value in re.findall(pattern(key), text) if _is_number(value)]
        return float(found[-1]) if found else None

    def last_int(key: str) -> int | None:
        found = [value for value in re.findall(pattern(key), text) if _is_number(value)]
        return int(float(found[-1])) if found else None

    def last_bool(key: str) -> bool | None:
        found = re.findall(pattern(key), text)
        if not found:
            return None
        return str(found[-1]).strip().upper() in {"T", "TRUE", ".TRUE.", "1"}

    return OpticsSettings(
        loptics=last_bool("LOPTICS"),
        lepsilon=last_bool("LEPSILON"),
        nbands=last_int("NBANDS"),
        cshift_ev=last_float("CSHIFT"),
        nedos=last_int("NEDOS"),
        omegamax_ev=last_float("OMEGAMAX"),
        ismear=last_int("ISMEAR"),
        sigma=last_float("SIGMA"),
    )


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def parse_dielectric(text: str | bytes) -> DielectricFunctions:
    """解析 OUTCAR 文本里的介电函数表、静态张量与求和规则数字。"""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if not text.strip():
        raise DielectricFormatError("OUTCAR 是空的")
    lines = text.replace("\r\n", "\n").replace("\f", "\n").splitlines()

    blocks: dict[tuple[str, str], DielectricBlock] = {}
    static_tensors: dict[str, Tensor] = {}
    plasma_interband: Tensor | None = None
    plasma_intraband: Tensor | None = None
    sum_rule_expected: float | None = None
    outer_node: float | None = None

    for index, line in enumerate(lines):
        header = RE_BLOCK_HEADER.search(line)
        if header is not None:
            kind: Literal["real", "imag"] = (
                "imag" if header.group("kind").upper() == "IMAGINARY" else "real"
            )
            variant_match = RE_VARIANT.findall(header.group("rest") or "")
            variant = variant_match[-1].lower() if variant_match else "unspecified"
            block = _parse_block(lines, index, kind=kind, variant=variant, where=f"行 {index + 1}")
            blocks[(variant, kind)] = block  # 同名同口径取最后一次
            continue

        tensor_match = RE_STATIC_TENSOR.search(line)
        if tensor_match is not None:
            key = tensor_match.group("kind") or "including local field effects in DFT"
            key = " ".join(key.lower().split())
            tensor = _parse_tensor(lines, index + 1, where=f"行 {index + 1} 的静态介电张量")
            if tensor is not None:
                static_tensors[key] = tensor
            continue

        if RE_PLASMA_INTERBAND.search(line):
            plasma_interband = _parse_tensor(lines, index + 1, where=f"行 {index + 1} 的带间 ω_p²")
            continue
        if RE_PLASMA_INTRABAND.search(line):
            plasma_intraband = _parse_tensor(lines, index + 1, where=f"行 {index + 1} 的带内 ω_p²")
            continue

        sum_rule = RE_SUM_RULE.search(line)
        if sum_rule is not None:
            sum_rule_expected = float(sum_rule.group("value"))
            continue

        node = RE_OUTER_NODE.search(line)
        if node is not None:
            outer_node = float(node.group("value"))

    return DielectricFunctions(
        blocks=tuple(blocks.values()),
        static_tensors=static_tensors,
        plasma_interband=plasma_interband,
        plasma_intraband=plasma_intraband,
        sum_rule_expected=sum_rule_expected,
        outer_node_ev=outer_node,
        settings=parse_optics_settings(text),
    )


def parse_dielectric_file(path: str | Path) -> DielectricFunctions:
    return parse_dielectric(read_text_auto(path))


# ---------------------------------------------------------------------------
# 块级解析
# ---------------------------------------------------------------------------


def _parse_block(
    lines: Sequence[str],
    header_index: int,
    *,
    kind: Literal["real", "imag"],
    variant: str,
    where: str,
) -> DielectricBlock:
    labels: list[str] | None = None
    energies: list[float] = []
    components: dict[str, list[float]] = {name: [] for name in DIELECTRIC_COMPONENTS}
    order: list[str] = []

    for cursor in range(header_index + 1, len(lines)):
        raw = lines[cursor]
        stripped = raw.strip()
        if not stripped:
            if energies:
                break
            continue
        if set(stripped) <= {"-", "="}:
            continue  # 分隔线
        tokens = stripped.split()
        if tokens[0].upper().startswith("E(") or tokens[0].upper() in {"E", "ENERGY"}:
            labels = tokens[1:]
            order = _component_order(labels, where=f"{where} 的列标签行 {cursor + 1}")
            continue
        if tokens[0].startswith("*"):
            raise DielectricFormatError(
                f"{where}: 行 {cursor + 1} 出现 '*******'（Fortran 数值溢出），这块介电函数不可用"
            )
        try:
            values = [float(token) for token in tokens]
        except ValueError:
            if energies:
                break
            raise DielectricFormatError(
                f"{where}: 行 {cursor + 1} 不是数值行，也不是列标签行：{raw.strip()!r}"
            ) from None
        if len(values) < 2:
            raise DielectricFormatError(f"{where}: 行 {cursor + 1} 只有 {len(values)} 列")
        if order and len(values) != len(order) + 1:
            raise DielectricFormatError(
                f"{where}: 行 {cursor + 1} 有 {len(values) - 1} 个分量，"
                f"但列标签行给了 {len(order)} 个（{order}）"
            )
        energies.append(values[0])
        if not order:
            # 没有列标签行：按规范顺序取前六个分量
            order = list(DIELECTRIC_COMPONENTS[: len(values) - 1])
        for position, name in enumerate(order):
            components[name].append(values[position + 1])

    if not energies:
        raise DielectricFormatError(f"{where}: 块头后面没有数据行")
    return DielectricBlock(
        kind=kind,
        variant=variant,
        energies_ev=tuple(energies),
        components={name: tuple(values) for name, values in components.items() if values},
        first_line=header_index + 1,
    )


def _component_order(labels: Sequence[str], *, where: str) -> list[str]:
    order: list[str] = []
    for label in labels:
        key = label.strip().upper()
        if key not in _LABEL_TO_COMPONENT:
            raise DielectricFormatError(f"{where}: 不认识的列标签 {label!r}")
        name = _LABEL_TO_COMPONENT[key]
        if name in order:
            raise DielectricFormatError(f"{where}: 列标签 {label!r} 重复")
        order.append(name)
    return order


def _parse_tensor(lines: Sequence[str], start: int, *, where: str) -> Tensor | None:
    """从 ``start`` 起读一个 3×3 张量块（跳过空行与分隔线），读不到就返回 None。

    VASP 有两种印法，**都要认**：

    * 静态介电张量（LEPSILON）：每行 3 个数。
    * ``plasma frequency squared``：每行 **6 个数**，是三个元素的
      ``(实部, 虚部)`` 对——即一行 = (M_x1re, M_x1im, M_x2re, M_x2im, M_x3re,
      M_x3im)。实测各向异性样本（四方 Si）里 ``xy=yx=-0.963``、
      ``xz=zx=0.691`` 正好对上，才确认是这个读法；当成"每行 6 列"会得到
      一个上下不一致的矩阵。

    行数不足 3 就报错——半截张量比没有张量更危险。
    """
    rows: list[tuple[float, ...]] = []
    for cursor in range(start, min(start + 16, len(lines))):
        stripped = lines[cursor].strip()
        if not stripped or set(stripped) <= {"-", "="}:
            continue
        tokens = stripped.split()
        try:
            numbers = [float(token) for token in tokens]
        except ValueError:
            break
        if len(numbers) == 3:
            values = numbers
        elif len(numbers) == 6:
            values = [numbers[0], numbers[2], numbers[4]]
        else:
            break
        rows.append(tuple(values))
        if len(rows) == 3:
            return (rows[0], rows[1], rows[2])
    if not rows:
        return None
    raise DielectricFormatError(f"{where}: 只读到 {len(rows)} 行，需要 3 行")


def _require_same_grid(imag: DielectricBlock, real: DielectricBlock) -> None:
    from assayer.models.dielectric import require_same_grid

    require_same_grid(imag, real)
