#!/usr/bin/env python
"""生成 P4-05「高通量验收」示例：10 个非磁性小晶胞 × 10 个等轴应变点 = 100 份 POSCAR。

用法（在仓库根，用 assayer 自己的解释器；裸 python 是失效的 Store 别名）：

    assayer\\.venv\\Scripts\\python.exe assayer\\examples\\structures\\high_throughput_100\\generate.py

写出位置就是本脚本所在目录，文件名 ``<chem>-<strain>.POSCAR``，共 100 个。

数据来源与用途
--------------
* 10 个基准晶格常数取**常用实验值**（常规文献/教科书里 300 K 附近、四舍五入到 3~4 位的值）。
  用途是**验收示例**：P4-05 需要一个「100 条真实可读、足够快」的批次来走通
  规划 → 提交 → 筛选 → 升级整条链路。它**不是物性数据源**，不做拟合，也不声称任何精度。
* 晶体结构是标准原型，全部非磁性（不写磁矩、不写 ISPIN）、无真空层、≤2 原子：
  金刚石（Si / C）、闪锌矿（SiC / BN / AlP）、岩盐（MgO / LiF / NaCl / MgS）、
  fcc 单原子（Al）。小晶胞是为了让 100 条都能秒级读入与规划。
* 等轴应变：三条晶格矢量**整体**乘 s = strain/1000，strain ∈ 975…1020
  （即 −2.5% … +2.5%，步长 0.5%）。分数坐标不变。

确定性
------
没有随机数、没有时间戳，浮点格式化位数固定：同一份脚本重复运行写出的 100 个文件
**逐字节相同**。格式选 VASP 5，但坐标行**不带元素符号**（最保守的写法，VASP 4/5 都能读）。
"""

from __future__ import annotations

from pathlib import Path

#: 输出目录 = 本脚本所在目录（不依赖当前工作目录）。
OUTPUT_DIR = Path(__file__).resolve().parent

#: 等轴应变点（晶格常数缩放 = strain / 1000）。
STRAINS = (975, 980, 985, 990, 995, 1000, 1005, 1010, 1015, 1020)

#: 数值位数：晶格矢量 10 位、分数坐标 8 位（远高于输入精度，保证可复现）。
LATTICE_DECIMALS = 10
COORD_DECIMALS = 8

#: (chem, 基准晶格常数 a/Å, ((元素, 分数坐标), …), 结构原型)
#:
#: 原胞矢量一律用 fcc 型 (0,a/2,a/2), (a/2,0,a/2), (a/2,a/2,0)：
#: 金刚石/闪锌矿/岩盐都是 fcc 布拉维格子 + 各自基元，fcc 单原子就是纯 fcc。
BASES = (
    ("si", 5.43, (("Si", (0.0, 0.0, 0.0)), ("Si", (0.25, 0.25, 0.25))), "金刚石"),
    ("c", 3.567, (("C", (0.0, 0.0, 0.0)), ("C", (0.25, 0.25, 0.25))), "金刚石"),
    ("sic", 4.36, (("Si", (0.0, 0.0, 0.0)), ("C", (0.25, 0.25, 0.25))), "闪锌矿"),
    ("bn", 3.615, (("B", (0.0, 0.0, 0.0)), ("N", (0.25, 0.25, 0.25))), "闪锌矿"),
    ("alp", 5.463, (("Al", (0.0, 0.0, 0.0)), ("P", (0.25, 0.25, 0.25))), "闪锌矿"),
    ("mgo", 4.212, (("Mg", (0.0, 0.0, 0.0)), ("O", (0.5, 0.5, 0.5))), "岩盐"),
    ("lif", 4.027, (("Li", (0.0, 0.0, 0.0)), ("F", (0.5, 0.5, 0.5))), "岩盐"),
    ("nacl", 5.64, (("Na", (0.0, 0.0, 0.0)), ("Cl", (0.5, 0.5, 0.5))), "岩盐"),
    ("al", 4.05, (("Al", (0.0, 0.0, 0.0)),), "fcc"),
    ("mgs", 5.62, (("Mg", (0.0, 0.0, 0.0)), ("S", (0.5, 0.5, 0.5))), "岩盐"),
)


def _group_by_element(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
) -> list[tuple[str, list[tuple[float, float, float]]]]:
    """按首次出现顺序把原子分组成 POSCAR 的「元素行 / 计数行」块（组内保持原顺序）。"""
    order: list[str] = []
    groups: dict[str, list[tuple[float, float, float]]] = {}
    for symbol, frac in atoms:
        if symbol not in groups:
            groups[symbol] = []
            order.append(symbol)
        groups[symbol].append(frac)
    return [(symbol, groups[symbol]) for symbol in order]


def poscar_text(chem: str, strain: int, a: float, atoms: tuple) -> str:
    """拼一份 POSCAR（VASP 5 格式：标题 / 缩放 / 三行晶格 / 元素 / 计数 / Direct / 分数坐标）。"""
    scale = strain / 1000.0
    a_scaled = a * scale
    half = a_scaled / 2.0
    vectors = ((0.0, half, half), (half, 0.0, half), (half, half, 0.0))
    groups = _group_by_element(atoms)

    lines = [f"assayer P4-05 example: {chem} strain={strain}/1000", "1.0"]
    for vector in vectors:
        lines.append(" ".join(f"{component:.{LATTICE_DECIMALS}f}" for component in vector))
    lines.append(" ".join(symbol for symbol, _ in groups))
    lines.append(" ".join(str(len(fracts)) for _, fracts in groups))
    lines.append("Direct")
    for _, fracts in groups:
        for frac in fracts:
            lines.append(" ".join(f"{component:.{COORD_DECIMALS}f}" for component in frac))
    return "\n".join(lines) + "\n"


def main() -> int:
    written: list[Path] = []
    for chem, a, atoms, _prototype in BASES:
        for strain in STRAINS:
            text = poscar_text(chem, strain, a, atoms)
            # 行尾不留空格（写盘前自检，别把脏数据留在库里）
            for line in text.splitlines():
                if line != line.rstrip():
                    raise SystemExit(f"自检失败：{chem}-{strain} 有行尾空格：{line!r}")
            target = OUTPUT_DIR / f"{chem}-{strain}.POSCAR"
            # write_bytes：固定 UTF-8 无 BOM + LF，不受平台换行转换影响
            target.write_bytes(text.encode("utf-8"))
            written.append(target)

    expected = len(BASES) * len(STRAINS)
    if len(written) != expected:
        raise SystemExit(f"自检失败：写出 {len(written)} 个文件，期望 {expected}")
    print(f"写出 {len(written)} 份 POSCAR -> {OUTPUT_DIR}")
    print(f"  {len(BASES)} 个化学体系 × {len(STRAINS)} 个等轴应变点（strain/1000 = 0.975…1.020）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
