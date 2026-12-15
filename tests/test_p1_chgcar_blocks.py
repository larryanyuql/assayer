"""P1/E-11：CHGCAR 的 1/2/4 块布局（非共线 σ 分量不再冒充磁化密度）。

**夹具格式来源**（每一段都可追溯到公开格式，不用"自造伪格式"）：

* VASP Wiki CHGCAR 页 § Format / § Magnetic calculations（2026-09 版本）：
  结构块只写一次；之后每份数据集是 ``FFT 网格尺寸行 + NGXF*NGYF*NGZF 个值
  + augmentation occupancies``。ISPIN=2 = 2 份数据集（电荷 / 磁化密度）；
  LNONCOLLINEAR = 4 份（电荷 / σ1 / σ2 / σ3，σ 方向由 SAXIS 定义）。
* ``tests/fixtures/magnetism/Fe_col.CHGCAR``：VASP 6.5.0 真实产物（bcc Fe，
  ISPIN=2，数据行降采样到 10³、头部与 augmentation 段逐字保留），用于 2 块路径。
* 1/4 块样本按上面的 Wiki 布局拼接：结构块 + 每份数据集 ``网格行 + 数据 +
  augmentation``（非共线时 Wiki 还写明每份后面多一段 "Augmentation
  occupancies (imaginary part)"，这里一并按该结构写出）。

2026-12-13 审查 E-11（``chgcar.py:97``）：旧实现 ``len(blocks) < 2``，只读前 2 块；
非共线 CHGCAR 的 σ1 被当成 ``magnetization``，``net_moment``/平面剖面/三源对账
全部取错分量，而且没有任何异常或 note。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from assayer.engines.vasp.chgcar import ChgcarDensity, parse_chgcar, parse_chgcar_file
from assayer.models.magnetism import MagnetismFormatError, SpinDensityMap

REAL_FIXTURES = Path(__file__).parent / "fixtures" / "magnetism"

#: 结构块：与真实 CHGCAR 同形（注释 / scale / 3 条晶格 / 物种 / 计数 / Direct / 坐标 / 空行）。
HEADER = """Fe test
    1.000000000000000
     2.870000    0.000000    0.000000
     0.000000    2.870000    0.000000
     0.000000    0.000000    2.870000
   Fe
     1
Direct
   0.000000  0.000000  0.000000

"""

GRID = (4, 4, 4)
SIZE = GRID[0] * GRID[1] * GRID[2]


def _values_line(values: list[float]) -> list[str]:
    """VASP 的数据段每行 5 个数（与真实文件一致）。"""
    return [
        " ".join(f"{value:.6E}" for value in values[start : start + 5])
        for start in range(0, len(values), 5)
    ]


def _augmentation(*, imaginary: bool = False) -> list[str]:
    """augmentation occupancies 段：与真实 Fe_col.CHGCAR 的段同形（1 个离子 12 个数）。"""
    lines = [
        "",
        "augmentation occupancies   1 12",
        "  0.3965463E+01 -0.3676104E-18 -0.2864626E-17 -0.4114818E-15 -0.4917909E-17",
        "  0.1237955E-15  0.0000000E+00  0.0000000E+00  0.0000000E+00  0.0000000E+00",
        "  0.0000000E+00  0.0000000E+00  0.0000000E+00",
    ]
    if imaginary:
        # Wiki：非共线每份数据集后面还有一段虚部占据数
        lines.extend(
            [
                "",
                "augmentation occupancies   1 12  imaginary part",
                "  0.0000000E+00  0.0000000E+00  0.0000000E+00  0.0000000E+00  0.0000000E+00",
                "  0.0000000E+00  0.0000000E+00  0.0000000E+00  0.0000000E+00  0.0000000E+00",
                "  0.0000000E+00  0.0000000E+00  0.0000000E+00",
            ]
        )
    return lines


def _dataset(values: list[float], *, imaginary: bool = False) -> list[str]:
    lines = ["", f"   {GRID[0]}   {GRID[1]}   {GRID[2]}"]
    lines.extend(_values_line(values))
    lines.extend(_augmentation(imaginary=imaginary))
    return lines


def build_chgcar(blocks: list[list[float]], *, imaginary: bool = False) -> str:
    """按 VASP Wiki 的 CHGCAR 布局拼 N 份数据块（结构块只写一次）。"""
    lines = HEADER.splitlines()
    for values in blocks:
        lines.extend(_dataset(values, imaginary=imaginary))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1 块 / 2 块：旧语义不变
# ---------------------------------------------------------------------------


def test_one_block_is_charge_only() -> None:
    text = build_chgcar([[0.5] * SIZE])
    parsed = parse_chgcar(text)
    assert isinstance(parsed, ChgcarDensity)
    assert parsed.block_count == 1
    assert parsed.noncollinear is False
    assert parsed.magnetization is None
    assert parsed.magnetization_components is None
    assert parsed.grid == GRID
    assert parsed.electrons == pytest.approx(0.5)
    with pytest.raises(MagnetismFormatError, match=r"磁化密度|ISPIN"):
        _ = parsed.net_moment


def test_two_block_real_vasp_fixture_still_means_collinear_magnetization() -> None:
    """真实 VASP 6.5.0 ISPIN=2 CHGCAR：第二块 = ρ↑−ρ↓，旧字段语义必须原样保留。"""
    parsed = parse_chgcar_file(REAL_FIXTURES / "Fe_col.CHGCAR")
    assert isinstance(parsed, SpinDensityMap)
    assert isinstance(parsed, ChgcarDensity)
    assert parsed.block_count == 2
    assert parsed.noncollinear is False
    assert parsed.magnetization is not None
    assert parsed.magnetization_components is None
    assert parsed.electrons == pytest.approx(16.0, abs=1e-4)
    assert parsed.net_moment == pytest.approx(4.5543, abs=5e-3)


def test_pymatgen_reads_the_real_two_block_fixture_identically() -> None:
    """独立实现交叉验证：pymatgen ``Chgcar`` 对同一份真实产物给出同样的两个积分。"""
    import numpy as np

    pymatgen = pytest.importorskip("pymatgen.io.vasp")
    oracle = pymatgen.Chgcar.from_file(str(REAL_FIXTURES / "Fe_col.CHGCAR"))
    parsed = parse_chgcar_file(REAL_FIXTURES / "Fe_col.CHGCAR")
    total = np.asarray(oracle.data["total"], dtype=float)
    diff = np.asarray(oracle.data["diff"], dtype=float)
    assert parsed.electrons == pytest.approx(float(total.sum() / total.size), abs=1e-4)
    assert parsed.net_moment == pytest.approx(float(diff.sum() / diff.size), abs=1e-4)


def test_three_blocks_are_rejected_instead_of_guessed() -> None:
    text = build_chgcar([[0.1] * SIZE, [0.2] * SIZE, [0.3] * SIZE])
    with pytest.raises(MagnetismFormatError, match="3 个数据块"):
        parse_chgcar(text)


def test_five_blocks_are_rejected() -> None:
    text = build_chgcar([[0.1] * SIZE for _ in range(5)])
    with pytest.raises(MagnetismFormatError, match="超过 4 个网格数据块"):
        parse_chgcar(text)


# ---------------------------------------------------------------------------
# 4 块（非共线）：σ1/σ2/σ3 不能冒充 magnetization
# ---------------------------------------------------------------------------


def _noncollinear_blocks() -> list[list[float]]:
    # 四个块给互不相同的常数：任何"错位取分量"都会立刻被数值打出来
    return [
        [0.5] * SIZE,  # 总电荷
        [1.0] * SIZE,  # σ1 (x)
        [-2.0] * SIZE,  # σ2 (y)
        [0.25] * SIZE,  # σ3 (z)
    ]


def test_four_blocks_expose_components_and_never_masquerade_as_magnetization() -> None:
    parsed = parse_chgcar(build_chgcar(_noncollinear_blocks(), imaginary=True))
    assert parsed.block_count == 4
    assert parsed.noncollinear is True
    # 旧字段 magnetization 只表示共线 ρ↑−ρ↓：非共线时必须是 None
    assert parsed.magnetization is None
    assert parsed.magnetization_components is not None
    # σ1 就是 x 分量，不是总磁矩
    assert float(parsed.magnetization_component("x").mean()) == pytest.approx(1.0)
    assert float(parsed.magnetization_component("y").mean()) == pytest.approx(-2.0)
    assert float(parsed.magnetization_component("z").mean()) == pytest.approx(0.25)
    assert parsed.component_moment(0) == pytest.approx(1.0)
    assert parsed.component_moment("y") == pytest.approx(-2.0)
    # 逐点合成 |m|：sqrt(1² + (-2)² + 0.25²) = 2.25
    assert parsed.spinor_moment_magnitude == pytest.approx(2.25)
    assert parsed.charge.shape == GRID


def test_noncollinear_net_moment_refuses_instead_of_returning_sigma_x() -> None:
    """E-11 的核心回归：旧实现把 ∫σ1 = 1.0 当 net_moment 报出来。"""
    parsed = parse_chgcar(build_chgcar(_noncollinear_blocks()))
    with pytest.raises(MagnetismFormatError, match="非共线"):
        _ = parsed.net_moment
    with pytest.raises(MagnetismFormatError, match="σ"):
        parsed.magnetization_component("w")
    with pytest.raises(MagnetismFormatError, match="下标只能是 0/1/2"):
        parsed.magnetization_component(3)


def test_noncollinear_truncated_component_block_is_an_error() -> None:
    lines = HEADER.splitlines()
    blocks = _noncollinear_blocks()
    lines.extend(_dataset(blocks[0]))
    lines.extend(_dataset(blocks[1]))
    lines.extend(_dataset(blocks[2][:60]))  # 第 3 块只给 60/64 个数
    # 块被截断时读到 augmentation 段 ⇒ 明确报"非数值 token"（旧实现会吞掉继续补齐）
    with pytest.raises(MagnetismFormatError, match=r"非数值 token|不完整"):
        parse_chgcar("\n".join(lines) + "\n")


def test_chgcar_density_block_layout_is_validated() -> None:
    """构造出来的 4 块对象若把 σ 塞进 magnetization，pydantic 校验必须拒绝。"""
    import numpy as np

    with pytest.raises(ValueError, match="magnetization"):
        ChgcarDensity(
            grid=GRID,
            cell=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            charge=np.zeros(GRID),
            magnetization=np.zeros(GRID),
            block_count=4,
            magnetization_components=(np.zeros(GRID), np.zeros(GRID), np.zeros(GRID)),
        )
