"""P1/E-14：LOCPOT 的多数据集（ISPIN=2 两份 / 非共线四份）。

**夹具格式来源**：

* VASP Wiki LOCPOT 页："For spin unpolarized ... a single dataset ... For collinear
  spin calculations (ISPIN=2), it contains two datasets: spin up and spin down.
  For noncollinear (LNONCOLLINEAR=.T.), it contains four datasets in the spinor
  representation of the potential."
* VASP 官方论坛（VASP 6.x，Global Moderator 对 "LOCPOT 第二个数据块" 的逐项说明）：
  文件 = 结构信息（POSCAR 式，只写一次）→ 第一份网格尺寸（3 个数）→ 自旋向上的
  总势 → 每个离子的初始局域自旋密度（数值段）→ 第二份网格尺寸 → 自旋向下的总势。
  因此**第二份数据集从自己的网格头开始**，中间可能夹一段纯数值的逐离子数据。
* 单数据集布局的真实参照来自一份 VASP 6.5.0 的真实 LOCPOT（本地验收留档，不随仓库
  分发：坐标块之后**只有一行**网格头 ``80 80 300``，随后每行 5 个势能值）。本文件的
  合成夹具沿用同一布局，只把网格缩小到可手算的 2×2×2。

2026-12-13 审查 E-14（``locpot.py:236-269``）：旧实现只支持一份数据集，ISPIN=2 的
第二份坐标块/网格行被当成"可选的 NGXF 细网格行"，个数判据必然落空，磁性体系的
功函数与势能对齐直接失败（报的还是"文件可能被截断"这种误导性消息）。
"""

from __future__ import annotations

import pytest

from assayer.engines.vasp.locpot import (
    LocpotDataset,
    LocpotFormatError,
    parse_locpot,
    planar_average,
    potential_alignment,
)

GRID = (2, 2, 2)
SIZE = GRID[0] * GRID[1] * GRID[2]

HEADER = """magnetic LOCPOT fixture
    1.000000000000000
     4.000000    0.000000    0.000000
     0.000000    4.000000    0.000000
     0.000000    0.000000    4.000000
   Al
     1
Direct
   0.000000  0.000000  0.000000

"""


def _values_block(values: list[float]) -> str:
    """VASP 的势能数据每行 5 个数。"""
    return "\n".join(
        " ".join(f"{value:18.10E}" for value in values[start : start + 5])
        for start in range(0, len(values), 5)
    )


def _dataset(values: list[float]) -> str:
    return "\n".join(
        [
            f"   {GRID[0]}   {GRID[1]}   {GRID[2]}",
            _values_block(values),
        ]
    )


#: 逐离子“初始局域自旋密度”数值段（VASP 论坛描述的第二份数据集之前那段）。
SPIN_DENSITY_SECTION = (
    "  0.1234567E+01  0.0000000E+00 -0.1833034E-17  0.3567487E-15 -0.9195550E-18\n"
    "  0.1226436E-15  0.0000000E+00  0.0000000E+00  0.0000000E+00  0.0000000E+00"
)


def build_single(values: list[float]) -> str:
    return HEADER + _dataset(values) + "\n"


def build_ispin2(up: list[float], down: list[float]) -> str:
    """结构块一次 + 第一份（网格+数据）+ 逐离子自旋密度段 + 第二份（网格+数据）。"""
    return HEADER + _dataset(up) + "\n" + SPIN_DENSITY_SECTION + "\n" + _dataset(down) + "\n"


def build_noncollinear(datasets: list[list[float]]) -> str:
    """四份数据集；按官方描述，逐离子自旋密度段只出现在相邻两份之间。"""
    parts = [HEADER]
    for position, values in enumerate(datasets):
        parts.append(_dataset(values) + "\n")
        if position < len(datasets) - 1:
            parts.append(SPIN_DENSITY_SECTION + "\n")
    return "".join(parts)


# ---------------------------------------------------------------------------
# 1. 单数据集：既有 API 完全不变
# ---------------------------------------------------------------------------


def test_single_dataset_api_is_unchanged() -> None:
    data = parse_locpot(build_single([1.0] * SIZE))
    assert isinstance(data, object)
    assert data.grid == GRID
    assert data.fine_grid is None
    assert len(data.potentials) == SIZE
    # 单数据集不重复存大数据：datasets 为空、n_datasets=1、dataset(0) 视图等价
    assert data.datasets == ()
    assert data.n_datasets == 1
    assert data.dataset(0).potentials == data.potentials
    assert planar_average(data).dataset == 0
    with pytest.raises(LocpotFormatError, match="只有 1 份"):
        data.dataset(1)


# ---------------------------------------------------------------------------
# 2. ISPIN=2：两份数据集都要读到且不能混淆
# ---------------------------------------------------------------------------


def test_ispin2_two_datasets_are_both_read_and_not_mixed() -> None:
    up = [1.0] * SIZE
    down = [-1.0] * SIZE
    data = parse_locpot(build_ispin2(up, down))
    assert data.n_datasets == 2
    assert len(data.datasets) == 2
    assert all(isinstance(item, LocpotDataset) for item in data.datasets)
    # 顶层字段 = 第一份（向后兼容），不是两份相加/覆盖
    assert data.grid == GRID
    assert tuple(data.potentials) == pytest.approx(tuple(up))
    assert tuple(data.dataset(1).potentials) == pytest.approx(tuple(down))
    assert data.dataset(0).index == 0
    assert data.dataset(1).index == 1
    # 平面平均按份分开
    up_average = planar_average(data, dataset=0)
    down_average = planar_average(data, dataset=1)
    assert up_average.values == pytest.approx((1.0, 1.0))
    assert down_average.values == pytest.approx((-1.0, -1.0))
    assert down_average.dataset == 1


def test_ispin2_tolerates_a_repeated_coordinate_block_between_datasets() -> None:
    """有些 LOCPOT（旧版本/后处理工具）在第二份前重复坐标块；结构上应照样识别。"""
    text = (
        HEADER
        + _dataset([2.0] * SIZE)
        + "\n  0.000000  0.000000  0.000000\n"
        + _dataset([3.0] * SIZE)
        + "\n"
    )
    data = parse_locpot(text)
    assert data.n_datasets == 2
    assert data.dataset(0).potentials == pytest.approx((2.0,) * SIZE)
    assert data.dataset(1).potentials == pytest.approx((3.0,) * SIZE)


def test_trailing_per_ion_section_after_the_last_dataset_is_tolerated() -> None:
    """最后一份之后若还有逐离子数值段：容下并记录个数，不把它当第二份数据。"""
    text = build_single([1.0] * SIZE) + "  0.1234567E+01  0.0000000E+00\n"
    data = parse_locpot(text)
    assert data.n_datasets == 1
    assert data.trailing_value_count == 2


# ---------------------------------------------------------------------------
# 3. 非共线：四份数据集
# ---------------------------------------------------------------------------


def test_noncollinear_four_datasets() -> None:
    expected = [[float(index)] * SIZE for index in range(4)]
    data = parse_locpot(build_noncollinear(expected))
    assert data.n_datasets == 4
    for index in range(4):
        assert tuple(data.dataset(index).potentials) == pytest.approx(tuple(expected[index]))


# ---------------------------------------------------------------------------
# 4. 未知份数 / 截断：明确报错（不许静默只读第一份）
# ---------------------------------------------------------------------------


def test_three_datasets_are_rejected() -> None:
    parts = [HEADER]
    for value in (1.0, 2.0, 3.0):
        parts.append(_dataset([value] * SIZE) + "\n")
    with pytest.raises(LocpotFormatError, match="3 份数据集"):
        parse_locpot("".join(parts))


def test_truncated_second_dataset_is_an_error() -> None:
    text = (
        HEADER
        + _dataset([1.0] * SIZE)
        + "\n"
        + f"   {GRID[0]}   {GRID[1]}   {GRID[2]}\n"
        + _values_block([-1.0] * (SIZE - 2))  # 第二份少了 2 个值
        + "\n"
    )
    with pytest.raises(LocpotFormatError, match=r"读到|截断"):
        parse_locpot(text)


def test_missing_second_dataset_data_is_an_error() -> None:
    text = HEADER + _dataset([1.0] * SIZE) + "\n   " + " ".join(str(v) for v in GRID) + "\n"
    with pytest.raises(LocpotFormatError, match=r"读到|截断"):
        parse_locpot(text)


def test_dataset_index_out_of_range_is_an_error() -> None:
    data = parse_locpot(build_ispin2([1.0] * SIZE, [2.0] * SIZE))
    with pytest.raises(LocpotFormatError, match="没有第 3 份"):
        data.dataset(2)
    with pytest.raises(LocpotFormatError, match="没有第 4 份"):
        planar_average(data, dataset=3)


# ---------------------------------------------------------------------------
# 5. 势能对齐：按份对齐，磁性 vs 非磁性拒绝
# ---------------------------------------------------------------------------


def test_potential_alignment_works_per_dataset() -> None:
    reference = parse_locpot(build_ispin2([1.0] * SIZE, [2.0] * SIZE))
    defect = parse_locpot(build_ispin2([1.5] * SIZE, [2.25] * SIZE))
    up = potential_alignment(defect, reference, dataset=0)
    down = potential_alignment(defect, reference, dataset=1)
    assert up.delta_v_ev == pytest.approx(0.5)
    assert down.delta_v_ev == pytest.approx(0.25)
    assert up.spread_ev == pytest.approx(0.0, abs=1e-12)


def test_potential_alignment_rejects_mismatched_dataset_counts() -> None:
    reference = parse_locpot(build_single([1.0] * SIZE))
    defect = parse_locpot(build_ispin2([2.0] * SIZE, [3.0] * SIZE))
    with pytest.raises(LocpotFormatError, match="数据集份数不一致"):
        potential_alignment(defect, reference)
