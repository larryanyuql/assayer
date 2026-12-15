"""P1/E-12：ICOHPLIST 的真实列序、自旋分段与"坏行必须报错"。

**夹具格式来源**（全部来自真实 LOBSTER 产物或官方实现，不用旧解析器的假设）：

* 真实 LOBSTER 5.x 样例：LOBSTER 官方姐妹工程 LobsterPy 的
  ``examples/NaCl/ICOHPLIST.lobster``（逐轨道分辨、8 列）表头与前两个键组，
  原样截取（只删掉中间行）；
* 列序权威定义：LOBSTER 手册的 ICOHPLIST 列定义，并用 pymatgen
  ``pymatgen.io.lobster.outputs.Icohplist`` 的 5.1.0 / 3.1.1 / 2.2.1 三个分支
  逐列核对（``length = float(line_parts[3])``、5.1.0 第 9 列是自旋向下 ICOHP、
  3.1.1/2.2.1 的自旋向下另起一段且段前重复表头、2.2.1 是 6 列
  ``编号 atom1 atom2 距离 ICOHP 多重度``）；
* 上一版仓库测试用的 ``左 右 长度 1 ICOHP`` 伪格式与旧解析器错在同一假设，
  2026-12-13 审查 E-12 点名的就是它（旧实现把真实文件解析成**空列表**，
  ``_icohp_mismatch`` 静默不做对账）。
"""

from __future__ import annotations

import numpy as np
import pytest

from assayer.engines.vasp.cohp import IcohpEntry, parse_cohpcar, parse_icohplist
from assayer.models.surface import SurfaceFormatError

#: 真实 LOBSTER 5.x ICOHPLIST 表头（LobsterPy examples/NaCl/ICOHPLIST.lobster 第 1 行）。
REAL_HEADER = "  COHP#       atomMU       atomNU     distance     translation      ICOHP (at) eF   for spin  1"

#: 真实文件的前两个键组（label 1 = Na1-Na1 5.69169 Å；label 2 = Na1-Na1 4.02464 Å），
#: 每组第一行是不带轨道后缀的“总 ICOHP”，其后是逐轨道分解行。行尾空格已去掉。
REAL_ROWS = """      1          Na1          Na1      5.69169       1  -1  -1           -0.00034
      1       Na1_3s       Na1_3s      5.69169       1  -1  -1            0.00044
      1     Na1_2p_y       Na1_3s      5.69169       1  -1  -1           -0.00000
      1       Na1_3s     Na1_2p_y      5.69169       1  -1  -1           -0.00000
      1     Na1_2p_x     Na1_2p_x      5.69169       1  -1  -1            0.00000
      2          Na1          Na1      4.02464       0   0  -1           -0.02923
      2       Na1_3s       Na1_3s      4.02464       0   0  -1           -0.02574
      2     Na1_2p_y       Na1_3s      4.02464       0   0  -1           -0.00087
      2     Na1_2p_z       Na1_3s      4.02464       0   0  -1           -0.00000
      2     Na1_2p_x       Na1_3s      4.02464       0   0  -1           -0.00087
      2       Na1_3s     Na1_2p_y      4.02464       0   0  -1           -0.00087
      2     Na1_2p_x     Na1_2p_x      4.02464       0   0  -1            0.00000"""


def _line(
    *, index: int, a1: str, a2: str, length: float, up: float, down: float | None = None
) -> str:
    """按 LOBSTER 5.x 列序写一行：``编号 atom1 atom2 距离 tx ty tz ICOHP(↑) [ICOHP(↓)]``。"""
    tail = f"  {down:12.5f}" if down is not None else ""
    return f"{index:7d}  {a1:>10s}  {a2:>10s}  {length:10.5f}      0   0   0  {up:12.5f}{tail}"


# ---------------------------------------------------------------------------
# 1. 真实 5.x 样例（8 列、逐轨道分辨）
# ---------------------------------------------------------------------------


def test_real_lobster_5x_sample_parses_and_is_not_empty() -> None:
    text = REAL_HEADER + "\n" + REAL_ROWS + "\n"
    entries = parse_icohplist(text)
    assert len(entries) == 2  # 两个键编号；轨道分解行归到各自的总行
    first, second = entries
    # 标签归一化成 CohpBond.pair 的形状（"Na1-Na1"），轨道后缀被去掉
    assert first.label == "Na1-Na1"
    assert first.length == pytest.approx(5.69169)
    assert first.total == pytest.approx(-0.00034)
    assert first.bond_index == 1
    assert first.translation == (1, -1, -1)
    assert first.orbital_resolved is True
    assert second.length == pytest.approx(4.02464)
    assert second.total == pytest.approx(-0.02923)
    assert second.translation == (0, 0, -1)


def test_old_parser_assumption_would_have_returned_an_empty_list() -> None:
    """E-12 的正面回归：旧实现读 ``tokens[2]``（atom2）当键长 → ValueError → continue。

    真实文件里第 3 列是原子名，所以旧路径必然抛 ValueError 并被吞成空列表；
    新实现必须读出数值。
    """
    text = REAL_HEADER + "\n" + REAL_ROWS + "\n"
    entries = parse_icohplist(text)
    assert entries, "真实格式必须解析出条目，不能返回空列表"
    assert all(entry.values for entry in entries)


def test_pymatgen_reads_the_same_real_sample_identically(tmp_path) -> None:
    """独立实现交叉验证：pymatgen ``Icohplist`` 与本解析器读同一份真实切片。

    pymatgen 是独立实现（``length = float(line_parts[3])``、键长与 ICOHP 的列位置
    按版本分支写死），两边得到同一组长度与 ICOHP 才说明本解析器的列序确实对。
    注意 pymatgen 不接受文件末尾多一个空行，这里按它的要求写单换行结尾。
    """
    pymatgen = pytest.importorskip("pymatgen.io.lobster")
    path = tmp_path / "ICOHPLIST.lobster"
    path.write_text((REAL_HEADER + "\n" + REAL_ROWS).rstrip() + "\n", encoding="utf-8")
    oracle = pymatgen.Icohplist(filename=str(path))
    entries = parse_icohplist(path.read_text(encoding="utf-8"))
    assert sorted(oracle.icohplist) == ["1", "2"]
    for entry, key in zip(entries, ("1", "2"), strict=True):
        reference = oracle.icohplist[key]
        assert entry.length == pytest.approx(reference["length"])
        assert entry.total == pytest.approx(next(iter(reference["icohp"].values())))


# ---------------------------------------------------------------------------
# 2. 5.x 自旋（9 列）与 3.x / 2.2.1（自旋向下另起一段）
# ---------------------------------------------------------------------------


def test_five_x_spin_polarized_has_both_spins_on_one_line() -> None:
    text = (
        REAL_HEADER
        + "\n"
        + _line(index=1, a1="Fe1", a2="Fe2", length=2.47, up=-1.5, down=-0.5)
        + "\n"
        + _line(index=2, a1="Fe1", a2="O3", length=2.01, up=-2.25, down=-0.75)
        + "\n"
    )
    entries = parse_icohplist(text)
    assert [entry.label for entry in entries] == ["Fe1-Fe2", "Fe1-O3"]
    assert entries[0].values == (pytest.approx(-1.5), pytest.approx(-0.5))
    assert entries[0].total == pytest.approx(-2.0)
    assert entries[1].values == (pytest.approx(-2.25), pytest.approx(-0.75))


def test_three_x_spin_split_into_two_blocks() -> None:
    """LOBSTER 3.x：8 列，自旋向下另起一段，段前重复一遍表头（pymatgen 同款判据）。"""
    mid_header = REAL_HEADER.replace("spin  1", "spin  2")
    text = (
        "\n".join(
            [
                REAL_HEADER,
                _line(index=1, a1="Al1", a2="O2", length=1.85, up=-1.234),
                _line(index=2, a1="Al3", a2="O2", length=1.92, up=-0.456),
                mid_header,
                _line(index=1, a1="Al1", a2="O2", length=1.85, up=-0.234),
                _line(index=2, a1="Al3", a2="O2", length=1.92, up=-0.056),
            ]
        )
        + "\n"
    )
    entries = parse_icohplist(text)
    assert len(entries) == 2
    assert entries[0].label == "Al1-O2"
    assert entries[0].values == (pytest.approx(-1.234), pytest.approx(-0.234))
    assert entries[1].total == pytest.approx(-0.512)


def test_two_two_one_layout_has_icohp_before_multiplicity() -> None:
    """LOBSTER 2.2.1：6 列 = ``编号 atom1 atom2 距离 ICOHP 多重度``。"""
    text = (
        "\n".join(
            [
                " ICOHPLIST.lobster (version 2.2.1)",
                "      1  Al1  O2  1.85000  -1.23400  2",
                "      2  Al3  O2  1.92000  -0.45600  1",
            ]
        )
        + "\n"
    )
    entries = parse_icohplist(text)
    assert [entry.length for entry in entries] == [pytest.approx(1.85), pytest.approx(1.92)]
    assert entries[0].total == pytest.approx(-1.234)
    assert entries[0].multiplicity == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# 3. 坏行 / 坏头：必须明确报错，不许静默空列表
# ---------------------------------------------------------------------------


def test_bad_data_row_raises_with_line_number() -> None:
    broken = REAL_HEADER + "\n" + REAL_ROWS + "\n" + "      3  Na1  Na1  不存在的距离  0 0 0 -0.1\n"
    with pytest.raises(SurfaceFormatError, match=r"无法按 8 列布局解析|第 13 行"):
        parse_icohplist(broken)


def test_wrong_column_count_raises() -> None:
    broken = REAL_HEADER + "\n" + REAL_ROWS + "\n" + "      3  Na1  Na1  4.0  0 0 0\n"
    with pytest.raises(SurfaceFormatError, match="列"):
        parse_icohplist(broken)


def test_empty_or_header_only_file_raises() -> None:
    with pytest.raises(SurfaceFormatError, match="没有数据行"):
        parse_icohplist("")
    with pytest.raises(SurfaceFormatError, match="没有数据行"):
        parse_icohplist(REAL_HEADER + "\n")


def test_unrecognized_layout_is_not_silently_swallowed() -> None:
    """旧实现最糟的路径：每行都 float 失败 ⇒ 返回 []，调用方以为"没有需要核对的键"。"""
    fake = "Al1 O2 1.85 1 -1.234\n"  # 5 列，不属于任何 LOBSTER 布局
    with pytest.raises(SurfaceFormatError):
        parse_icohplist(fake)


# ---------------------------------------------------------------------------
# 4. 对账路径：ICOHPLIST 的 ICOHP 与 COHPCAR 的积分末值能对上
# ---------------------------------------------------------------------------


def test_icohplist_entries_line_up_with_cohpcar_bond_labels() -> None:
    """``_icohp_mismatch`` 用 ``CohpBond.label`` 查 ICOHPLIST 的 label：

    这里直接验证两个文件的标签集合能相交（旧实现 label 是 ``al1-o2``/空列表，
    永远对不上）。
    """
    energies = np.linspace(-5.0, 5.0, 11)
    icohp = np.linspace(-1.0, -0.5, energies.size)
    cohp = np.zeros_like(energies)
    file = [
        " COHPCAR.lobster (version 5.0.0)",
        "  2  1  -5.000000  0.000000",
        " No.1:Al1->O2(1.850000)",
    ]
    # 列序：能量 + 每自旋 [平均值 COHP, 平均值 ICOHP, 逐键 COHP, 逐键 ICOHP]（1 自旋）
    for index in range(energies.size):
        file.append(
            " ".join(
                f"{value:9.5f}"
                for value in (
                    energies[index],
                    0.0,
                    icohp[index],
                    cohp[index],
                    icohp[index],
                )
            )
        )
    parsed_cohp = parse_cohpcar("\n".join(file) + "\n")
    entries = parse_icohplist(
        REAL_HEADER + "\n" + _line(index=1, a1="Al1", a2="O2", length=1.85, up=-0.5) + "\n"
    )
    bond_labels = {bond.label for bond in parsed_cohp.bonds()}
    assert bond_labels == {"Al1-O2"}
    by_label = {entry.label: entry for entry in entries}
    assert "Al1-O2" in by_label
    assert by_label["Al1-O2"].total == pytest.approx(-0.5)


def test_icohp_entry_dataclass_accepts_extra_provenance_fields() -> None:
    entry = IcohpEntry(
        label="Al1-O2",
        length=1.85,
        multiplicity=1.0,
        values=(-1.0, -0.5),
        bond_index=7,
        atom1="Al1",
        atom2="O2",
        translation=(1, 0, -1),
    )
    assert entry.total == pytest.approx(-1.5)
    assert entry.bond_index == 7
