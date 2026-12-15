"""P1/E-13：DOSCAR 的 4 列投影不是"唯一等于 LORBIT=11 lm_sp"。

**夹具格式来源**：

* VASP Wiki DOSCAR / LORBIT 页：``LORBIT=10`` 写 l 分解（s/p/d，含 f 价电子时多一列
  f："depending on the system, an 'f' column is written as well"），
  ``LORBIT=11`` 写 lm 分解（s + 3p + 5d + 7f）；DOSCAR 首部**不记录 LORBIT**。
  因此"每自旋 4 个分量"有两种互斥含义：``LORBIT=11`` 的 s/p 体系
  ``s, p_y, p_z, p_x``，或 ``LORBIT=10`` 的含 f 体系 ``s, p, d, f``。
* 真实夹具：``tests/fixtures/doscar/DOSCAR.Si2_lorbit11_real.gz``（VASP 6.5.0，
  Si ISPIN=1 LORBIT=11，每自旋 9 个 lm 分量）与 ``DOSCAR.Fe1_lorbit11_ispin2_real.gz``
  （Fe ISPIN=2）——用来钉住"既有 9 列路径不回退"。
* 4/16/3 分量的合成样本按上面 Wiki 的列定义拼接（每行 = 能量 + 1+分量数 列），
  合成只用于构造可解析的列结构，判定口径由 Wiki 文字给出。

2026-12-13 审查 E-13（``doscar.py:45,311-317``）：旧实现把"每自旋 4 列"唯一映射成
``lm_sp``，LORBIT=10 的 f 体系会被静默折成 ``元素:p``（p+d+f 之和），d/f 道消失。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from assayer.engines.vasp.doscar import DoscarFormatError, parse_doscar, parse_doscar_file

REAL_FIXTURES = Path(__file__).parent / "fixtures" / "doscar"
REAL_SI_LORBIT11 = REAL_FIXTURES / "DOSCAR.Si2_lorbit11_real.gz"

#: 4 个能量点；首部 E(max)/E(min)/NEDOS/E(fermi) 与数据行自洽。
ENERGIES = (-1.0, 0.0, 1.0, 2.0)
NEDOS = len(ENERGIES)


def _doscar(*, components: int, spins: int = 1, species: str = "Si") -> str:
    """按 VASP DOSCAR 真实布局拼一份最小文件（1 个离子）。

    布局：6 行首部 → ``NEDOS`` 行总 DOS（3 列 / ISPIN=2 为 5 列）→
    每个离子：**重复一遍首部第 6 行** + ``NEDOS`` 行投影（能量 + 分量列；
    ISPIN=2 时按 ``c1↑ c1↓ c2↑ c2↓ …`` 交错，与真实 VASP 一致）。
    """
    ncdij = 2 if spins == 2 else 1
    lines = [
        f"{1:5d}{1:5d}{1:5d}{ncdij:5d}",
        "  0.4000000E+02  0.5000000E+01  0.5000000E+01  0.5000000E+01  0.1000000E-15",
        "  1.0000000E-04",
        "  CAR",
        f" {species} E-13 fixture",
        "  2.0000  -1.0000  4  0.0000  1.0000",
    ]
    for energy in ENERGIES:
        if spins == 2:
            lines.append(f"{energy:10.6f}{0.50:10.6f}{0.40:10.6f}{0.0:10.6f}{0.0:10.6f}")
        else:
            lines.append(f"{energy:10.6f}{0.90:10.6f}{0.0:10.6f}")
    lines.append("  2.0000  -1.0000  4  0.0000  1.0000")  # 真实 VASP 在投影块前重复首部行
    for energy in ENERGIES:
        # 第 k 个分量（0-based）的值 = 0.1 * (k + 1)；自旋通道用 0.5 倍缩放区分
        values: list[float] = []
        for component in range(components):
            for spin in range(spins):
                values.append(0.1 * (component + 1) * (1.0 if spin == 0 else 0.5))
        lines.append(f"{energy:10.6f}" + "".join(f"{value:10.6f}" for value in values))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1. 4 列二义性：参数（lorbit / orbital_scheme）决定语义
# ---------------------------------------------------------------------------


def test_four_columns_with_lorbit_11_are_lm_sp() -> None:
    """s, p_y, p_z, p_x：p 道 = p_y + p_z + p_x 三列之和。"""
    dos = parse_doscar(_doscar(components=4), species=["Si"], lorbit=11)
    assert list(dos.orbital_labels) == ["s", "p_y", "p_z", "p_x"]
    assert set(dos.projection_keys()) == {"Si:s", "Si:p"}
    assert dos.projected["up"]["Si:s"][0] == pytest.approx(0.1)
    assert dos.projected["up"]["Si:p"][0] == pytest.approx(0.2 + 0.3 + 0.4)


def test_four_columns_with_lorbit_10_are_l_decomposed_spdf() -> None:
    """s, p, d, f：四列各自成道；旧实现会把它们折成一个错的 p 道。"""
    dos = parse_doscar(_doscar(components=4), species=["Si"], lorbit=10)
    assert list(dos.orbital_labels) == ["s", "p", "d", "f"]
    assert set(dos.projection_keys()) == {"Si:s", "Si:p", "Si:d", "Si:f"}
    assert dos.projected["up"]["Si:p"][0] == pytest.approx(0.2)
    assert dos.projected["up"]["Si:d"][0] == pytest.approx(0.3)
    assert dos.projected["up"]["Si:f"][0] == pytest.approx(0.4)
    # 旧行为：p 道 = 0.2+0.3+0.4；d/f 道不存在
    assert dos.projected["up"]["Si:p"][0] != pytest.approx(0.9)


def test_four_columns_without_lorbit_is_refused_not_guessed() -> None:
    with pytest.raises(DoscarFormatError, match="二义"):
        parse_doscar(_doscar(components=4), species=["Si"])


def test_four_columns_can_be_resolved_by_explicit_scheme() -> None:
    lm = parse_doscar(_doscar(components=4), species=["Si"], orbital_scheme="lm_sp")
    l_decomposed = parse_doscar(_doscar(components=4), species=["Si"], orbital_scheme="l_spdf")
    assert list(lm.orbital_labels) == ["s", "p_y", "p_z", "p_x"]
    assert list(l_decomposed.orbital_labels) == ["s", "p", "d", "f"]
    with pytest.raises(DoscarFormatError, match="lm_spd"):
        parse_doscar(_doscar(components=4), species=["Si"], orbital_scheme="lm_spd")


def test_four_columns_spin_polarized_keeps_interleaving() -> None:
    """ISPIN=2 的 4 分量/自旋 = 8 个分量列，按分量交错；两通道都要读对。"""
    dos = parse_doscar(_doscar(components=4, spins=2), species=["Si"], lorbit=11)
    assert dos.spins == ("up", "down")
    assert dos.projected["up"]["Si:p"][0] == pytest.approx(0.9)
    assert dos.projected["down"]["Si:p"][0] == pytest.approx(0.45)


# ---------------------------------------------------------------------------
# 2. 既有列数路径不回退（1 / 3 / 9 / 16）
# ---------------------------------------------------------------------------


def test_nine_components_still_auto_map_to_lm_spd() -> None:
    dos = parse_doscar(_doscar(components=9), species=["Si"])
    assert len(dos.orbital_labels) == 9
    assert list(dos.orbital_labels[:4]) == ["s", "p_y", "p_z", "p_x"]
    assert set(dos.projection_keys()) == {"Si:s", "Si:p", "Si:d"}


def test_sixteen_components_still_auto_map_to_lm_spdf() -> None:
    dos = parse_doscar(_doscar(components=16), species=["Si"])
    assert len(dos.orbital_labels) == 16
    assert dos.orbital_labels[-1] == "f_x(x2-3y2)"
    assert set(dos.projection_keys()) == {"Si:s", "Si:p", "Si:d", "Si:f"}


def test_three_components_still_auto_map_to_l_spd() -> None:
    dos = parse_doscar(_doscar(components=3), species=["Si"])
    assert list(dos.orbital_labels) == ["s", "p", "d"]


def test_one_component_is_s_only() -> None:
    dos = parse_doscar(_doscar(components=1), species=["Si"])
    assert list(dos.orbital_labels) == ["s"]
    assert set(dos.projection_keys()) == {"Si:s"}


def test_real_vasp_lorbit11_si_fixture_still_parses() -> None:
    """真实 VASP 6.5.0 Si（LORBIT=11、ISPIN=1、9 个 lm 分量）走 auto 必须不回退。"""
    dos = parse_doscar_file(REAL_SI_LORBIT11, species=["Si", "Si"])
    assert len(dos.orbital_labels) == 9
    assert set(dos.projection_keys()) == {"Si:s", "Si:p", "Si:d"}


# ---------------------------------------------------------------------------
# 3. lorbit 与分量数不自洽时必须报错
# ---------------------------------------------------------------------------


def test_lorbit_10_with_nine_components_is_inconsistent() -> None:
    with pytest.raises(DoscarFormatError, match="LORBIT=10"):
        parse_doscar(_doscar(components=9), species=["Si"], lorbit=10)


def test_lorbit_11_with_three_components_is_inconsistent() -> None:
    with pytest.raises(DoscarFormatError, match="LORBIT=11"):
        parse_doscar(_doscar(components=3), species=["Si"], lorbit=11)


def test_lorbit_must_be_10_or_11() -> None:
    with pytest.raises(DoscarFormatError, match="lorbit"):
        parse_doscar(_doscar(components=4), species=["Si"], lorbit=12)
