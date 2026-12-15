"""P3-06：OUTCAR/OSZICAR 磁学段的解析回归（真实样本，不是合成格式）。

样本是 test-host 上 VASP 6.5.0 实跑的 bcc Fe（P3-06，2026-11-24）切出来的：
``Fe_ncl.OUTCAR``（LNONCOLLINEAR + LSORBIT，SAXIS=0 0 1，LORBIT=11）与
``Fe_col.OUTCAR``（共线 ISPIN=2，LORBIT=11）。切法见
``assayer/.assayer-test/extract_mag_fixture.py``（头 + 最后 6 个电子步 + 变换矩阵块）。
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from assayer.engines.vasp.magnetization import (
    MagneticMoments,
    MagnetismFormatError,
    MomentVector,
    parse_magmom_echo,
    parse_magnetic_moments,
    parse_magnetic_moments_file,
    parse_oszicar_magnetization,
    parse_saxis_echo,
)
from assayer.models.magnetism import from_cartesian, to_cartesian

FIXTURES = Path(__file__).parent / "fixtures" / "magnetism"


@pytest.fixture(scope="module")
def noncollinear() -> MagneticMoments:
    return parse_magnetic_moments_file(FIXTURES / "Fe_ncl.OUTCAR")


@pytest.fixture(scope="module")
def collinear() -> MagneticMoments:
    return parse_magnetic_moments_file(FIXTURES / "Fe_col.OUTCAR")


# ------------------------------------------------------------------ 总磁矩


def test_noncollinear_total_moment_is_a_vector(noncollinear: MagneticMoments) -> None:
    """非共线：磁矩是三分量矢量，模长才是"磁矩"。"""
    assert noncollinear.noncollinear
    moment = noncollinear.series.moment
    assert moment.magnitude == pytest.approx(4.5623, abs=1e-3)
    assert moment.z == pytest.approx(4.5623, abs=1e-3)
    assert abs(moment.x) < 1e-2 and abs(moment.y) < 1e-2


def test_collinear_total_moment_is_a_scalar(collinear: MagneticMoments) -> None:
    assert not collinear.noncollinear
    assert collinear.series.moment.magnitude == pytest.approx(4.5739, abs=1e-3)
    assert collinear.series.moment.x == 0.0


def test_series_keeps_every_electronic_step(noncollinear: MagneticMoments) -> None:
    """多个电子步都保留（切样本时特意留了若干步，正是为了能测方向漂移）。"""
    assert len(noncollinear.series.steps) >= 6
    assert [step.index for step in noncollinear.series.steps] == list(
        range(1, len(noncollinear.series.steps) + 1)
    )


def test_augmentation_part_is_attached(noncollinear: MagneticMoments) -> None:
    """``augmentation part``（PAW 球内）要和同一电子步配对，不能错位一行。"""
    step = noncollinear.series.final
    assert step.augmentation is not None
    assert 0.0 < step.augmentation.magnitude < step.moment.magnitude


def test_transverse_drift_is_small_for_a_fixed_axis(noncollinear: MagneticMoments) -> None:
    """SAXIS 扫描里磁矩方向是变分自由度：这里量出它究竟漂了多少。"""
    drift = noncollinear.series.transverse_drift()
    assert 0.0 <= drift < 0.01


def test_transverse_drift_detects_a_rotating_moment() -> None:
    """人为构造一段"磁矩在转"的序列：漂移必须能被测出来（否则该字段永远等于 0）。"""
    from assayer.models.magnetism import MagnetizationSeries, MagnetizationStep

    steps = [
        MagnetizationStep(
            index=index, electrons=16.0, moment=MomentVector(x=float(index) * 0.1, z=2.0)
        )
        for index in range(1, 6)
    ]
    series = MagnetizationSeries(steps=steps)
    assert series.transverse_drift(skip=0) > 0.2


# ------------------------------------------------------------------ 位点表


def test_noncollinear_has_three_site_tables(noncollinear: MagneticMoments) -> None:
    components = [table.component for table in noncollinear.tables if table.kind == "magnetization"]
    assert components == ["x", "y", "z"]
    assert noncollinear.tables[0].channels == ("s", "p", "d", "tot")
    assert len(noncollinear.tables[0].rows) == 2


def test_site_moment_magnitudes_are_combined(noncollinear: MagneticMoments) -> None:
    """逐位点磁矩的模长由三个分量合成（2.29 μB/Fe）。"""
    magnitudes = noncollinear.site_moment_magnitudes()
    assert len(magnitudes) == 2
    assert all(value == pytest.approx(2.292, abs=2e-3) for value in magnitudes)


def test_orbital_breakdown_sums_to_the_site_moment(noncollinear: MagneticMoments) -> None:
    """s/p/d 之和应等于位点之和（同一张表的 tot 列）。"""
    orbitals = noncollinear.orbital_breakdown("z")
    total = sum(orbitals.values())
    sites = sum(noncollinear.component("z"))
    # OUTCAR 的位点表只印 3 位小数：求和一致到 0.001 以内就是同一张表
    assert total == pytest.approx(sites, abs=2e-3)
    assert orbitals["d"] > 2.0  # 3d 铁的磁矩主要来自 d 通道


def test_collinear_single_table_is_relabelled_total(collinear: MagneticMoments) -> None:
    """共线时 VASP 也把唯一的磁矩表印成 ``magnetization (x)``，那是标量不是 x 分量。"""
    assert collinear.has_site_data
    assert collinear.table("magnetization").component == "total"
    assert collinear.table("charge").component == "total"


def test_charge_table_site_totals(collinear: MagneticMoments) -> None:
    totals = collinear.table("charge").site_totals
    assert len(totals) == 2
    assert all(6.0 < value < 8.0 for value in totals)


# ------------------------------------------------------------------ 参考系


def test_saxis_echo_defaults_to_z() -> None:
    assert parse_saxis_echo("nothing here") == (0.0, 0.0, 1.0)


def test_saxis_echo_reads_the_bracketed_line() -> None:
    text = "   [   SAXIS = 1 0 0]\n"
    assert parse_saxis_echo(text) == (1.0, 0.0, 0.0)


def test_magmom_echo_takes_the_last_occurrence() -> None:
    text = "   [   MAGMOM = 1.0 1.0]\n ... \n   [   MAGMOM = 0 0 2.2 0 0 2.2]\n"
    assert parse_magmom_echo(text) == (0.0, 0.0, 2.2, 0.0, 0.0, 2.2)


def test_transformation_matrix_is_read_from_outcar(noncollinear: MagneticMoments) -> None:
    """OUTCAR 自己印的「SAXIS → cartesian」矩阵：换算方向优先用它。"""
    matrix = noncollinear.cartesian_matrix
    assert matrix is not None
    assert matrix[2][2] == pytest.approx(1.0, abs=1e-6)


def test_to_cartesian_points_along_saxis() -> None:
    """自旋子基底的 ``σ₃`` 必须指向 SAXIS：``to_cartesian((0,0,1), saxis) ≈ ŝ``。"""
    for saxis in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 1.0, 1.0)):
        norm = math.sqrt(sum(component * component for component in saxis))
        unit = tuple(component / norm for component in saxis)
        mapped = to_cartesian((0.0, 0.0, 1.0), saxis)
        for got, want in zip(mapped, unit, strict=True):
            assert got == pytest.approx(want, abs=1e-9)


def test_to_cartesian_is_invertible() -> None:
    saxis = (1.0, 2.0, 3.0)
    vector = (0.4, -1.2, 2.5)
    assert to_cartesian(from_cartesian(vector, saxis), saxis) == pytest.approx(vector, abs=1e-12)


def test_to_cartesian_rejects_zero_saxis() -> None:
    with pytest.raises(MagnetismFormatError):
        to_cartesian((0.0, 0.0, 1.0), (0.0, 0.0, 0.0))


# ------------------------------------------------------------------ OSZICAR


def test_oszicar_collinear_mag_column() -> None:
    text = "   1 F= -.16371629E+02 E0= -.16370790E+02  d E =-.167829E-02  mag=     2.1980\n"
    rows = parse_oszicar_magnetization(text)
    assert len(rows) == 1
    step, energy, moment = rows[0]
    assert step == 1
    assert energy == pytest.approx(-16.371629)
    assert moment.magnitude == pytest.approx(2.198, abs=1e-6)


def test_oszicar_noncollinear_mag_has_three_components() -> None:
    text = "   1 F= -.16371629E+02 E0= -.16370790E+02  d E =-.167829E-02  mag=     0.0000     0.0000     4.0118\n"
    rows = parse_oszicar_magnetization(text)
    moment = rows[0][2]
    assert moment.components == pytest.approx((0.0, 0.0, 4.0118))


# ------------------------------------------------------------------ 错误路径


def test_missing_magnetization_raises() -> None:
    with pytest.raises(MagnetismFormatError, match=r"ISPIN=1|没有"):
        parse_magnetic_moments(" free  energy   TOTEN  =  -1.0 eV\n")


def test_site_table_with_wrong_column_count_raises() -> None:
    text = (
        " magnetization (x)\n\n"
        "# of ion       s       p       d       tot\n"
        "------------------------------------------\n"
        "    1        0.000   0.001   2.000\n"
    )
    with pytest.raises(MagnetismFormatError, match="列"):
        parse_magnetic_moments(text + " number of electron  16.0 magnetization  0.0\n")


def test_moment_with_two_values_raises() -> None:
    """1 个（共线）或 3 个（非共线）之外的个数都是格式错，不能猜。"""
    with pytest.raises(MagnetismFormatError):
        MomentVector.from_components([1.0, 2.0])
