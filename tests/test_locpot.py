"""LOCPOT 解析、平面平均与势能对齐的单元测试。

样本在 ``tests/fixtures/locpot`` 下，是脚本生成的**合成**文本：4 个 Al 原子
放在 c = 25 Å 的板层里，真空区势能严格等于常数平台（-4.0 eV），板层区是
解析定义的势阱 + 面内起伏（面内起伏在整平面上平均为 0）。因此"平台值 =
-4.0"是**可解析验证**的期望值，不是从实现输出反推出来的。

覆盖三类真实风险：

* 网格布局歧义：细网格行可写可不写，只能按数据个数判断；个数不对时必须
  报出两个期望数，而不是错位读进势能；
* 坐标块多列/无空行/CRLF/三种指数写法等真实文件噪声；
* 势能对齐的前置条件：网格、晶格、原子数不一致时拒绝，窗口越界/为空时拒绝
  ——这些是"算出一个看起来正常的错数"的入口。
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from assayer.engines.vasp.locpot import (
    LocpotData,
    LocpotFormatError,
    parse_locpot,
    planar_average,
    potential_alignment,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "locpot"
NGF = FIXTURES / "Al4_slab_ngf.LOCPOT"
NO_NGF = FIXTURES / "Al4_slab_no_ngf.LOCPOT"

COARSE_GRID = (6, 6, 40)
FINE_GRID = (12, 12, 80)
VACUUM_EV = -4.0
SLAB_START = 0.36
SLAB_END = 0.64
SLAB_RAMP = 0.04
OFFSET_EV = 0.4375


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _slab_window(z: float) -> float:
    """与 ``make_locpot.py`` 相同的板层权重（测试独立实现，不复用生成器）。"""
    if z <= SLAB_START or z >= SLAB_END:
        return 0.0
    if z < SLAB_START + SLAB_RAMP:
        t = (z - SLAB_START) / SLAB_RAMP
        return t * t * (3.0 - 2.0 * t)
    if z > SLAB_END - SLAB_RAMP:
        t = (SLAB_END - z) / SLAB_RAMP
        return t * t * (3.0 - 2.0 * t)
    return 1.0


def _defect_potentials(
    reference: LocpotData,
    *,
    offset: float = OFFSET_EV,
    amplitude: float = 2.0,
) -> list[float]:
    """参考势 + 常数偏移 + 只存在于板层内的局域扰动（真空里严格为 0）。"""
    nx, ny, nz = reference.fine_grid or reference.grid
    values: list[float] = []
    for k in range(nz):
        z = (k + 0.5) / nz
        weight = _slab_window(z)
        bump = amplitude * weight * (1.0 + math.cos(2.0 * math.pi * z))
        for j in range(ny):
            for i in range(nx):
                values.append(reference.value_at(i, j, k) + offset + bump)
    return values


def _render_locpot(
    data: LocpotData,
    potentials: list[float],
    *,
    grid: tuple[int, int, int] | None = None,
    fine_grid: tuple[int, int, int] | None = None,
    blank_line: bool = True,
    fmt: str = "{:.10E}",
) -> str:
    """按与 fixture 相同的布局重写一份文本（用于构造缺陷/坏样本）。"""
    lines: list[str] = ["synthetic defect", f"  {data.scale:.10f}"]
    for row in data.lattice:
        lines.append("  " + " ".join(f"{value: .10f}" for value in row))
    lines.append("  " + " ".join(data.species))
    lines.append("  " + " ".join(str(count) for count in data.counts))
    lines.append("Direct")
    for coord in data.frac_coords:
        lines.append("  " + " ".join(f"{value: .10f}" for value in coord))
    if blank_line:
        lines.append("")
    actual_grid = grid if grid is not None else data.grid
    lines.append("  " + " ".join(str(value) for value in actual_grid))
    if fine_grid is not None:
        lines.append("  " + " ".join(str(value) for value in fine_grid))
    for start in range(0, len(potentials), 5):
        chunk = potentials[start : start + 5]
        lines.append(" ".join(fmt.format(value) for value in chunk))
    return "\n".join(lines) + "\n"


def _tiny_locpot(
    data_lines: list[str],
    *,
    coords: list[str] | None = None,
    selective: bool = False,
) -> str:
    """最小 1 原子 / 2×2×2 网格文本，用来单独测格式噪声。"""
    coords = coords if coords is not None else ["0.0 0.0 0.0"]
    lines = [
        "tiny",
        "1.0",
        "2.0 0.0 0.0",
        "0.0 2.0 0.0",
        "0.0 0.0 2.0",
        "Al",
        str(len(coords)),
    ]
    if selective:
        lines.append("Selective dynamics")
    lines.append("Direct")
    lines.extend(coords)
    lines.append("2 2 2")
    lines.extend(data_lines)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1. 两种网格布局
# ---------------------------------------------------------------------------


def test_parse_fine_grid_layout() -> None:
    data = parse_locpot(_read(NGF))
    assert data.grid == COARSE_GRID
    assert data.fine_grid == FINE_GRID
    assert len(data.potentials) == FINE_GRID[0] * FINE_GRID[1] * FINE_GRID[2]
    assert data.n_atoms == 4
    assert data.species == ("Al",)
    assert data.counts == (4,)
    assert data.scale == pytest.approx(1.0)
    assert data.cell_lengths == pytest.approx((8.0, 8.0, 25.0))
    # 合成样本必须真的小到能入库
    assert NGF.stat().st_size < 100 * 1024


def test_parse_without_fine_grid_layout() -> None:
    data = parse_locpot(_read(NO_NGF))
    assert data.grid == COARSE_GRID
    assert data.fine_grid is None
    assert len(data.potentials) == COARSE_GRID[0] * COARSE_GRID[1] * COARSE_GRID[2]
    assert data.potentials[0] == pytest.approx(VACUUM_EV)
    assert data.n_atoms == 4
    assert NO_NGF.stat().st_size < 100 * 1024


def test_both_layouts_describe_same_geometry_and_plateau() -> None:
    fine = parse_locpot(_read(NGF))
    coarse = parse_locpot(_read(NO_NGF))
    assert fine.frac_coords == coarse.frac_coords
    assert fine.lattice == coarse.lattice
    assert fine.cell_lengths == pytest.approx(coarse.cell_lengths)
    assert planar_average(fine).values[0] == pytest.approx(VACUUM_EV)
    assert planar_average(coarse).values[0] == pytest.approx(VACUUM_EV)


def test_ambiguous_layout_prefers_coarse_grid() -> None:
    # 人为构造：按粗网格解释有 4 个数据值、按细网格解释有 1 个，两个假设都成立。
    # 规格要求这种退化情形用粗网格，避免把细网格头当成势能值。
    text = _tiny_locpot(["1 1 1 0.5"]).replace("2 2 2", "1 1 4")
    data = parse_locpot(text)
    assert data.grid == (1, 1, 4)
    assert data.fine_grid is None
    assert data.potentials == pytest.approx((1.0, 1.0, 1.0, 0.5))


# ---------------------------------------------------------------------------
# 2. 平面平均
# ---------------------------------------------------------------------------


def test_planar_average_positions_are_plane_centres() -> None:
    data = parse_locpot(_read(NO_NGF))
    average = planar_average(data)
    assert average.axis == 2
    assert average.lattice_length == pytest.approx(25.0)
    assert len(average.positions) == 40
    assert average.positions[0] == pytest.approx(0.5 / 40 * 25.0)
    assert average.positions[-1] == pytest.approx(39.5 / 40 * 25.0)
    assert average.positions[1] - average.positions[0] == pytest.approx(25.0 / 40)

    along_a = planar_average(data, axis=0)
    assert along_a.lattice_length == pytest.approx(8.0)
    assert len(along_a.positions) == 6
    assert along_a.positions[0] == pytest.approx(0.5 / 6 * 8.0)


def test_planar_average_plateau_and_slab_values() -> None:
    values = planar_average(parse_locpot(_read(NO_NGF))).values
    # 窗口 (0, 0.25) 内的 10 个面全部落在真空里：平台必须严格是 -4.0
    assert values[:10] == pytest.approx([VACUUM_EV] * 10, abs=1e-9)
    # 板层中心（分数坐标 0.5）是势阱底部 -4.0 - 7.0；面内起伏平均后为 0
    assert values[20] == pytest.approx(-11.0, abs=1e-6)

    fine_values = planar_average(parse_locpot(_read(NGF))).values
    assert len(fine_values) == 80
    assert fine_values[:10] == pytest.approx([VACUUM_EV] * 10, abs=1e-9)
    assert fine_values[40] == pytest.approx(-11.0, abs=1e-6)


def test_planar_average_rejects_bad_axis() -> None:
    data = parse_locpot(_read(NO_NGF))
    with pytest.raises(LocpotFormatError, match="axis"):
        planar_average(data, axis=3)


def test_value_at_uses_fortran_order_and_checks_bounds() -> None:
    data = parse_locpot(_read(NO_NGF))
    nx, ny, _ = data.grid
    for i, j, k in ((0, 0, 0), (2, 5, 13), (5, 1, 39)):
        assert data.value_at(i, j, k) == data.potentials[i + nx * (j + ny * k)]

    for i, j, k in ((6, 0, 0), (-1, 0, 0), (0, 6, 0), (0, 0, 40)):
        with pytest.raises(IndexError):
            data.value_at(i, j, k)

    # 有细网格时，value_at 的边界是细网格（势能写在细 FFT 网格上）
    fine = parse_locpot(_read(NGF))
    assert fine.value_at(11, 11, 79) == fine.potentials[-1]
    with pytest.raises(IndexError):
        fine.value_at(12, 0, 0)


# ---------------------------------------------------------------------------
# 3. 势能对齐
# ---------------------------------------------------------------------------


def test_potential_alignment_recovers_constant_offset() -> None:
    reference = parse_locpot(_read(NO_NGF))
    defect = parse_locpot(_render_locpot(reference, _defect_potentials(reference)))

    result = potential_alignment(defect, reference)
    assert result.window == (0.0, 0.25)
    assert result.delta_v_ev == pytest.approx(OFFSET_EV, abs=1e-9)
    assert result.spread_ev == pytest.approx(0.0, abs=1e-12)
    assert result.defect_mean_ev - result.reference_mean_ev == pytest.approx(OFFSET_EV, abs=1e-9)
    assert len(result.positions_ev) == 10
    assert result.positions_ev[0][0] == pytest.approx(0.5 / 40 * 25.0)
    assert all(
        difference == pytest.approx(OFFSET_EV, abs=1e-9) for _, difference in result.positions_ev
    )

    # 符号约定：反过来相减必须得到 -ΔV
    reverse = potential_alignment(reference, defect)
    assert reverse.delta_v_ev == pytest.approx(-OFFSET_EV, abs=1e-9)


def test_potential_alignment_works_on_fine_grid_data() -> None:
    reference = parse_locpot(_read(NGF))
    defect_text = _render_locpot(
        reference,
        _defect_potentials(reference),
        fine_grid=FINE_GRID,
    )
    defect = parse_locpot(defect_text)
    result = potential_alignment(defect, reference)
    # 细网格下真空窗口里有 20 个平面中心（80 × 0.25）
    assert len(result.positions_ev) == 20
    assert result.delta_v_ev == pytest.approx(OFFSET_EV, abs=1e-9)
    assert result.spread_ev == pytest.approx(0.0, abs=1e-12)
    assert result.positions_ev[0][0] == pytest.approx(0.5 / 80 * 25.0)


def test_potential_alignment_spread_flags_non_flat_window() -> None:
    reference = parse_locpot(_read(NO_NGF))
    defect = parse_locpot(_render_locpot(reference, _defect_potentials(reference)))
    # 窗口移进板层：局域扰动随 z 变化，spread 应当明显大于 0
    result = potential_alignment(defect, reference, window=(0.4, 0.6))
    assert result.spread_ev > 0.1
    assert result.delta_v_ev != pytest.approx(OFFSET_EV, abs=1e-6)


def test_potential_alignment_requires_same_grid() -> None:
    fine = parse_locpot(_read(NGF))
    coarse = parse_locpot(_read(NO_NGF))
    with pytest.raises(LocpotFormatError, match="同一网格"):
        potential_alignment(fine, coarse)


@pytest.mark.parametrize("window", [(-0.1, 0.2), (0.0, 1.2), (0.4, 0.4), (0.5, 0.4)])
def test_potential_alignment_rejects_invalid_window(
    window: tuple[float, float],
) -> None:
    reference = parse_locpot(_read(NO_NGF))
    with pytest.raises(LocpotFormatError, match="窗口"):
        potential_alignment(reference, reference, window=window)


def test_potential_alignment_rejects_window_without_planes() -> None:
    reference = parse_locpot(_read(NO_NGF))
    # 40 个平面的中心最小是 0.0125，窗口 (0, 0.001) 里一个都没有
    with pytest.raises(LocpotFormatError, match="没有平面"):
        potential_alignment(reference, reference, window=(0.0, 0.001))


# ---------------------------------------------------------------------------
# 4. 坏输入与格式噪声
# ---------------------------------------------------------------------------


def test_empty_text_rejected() -> None:
    for text in ("", "   \n\n"):
        with pytest.raises(LocpotFormatError, match="为空"):
            parse_locpot(text)


def test_missing_potential_data_rejected() -> None:
    reference = parse_locpot(_read(NO_NGF))
    text = _render_locpot(reference, [])
    with pytest.raises(LocpotFormatError) as excinfo:
        parse_locpot(text)
    message = str(excinfo.value)
    assert "读到" in message
    assert str(COARSE_GRID[0] * COARSE_GRID[1] * COARSE_GRID[2]) in message


def test_token_count_mismatch_reports_both_expected_counts() -> None:
    lines = _read(NGF).splitlines()
    last = max(index for index, line in enumerate(lines) if line.strip())
    tokens = lines[last].split()
    lines[last] = " ".join(tokens[:-1])  # 删掉最后一个势能值
    bad_text = "\n".join(lines)

    with pytest.raises(LocpotFormatError) as excinfo:
        parse_locpot(bad_text)
    message = str(excinfo.value)
    assert "读到" in message
    assert str(COARSE_GRID[0] * COARSE_GRID[1] * COARSE_GRID[2]) in message
    assert str(FINE_GRID[0] * FINE_GRID[1] * FINE_GRID[2]) in message


def test_scientific_exponent_variants() -> None:
    text = _tiny_locpot(
        [
            "0.123456789E+02 -0.123456E+02 1.2345E+02 4.5",
            "1.0 2.0 3.0 4.0",
        ]
    )
    data = parse_locpot(text)
    assert data.potentials == pytest.approx((12.3456789, -12.3456, 123.45, 4.5, 1.0, 2.0, 3.0, 4.0))


def test_coordinate_extra_columns_and_selective_dynamics() -> None:
    text = _tiny_locpot(
        ["1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0"],
        coords=["0.0 0.0 0.0 T T T"],
        selective=True,
    )
    data = parse_locpot(text)
    assert data.frac_coords == ((0.0, 0.0, 0.0),)
    assert data.n_atoms == 1


def test_crlf_line_endings() -> None:
    lf = _read(NGF)
    crlf = lf.replace("\n", "\r\n")
    lf_data = parse_locpot(lf)
    crlf_data = parse_locpot(crlf)
    assert crlf_data.grid == lf_data.grid
    assert crlf_data.fine_grid == lf_data.fine_grid
    assert crlf_data.potentials == lf_data.potentials
    assert crlf_data.frac_coords == lf_data.frac_coords
