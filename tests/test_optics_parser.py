"""VASP 介电函数解析器（任务 P3-05）。

这组测试盯的都是**不报错就错**的读法：

1. **两种口径不能混**：``density-density`` 的 ε₂(0)=0、``current-current`` 的
   ε₂(0)=62.5（ω→0 发散）。用错口径，吸收边会落在 0 eV。
2. **列按标签、行按能量**：标签行缺失时退回规范顺序；标签重复/不认识要报错，
   不能"按位置凑"。
3. **NEDOS 的前缀陷阱**：OUTCAR 里还有 ``EFERMI_NEDOS = 21``，裸正则会把
   NEDOS 读成 21（真实踩过）。
4. **半截块比没有块更危险**：缺实部、网格不等长、``*******`` 溢出都必须抛错。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from assayer.engines.vasp.dielectric import (
    DIELECTRIC_COMPONENTS,
    DielectricFormatError,
    parse_dielectric,
    parse_optics_settings,
    undersampling_note,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "optics"
SI = FIXTURES / "Si_dielectric.OUTCAR"

HEADER_IMAG = (
    "   frequency dependent IMAGINARY DIELECTRIC FUNCTION "
    "(independent particle, no local field effects) density-density"
)
HEADER_REAL = (
    "   frequency dependent      REAL DIELECTRIC FUNCTION "
    "(independent particle, no local field effects) density-density"
)
COLUMNS = "     E(ev)      X         Y         Z        XY        YZ        ZX"
RULE = "  " + "-" * 100


def _block(
    header: str, rows: list[tuple[float, ...]], columns: str = COLUMNS, rule: str = RULE
) -> str:
    lines = [header, columns, rule]
    lines.extend("  " + "  ".join(f"{value:12.6f}" for value in row) for row in rows)
    return "\n".join(lines)


def _rows(count: int, offset: float = 0.0, **overrides: float) -> list[tuple[float, ...]]:
    rows = []
    for index in range(count):
        energy = index * 0.5
        base = 1.0 + offset + index
        row = (energy, base, base, base, 0.0, 0.0, 0.0)
        if "real" in overrides:
            row = (energy, overrides["real"], overrides["real"], overrides["real"], 0.0, 0.0, 0.0)
        rows.append(row)
    return rows


def test_parses_four_blocks_from_real_outcar():
    functions = parse_dielectric(SI.read_text(encoding="utf-8", errors="replace"))
    assert set(functions.variants) == {"density-density", "current-current"}
    kinds = {(block.variant, block.kind) for block in functions.blocks}
    assert kinds == {
        ("density-density", "imag"),
        ("density-density", "real"),
        ("current-current", "imag"),
        ("current-current", "real"),
    }


def test_pair_defaults_to_density_density():
    functions = parse_dielectric(SI.read_text(encoding="utf-8", errors="replace"))
    imag, real = functions.pair()
    assert imag.variant == "density-density"
    assert real.variant == "density-density"
    assert imag.kind == "imag" and real.kind == "real"


def test_pair_can_select_current_current():
    functions = parse_dielectric(SI.read_text(encoding="utf-8", errors="replace"))
    imag, _ = functions.pair("current-current")
    assert imag.variant == "current-current"


def test_pair_rejects_unknown_variant():
    functions = parse_dielectric(SI.read_text(encoding="utf-8", errors="replace"))
    with pytest.raises(DielectricFormatError) as excinfo:
        functions.pair("dipole-dipole")
    assert "dipole-dipole" in str(excinfo.value)


def test_density_and_current_variants_differ_at_zero_frequency():
    """两种口径在 ω→0 的行为不同，这正是不许混用的原因。"""
    functions = parse_dielectric(SI.read_text(encoding="utf-8", errors="replace"))
    density_imag = functions.block("imag")
    current_imag, _ = functions.pair("current-current")
    assert density_imag.isotropic()[0] == pytest.approx(0.0, abs=1e-9)
    assert current_imag.isotropic()[0] > 50.0


def test_static_dielectric_matches_provenance():
    functions = parse_dielectric(SI.read_text(encoding="utf-8", errors="replace"))
    _, real = functions.pair()
    assert real.isotropic()[0] == pytest.approx(13.517, abs=1e-3)
    assert real.static("xx") == pytest.approx(13.517, abs=1e-3)


def test_grid_step_and_row_count():
    functions = parse_dielectric(SI.read_text(encoding="utf-8", errors="replace"))
    imag, _ = functions.pair()
    assert len(imag.energies_ev) == 200  # NEDOS=2000 ⇒ OUTCAR 只印 1/10
    assert imag.grid_step_ev == pytest.approx(0.4006, abs=1e-3)


def test_isotropic_average_uses_diagonal_only():
    rows = [(0.0, 1.0, 2.0, 3.0, 9.0, 9.0, 9.0), (1.0, 1.0, 2.0, 3.0, 9.0, 9.0, 9.0)]
    text = _block(HEADER_IMAG, rows)
    functions = parse_dielectric(text)
    imag = functions.block("imag")
    assert imag.isotropic() == (2.0, 2.0)


def test_columns_are_located_by_label_not_position():
    """列顺序被打乱也要读对：Y 列的值必须进 yy。"""
    columns = "     E(ev)      Y         X         Z        YZ        ZX        XY"
    rows = [(0.0, 7.0, 1.0, 3.0, 0.0, 0.0, 0.0), (1.0, 7.0, 1.0, 3.0, 0.0, 0.0, 0.0)]
    functions = parse_dielectric(_block(HEADER_IMAG, rows, columns=columns))
    imag = functions.block("imag")
    assert imag.component("yy")[0] == pytest.approx(7.0)
    assert imag.component("xx")[0] == pytest.approx(1.0)


def test_label_aliases_xz_maps_to_zx():
    columns = "     E(ev)      X         Y         Z        XZ        YZ        XY"
    rows = [(0.0, 1.0, 1.0, 1.0, 5.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0, 5.0, 0.0, 0.0)]
    functions = parse_dielectric(_block(HEADER_IMAG, rows, columns=columns))
    imag = functions.block("imag")
    assert imag.component("zx")[0] == pytest.approx(5.0)


def test_missing_labels_fall_back_to_canonical_order():
    text = "\n".join(
        [
            HEADER_IMAG,
            "  0.0  1.0  2.0  3.0  4.0  5.0  6.0",
            "  0.5  1.0  2.0  3.0  4.0  5.0  6.0",
        ]
    )
    functions = parse_dielectric(text)
    imag = functions.block("imag")
    for position, name in enumerate(DIELECTRIC_COMPONENTS):
        assert imag.component(name)[0] == pytest.approx(float(position + 1))


def test_unknown_column_label_is_rejected():
    columns = "     E(ev)      Q         Y         Z        XY        YZ        ZX"
    with pytest.raises(DielectricFormatError) as excinfo:
        parse_dielectric(_block(HEADER_IMAG, _rows(3), columns=columns))
    assert "不认识的列标签" in str(excinfo.value)


def test_missing_imaginary_block_breaks_pairing():
    text = _block(HEADER_REAL, _rows(3))
    functions = parse_dielectric(text)
    assert functions.has_frequency_data
    with pytest.raises(DielectricFormatError) as excinfo:
        functions.pair()
    assert "成对" in str(excinfo.value)


def test_grid_length_mismatch_is_rejected():
    text = "\n".join(
        [
            _block(HEADER_IMAG, _rows(3)),
            _block(HEADER_REAL, _rows(4)),
        ]
    )
    functions = parse_dielectric(text)
    with pytest.raises(DielectricFormatError) as excinfo:
        functions.pair()
    assert "网格不一致" in str(excinfo.value)


def test_overflow_marker_is_rejected():
    rows = [(0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0)]
    broken = _block(HEADER_IMAG, rows).replace("  ", "  ", 1)
    broken += "\n  ********  ********  ********  ********  ********  ********  ********"
    with pytest.raises(DielectricFormatError) as excinfo:
        parse_dielectric(broken)
    assert "溢出" in str(excinfo.value)


def test_non_increasing_energy_is_rejected():
    rows = [(0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0), (0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0)]
    with pytest.raises(ValueError, match="递增"):
        parse_dielectric(_block(HEADER_IMAG, rows))


def test_last_block_wins_on_restart():
    """续算会在尾部重印同一张表：最后一份才对应最终结果。"""
    first = _block(HEADER_IMAG, _rows(3, offset=0.0))
    second = _block(HEADER_IMAG, _rows(3, offset=100.0))
    functions = parse_dielectric(first + "\n\n" + second)
    imag = functions.block("imag")
    assert imag.isotropic()[0] == pytest.approx(101.0)


def test_nedos_is_not_read_from_efermi_nedos():
    """OUTCAR 里有 EFERMI_NEDOS = 21；裸正则会把它当成 NEDOS。"""
    settings = parse_optics_settings(
        "   NEDOS = 2000\n   EFERMI_NEDOS =   21; number of points for ismear=-14 and -15\n"
    )
    assert settings.nedos == 2000


def test_settings_from_real_outcar():
    functions = parse_dielectric(SI.read_text(encoding="utf-8", errors="replace"))
    settings = functions.settings
    assert settings.loptics is True
    assert settings.nbands == 48
    assert settings.cshift_ev == pytest.approx(0.1)
    assert settings.nedos == 2000
    assert settings.ismear == 0


def test_plasma_and_sum_rule_from_real_outcar():
    functions = parse_dielectric(SI.read_text(encoding="utf-8", errors="replace"))
    assert functions.plasma_interband is not None
    assert functions.plasma_interband[0][0] == pytest.approx(253.733, abs=1e-2)
    assert functions.sum_rule_expected == pytest.approx(275.596, abs=1e-2)
    assert functions.outer_node_ev == pytest.approx(16.8, abs=1e-6)


def test_plasma_block_is_parsed_as_real_imaginary_pairs():
    """``plasma frequency squared`` 每行 6 个数 = 三个 (实部, 虚部) 对。

    这条来自各向异性样本（四方 Si）：把它当成"每行 6 列"会得到一个上下
    不一致的矩阵（xy≠yx），实测才确认是 (re, im) 对。
    """
    text = "\n".join(
        [
            "  plasma frequency squared (from interband transitions, int dw w eps(2)(w)) (eV^2)",
            RULE,
            "     234.715       0.000      -0.963       0.000       0.691       0.000",
            "      -0.963       0.000     234.715       0.000       0.691       0.000",
            "       0.691      -0.000       0.691      -0.000     234.737       0.000",
        ]
    )
    functions = parse_dielectric(text)
    tensor = functions.plasma_interband
    assert tensor is not None
    assert tensor[0][0] == pytest.approx(234.715)
    assert tensor[0][1] == pytest.approx(-0.963)
    assert tensor[1][0] == pytest.approx(-0.963)  # 对称
    assert tensor[2][2] == pytest.approx(234.737)


def test_static_tensor_block_is_parsed():
    text = "\n".join(
        [
            "  MACROSCOPIC STATIC DIELECTRIC TENSOR (including local field effects in DFT)",
            RULE,
            "      12.000     0.000     0.000",
            "       0.000    12.000     0.000",
            "       0.000     0.000    12.500",
        ]
    )
    functions = parse_dielectric(text)
    tensor = functions.static_tensor("including local field effects in DFT")
    assert tensor is not None
    assert tensor[2][2] == pytest.approx(12.5)


def test_lepsilon_independent_particle_header_is_parsed():
    """VASP 6.5 的 LEPSILON 印的是 ``HEAD OF MICROSCOPIC ...``，不是 MACROSCOPIC。

    实测样本（Si，2026-11-23）里这一块是 13.6446，与 LOPTICS 的 ε₁(0)=13.517
    差 0.9%——它正是"两条独立算法互证"的入口，读不到就少了一个交叉验证。
    """
    text = "\n".join(
        [
            "  HEAD OF MICROSCOPIC STATIC DIELECTRIC TENSOR (INDEPENDENT PARTICLE, "
            "excluding Hartree and local field effects)",
            "  ------------------------------------------------------",
            "          13.644632     0.000000     0.000000",
            "           0.000000    13.644632     0.000000",
            "           0.000000     0.000000    13.644632",
            "  ------------------------------------------------------",
        ]
    )
    functions = parse_dielectric(text)
    assert functions.static_tensors
    kind = next(iter(functions.static_tensors))
    assert "independent particle" in kind
    tensor = functions.static_tensor(kind)
    assert tensor is not None
    assert tensor[0][0] == pytest.approx(13.644632)


def test_empty_outcar_is_rejected():
    with pytest.raises(DielectricFormatError):
        parse_dielectric("   \n  \n")


def test_undersampling_note_fires_on_coarse_grid():
    functions = parse_dielectric(SI.read_text(encoding="utf-8", errors="replace"))
    imag, _ = functions.pair()
    note = undersampling_note(imag, cshift_ev=0.1)
    assert note is not None
    assert "NEDOS≥" in note
    assert "0.401" in note


def test_undersampling_note_is_quiet_on_fine_grid():
    rows = [(index * 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) for index in range(50)]
    functions = parse_dielectric(_block(HEADER_IMAG, rows))
    imag = functions.block("imag")
    assert undersampling_note(imag, cshift_ev=0.1) is None
