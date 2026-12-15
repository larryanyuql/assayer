"""P3-03：OUTCAR 弹性张量解析器的回归（三块模量 + 应力块参考态）。

被测的是"读数"这一步，因此每个用例都对准一类**静默出错**的可能：

* 单位：kBar→GPa 是 10 倍关系，读错单位时张量整体错 10 倍却依然"数值正常"；
* 行列顺序：按位置读，在 C12 与 C13 只差一点点时会给出另一个张量，
  而"力学稳定"这类结论照样算得出来；
* 缺块：普通 SCF/弛豫作业本来就没有这些块，必须返回 ``None`` 而不是报错；
* 半截块：少行/少列/``********`` 必须报错——半截矩阵会被下游当成完整张量；
* 应力块：``external pressure`` 会有很多份，取错一份就把"零应力参考态"判错。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from assayer.engines.vasp.elastic import (
    TENSOR_LABELS,
    ElasticModuli,
    ElasticModuliError,
    parse_elastic_moduli,
    parse_elastic_moduli_file,
    parse_external_pressure_kbar,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "elastic"
AL_FCC = FIXTURES / "Al_fcc.OUTCAR"
SCRAMBLED = FIXTURES / "Scrambled_labels.OUTCAR"
#: 真实的弛豫作业 OUTCAR（没有 IBRION=6 的模量块），用来钉住"缺块 ⇒ None"。
PLAIN_OUTCAR = (
    Path(__file__).resolve().parent / "fixtures" / "outcar" / "Si2_relaxed_converged.OUTCAR"
)

#: ``Scrambled_labels.OUTCAR`` 的 TOTAL 块（kBar，已按规范行列顺序重排）。
#: 非对角元互不相同、且与转置不相等，任何"按位置读"的错误都会改变这张表。
SCRAMBLED_KBAR = (
    (1.000e3, 1.000e1, 2.000e1, 1.200e1, 7.000e0, 1.300e1),
    (1.100e1, 1.100e3, 3.000e1, 8.000e0, 1.400e1, 9.000e0),
    (2.100e1, 3.100e1, 1.200e3, 1.500e1, 1.000e0, 1.600e1),
    (1.700e1, 1.800e1, 1.900e1, 4.000e2, 1.100e0, 1.200e0),
    (2.000e1, 2.100e1, 2.200e1, 1.300e0, 5.000e2, 1.400e0),
    (2.300e1, 2.400e1, 2.500e1, 1.500e0, 1.600e0, 6.000e2),
)


# ---------------------------------------------------------------------------
# 构造"变体文本"的辅助（只用于打坏格式，不参与样本值的断言）
# ---------------------------------------------------------------------------


def _complete_rows(scale: float = 1.0e3) -> list[tuple[str, list[str]]]:
    """一个完整的对角 6×6 块；数值按字符串给，方便故意写坏某一格。"""
    return [
        (label, [f"{scale if row == column else 0.0:12.3E}" for column in range(6)])
        for row, label in enumerate(TENSOR_LABELS)
    ]


def _block(
    rows: Sequence[tuple[str, Sequence[str]]],
    *,
    header: str = " TOTAL ELASTIC MODULI (kBar)",
    columns: Sequence[str] = TENSOR_LABELS,
) -> list[str]:
    """按 VASP 的行宽拼一个模量块（行首两空格、`Direction` 行、`---` 分隔线）。"""
    lines = [
        header,
        "  Direction" + "".join(f"{label:>12}" for label in columns),
        " " + "-" * 83,
    ]
    lines.extend(
        "  " + label + " " * 6 + "".join(f"{cell:>12}" for cell in cells) for label, cells in rows
    )
    lines.append(" " + "-" * 83)
    return lines


def _stress_block(pressure: float) -> list[str]:
    """按真实形状拼一个应力块（末尾是 ``external pressure`` 行）。"""
    return [
        "  FORCE on cell =-STRESS in cart. coord.  units (eV):",
        "  Direction" + "".join(f"{label:>12}" for label in TENSOR_LABELS),
        " " + "-" * 84,
        "  Total       0.01406     0.01406     0.01406     0.00000     0.00000    -0.00000",
        "  in kB       1.37309     1.37309     1.37309     0.00000     0.00000    -0.00000",
        f"  external pressure = {pressure:11.2f} kB  Pullay stress =        0.00 kB",
        "",
    ]


def _assert_matrix(
    actual: tuple[tuple[float, ...], ...] | None,
    expected: Sequence[Sequence[float]],
    *,
    abs_tol: float = 1e-9,
) -> None:
    assert actual is not None, "期望读到一个 6×6 矩阵，实际是 None"
    assert len(actual) == len(expected) == len(TENSOR_LABELS)
    for row_actual, row_expected in zip(actual, expected, strict=True):
        assert len(row_actual) == len(row_expected) == len(TENSOR_LABELS)
        assert row_actual == pytest.approx(row_expected, abs=abs_tol)


# ---------------------------------------------------------------------------
# 1. 三块都读到、单位换算正确
# ---------------------------------------------------------------------------


def test_canonical_label_order_is_fixed() -> None:
    assert TENSOR_LABELS == ("XX", "YY", "ZZ", "XY", "YZ", "ZX")


def test_al_fcc_reads_three_blocks_and_converts_kbar_to_gpa() -> None:
    moduli = parse_elastic_moduli_file(AL_FCC)
    assert isinstance(moduli, ElasticModuli)
    assert moduli.is_complete
    assert moduli.has_total
    assert set(moduli.blocks) == {"total", "symmetrized", "ionic"}
    assert moduli.unit == "kBar"
    assert moduli.block_units == {"total": "kBar", "symmetrized": "kBar", "ionic": "kBar"}

    total = moduli.total_gpa
    assert total is not None
    assert len(total) == 6
    assert all(len(row) == 6 for row in total)

    # 1 kBar = 0.1 GPa：1660 kBar 必须读成 166.0 GPa（差 10 倍就是单位读错了）
    assert total[0][0] == pytest.approx(1660.0 / 10.0, abs=1e-9)
    # 样本故意不对称（C12=642、C21=643 kBar），转置读会在这里露馅
    assert total[0][1] == pytest.approx(64.2, abs=1e-9)
    assert total[1][0] == pytest.approx(64.3, abs=1e-9)
    assert total[0][2] == pytest.approx(63.8, abs=1e-9)
    assert total[2][0] == pytest.approx(63.7, abs=1e-9)
    # 非零的 XY 分量：只读对角（或把非对角清零）的实现会被这条抓住
    assert total[0][3] == pytest.approx(0.1234, abs=1e-9)
    assert total[3][3] == pytest.approx(79.7, abs=1e-9)
    assert total[4][4] == pytest.approx(79.6, abs=1e-9)
    assert total[5][5] == pytest.approx(79.5, abs=1e-9)

    symmetrized = moduli.symmetrized_gpa
    assert symmetrized is not None
    # 对称化块按定义对称：C(XX,YY) 与 C(YY,XX) 都是 642.5 kBar
    assert symmetrized[0][1] == pytest.approx(symmetrized[1][0], abs=1e-9)
    assert symmetrized[0][1] == pytest.approx(64.25, abs=1e-9)

    ionic = moduli.ionic_gpa
    assert ionic is not None
    # 离子弛豫贡献是负的小量（已包含在 TOTAL 里，不是"额外加上去"的一项）
    assert ionic[0][0] == pytest.approx(-0.12, abs=1e-9)


# ---------------------------------------------------------------------------
# 2. 列顺序被打乱 / 行标签用别名
# ---------------------------------------------------------------------------


def test_scrambled_columns_and_row_aliases_land_in_canonical_positions() -> None:
    moduli = parse_elastic_moduli_file(SCRAMBLED)
    assert isinstance(moduli, ElasticModuli)
    expected = tuple(tuple(value / 10.0 for value in row) for row in SCRAMBLED_KBAR)
    _assert_matrix(moduli.total_gpa, expected)

    # 只有两块：没有 SYMMETRIZED 就是 None（不是错误），模型照样返回
    assert moduli.symmetrized_gpa is None
    assert moduli.has_total
    assert not moduli.is_complete
    # 旧版块头 ELASTIC MODULI CONTR FROM IONIC RELAXATION 也要认
    ionic = moduli.ionic_gpa
    assert ionic is not None
    assert ionic[0][0] == pytest.approx(-0.12, abs=1e-9)

    # 转置会露馅：C(XX,XY)=12 kBar、C(XY,XX)=17 kBar
    total = moduli.total_gpa
    assert total is not None
    assert total[0][3] == pytest.approx(1.2, abs=1e-9)
    assert total[3][0] == pytest.approx(1.7, abs=1e-9)


# ---------------------------------------------------------------------------
# 3. 没有块 ⇒ None（普通 SCF/弛豫作业的正常情形）
# ---------------------------------------------------------------------------


def test_files_without_moduli_blocks_return_none() -> None:
    assert parse_elastic_moduli("") is None
    assert parse_elastic_moduli(b"") is None
    assert parse_elastic_moduli(" vasp.6.5.0\n reached required accuracy\n") is None
    # 只有应力块也不算有模量块：两者共用 Direction 行，容易被误判成模量块
    assert parse_elastic_moduli("\n".join(_stress_block(1.37))) is None
    # 真实弛豫作业的 OUTCAR（IBRION=6 之外本来就没有这些块）
    assert parse_elastic_moduli_file(PLAIN_OUTCAR) is None


# ---------------------------------------------------------------------------
# 4. 块存在但不完整 ⇒ 报错（含行号/缺失标签）
# ---------------------------------------------------------------------------


def test_missing_rows_raise_with_missing_labels() -> None:
    text = "\n".join(_block(_complete_rows()[:3]))
    with pytest.raises(ElasticModuliError) as excinfo:
        parse_elastic_moduli(text)
    message = str(excinfo.value)
    assert "TOTAL" in message
    assert "第 1 行" in message  # 块头所在行
    assert "文件结尾" in message
    for missing in ("XY", "YZ", "ZX"):
        assert missing in message
    # 读到的三行不算数：绝不能返回 3×6 的半截矩阵
    assert "只读到 3 行" in message


def test_block_interrupted_by_unrelated_output_reports_that_line() -> None:
    lines = [
        " vasp.6.5.0",
        *_block(_complete_rows()[:2]),
        "  reached required accuracy - stopping structural energy minimisation",
        *_block(_complete_rows()),
    ]
    with pytest.raises(ElasticModuliError) as excinfo:
        parse_elastic_moduli("\n".join(lines))
    message = str(excinfo.value)
    assert "第 8 行" in message  # 打断块的那一行（块头在第 2 行）
    assert "第 2 行" in message
    assert "ZZ" in message


# ---------------------------------------------------------------------------
# 5. 非数（Fortran 溢出）⇒ 报错
# ---------------------------------------------------------------------------


def test_overflow_stars_raise_with_line_number() -> None:
    rows = _complete_rows()
    rows[2] = ("ZZ", ["********", *[f"{0.0:12.3E}"] * 5])
    with pytest.raises(ElasticModuliError) as excinfo:
        parse_elastic_moduli("\n".join(_block(rows)))
    message = str(excinfo.value)
    assert "********" in message
    assert "第 6 行" in message  # 块头 1、Direction 2、分隔线 3、XX 4、YY 5、ZZ 6


# ---------------------------------------------------------------------------
# 6. external pressure：多个块取最后一个
# ---------------------------------------------------------------------------


def test_external_pressure_takes_last_block() -> None:
    text = "\n".join([*_stress_block(2.61), *_stress_block(-0.45)])
    assert parse_external_pressure_kbar(text) == pytest.approx(-0.45, abs=1e-9)
    # 样本里两个应力块：初始 2.61、最终 1.37 —— 取最后一份
    fixture_text = AL_FCC.read_text(encoding="utf-8")
    assert parse_external_pressure_kbar(fixture_text) == pytest.approx(1.37, abs=1e-9)
    assert parse_external_pressure_kbar(" vasp.6.5.0\n") is None


def test_external_pressure_in_other_unit_raises() -> None:
    text = "  external pressure =        1.37 GPa  Pullay stress =        0.00 kB"
    with pytest.raises(ElasticModuliError) as excinfo:
        parse_external_pressure_kbar(text)
    assert "GPa" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 7. 只有 SYMMETRIZED（没有 TOTAL）不崩：模型允许三块都为 None，但至少一块存在
# ---------------------------------------------------------------------------


def test_symmetrized_only_returns_model_without_total() -> None:
    text = "\n".join(_block(_complete_rows(160.0), header=" SYMMETRIZED ELASTIC MODULI (kBar)"))
    moduli = parse_elastic_moduli(text)
    assert moduli is not None
    assert moduli.total_gpa is None
    assert not moduli.has_total
    assert moduli.symmetrized_gpa is not None
    assert moduli.symmetrized_gpa[0][0] == pytest.approx(16.0, abs=1e-9)
    assert moduli.unit == "kBar"
    assert moduli.is_complete is False


def test_model_rejects_empty_and_malformed_matrices() -> None:
    # 一块都没有的模型没有意义（解析器在这种情况下直接返回 None）
    with pytest.raises(ValueError):
        ElasticModuli()
    # 形状不对的矩阵不许进入模型
    with pytest.raises(ValueError):
        ElasticModuli(total_gpa=((1.0, 2.0),))
    assert issubclass(ElasticModuliError, ValueError)


# ---------------------------------------------------------------------------
# 附加判据：单位口径、重复块、坏标签/坏列数
# ---------------------------------------------------------------------------


def test_gpa_unit_is_kept_as_printed() -> None:
    text = "\n".join(_block(_complete_rows(160.0), header=" TOTAL ELASTIC MODULI (GPa)"))
    moduli = parse_elastic_moduli(text)
    assert moduli is not None
    assert moduli.unit == "GPa"
    assert moduli.total_gpa is not None
    # 写 GPa 就原样保留（160 GPa 不能变成 16 GPa）
    assert moduli.total_gpa[0][0] == pytest.approx(160.0, abs=1e-12)


def test_ionic_header_wording_variants_are_recognized() -> None:
    for header in (
        " ELASTIC MODULI IONIC CONTR (kBar)",
        " ELASTIC MODULI IONIC CONTRIBUTION (kBar)",
        " ELASTIC MODULI CONTR FROM IONIC RELAXATION (kBar)",
    ):
        moduli = parse_elastic_moduli("\n".join(_block(_complete_rows(10.0), header=header)))
        assert moduli is not None, header
        assert moduli.total_gpa is None
        assert moduli.ionic_gpa is not None
        assert moduli.ionic_gpa[0][0] == pytest.approx(1.0, abs=1e-9)


def test_unknown_unit_raises_instead_of_guessing() -> None:
    text = "\n".join(_block(_complete_rows(), header=" TOTAL ELASTIC MODULI (eV)"))
    with pytest.raises(ElasticModuliError) as excinfo:
        parse_elastic_moduli(text)
    assert "eV" in str(excinfo.value)


def test_repeated_block_takes_the_last_one() -> None:
    text = "\n".join([*_block(_complete_rows(1.0e3)), *_block(_complete_rows(2.0e3))])
    moduli = parse_elastic_moduli(text)
    assert moduli is not None
    assert moduli.total_gpa is not None
    # 续算会在尾部重印；最终结构对应最后一份（1000 → 200 GPa）
    assert moduli.total_gpa[0][0] == pytest.approx(200.0, abs=1e-9)


def test_duplicate_row_label_raises() -> None:
    rows = _complete_rows()
    rows[1] = ("XX", rows[1][1])
    with pytest.raises(ElasticModuliError) as excinfo:
        parse_elastic_moduli("\n".join(_block(rows)))
    assert "出现了两次" in str(excinfo.value)


def test_unknown_column_label_raises() -> None:
    columns = ("XX", "YY", "ZZ", "XY", "YZ", "QQ")
    with pytest.raises(ElasticModuliError) as excinfo:
        parse_elastic_moduli("\n".join(_block(_complete_rows(), columns=columns)))
    message = str(excinfo.value)
    assert "QQ" in message
    assert "第 2 行" in message


def test_column_count_must_be_six() -> None:
    columns = ("XX", "YY", "ZZ", "XY", "YZ")
    with pytest.raises(ElasticModuliError) as excinfo:
        parse_elastic_moduli("\n".join(_block(_complete_rows(), columns=columns)))
    assert "5 个" in str(excinfo.value)


def test_row_with_wrong_value_count_raises() -> None:
    rows = _complete_rows()
    rows[3] = ("XY", [f"{0.0:12.3E}"] * 5)
    with pytest.raises(ElasticModuliError) as excinfo:
        parse_elastic_moduli("\n".join(_block(rows)))
    assert "5 个数值" in str(excinfo.value)
    assert "第 7 行" in str(excinfo.value)


def test_header_without_direction_line_raises() -> None:
    with pytest.raises(ElasticModuliError) as excinfo:
        parse_elastic_moduli(" TOTAL ELASTIC MODULI (kBar)\n")
    assert "Direction" in str(excinfo.value)


def test_accepts_bytes_input() -> None:
    text = "\n".join(_block(_complete_rows()))
    moduli = parse_elastic_moduli(text.encode("utf-8"))
    assert moduli is not None
    assert moduli.total_gpa is not None
    assert moduli.total_gpa[0][0] == pytest.approx(100.0, abs=1e-9)
