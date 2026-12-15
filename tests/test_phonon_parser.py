"""P3-04：OUTCAR 有限位移构型解析器的回归（坐标/力/能量 + 作业证据）。

被测的是"读数"这一步，因此每个用例都对准一类**静默出错**的可能：

* 行数：少一行是截断，多一行说明原子数与 ``NIONS`` 不符——两者都必须报错，
  半截力表会被下游当成完整 Hessian 去算频率；
* 列：按固定列宽切片在数值宽度变化时会静默错位，所以用例混用 ``1.0E-05``
  与长小数，并把某一行的字段数改坏；
* 能量：跨块借能量会让未位移参考构型拿到别的构型的能量，且数值"看起来很正常"，
  因此让第一个构型没有能量、第二个才有；
* 证据：``finished``/``accuracy_marker`` 是"作业跑没跑完"的旁证，不能凭空为真。

所有 OUTCAR 文本都在用例里内联构造，逐字复刻 2026-11-23 在 VASP 6.5.0 上实测的
排版（块头、横线、``total drift:``、``FREE ENERGIE`` 行），不依赖网络或远端。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from assayer.engines.vasp.phonon import (
    ForceConfigurationError,
    parse_displacement_context,
    parse_force_configuration_file,
    parse_force_configurations,
)

#: 实测样本的 NIONS。
NIONS = 16

#: 构型块头与两条横线（逐字取自实测样本）。
HEADER = " POSITION                                       TOTAL-FORCE (eV/Angst)"
RULE = " " + "-" * 83
DRIFT = "    total drift:                                0.000000      0.000000      0.000000"

#: 实测样本的前两行原子（坐标 + 力）；其余 14 行由 :func:`_atoms` 补足 NIONS。
SAMPLED_ATOMS: tuple[tuple[float, ...], ...] = (
    (0.01500, 0.00000, 0.00000, -0.189160, 0.000000, 0.000000),
    (2.71500, 2.71500, 0.00000, -0.006517, 0.011265, 0.000014),
)


# ---------------------------------------------------------------------------
# 内联 OUTCAR 的拼装（只构造文本，不参与断言值）
# ---------------------------------------------------------------------------


def _atom_line(values: Sequence[float]) -> str:
    """按实测样本的列宽拼一行"3 坐标 + 3 力"。

    VASP 的列宽会随数值长度变化，这里复刻的只是样本排版；解析器**不能**依赖它
    （否则把列宽改掉的那几个用例就没有意义了）。
    """
    x, y, z, fx, fy, fz = values
    return f"{x:13.5f}{y:13.5f}{z:13.5f}{fx:17.6f}{fy:14.6f}{fz:14.6f}"


def _atoms(count: int = NIONS, *, shift: float = 0.0) -> list[tuple[float, ...]]:
    """前两行是样本值，其余原子取确定性的平凡值凑满 ``count``。

    ``shift`` 让每个构型块可区分（第 k 个块把参考构型的 x 坐标整体平移）；
    力也随之一同平移，避免"坐标变了力没变"这种样本不真实的情况。
    """
    values = list(SAMPLED_ATOMS)
    for i in range(2, count):
        values.append(
            (1.25 + 0.5 * i, 0.75 + 0.25 * i, -0.125 * i, 0.001 * i, -0.002 * i, 0.0005 * i)
        )
    return [(x + shift, y, z, fx - 0.1 * shift, fy, fz) for x, y, z, fx, fy, fz in values[:count]]


def _block_lines(row_lines: Sequence[str], *, drift: bool = True) -> list[str]:
    """构型块：表头、横线、原子行、横线、可选的 ``total drift:``。"""
    lines = [HEADER, RULE, *row_lines, RULE]
    if drift:
        lines.append(DRIFT)
    return lines


def _block(rows: Sequence[Sequence[float]], *, drift: bool = True) -> list[str]:
    return _block_lines([_atom_line(row) for row in rows], drift=drift)


def _energy(toten: str) -> list[str]:
    """块之后的能量段；``free`` 与 ``energy`` 之间保持实测的两个空格。"""
    return [
        " FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)",
        " ---------------------------------------------------",
        f"  free  energy   TOTEN  =       {toten} eV",
        "",
    ]


def _preamble(*, ibrion: int = 5, with_nions: bool = True) -> list[str]:
    """OUTCAR 头部回显（版本行 + INCAR 参数）；``with_nions=False`` 模拟回显缺失。"""
    lines = [
        " vasp.6.5.0 23Apr24 (build Nov 20 2026 14:21:34) complex",
        "",
        f"   IBRION =   {ibrion}    ionic relaxation",
        "   ISIF   =   2    calculate force and stress",
        "   NSW    =  229   number of steps for IOM",
        "   POTIM  =   0.0150    time-step for ionic-motion",
        "   NFREE  =   2    number of steps for IOM",
        "   ISYM   =   2    symmetry",
        "   ENCUT  =  400.000000 eV   energy cutoff",
        "   EDIFF  = 1.000000E-05  stopping-criterion for ELM",
    ]
    if with_nions:
        lines.append("   NIONS =   16")
    lines.append("")
    return lines


def _outcar(*sections: Sequence[str]) -> str:
    return "\n".join(line for section in sections for line in section) + "\n"


def _header_line_numbers(text: str) -> list[int]:
    """所有构型块头的 1 起行号，用来断言错误消息里的行号。"""
    return [index + 1 for index, line in enumerate(text.splitlines()) if line == HEADER]


# ---------------------------------------------------------------------------
# 构型抽取
# ---------------------------------------------------------------------------


def test_three_configurations_values() -> None:
    text = _outcar(
        _preamble(),
        _block(_atoms()),
        _energy("-66.31913561"),
        _block(_atoms(shift=0.015)),
        _energy("-66.31889544"),
        _block(_atoms(shift=-0.015)),
        _energy("-66.31938752"),
    )
    configurations = parse_force_configurations(text)
    assert configurations is not None
    assert len(configurations) == 3
    assert [configuration.index for configuration in configurations] == [0, 1, 2]
    for configuration in configurations:
        assert configuration.positions.shape == (NIONS, 3)
        assert configuration.forces.shape == (NIONS, 3)
        assert configuration.positions.dtype == np.float64
        assert configuration.forces.dtype == np.float64

    reference = configurations[0]
    assert reference.positions[0, 0] == pytest.approx(0.015)
    assert reference.positions[1, 0] == pytest.approx(2.715)
    assert reference.positions[1, 1] == pytest.approx(2.715)
    assert reference.positions[2, 2] == pytest.approx(-0.25)
    assert reference.forces[0, 0] == pytest.approx(-0.189160)
    assert reference.forces[1, 1] == pytest.approx(0.011265)
    assert reference.forces[1, 2] == pytest.approx(0.000014)
    assert [configuration.energy_ev for configuration in configurations] == pytest.approx(
        [-66.31913561, -66.31889544, -66.31938752]
    )

    # 位移向量由分析层用"本构型坐标 − 参考坐标"算，解析器只保证块序对得上号。
    assert configurations[1].positions[0, 0] == pytest.approx(0.030)
    assert configurations[2].positions[0, 0] == pytest.approx(0.000)


def test_single_configuration() -> None:
    text = _outcar(_preamble(), _block(_atoms()), _energy("-66.31913561"))
    configurations = parse_force_configurations(text)
    assert configurations is not None
    assert len(configurations) == 1
    assert configurations[0].energy_ev == pytest.approx(-66.31913561)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \n\n\t\n",
        # 普通 SCF 作业：有 INCAR 回显与能量，但没有 POSITION/TOTAL-FORCE 块。
        _outcar(_preamble(ibrion=2), _energy("-66.31913561")),
    ],
)
def test_no_force_blocks_returns_none(text: str) -> None:
    assert parse_force_configurations(text) is None


def test_truncated_block_reports_header_line() -> None:
    text = _outcar(_preamble(), _block(_atoms(count=15)))
    header_line = _header_line_numbers(text)[0]
    with pytest.raises(ForceConfigurationError) as excinfo:
        parse_force_configurations(text)
    message = str(excinfo.value)
    assert f"第 {header_line} 行" in message
    assert "只读到 15 行" in message
    assert "期望 16 行（NIONS=16）" in message


def test_row_with_five_numbers_raises() -> None:
    row_lines = [_atom_line(atom) for atom in _atoms()]
    row_lines[4] = "      1.00000      2.00000      3.00000      4.00000      5.00000"
    text = _outcar(_preamble(), _block_lines(row_lines))
    with pytest.raises(ForceConfigurationError) as excinfo:
        parse_force_configurations(text)
    message = str(excinfo.value)
    assert "实际 5 个" in message
    assert "6 个浮点数" in message


def test_star_overflow_raises() -> None:
    row_lines = [_atom_line(atom) for atom in _atoms()]
    row_lines[5] = (
        "      1.00000      2.00000      3.00000        ********      0.000000      0.000000"
    )
    text = _outcar(_preamble(), _block_lines(row_lines))
    with pytest.raises(ForceConfigurationError) as excinfo:
        parse_force_configurations(text)
    assert "星号" in str(excinfo.value)


def test_energy_is_not_borrowed_from_next_configuration() -> None:
    # 第一个构型没有能量行；第二个构型之后才有。跨块扫描会把第二条借给第一个。
    text = _outcar(
        _preamble(),
        _block(_atoms()),
        _block(_atoms(shift=0.015)),
        _energy("-66.31889544"),
    )
    configurations = parse_force_configurations(text)
    assert configurations is not None
    assert len(configurations) == 2
    assert configurations[0].energy_ev is None
    assert configurations[1].energy_ev == pytest.approx(-66.31889544)


def test_bytes_input_and_binary_garbage() -> None:
    text = _outcar(_preamble(), _block(_atoms()), _energy("-66.31913561"))
    configurations = parse_force_configurations(text.encode("utf-8"))
    assert configurations is not None
    assert len(configurations) == 1
    assert configurations[0].energy_ev == pytest.approx(-66.31913561)

    # 二进制垃圾不是"看起来像构型块"的文本：应判定为"不是有限位移"，返回 None。
    assert parse_force_configurations(b"\x00\xff\xfe not an outcar \x00") is None


def test_rows_more_than_nions_raises() -> None:
    text = _outcar(_preamble(), _block(_atoms(count=17)))
    with pytest.raises(ForceConfigurationError) as excinfo:
        parse_force_configurations(text)
    message = str(excinfo.value)
    assert "多出一行数据" in message
    assert "NIONS=16" in message


def test_row_count_mismatch_without_nions_echo() -> None:
    # 回显缺 NIONS 时以首块行数为基准；第二个块只有 12 行 ⇒ 不能静默取最小值。
    text = _outcar(
        _preamble(with_nions=False),
        _block(_atoms(count=16)),
        _block(_atoms(count=12)),
    )
    header_line = _header_line_numbers(text)[1]
    with pytest.raises(ForceConfigurationError) as excinfo:
        parse_force_configurations(text)
    message = str(excinfo.value)
    assert f"第 {header_line} 行" in message
    assert "只读到 12 行" in message
    assert "期望 16 行（取自第一个构型块）" in message


def test_single_block_without_nions_uses_block_itself() -> None:
    text = _outcar(_preamble(with_nions=False), _block(_atoms()), _energy("-66.31913561"))
    configurations = parse_force_configurations(text)
    assert configurations is not None
    assert len(configurations) == 1
    assert configurations[0].positions.shape == (NIONS, 3)


def test_scientific_notation_and_energy_spelling() -> None:
    row_lines = [_atom_line(atom) for atom in _atoms()]
    row_lines[0] = (
        "      0.01500      0.00000      0.00000       1.0E-05      0.000000      0.000000"
    )
    text = _outcar(
        _preamble(),
        _block_lines(row_lines),
        [
            " FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)",
            " ---------------------------------------------------",
            "  Free  Energy   TOTEN=-66.31913561 eV",
        ],
    )
    configurations = parse_force_configurations(text)
    assert configurations is not None
    assert configurations[0].forces[0, 0] == pytest.approx(1.0e-5)
    assert configurations[0].energy_ev == pytest.approx(-66.31913561)


def test_parse_file(tmp_path: Path) -> None:
    text = _outcar(_preamble(), _block(_atoms()), _energy("-66.31913561"))
    target = tmp_path / "OUTCAR"
    target.write_text(text, encoding="utf-8")
    configurations = parse_force_configuration_file(target)
    assert configurations is not None
    assert len(configurations) == 1
    assert configurations[0].forces[0, 0] == pytest.approx(-0.189160)


# ---------------------------------------------------------------------------
# 作业回显与证据
# ---------------------------------------------------------------------------


def test_context_reads_incar_echo() -> None:
    context = parse_displacement_context(_outcar(_preamble()))
    assert context.ibrion == 5
    assert context.nfree == 2
    assert context.potim == pytest.approx(0.015)
    assert context.isym == 2
    assert context.nsw_bound == 229
    assert context.nions == 16
    assert context.encut_ev == pytest.approx(400.0)
    assert context.ediff == pytest.approx(1.0e-5)


def test_finished_and_accuracy_markers() -> None:
    quiet = parse_displacement_context(_outcar(_preamble()))
    assert quiet.finished is False
    assert quiet.accuracy_marker is False

    noisy = parse_displacement_context(
        _outcar(
            _preamble(),
            [
                " reached required accuracy - stopping structural energy minimisation",
                "",
                " General timing and accounting informations for this job:",
            ],
        )
    )
    assert noisy.finished is True
    assert noisy.accuracy_marker is True


def test_is_finite_displacement_flag() -> None:
    finite = parse_displacement_context(_outcar(_preamble(ibrion=5)))
    relax = parse_displacement_context(_outcar(_preamble(ibrion=2)))
    assert finite.is_finite_displacement is True
    assert relax.is_finite_displacement is False
