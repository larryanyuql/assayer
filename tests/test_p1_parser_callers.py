"""P1 解析器修复的**调用方接线**回归（E-11/E-13/E-14/E-12 的跨包收尾）。

前一批修了解析器本体：DOSCAR 的 4 列投影必须显式给 ``lorbit=10/11``（DOSCAR 自己
不写 LORBIT，见 ``engines/vasp/doscar.py``）、CHGCAR 的 1/2/4 块、LOCPOT 的多数据集、
ICOHPLIST 的真实列序。本文件钉的是"调用方不同步就会出现的真实输入回归"：

1. **DOSCAR 的 LORBIT 来源**：解析上下文 / fetch / plot 三个入口都必须从同一份
   OUTCAR 的 INCAR 回显取 ``LORBIT`` 再传给 ``parse_doscar``；取不到时只允许
   4 列二义性明确报错，且错误里要写清"LORBIT 从哪来、缺了怎么办"。
   ``LORBIT=12`` 的 DOSCAR 布局与 11 相同（只让 PROCAR 带相位），按 lm 口径处理；
   回显可能是独立行，也可能内联在 ISMEAR/SIGMA 行尾（真实 fixture 就是后者），
   两种都必须认；plot 只读 OUTCAR 头部（真实 OUTCAR 常 10²–10³ MB），不整份读入。
   夹具按 VASP DOSCAR 的真实布局拼（6 行首部 → NEDOS 行总 DOS → 每个离子
   **重复一遍首部行** + NEDOS 行投影），与 ``test_p1_doscar_columns.py`` 同源。
2. **非共线 CHGCAR**：``magnetic`` 命令不能把 4 块 CHGCAR 报成"只有一块（ISPIN=1）"。
   这里用真实 VASP 6.5.0 的非共线 Fe OUTCAR（``tests/fixtures/magnetism/Fe_ncl.OUTCAR``）
   + 按 VASP Wiki 块布局拼的 4 块 CHGCAR 走完整 CLI。
3. **多数据集 LOCPOT**：功函数 / 势能对齐默认只用 dataset[0]（自旋↑），必须显式
   note/诊断，不能静默只报一个通道；且 2 份（ISPIN=2）与 4 份（非共线：
   dataset[0]=标量势、dataset[1:]=B 场 σx/σy/σz）的措辞必须分开。
4. **ICOHPLIST 对账**：同一 pair 的多个平移矢量不能 last-wins；坏 ICOHPLIST 必须
   降级成 note，而不是让 ``SurfaceFormatError`` 冒到 ``_guard`` 报成"cohp 失败"；
   2.2.1 的第 6 列是多重度（等价键条数），不参与 ICOHP 换算。

2026-12-13 审查 E-13/E-11/E-14/E-12 的收尾；格式来源是 VASP Wiki 的
DOSCAR/CHGCAR/LOCPOT 页与 LOBSTER 官方 ICOHPLIST 列定义。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from rich.console import Console
from tests import surface_builders as build
from typer.testing import CliRunner

from assayer.analysis.magnetism import spin_density_summary
from assayer.analysis.surface import cohp_summary
from assayer.cli.commands.fetch import _with_electronic_structure
from assayer.cli.commands.plot import _plot_dos, _read_text_head
from assayer.cli.commands.surface import _icohp_mismatch
from assayer.cli.main import app
from assayer.engines.vasp.chgcar import parse_chgcar
from assayer.engines.vasp.cohp import IcohpEntry, parse_cohpcar, parse_icohplist
from assayer.engines.vasp.doscar import DoscarFormatError, parse_doscar
from assayer.engines.vasp.parser import (
    convergence_report_from_outputs,
    describe_doscar_error,
    lorbit_for_doscar,
    parse_lorbit_from_outcar,
)
from assayer.models.magnetism import MagnetismFormatError
from assayer.models.result import ParsedResult

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SI2_POSCAR = (FIXTURES / "structures" / "Si2.POSCAR").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. DOSCAR 的 LORBIT 接线（解析上下文 / fetch / plot）
# ---------------------------------------------------------------------------

#: 4 个能量点；首部 E(max)/E(min)/NEDOS/E(fermi) 与数据行自洽。
ENERGIES = (-1.0, 0.0, 1.0, 2.0)
NEDOS = len(ENERGIES)


def _doscar(*, components: int, n_ions: int = 2, species: str = "Si") -> str:
    """按真实 VASP DOSCAR 布局拼一份最小文件（单自旋、1 个分量块）。

    *LORBIT=11 的 Si*：``components=4`` → 每自旋 ``s, p_y, p_z, p_x``；
    *LORBIT=10 的 f 体系*：``components=4`` → 每自旋 ``s, p, d, f``。
    列数相同、语义不同——这正是本文件要钉的二义性。
    """
    header = [
        f"{n_ions:5d}{n_ions:5d}{1:5d}{1:5d}",
        "  0.1000000E+03  0.1000000E+02  0.1000000E+02  0.1000000E+02  0.1000000E-15",
        "  1.0000000E-04",
        "  CAR",
        f" {species} LORBIT fixture",
        "  2.0000  -1.0000  4  0.0000  1.0000",
    ]
    lines = list(header)
    for energy in ENERGIES:
        lines.append(f"{energy:10.6f}{0.90:10.6f}{0.0:10.6f}")
    for _ion in range(n_ions):
        # 真实 VASP 在每个离子的投影块前重复一遍首部第 6 行（全是浮点数）。
        lines.append("  2.0000  -1.0000  4  0.0000  1.0000")
        for energy in ENERGIES:
            values = [0.1 * (component + 1) for component in range(components)]
            lines.append(f"{energy:10.6f}" + "".join(f"{value:10.6f}" for value in values))
    return "\n".join(lines) + "\n"


def _outcar(lorbit: int | None, *, icharg: int = 11) -> str:
    """非自洽步的 OUTCAR：回显 ICHARG（触发电子结构证据），可选回显 LORBIT。"""
    lines = [" vasp.6.5.0 16Apr2025 (build Nov 12 2025 14:19:23) complex"]
    lines.append(f"  ICHARG =   {icharg}")
    lines.append("  NSW    =      0    IBRION =     -1")
    if lorbit is not None:
        lines.append(f"  LORBIT = {lorbit}")
    return "\n".join(lines) + "\n"


def _parsed_result() -> ParsedResult:
    return ParsedResult(step_id="Ce/dos:dos", cache_key="p1-parser-callers", converged=True)


def _ce_poscar() -> str:
    """含 f 价电子的 1 原子 CONTCAR（LORBIT=10 的 f 体系用）。"""
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.vasp import Poscar

    return Poscar(Structure(Lattice.cubic(5.0), ["Ce"], [[0.0, 0.0, 0.0]])).get_str()


def test_parse_lorbit_returns_raw_echo_and_resolver_handles_lorbit_12() -> None:
    # 原始回显要保留：否则 LORBIT=2/12 会被混淆成"没有记录"
    assert parse_lorbit_from_outcar("  LORBIT = 11\n") == 11
    assert parse_lorbit_from_outcar("  LORBIT = 12\n") == 12
    assert parse_lorbit_from_outcar("  LORBIT = 2\n") == 2
    assert parse_lorbit_from_outcar("  ICHARG = 11\n") is None
    assert parse_lorbit_from_outcar(None) is None
    # LORBIT=12 的 DOSCAR 投影布局与 11 相同（只对 PROCAR 有影响），归一成 11
    assert lorbit_for_doscar(10) == 10
    assert lorbit_for_doscar(11) == 11
    assert lorbit_for_doscar(12) == 11
    # 其他档位不改变 4 列二义性
    assert lorbit_for_doscar(2) is None
    assert lorbit_for_doscar(None) is None


def test_parse_lorbit_handles_inline_echo_from_real_outcar_fixture() -> None:
    """真实 OUTCAR 把 LORBIT 内联在 ISMEAR/SIGMA 行尾（验收 p1-accept-b 的回归）。"""
    text = (FIXTURES / "outcar" / "Si2_relaxed_converged.OUTCAR").read_text(encoding="utf-8")
    inline = next(line for line in text.splitlines() if "LORBIT" in line)
    # 这一行同时带着 ISMEAR/SIGMA：行首锚定会漏掉，行内独立记号才认得
    assert "SIGMA" in inline and "LORBIT" in inline
    assert parse_lorbit_from_outcar(text) == 11
    # 只给这一行（没有整份 OUTCAR）也要认
    assert parse_lorbit_from_outcar(inline + "\n") == 11


def test_parse_lorbit_accepts_dedicated_lines_and_rejects_lookalikes() -> None:
    """独立行格式照旧；别的标签/无等号的建议文字不能被误抓。"""
    assert parse_lorbit_from_outcar(_outcar(11)) == 11
    assert parse_lorbit_from_outcar("  LORBIT = 12\n") == 12
    assert parse_lorbit_from_outcar(_outcar(None)) is None
    for decoy in (
        "  LORBIT_FAKE = 11\n",  # 别的标签（LORBIT_ 前缀）
        "  MY_LORBIT = 10\n",  # 别的标签（前缀词 + 下划线）
        "  LORBITX = 11\n",  # 别的标签（后缀）
        "  lorbit 11 (suggested)\n",  # 无等号的建议文字
    ):
        assert parse_lorbit_from_outcar(decoy) is None, decoy


def test_describe_doscar_error_adds_the_actionable_hint_only_when_lorbit_missing() -> None:
    with pytest.raises(DoscarFormatError) as info:
        parse_doscar(_doscar(components=4), species=["Si", "Si"])
    hinted = describe_doscar_error(info.value, None)
    assert "DOSCAR 4 列需 LORBIT=10/11" in hinted
    assert "OUTCAR 里没有 LORBIT 记录" in hinted
    # 有回显但档位不能消歧：必须说清"有 LORBIT=N 但不行"，不能谎称没有记录
    tricky = describe_doscar_error(info.value, 2)
    assert "LORBIT=2" in tricky
    assert "OUTCAR 里没有 LORBIT 记录" not in tricky
    # 已经给了 LORBIT 的错误原样返回（不把 4 列二义性提示贴到别的错误上）
    assert describe_doscar_error(info.value, 11) == str(info.value)
    assert describe_doscar_error(info.value, 12) == str(info.value)


# ---- 解析上下文（engines/vasp/parser.py 的 ICHARG=11 证据链） ----


def test_parser_path_uses_lorbit_from_outcar_for_four_column_doscar() -> None:
    """LORBIT=11 的 4 列 DOSCAR：不传 lorbit 会被拒绝，传了才判"非自洽完好"。"""
    report = convergence_report_from_outputs(
        {
            "OUTCAR": _outcar(11),
            ".assayer_status": "EXIT_CODE=0\nVASP_VERSION=6.5.0\n",
            "scheduler_state": "COMPLETED",
            "DOSCAR": _doscar(components=4),
        }
    )
    assert report.converged is True
    assert "doscar" in report.sources_used
    assert any(item.source == "doscar" and item.positive for item in report.evidence)


def test_parser_path_accepts_lorbit10_f_system_four_column_doscar() -> None:
    report = convergence_report_from_outputs(
        {
            "OUTCAR": _outcar(10),
            ".assayer_status": "EXIT_CODE=0\n",
            "scheduler_state": "COMPLETED",
            "DOSCAR": _doscar(components=4, n_ions=1, species="Ce"),
        }
    )
    assert report.converged is True
    assert "doscar" in report.sources_used


def test_parser_path_treats_lorbit12_as_lm_decomposition() -> None:
    """LORBIT=12 的 DOSCAR 布局与 11 相同（只让 PROCAR 带相位）：必须能解析。"""
    report = convergence_report_from_outputs(
        {
            "OUTCAR": _outcar(12),
            ".assayer_status": "EXIT_CODE=0\n",
            "scheduler_state": "COMPLETED",
            "DOSCAR": _doscar(components=4),
        }
    )
    assert report.converged is True
    assert "doscar" in report.sources_used


def test_parser_path_lorbit_that_cannot_disambiguate_is_reported_honestly() -> None:
    """LORBIT=2（有回显但不能消歧）不能说成"OUTCAR 里没有 LORBIT 记录"。"""
    report = convergence_report_from_outputs(
        {
            "OUTCAR": _outcar(2),
            ".assayer_status": "EXIT_CODE=0\n",
            "scheduler_state": "COMPLETED",
            "DOSCAR": _doscar(components=4),
        }
    )
    assert report.converged is False
    detail = next(item.detail for item in report.evidence if item.source == "doscar")
    assert "LORBIT=2" in detail
    assert "无法从文件确定" in detail
    assert "OUTCAR 里没有 LORBIT 记录" not in detail


def test_parser_path_missing_lorbit_is_an_actionable_error_not_a_crash() -> None:
    report = convergence_report_from_outputs(
        {
            "OUTCAR": _outcar(None),
            ".assayer_status": "EXIT_CODE=0\n",
            "scheduler_state": "COMPLETED",
            "DOSCAR": _doscar(components=4),
        }
    )
    assert report.converged is False
    detail = next(item.detail for item in report.evidence if item.source == "doscar")
    assert "DOSCAR 4 列需 LORBIT=10/11" in detail
    assert "OUTCAR 里没有 LORBIT 记录" in detail


# ---- fetch（cli/commands/fetch.py 的 DOS 摘要富化） ----


def test_fetch_path_reads_lorbit11_four_column_si() -> None:
    result = _with_electronic_structure(
        _parsed_result(),
        {
            "OUTCAR": _outcar(11),
            "DOSCAR": _doscar(components=4),
            "CONTCAR": SI2_POSCAR,
        },
    )
    assert result.properties["dos"]["projections"] == ["Si:p", "Si:s"]
    assert "dos_error" not in result.properties


def test_fetch_path_reads_lorbit10_f_system_four_columns() -> None:
    result = _with_electronic_structure(
        _parsed_result(),
        {
            "OUTCAR": _outcar(10),
            "DOSCAR": _doscar(components=4, n_ions=1, species="Ce"),
            "CONTCAR": _ce_poscar(),
        },
    )
    # LORBIT=10 的 4 列是 s/p/d/f：旧路径会把 d/f 折进 p 道
    assert result.properties["dos"]["projections"] == ["Ce:d", "Ce:f", "Ce:p", "Ce:s"]


def test_fetch_path_treats_lorbit12_as_lm_decomposition() -> None:
    result = _with_electronic_structure(
        _parsed_result(),
        {
            "OUTCAR": _outcar(12),
            "DOSCAR": _doscar(components=4),
            "CONTCAR": SI2_POSCAR,
        },
    )
    assert result.properties["dos"]["projections"] == ["Si:p", "Si:s"]
    assert "dos_error" not in result.properties


def test_fetch_path_missing_lorbit_records_actionable_dos_error() -> None:
    result = _with_electronic_structure(
        _parsed_result(),
        {
            "OUTCAR": _outcar(None),
            "DOSCAR": _doscar(components=4),
            "CONTCAR": SI2_POSCAR,
        },
    )
    assert "dos" not in result.properties
    error = result.properties["dos_error"]
    assert "DOSCAR 4 列需 LORBIT=10/11" in error
    assert "OUTCAR 里没有 LORBIT 记录" in error


# ---- plot（cli/commands/plot.py 的 DOS 出图） ----


def _dos_outputs(root: Path, *, doscar: str, outcar: str, contcar: str) -> tuple[Path, Path]:
    outputs = root / "dos_step" / "outputs"
    outputs.mkdir(parents=True)
    (outputs / "DOSCAR").write_text(doscar, encoding="utf-8", newline="\n")
    (outputs / "OUTCAR").write_text(outcar, encoding="utf-8", newline="\n")
    (outputs / "CONTCAR").write_text(contcar, encoding="utf-8", newline="\n")
    target = root / "analysis"
    target.mkdir()
    return outputs, target


def test_plot_path_reads_four_column_si_with_lorbit11(tmp_path: Path) -> None:
    outputs, target = _dos_outputs(
        tmp_path, doscar=_doscar(components=4), outcar=_outcar(11), contcar=SI2_POSCAR
    )
    errors: list[str] = []
    skipped: list[str] = []
    row = _plot_dos(outputs, target, "dos_step", None, 6.0, 100, errors, skipped)
    assert row is not None
    assert errors == []
    assert "PDOS 2 组" in row[2]  # Si 的 s + p 两壳层
    assert (target / "dos_dos_step.png").is_file()


def test_plot_path_reads_lorbit10_f_system_four_columns(tmp_path: Path) -> None:
    outputs, target = _dos_outputs(
        tmp_path,
        doscar=_doscar(components=4, n_ions=1, species="Ce"),
        outcar=_outcar(10),
        contcar=_ce_poscar(),
    )
    errors: list[str] = []
    skipped: list[str] = []
    row = _plot_dos(outputs, target, "dos_step", None, 6.0, 100, errors, skipped)
    assert row is not None
    assert errors == []
    assert "PDOS 4 组" in row[2]  # s + p + d + f
    assert (target / "dos_dos_step.png").is_file()


def test_read_text_head_reads_only_the_requested_prefix(tmp_path: Path) -> None:
    """OUTCAR 只读头部：2 MB 文件也不能整份读进内存（返回值被 limit 截断）。"""
    path = tmp_path / "OUTCAR"
    path.write_text("  LORBIT = 12\n" + "x" * 2_000_000, encoding="utf-8", newline="\n")
    head = _read_text_head(path, limit=64)
    assert len(head) == 64
    assert "LORBIT = 12" in head
    assert _read_text_head(tmp_path / "missing.OUTCAR") == ""


def test_plot_path_handles_a_multi_megabyte_outcar(tmp_path: Path) -> None:
    """真实 OUTCAR 常 10²–10³ MB：LORBIT 在前部，出图不应因整份读入而崩/慢。"""
    big_outcar = _outcar(12) + (" filler line 1.0 2.0 3.0\n" * 80_000)  # ≈2 MB
    outputs, target = _dos_outputs(
        tmp_path, doscar=_doscar(components=4), outcar=big_outcar, contcar=SI2_POSCAR
    )
    errors: list[str] = []
    skipped: list[str] = []
    row = _plot_dos(outputs, target, "dos_step", None, 6.0, 100, errors, skipped)
    assert row is not None
    assert errors == []
    assert "PDOS 2 组" in row[2]
    assert (target / "dos_dos_step.png").is_file()


def test_plot_path_missing_lorbit_reports_actionable_error(tmp_path: Path) -> None:
    outputs, target = _dos_outputs(
        tmp_path, doscar=_doscar(components=4), outcar=_outcar(None), contcar=SI2_POSCAR
    )
    errors: list[str] = []
    skipped: list[str] = []
    row = _plot_dos(outputs, target, "dos_step", None, 6.0, 100, errors, skipped)
    assert row is None
    assert skipped == []
    assert len(errors) == 1
    assert "DOSCAR 4 列需 LORBIT=10/11" in errors[0]
    assert "OUTCAR 里没有 LORBIT 记录" in errors[0]


# ---------------------------------------------------------------------------
# 2. 非共线 CHGCAR（magnetic 命令的 note 不能误报 ISPIN=1）
# ---------------------------------------------------------------------------

CHGCAR_HEADER = """Fe ncl fixture
    1.000000000000000
     2.870000    0.000000    0.000000
     0.000000    2.870000    0.000000
     0.000000    0.000000    2.870000
   Fe
     1
Direct
   0.000000  0.000000  0.000000

"""
CHGCAR_GRID = (4, 4, 4)


def _chgcar_blocks(blocks: list[list[float]]) -> str:
    """按 VASP Wiki 的 CHGCAR 布局拼 N 份数据块（结构块只写一次）。"""
    lines = CHGCAR_HEADER.splitlines()
    for values in blocks:
        lines.append("")
        lines.append(f"   {CHGCAR_GRID[0]}   {CHGCAR_GRID[1]}   {CHGCAR_GRID[2]}")
        for start in range(0, len(values), 5):
            lines.append(" " + " ".join(f"{value:.6E}" for value in values[start : start + 5]))
        lines.extend(
            [
                "",
                "augmentation occupancies   1 12",
                "  0.3965463E+01 -0.3676104E-18 -0.2864626E-17 -0.4114818E-15",
                "  0.1237955E-15  0.0000000E+00  0.0000000E+00  0.0000000E+00",
                "  0.0000000E+00  0.0000000E+00  0.0000000E+00",
            ]
        )
    return "\n".join(lines) + "\n"


def _write_noncollinear_run(tmp_path: Path) -> Path:
    run = tmp_path / "fe_ncl"
    run.mkdir()
    outcar = (FIXTURES / "magnetism" / "Fe_ncl.OUTCAR").read_text(encoding="utf-8")
    if "General timing and accounting" not in outcar:
        # 夹具是截取的片段：补上正常收尾标志，命令才不会被"作业被中断"拒绝。
        outcar += "\n General timing and accounting informations for this run:\n"
    (run / "OUTCAR").write_text(outcar, encoding="utf-8", newline="\n")
    size = CHGCAR_GRID[0] * CHGCAR_GRID[1] * CHGCAR_GRID[2]
    blocks = [
        [0.5] * size,  # 总电荷
        [1.0] * size,  # σx
        [-2.0] * size,  # σy
        [0.25] * size,  # σz
    ]
    (run / "CHGCAR").write_text(_chgcar_blocks(blocks), encoding="utf-8", newline="\n")
    return run


def test_magnetic_cli_reports_noncollinear_chgcar_components(tmp_path: Path) -> None:
    run = _write_noncollinear_run(tmp_path)
    result = CliRunner().invoke(app, ["magnetic", f"dir:{run}", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout[result.stdout.index("{") :])
    notes = payload["notes"]
    # 不许再把 4 块 CHGCAR 说成"只有一块（ISPIN=1）"
    assert not any("只有一块（ISPIN=1）" in note for note in notes)
    assert not any("没有可用的 CHGCAR" in note for note in notes)
    noncollinear_note = next(note for note in notes if "非共线布局" in note)
    assert "σx=" in noncollinear_note and "σy=" in noncollinear_note
    assert "∫|m|dV = +2.250" in noncollinear_note  # sqrt(1²+(-2)²+0.25²)
    assert payload["spin_density"] is None


def test_spin_density_summary_points_noncollinear_users_to_the_component_api() -> None:
    """analysis/magnetism.py 的非共线错误必须指路分量接口，而不是只说 ISPIN=1。"""
    size = CHGCAR_GRID[0] * CHGCAR_GRID[1] * CHGCAR_GRID[2]
    density = parse_chgcar(
        _chgcar_blocks([[0.5] * size, [1.0] * size, [-2.0] * size, [0.25] * size])
    )
    with pytest.raises(MagnetismFormatError, match="非共线"):
        spin_density_summary(density)
    with pytest.raises(MagnetismFormatError, match=r"magnetization_component|spinor_moment"):
        spin_density_summary(density)


# ---------------------------------------------------------------------------
# 3. 多数据集 LOCPOT：功函数与势能对齐都要显式说明"只用 dataset[0]"
# ---------------------------------------------------------------------------


def _locpot_text(
    cell: tuple[tuple[float, float, float], ...],
    symbols: list[str],
    fracs: tuple[tuple[float, float, float], ...],
    profiles: list[float],
    *,
    grid: tuple[int, int, int] = (2, 2, 20),
) -> str:
    """写一份 ``profiles`` 份数据集的 LOCPOT（VASP 真实布局：结构块只写一次）。

    相邻两份之间按官方描述写一小段"逐离子初始自旋密度"数值段；解析器允许
    从数值段直接跳到下一份网格头。
    """
    nx, ny, nz = grid
    counts = [len(fracs)]
    lines = ["magnetic LOCPOT fixture", "    1.000000000000000"]
    lines.extend(f"  {row[0]:.10f}  {row[1]:.10f}  {row[2]:.10f}" for row in cell)
    lines.append("   " + "   ".join(symbols))
    lines.append("   " + "   ".join(str(count) for count in counts))
    lines.append("Direct")
    lines.extend(f"  {frac[0]:.10f}  {frac[1]:.10f}  {frac[2]:.10f}" for frac in fracs)
    for profile in profiles:
        lines.append("")
        lines.append(f"   {nx}   {ny}   {nz}")
        tokens: list[str] = []
        for _ in range(nz):
            # 平面势：同一 k 平面的 (nx*ny) 个点同值（平面平均才有干净的平台）。
            tokens.extend([f" {profile:.10E}"] * (nx * ny))
        for start in range(0, len(tokens), 5):
            lines.append(" ".join(tokens[start : start + 5]))
        lines.append("  0.1000000E+01  0.0000000E+00")
    return "\n".join(lines) + "\n"


WF_CELL = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 20.0))
WF_FRACS = ((0.0, 0.0, 0.5),)


def _write_workfunction_dir(root: Path, *, profiles: list[float]) -> Path:
    root.mkdir(parents=True)
    (root / "POSCAR").write_text(
        build.poscar(WF_CELL, ["Al"], WF_FRACS), encoding="utf-8", newline="\n"
    )
    (root / "INCAR").write_text(
        "SYSTEM = synthetic\nENCUT = 400\nISMEAR = -5\nLVTOT = .TRUE.\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "OUTCAR").write_text(build.outcar(1.1), encoding="utf-8", newline="\n")
    (root / "LOCPOT").write_text(
        _locpot_text(WF_CELL, ["Al"], WF_FRACS, profiles=profiles),
        encoding="utf-8",
        newline="\n",
    )
    return root


@pytest.mark.parametrize(
    ("n_datasets", "expected_terms"),
    [
        # ISPIN=2：dataset[0]/[1] = 自旋↑/↓
        (2, ("自旋↑", "自旋↓ 未参与")),
        # 非共线：dataset[0] = 标量势，dataset[1:] = B 场 σx/σy/σz（不是"自旋↑"）
        (4, ("dataset[0]=标量势", "σ 分量未参与")),
    ],
)
def test_workfunction_notes_which_dataset_is_used(
    tmp_path: Path, n_datasets: int, expected_terms: tuple[str, str]
) -> None:
    profiles = [4.30 + 0.01 * index for index in range(n_datasets)]
    directory = _write_workfunction_dir(tmp_path / f"wf_{n_datasets}", profiles=profiles)
    result = CliRunner().invoke(app, ["workfunction", str(directory), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout[result.stdout.index("{") :])
    assert payload["work_functions"], "多数据集 LOCPOT 仍应给出功函数（用 dataset[0]）"
    note = next(note for note in payload["notes"] if "LOCPOT 有" in note)
    assert f"LOCPOT 有 {n_datasets} 份数据集" in note
    assert all(term in note for term in expected_terms), note
    # 非共线的 dataset[0] 是标量势，不是"自旋↑"：不能两者混写
    if n_datasets == 4:
        assert "自旋↑" not in note
    else:
        assert "标量势" not in note


SI_GE_POSCAR = """SiGe defect cell
    1.000000000000000
     0.000000000000000    2.715000000000000    2.715000000000000
     2.715000000000000    0.000000000000000    2.715000000000000
     2.715000000000000    2.715000000000000    0.000000000000000
   Si Ge
     1 1
Direct
    0.000000000000000    0.000000000000000    0.000000000000000
    0.250000000000000    0.250000000000000    0.250000000000000
"""
BASE_OUTCAR = (FIXTURES / "outcar" / "Si2_relaxed_converged.OUTCAR").read_text(encoding="utf-8")
STABILITY_CELL = (
    (0.0, 2.715, 2.715),
    (2.715, 0.0, 2.715),
    (2.715, 2.715, 0.0),
)
STABILITY_FRACS = ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25))


def _write_stability_calc(
    root: Path, name: str, *, energy: float, poscar: str, locpot: str
) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "CONTCAR").write_text(poscar, encoding="utf-8", newline="\n")
    outcar = BASE_OUTCAR.replace("-10.84624567", f"{energy:.8f}")
    (directory / "OUTCAR").write_text(outcar, encoding="utf-8", newline="\n")
    (directory / "LOCPOT").write_text(locpot, encoding="utf-8", newline="\n")
    return directory


@pytest.mark.parametrize(
    ("n_datasets", "expected_terms"),
    [
        (2, ("自旋↑", "自旋↓ 未参与")),
        (4, ("dataset[0]=标量势", "σ 分量未参与")),
    ],
)
def test_stability_alignment_notes_which_dataset_is_used(
    context, tmp_path: Path, n_datasets: int, expected_terms: tuple[str, str]
) -> None:
    from assayer.cli.commands.stability import run_stability_defect

    bulk_profiles = [4.30 + 0.01 * index for index in range(n_datasets)]
    defect_profiles = [4.80 + 0.01 * index for index in range(n_datasets)]
    bulk = _write_stability_calc(
        tmp_path,
        "bulk",
        energy=-10.0,
        poscar=SI2_POSCAR,
        locpot=_locpot_text(STABILITY_CELL, ["Si"], STABILITY_FRACS, profiles=bulk_profiles),
    )
    defect = _write_stability_calc(
        tmp_path,
        "defect",
        energy=-9.0,
        poscar=SI_GE_POSCAR,
        locpot=_locpot_text(STABILITY_CELL, ["Si"], STABILITY_FRACS, profiles=defect_profiles),
    )
    out = tmp_path / "payload.json"
    run_stability_defect(
        context,
        console=Console(stderr=True, width=100, force_terminal=False),
        bulk=f"dir:{bulk}",
        defects=[f"1=dir:{defect}"],
        mu=["Si=-5.0", "Ge=-4.0"],
        e_fermi=0.0,
        vbm_ev=5.6,
        align_window="0.0:0.25",
        alignment_ev=None,
        epsilon=None,
        band_gap=None,
        json_output=True,
        out=str(out),
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    note = next(
        message
        for message in payload["diagnostics"]
        if f"LOCPOT 有 {n_datasets} 份数据集" in message
    )
    assert all(term in note for term in expected_terms), note
    if n_datasets == 4:
        assert "自旋↑" not in note


# ---------------------------------------------------------------------------
# 4. ICOHPLIST 对账：同一 pair 多平移矢量要聚合；坏文件降级成 note
# ---------------------------------------------------------------------------

#: 真实 LOBSTER 5.x ICOHPLIST 表头（列序由 pymatgen ``Icohplist`` 交叉核对）。
ICOHPLIST_HEADER = (
    "  COHP#       atomMU       atomNU     distance     translation"
    "      ICOHP (at) eF   for spin  1"
)


def _icohplist_line(index: int, left: str, right: str, length: float, value: float) -> str:
    return f"{index:7d}  {left:>10s}  {right:>10s}  {length:10.5f}      0   0   0  {value:12.6f}"


def _cohpcar_same_pair_two_lengths() -> tuple[str, float, float]:
    """同一对原子两个平移（5.69 Å / 4.02 Å）；返回 ``(文本, 两个 E_F 处的 ICOHP)``。"""
    energies = np.linspace(-5.0, 5.0, 11)
    zeros = np.zeros((1, energies.size))
    icohp_a = np.linspace(-0.3, -0.1, energies.size)
    icohp_b = np.linspace(-0.9, -0.3, energies.size)
    text = build.cohpcar(
        [
            ("Na1->Na1", 5.69169, zeros, icohp_a[None, :]),
            ("Na1->Na1", 4.02464, zeros, icohp_b[None, :]),
        ],
        energies,
        efermi=0.0,
    )
    return text, float(np.interp(0.0, energies, icohp_a)), float(np.interp(0.0, energies, icohp_b))


def test_icohp_mismatch_aggregates_translation_records_by_pair() -> None:
    """旧实现按 label 建 dict → last-wins：总和被最后一条平移记录冒充，报假不一致。"""
    text, icohp_a, icohp_b = _cohpcar_same_pair_two_lengths()
    parsed = parse_cohpcar(text)
    analysis = cohp_summary(parsed.bonds(), parsed.energies.tolist(), parsed.efermi)
    entries = [
        ICOHPLIST_HEADER,
        _icohplist_line(1, "Na1", "Na1", 5.69169, icohp_a),
        _icohplist_line(2, "Na1", "Na1", 4.02464, icohp_b),
    ]
    parsed_entries = parse_icohplist("\n".join(entries) + "\n")
    assert len(parsed_entries) == 2  # 两条同 label、不同距离的记录都保留
    assert _icohp_mismatch(analysis, parsed_entries) == []
    # 真不一致仍要报出来（聚合不是把所有差异都吞掉）
    parsed_entries[1] = IcohpEntry(
        label=parsed_entries[1].label,
        length=parsed_entries[1].length,
        multiplicity=parsed_entries[1].multiplicity,
        values=(0.0,),
        bond_index=2,
        atom1="Na1",
        atom2="Na1",
        translation=(0, 0, 0),
    )
    problems = _icohp_mismatch(analysis, parsed_entries)
    assert len(problems) == 1
    assert "平移记录" in problems[0]


def _icohplist_221(index: int, length: float, value: float, multiplicity: int) -> str:
    """LOBSTER 2.2.1 的 6 列行：``编号 atom1 atom2 距离 ICOHP 多重度``。"""
    return (
        f"{index:7d}  {'Na1':>10s}  {'Na1':>10s}  {length:10.5f}  {value:12.5f}  {multiplicity:3d}"
    )


def test_icohp_mismatch_does_not_multiply_the_221_multiplicity() -> None:
    """2.2.1 的第 6 列是等价键条数，不是 ICOHP 倍数：

    ``parse_cohpcar`` 侧没有多重度列（每条记录一个列），单边乘倍数会造出**假不一致**。
    """
    text, icohp_a, icohp_b = _cohpcar_same_pair_two_lengths()
    parsed = parse_cohpcar(text)
    analysis = cohp_summary(parsed.bonds(), parsed.energies.tolist(), parsed.efermi)
    rows = [
        _icohplist_221(1, 5.69169, icohp_a, multiplicity=2),
        _icohplist_221(2, 4.02464, icohp_b, multiplicity=1),
    ]
    entries = parse_icohplist("\n".join(rows) + "\n")
    assert entries[0].multiplicity == 2.0
    # 原值求和 = COHPCAR 的 pair 积分 → 不能报不一致（乘 2 会变成 -1.0 vs -0.8）
    assert _icohp_mismatch(analysis, entries) == []
    # 真不一致时说明要中性：写"多重度不参与换算"，不能写成"×多重度"
    entries[1] = IcohpEntry(
        label=entries[1].label,
        length=entries[1].length,
        multiplicity=entries[1].multiplicity,
        values=(0.0,),
        bond_index=2,
        atom1="Na1",
        atom2="Na1",
        translation=(0, 0, 0),
    )
    problems = _icohp_mismatch(analysis, entries)
    assert len(problems) == 1
    assert "多重度" in problems[0]
    assert "不参与换算" in problems[0]
    assert "×" not in problems[0]


def _cohp_directory(root: Path, *, icohplist_text: str) -> Path:
    root.mkdir(parents=True)
    cell = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 20.0))
    fracs = ((0.0, 0.0, 0.45), (0.0, 0.0, 0.55))
    (root / "POSCAR").write_text(build.poscar(cell, ["Al", "O"], fracs), encoding="utf-8")
    energies = np.linspace(-6.0, 4.0, 51)
    bonding = 2.0 * np.exp(-((energies + 2.0) ** 2))
    icohp = np.concatenate(
        [[0.0], np.cumsum(0.5 * (bonding[1:] + bonding[:-1]) * np.diff(energies))]
    )
    (root / "COHPCAR.lobster").write_text(
        build.cohpcar([("Al1->O2", 1.85, bonding[None, :], icohp[None, :])], energies, efermi=0.0),
        encoding="utf-8",
    )
    (root / "ICOHPLIST.lobster").write_text(icohplist_text, encoding="utf-8")
    return root


def test_cohp_cli_turns_a_broken_icohplist_into_a_note_not_a_failure(
    tmp_path: Path,
) -> None:
    """坏 ICOHPLIST 不许冒到 _guard 变成"cohp 失败"：COHPCAR 的结论仍然可用。"""
    directory = _cohp_directory(
        tmp_path / "cohp_bad_icohplist",
        icohplist_text="这不是 LOBSTER 的 ICOHPLIST\n1 2 3\n",
    )
    result = CliRunner().invoke(app, ["cohp", str(directory), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout[result.stdout.index("{") :])
    assert payload["mismatches"] == []
    assert any(
        "ICOHPLIST" in note and "不可解析" in note and "对账" in note for note in payload["notes"]
    ), payload["notes"]
    assert "cohp 失败" not in result.output
