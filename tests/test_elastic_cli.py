"""给 `assayer elastic` 写回归测试（P3-03）。

测试用**合成 OUTCAR 目录**（`dir:` 规格），不碰集群：把"张量 → 模量 → 判据 → 报告"
这条链钉死。真实数值的验收在内部验收记录（P3-03）里，不在单元测试里。
"""

from __future__ import annotations

import json

import pytest
from rich.console import Console

from assayer.cli.commands.elastic import EXIT_UNSTABLE, run_elastic
from assayer.cli.context import build_context
from assayer.cli.spec import SpecError

TAIL = """
 General timing and accounting informations for this job:
 ========================================================
"""


def _outcar(c11: float, c12: float, c44: float) -> str:
    """造一份只含 TOTAL 弹性块 + 应力块 + 正常收尾的 OUTCAR（kBar 与 GPa 差 10 倍）。"""
    rows = {
        "XX": (c11, c12, c12, 0.0, 0.0, 0.0),
        "YY": (c12, c11, c12, 0.0, 0.0, 0.0),
        "ZZ": (c12, c12, c11, 0.0, 0.0, 0.0),
        "XY": (0.0, 0.0, 0.0, c44, 0.0, 0.0),
        "YZ": (0.0, 0.0, 0.0, 0.0, c44, 0.0),
        "ZX": (0.0, 0.0, 0.0, 0.0, 0.0, c44),
    }
    lines = [" TOTAL ELASTIC MODULI (kBar)"]
    lines.append("  Direction    XX          YY          ZZ          XY          YZ          ZX")
    lines.append(" " + "-" * 83)
    for label, values in rows.items():
        cells = "".join(f"  {value * 10.0:10.3E}" for value in values)
        lines.append(f"  {label:>3}{cells}")
    lines.append(" " + "-" * 83)
    lines.append("")
    lines.append("  FORCE on cell =-STRESS in cart. coord.  units (eV):")
    lines.append("  Direction    XX          YY          ZZ          XY          YZ          ZX")
    lines.append(
        "  Total       0.01406     0.01406     0.01406     0.00000     0.00000    -0.00000"
    )
    lines.append(
        "  in kB       1.37309     1.37309     1.37309     0.00000     0.00000    -0.00000"
    )
    lines.append("  external pressure =        1.37 kB  Pullay stress =        0.00 kB")
    return "\n".join(lines) + "\n" + TAIL


@pytest.fixture()
def make_run(tmp_path):
    """写一个 `dir:` 可用的目录：OUTCAR + CONTCAR（1 原子 fcc 原胞，立方）。"""
    poscar = (
        "Al1\n1.0\n"
        "   0.000000000000  2.025000000000  2.025000000000\n"
        "   2.025000000000  0.000000000000  2.025000000000\n"
        "   2.025000000000  2.025000000000  0.000000000000\n"
        "Al\n1\nDirect\n   0.000000000000  0.000000000000  0.000000000000\n"
    )

    def _build(c11=110.0, c12=60.0, c44=30.0) -> str:
        root = tmp_path / f"run_{c11}_{c12}_{c44}"
        root.mkdir(parents=True, exist_ok=True)
        (root / "OUTCAR").write_text(_outcar(c11, c12, c44), encoding="utf-8")
        (root / "CONTCAR").write_text(poscar, encoding="utf-8")
        return f"dir:{root}"

    return _build


def _run(context, spec: str, **kwargs) -> int:
    return run_elastic(
        context,
        console=Console(record=True, width=120),
        spec=spec,
        **kwargs,
    )


@pytest.fixture()
def context(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    return build_context(project_dir=project, home=home)


def test_cubic_al_like_numbers(context, make_run, capsys):
    """Al 量级的立方张量：界面要给出 B/G/E 与判据结论，退出码 0。"""
    code = _run(context, make_run(110.0, 60.0, 30.0))
    assert code == 0
    printed = capsys.readouterr().out
    assert "力学稳定" in printed
    assert "C44 > 0" in printed


def test_json_payload_has_schema_and_isotropic(context, make_run, tmp_path):
    target = tmp_path / "result.json"
    code = _run(context, make_run(110.0, 60.0, 30.0), out=str(target))
    assert code == 0
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["schema"] == "assayer.elastic/1"
    # 立方：B = (C11 + 2C12)/3 = 76.67，G_V = (C11−C12+3C44)/5 = 28
    assert payload["isotropic"]["bulk_hill"] == pytest.approx((110.0 + 120.0) / 3, abs=1e-6)
    assert payload["isotropic"]["shear_voigt"] == pytest.approx(
        (110.0 - 60.0 + 3 * 30.0) / 5, abs=1e-6
    )
    assert payload["stability"]["crystal_system"] == "cubic"
    assert payload["verification"]["converged"] is True
    assert payload["verification"]["residual_pressure_kbar"] == pytest.approx(1.37, abs=1e-9)


def test_unstable_tensor_returns_exit_3_without_isotropic(context, make_run, tmp_path):
    """C44 < 0：Born 判据不满足 ⇒ 退出码 3，且**不给** B/G/E（柔度不存在）。"""
    target = tmp_path / "unstable.json"
    code = _run(context, make_run(110.0, 60.0, -30.0), out=str(target))
    assert code == EXIT_UNSTABLE
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["stability"]["stable"] is False
    assert payload["isotropic"] is None
    assert payload["compliance_gpa_inv"] is None
    failed = [item["name"] for item in payload["stability"]["criteria"] if not item["passed"]]
    assert failed == ["C44 > 0"]


def test_missing_elastic_block_is_a_readable_error(context, make_run, tmp_path):
    """普通 SCF 的 OUTCAR（没有 IBRION=6 的块）⇒ 明确报错，而不是算出 0。"""
    spec = make_run(110.0, 60.0, 30.0)
    outcar = tmp_path / spec[4:] / "OUTCAR"
    outcar.write_text(" free  energy   TOTEN  =  -3.7 eV\n" + TAIL, encoding="utf-8")
    with pytest.raises(SpecError, match="IBRION=6"):
        _run(context, spec)


def test_truncated_block_is_an_error_not_a_half_matrix(context, make_run, tmp_path):
    spec = make_run(110.0, 60.0, 30.0)
    outcar = tmp_path / spec[4:] / "OUTCAR"
    text = outcar.read_text(encoding="utf-8")
    # 砍掉 ZZ 行之后的全部内容（块不完整）
    cut = text.split("  ZZ")[0] + TAIL
    outcar.write_text(cut, encoding="utf-8")
    with pytest.raises(SpecError, match="弹性模量块读不了"):
        _run(context, spec)


def test_residual_pressure_warning(context, make_run, tmp_path):
    """残余静水压超阈值时要给诊断（参考态没弛豫好会系统性污染 C_ij）。"""
    spec = make_run(110.0, 60.0, 30.0)
    outcar = tmp_path / spec[4:] / "OUTCAR"
    text = outcar.read_text(encoding="utf-8").replace(
        "external pressure =        1.37 kB", "external pressure =       12.00 kB"
    )
    outcar.write_text(text, encoding="utf-8")
    target = tmp_path / "p.json"
    assert _run(context, spec, out=str(target)) == 0
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["verification"]["residual_pressure_kbar"] == pytest.approx(12.0)
    assert any("残余静水压" in note for note in payload["notes"])


def test_plot_is_written(context, make_run, tmp_path):
    target = tmp_path / "young.png"
    code = _run(context, make_run(110.0, 60.0, 30.0), plot=str(target))
    assert code == 0
    assert target.is_file() and target.stat().st_size > 10_000


def test_crystal_system_override(context, make_run, tmp_path):
    """--crystal-system 覆盖结构推断（例如结构文件缺失/对称性破缺时）。"""
    target = tmp_path / "hex.json"
    _run(context, make_run(110.0, 60.0, 30.0), crystal_system="hexagonal", out=str(target))
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["stability"]["crystal_system"] == "hexagonal"
    assert payload["stability"]["criteria"], "六方必须有命名判据"
