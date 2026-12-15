"""``assayer optics``（任务 P3-05）：SPEC 解析、口径选择、带隙错位、JSON 结论与退出码。

盯的四件事：

1. **SPEC 解析**：``run:<id>@<step>`` 要能扫到"真有介电块"的那个作业；多个作业都有
   介电块时必须要求显式 ``@step``（静默挑一个比报错更贵）；
2. **口径**：默认 density-density；``--variant current-current`` 可用，但 ε₂(0) 发散；
3. **带隙错位**：``--reference-gap`` 会把剪刀量、修正后的 ε∞ 与吸收边一起写进 JSON，
   ``gap.notes`` 必须说清"对直接带隙定义"这个前提；
4. **退出码**：正常 0；没有介电块 / 作业没正常收尾 / ε∞ 非物理 → 2（拒绝判定）。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from assayer.cli.main import app

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "optics"
SI_OUTCAR = FIXTURES / "Si_dielectric.OUTCAR"


def _eigenval(*, gap_ev: float = 1.0, direct_gap_ev: float = 1.5, n_bands: int = 4) -> str:
    """构造一份最小 EIGENVAL：3 条占据带 + 1 条空带。

    设计成**间接**带隙：价带顶在 k=0（5.0 eV），导带底在 k=1（6.0 eV），
    所以基本带隙 = 1.0；每个 k 点内部的最小间距是 1.5 ⇒ 直接带隙 1.5。
    """
    band_edges = [
        (5.0, 5.0 + direct_gap_ev),  # k=0：价带顶在这里
        (
            5.0 - (direct_gap_ev - gap_ev),
            5.0 - (direct_gap_ev - gap_ev) + direct_gap_ev,
        ),  # k=1：导带底在这里
        (4.9, 4.9 + direct_gap_ev),
        (4.8, 4.8 + direct_gap_ev + 0.3),
    ]
    lines = [
        "    1    1    1    1",
        "   0.1000000E+02  0.1000000E-09  0.1000000E-09  0.1000000E-09  0.5000000E-15",
        "   1.0000000000000000E-004",
        "  CAR ",
        "  synthetic",
        f"     8    {len(band_edges)}    {n_bands}",
        " ",
    ]
    for k_index, (valence, conduction) in enumerate(band_edges):
        lines.append(f"  0.1{k_index}  0.0  0.0  0.25")
        lines.append(f"       1         {-6.0:.6f}   1.000000")
        lines.append(f"       2         {valence - 0.05:.6f}   1.000000")
        lines.append(f"       3         {valence:.6f}   1.000000")
        lines.append(f"       4         {conduction:.6f}   0.000000")
    return "\n".join(lines) + "\n"


def _run_dir(root: Path, *, step: str = "optics", outcar: str | None = None) -> Path:
    directory = root / "run-1" / f"01_{step}" / "outputs"
    directory.mkdir(parents=True)
    shutil.copyfile(SI_OUTCAR, directory / "OUTCAR")
    if outcar is not None:
        (directory / "OUTCAR").write_text(outcar, encoding="utf-8", newline="\n")
    (directory / "EIGENVAL").write_text(_eigenval(), encoding="utf-8", newline="\n")
    (directory / "POSCAR").write_text(
        "Si2\n1.0\n  0.0 2.715 2.715\n 2.715 0.0 2.715\n 2.715 2.715 0.0\n Si\n 2\n"
        "Direct\n 0.0 0.0 0.0\n 0.25 0.25 0.25\n",
        encoding="utf-8",
        newline="\n",
    )
    return directory


def _invoke(*args: str):
    return CliRunner().invoke(app, ["optics", *args])


# ---------------------------------------------------------------------------
# dir: 直读
# ---------------------------------------------------------------------------


def test_dir_spec_reports_dielectric_constants(tmp_path: Path):
    directory = _run_dir(tmp_path)
    result = _invoke(f"dir:{directory}")
    assert result.exit_code == 0, result.stdout
    assert "13.517" in result.stdout
    assert "density-density" in result.stdout


def test_json_payload_has_schema_and_spectra(tmp_path: Path):
    directory = _run_dir(tmp_path)
    result = _invoke(f"dir:{directory}", "--json")
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["schema"] == "assayer.optics/1"
    assert payload["input"]["variant"] == "density-density"
    assert payload["static"]["eps_inf"] == pytest.approx(13.517, abs=1e-3)
    assert len(payload["dielectric_function"]["eps1"]) == len(
        payload["dielectric_function"]["energies_ev"]
    )
    assert payload["sum_rule"]["ratio_interband"] == pytest.approx(0.964, abs=5e-3)


def test_out_writes_json_file(tmp_path: Path):
    directory = _run_dir(tmp_path)
    target = tmp_path / "optics.json"
    result = _invoke(f"dir:{directory}", "--json", "--out", str(target))
    assert result.exit_code == 0
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["static"]["eps_inf"] == pytest.approx(13.517, abs=1e-3)


def test_current_current_variant_is_selectable(tmp_path: Path):
    directory = _run_dir(tmp_path)
    result = _invoke(f"dir:{directory}", "--variant", "current-current", "--json")
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["input"]["variant"] == "current-current"
    assert payload["dielectric_function"]["eps2"][0] > 50.0


def test_reference_gap_builds_scissor_block(tmp_path: Path):
    directory = _run_dir(tmp_path)
    result = _invoke(f"dir:{directory}", "--reference-gap", "3.4", "--json")
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["gap"]["reference_gap_ev"] == pytest.approx(3.4)
    assert payload["gap"]["scissor_ev"] == pytest.approx(3.4 - payload["gap"]["direct_gap_ev"])
    assert payload["scissor"]["delta_ev"] == pytest.approx(payload["gap"]["scissor_ev"])
    assert payload["scissor"]["static_eps_inf_after"] < payload["scissor"]["static_eps_inf_before"]
    assert any("刚性剪刀" in note for note in payload["scissor"]["notes"])


def test_scissor_none_disables_correction(tmp_path: Path):
    directory = _run_dir(tmp_path)
    result = _invoke(f"dir:{directory}", "--reference-gap", "3.4", "--scissor", "none", "--json")
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["scissor"] is None
    assert payload["gap"]["scissor_ev"] is not None  # 错位仍然量化


def test_scissor_accepts_explicit_value(tmp_path: Path):
    directory = _run_dir(tmp_path)
    result = _invoke(f"dir:{directory}", "--scissor", "0.5", "--json")
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["scissor"]["delta_ev"] == pytest.approx(0.5)


def test_onset_and_gap_are_both_reported(tmp_path: Path):
    directory = _run_dir(tmp_path)
    result = _invoke(f"dir:{directory}", "--json")
    payload = json.loads(result.stdout)
    assert payload["onset_ev"] == pytest.approx(2.40, abs=0.01)
    assert payload["gap"]["fundamental_gap_ev"] == pytest.approx(1.0, abs=1e-6)
    assert payload["gap"]["direct_gap_ev"] == pytest.approx(1.5, abs=1e-6)


# ---------------------------------------------------------------------------
# run: 解析与歧义
# ---------------------------------------------------------------------------


def _make_run(
    context, run_id: str, steps: tuple[str, ...] = ("01_optics",), *, with_dielectric: bool = True
) -> Path:
    """在临时 project 目录里搭一个 run（cli 的 run: 分支靠 ``context.runs`` 找目录）。"""
    run_dir = context.runs(run_id)
    for step_name in steps:
        directory = run_dir / step_name / "outputs"
        directory.mkdir(parents=True, exist_ok=True)
        text = (
            SI_OUTCAR.read_text(encoding="utf-8", errors="replace")
            if with_dielectric
            else "   General timing and accounting informations for this job:\n"
        )
        (directory / "OUTCAR").write_text(text, encoding="utf-8", newline="\n")
        (directory / "EIGENVAL").write_text(_eigenval(), encoding="utf-8", newline="\n")
    return run_dir


def test_run_spec_finds_the_step_with_dielectric_data(context):
    _make_run(context, "Si-optics-001")
    result = _invoke("run:Si-optics-001", "--json")
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["input"]["run_id"] == "Si-optics-001"
    assert payload["static"]["eps_inf"] == pytest.approx(13.517, abs=1e-3)


def test_run_spec_skips_steps_without_dielectric_blocks(context):
    """多作业 run 里只有光学那一步有介电块：不该因为别的步骤没数据就报错。"""
    _make_run(context, "Si-optics-002", steps=("01_relax",), with_dielectric=False)
    _make_run(context, "Si-optics-002", steps=("02_optics",))
    result = _invoke("run:Si-optics-002", "--json")
    assert result.exit_code == 0, result.stdout
    assert "02_optics" in json.loads(result.stdout)["input"]["source_dir"]


def test_run_spec_requires_step_when_ambiguous(context):
    _make_run(context, "Si-optics-003", steps=("01_optics", "02_optics"))
    result = _invoke("run:Si-optics-003")
    assert result.exit_code == 2
    assert "@<step>" in result.stdout

    picked = _invoke("run:Si-optics-003@02_optics", "--json")
    assert picked.exit_code == 0
    assert "02_optics" in json.loads(picked.stdout)["input"]["source_dir"]


def test_run_spec_without_optics_step_is_rejected(context):
    _make_run(context, "Si-optics-004", steps=("01_relax",), with_dielectric=False)
    result = _invoke("run:Si-optics-004")
    assert result.exit_code == 2
    assert "LOPTICS" in result.stdout


def test_dir_without_outcar_is_rejected(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    result = _invoke(f"dir:{empty}")
    assert result.exit_code == 2
    assert "没有 OUTCAR" in result.stdout


def test_outcar_without_dielectric_block_is_rejected(tmp_path: Path):
    directory = _run_dir(tmp_path)
    (directory / "OUTCAR").write_text(
        "   General timing and accounting informations for this job:\n", encoding="utf-8"
    )
    result = _invoke(f"dir:{directory}")
    assert result.exit_code == 2
    assert "介电" in result.stdout


def test_unfinished_outcar_is_refused(tmp_path: Path):
    """去掉收尾行：数据齐但作业没正常结束 → 拒绝判定（2），不是"算出了一个结论"。"""
    directory = _run_dir(tmp_path)
    text = (directory / "OUTCAR").read_text(encoding="utf-8")
    trimmed = "\n".join(
        line for line in text.splitlines() if "General timing and accounting" not in line
    )
    (directory / "OUTCAR").write_text(trimmed, encoding="utf-8", newline="\n")
    result = _invoke(f"dir:{directory}")
    assert result.exit_code == 2
    assert "正常收尾" in result.stdout


def test_plot_is_written(tmp_path: Path):
    directory = _run_dir(tmp_path)
    target = tmp_path / "optics.png"
    result = _invoke(f"dir:{directory}", "--plot", str(target))
    assert result.exit_code == 0, result.stdout
    assert target.is_file() and target.stat().st_size > 10_000


def test_dfpt_static_tensor_is_reported_as_cross_check(tmp_path: Path):
    """同一份 OUTCAR 若同时有 LEPSILON 的独立粒子张量，要和 LOPTICS 的 ε∞ 并列显示。"""
    directory = _run_dir(tmp_path)
    outcar = directory / "OUTCAR"
    text = outcar.read_text(encoding="utf-8")
    block = "\n".join(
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
    outcar.write_text(text + "\n" + block + "\n", encoding="utf-8", newline="\n")
    result = _invoke(f"dir:{directory}")
    assert result.exit_code == 0, result.stdout
    assert "DFPT ε∞" in result.stdout
    assert "13.645" in result.stdout
