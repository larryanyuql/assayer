"""``assayer magnetic``（任务 P3-06）：多作业目录解析、方向识别、MAE、噪声与退出码。

真实样本（test-host / VASP 6.5.0 / vasp_ncl，10×10×6 与 8×8×8，EDIFF=1E-7）：

* bcc Fe：``[001]`` 与 ``[100]`` 是**晶体点群等价**方向，真实 MAE = 0，
  实测差 0.29 μeV/原子 —— 整个流程的零点误差；
* hcp Co：c 轴（易）vs 面内（难），实测 MAE = 24.4 μeV/原子（实验 K₁ ≈ 28）。

所以这两套样本正好覆盖"必须判未分辨"与"必须判已分辨"两端。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from assayer.cli.main import app

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MAG = FIXTURES / "magnetism"
STRUCTURES = FIXTURES / "structures"

FE_MAE_MEV_PER_ATOM = 0.00029
CO_MAE_MEV_PER_ATOM = 0.0244


def _invoke(*args: str):
    return CliRunner().invoke(app, ["magnetic", *args])


def _payload(result) -> dict:
    return json.loads(result.stdout)


def _copy(source: Path, target: Path, *, poscar: str | None = None) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target / "OUTCAR")
    if poscar is not None:
        shutil.copyfile(STRUCTURES / poscar, target / "POSCAR")
    return target


def _fe_run(root: Path) -> Path:
    """bcc Fe：一个共线参考作业（带 CHGCAR）+ 两个 SOC 方向作业。"""
    base = root / "fe-run"
    reference = _copy(
        MAG / "Fe_col.OUTCAR", base / "01_scf_collinear" / "outputs", poscar="Fe2.POSCAR"
    )
    shutil.copyfile(MAG / "Fe_col.CHGCAR", reference / "CHGCAR")
    _copy(MAG / "Fe_soc_z.OUTCAR", base / "02_soc_axis_z" / "outputs", poscar="Fe2.POSCAR")
    _copy(MAG / "Fe_soc_x.OUTCAR", base / "03_soc_axis_x" / "outputs", poscar="Fe2.POSCAR")
    return base


def _co_run(root: Path) -> Path:
    """hcp Co：只有两个 SOC 方向作业（没有共线参考、没有 CHGCAR）。"""
    base = root / "co-run"
    _copy(MAG / "Co_soc_z.OUTCAR", base / "01_soc_axis_z" / "outputs", poscar="Co2.POSCAR")
    _copy(MAG / "Co_soc_x.OUTCAR", base / "02_soc_axis_x" / "outputs", poscar="Co2.POSCAR")
    return base


# ------------------------------------------------------------------ 磁矩/自旋密度


def test_moments_and_spin_density_from_the_collinear_run(tmp_path: Path) -> None:
    run = _fe_run(tmp_path)
    result = _invoke(f"dir:{run}", "--json")
    assert result.exit_code == 0, result.stdout
    payload = _payload(result)
    assert payload["schema"] == "assayer.magnetic/1"
    assert payload["input"]["n_atoms"] == 2
    assert payload["input"]["composition"] == {"Fe": 2.0}

    moment = payload["moment"]
    assert moment["total"] == pytest.approx(4.5739, abs=1e-3)
    assert moment["per_atom"] == pytest.approx(2.287, abs=1e-3)
    assert moment["site_moments"] == pytest.approx([2.299, 2.299], abs=2e-2)
    assert moment["noncollinear"] is False

    density = payload["spin_density"]
    assert density["net_moment"] == pytest.approx(4.5549, abs=5e-3)
    assert density["deviation_from_outcar"] == pytest.approx(0.0, abs=0.05)
    assert len(density["profile"]) == 10


def test_directions_are_derived_from_the_outcar_not_the_directory_name(tmp_path: Path) -> None:
    run = _co_run(tmp_path)
    payload = _payload(_invoke(f"dir:{run}", "--json"))
    axes = {
        row["label"]: tuple(round(component, 3) for component in row["axis"])
        for row in payload["directions"]
    }
    assert axes == {"01_soc_axis_z": (0.0, 0.0, 1.0), "02_soc_axis_x": (1.0, 0.0, -0.0)}
    thetas = {row["label"]: round(row["theta_deg"], 1) for row in payload["directions"]}
    assert thetas == {"01_soc_axis_z": 0.0, "02_soc_axis_x": 90.0}


def test_run_spec_reads_step_outputs_directory(tmp_path: Path) -> None:
    """``run:<id>`` 必须读 ``<step>/outputs``（回归：曾把 step 目录当产物目录）。

    ``dir:`` 分支一直是对的；``run:`` 走 ``_candidate_step_dirs``——它按
    ``<step>/outputs/OUTCAR`` 找到 step 目录后，对外必须交出 outputs 目录，
    否则下游 ``read_text(directory / "OUTCAR")`` 读到空串、结构也读不到。
    """
    from assayer.cli.context import build_context
    from assayer.models.records import RunRecord

    base = _fe_run(tmp_path)
    run_id = "mag-run"
    # 与真实 submit 一致：local_dir 指向 run 根，下面才是 step/outputs 两层
    build_context(platform="local").store.save_run(
        RunRecord(
            run_id=run_id,
            platform="local",
            material_fingerprint="fp",
            plan_fingerprint="pf",
            local_dir=str(base),
        )
    )

    result = _invoke(f"run:{run_id}", "--json")
    assert result.exit_code == 0, result.stdout
    payload = _payload(result)
    assert payload["input"]["run_id"] == run_id
    assert payload["input"]["reference_run"] == "01_scf_collinear"
    assert payload["input"]["runs"] == ["01_scf_collinear", "02_soc_axis_z", "03_soc_axis_x"]
    assert payload["moment"]["total"] == pytest.approx(4.5739, abs=1e-3)

    # ``@step`` 只在 step 目录名下过滤，仍要落到该 step 的 outputs 目录
    focused = _payload(_invoke(f"run:{run_id}@soc_axis_z", "--json"))
    assert focused["input"]["runs"] == ["02_soc_axis_z"]


# ------------------------------------------------------------------ MAE


def test_cubic_iron_mae_is_not_resolved(tmp_path: Path) -> None:
    """立方 Fe 的等价方向：MAE 必须报成"未分辨"，而不是 0.0003 meV 的结论。"""
    run = _fe_run(tmp_path)
    payload = _payload(_invoke(f"dir:{run}", "--json"))
    anisotropy = payload["anisotropy"]
    assert anisotropy is not None
    assert anisotropy["mae_mev_per_atom"] == pytest.approx(FE_MAE_MEV_PER_ATOM, abs=5e-5)
    assert anisotropy["null_test_mev_per_atom"] == pytest.approx(FE_MAE_MEV_PER_ATOM, abs=5e-5)
    assert anisotropy["null_pairs"] == [["02_soc_axis_z", "03_soc_axis_x"]]
    assert len(payload["notes"]) > 0
    assert any("未超过两倍误差门限" in note for note in payload["notes"])


def test_hexagonal_cobalt_mae_is_resolved(tmp_path: Path) -> None:
    run = _co_run(tmp_path)
    payload = _payload(_invoke(f"dir:{run}", "--json"))
    anisotropy = payload["anisotropy"]
    assert anisotropy["mae_mev_per_atom"] == pytest.approx(CO_MAE_MEV_PER_ATOM, abs=2e-3)
    assert anisotropy["easy"]["label"] == "01_soc_axis_z"  # c 轴易磁化
    assert anisotropy["hard"]["label"] == "02_soc_axis_x"
    assert anisotropy["null_test_mev_per_atom"] is None  # 六角 c 与面内不等价
    assert anisotropy["fit"]["k1"] == pytest.approx(CO_MAE_MEV_PER_ATOM, abs=2e-3)


def test_reference_axis_changes_theta_not_mae(tmp_path: Path) -> None:
    run = _co_run(tmp_path)
    along_c = _payload(_invoke(f"dir:{run}", "--json"))
    along_a = _payload(_invoke(f"dir:{run}", "--json", "--reference-axis", "a"))
    assert along_c["anisotropy"]["mae_mev_per_atom"] == pytest.approx(
        along_a["anisotropy"]["mae_mev_per_atom"], abs=1e-9
    )
    assert round(along_a["directions"][0]["theta_deg"], 1) == 90.0


def test_coarse_and_fine_meshes_are_reported_separately(tmp_path: Path) -> None:
    """混着两套 k 网格时必须分组：MAE 取自最密的一套，并把网格散布报出来。"""
    run = tmp_path / "mixed"
    _copy(MAG / "Co_soc_z.OUTCAR", run / "01_now", poscar="Co2.POSCAR")
    _copy(MAG / "Co_soc_x.OUTCAR", run / "02_nox", poscar="Co2.POSCAR")
    _copy(MAG / "Fe_soc_z.OUTCAR", run / "03_finez", poscar="Fe2.POSCAR")
    _copy(MAG / "Fe_soc_x.OUTCAR", run / "04_finex", poscar="Fe2.POSCAR")
    payload = _payload(_invoke(f"dir:{run}", "--json"))
    anisotropy = payload["anisotropy"]
    # Co 三件 600 点、Fe 两件 512 点 ⇒ 参考网格是 600（更密）
    assert anisotropy["reference_mesh_points"] == 600
    assert set(anisotropy["mesh_mae_mev_per_atom"]) == {"600", "512"}
    assert anisotropy["mesh_spread_mev_per_atom"] is not None


def test_single_direction_reports_no_mae(tmp_path: Path) -> None:
    run = tmp_path / "one"
    _copy(MAG / "Co_soc_z.OUTCAR", run / "01_soc" / "outputs", poscar="Co2.POSCAR")
    result = _invoke(f"dir:{run}", "--json")
    assert result.exit_code == 0
    payload = _payload(result)
    assert payload["anisotropy"] is None
    assert any("至少两个方向" in note for note in payload["notes"])


# ------------------------------------------------------------------ 表格与图


def test_human_tables_render(tmp_path: Path) -> None:
    run = _fe_run(tmp_path)
    result = _invoke(f"dir:{run}")
    assert result.exit_code == 0, result.stdout
    assert "磁性" in result.stdout
    assert "总磁矩" in result.stdout
    assert "逐位点磁矩" in result.stdout
    assert "磁晶各向异性" in result.stdout
    assert "自旋密度" in result.stdout


def test_plot_is_written(tmp_path: Path) -> None:
    run = _fe_run(tmp_path)
    target = tmp_path / "mae.png"
    result = _invoke(f"dir:{run}", "--plot", str(target))
    assert result.exit_code == 0, result.stdout
    assert target.is_file() and target.stat().st_size > 5000


# ------------------------------------------------------------------ 退出码


def test_interrupted_outcar_refuses(tmp_path: Path) -> None:
    """没有 "General timing and accounting" 的 OUTCAR：作业没正常收尾，拒绝判定。"""
    run = tmp_path / "cut"
    directory = _copy(MAG / "Fe_col.OUTCAR", run / "01_scf" / "outputs", poscar="Fe2.POSCAR")
    text = (directory / "OUTCAR").read_text(encoding="utf-8")
    (directory / "OUTCAR").write_text(
        text.split("General timing and accounting")[0], encoding="utf-8", newline="\n"
    )
    result = _invoke(f"dir:{run}")
    assert result.exit_code == 2
    assert "拒绝判定" in result.stdout


def test_nonmagnetic_result_refuses(tmp_path: Path) -> None:
    """声明了磁性却收敛到零磁矩：MAE 没有意义，必须拒绝判定。"""
    run = tmp_path / "zero"
    directory = _copy(MAG / "Fe_col.OUTCAR", run / "01_scf" / "outputs", poscar="Fe2.POSCAR")
    text = (directory / "OUTCAR").read_text(encoding="utf-8")
    lines = []
    for line in text.splitlines():
        if "number of electron" in line and "magnetization" in line:
            # 把每个电子步的磁矩都清零（只清一个数不清，序列的最后一条才是收敛值）
            head = line.split("magnetization")[0]
            count = len(line.split("magnetization")[1].split())
            line = head + "magnetization" + "   0.0000" * count
        lines.append(line)
    (directory / "OUTCAR").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    result = _invoke(f"dir:{run}")
    assert result.exit_code == 2
    assert "拒绝判定" in result.stdout


def test_directory_without_outcar_is_a_usage_error(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    result = _invoke(f"dir:{empty}")
    assert result.exit_code != 0
