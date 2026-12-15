"""``assayer adsorption`` / ``assayer neb`` 的接线（P3-08）。

两类用例，界线同 ``test_transport_cli.py``：

* **真实样本**（``tests/fixtures/catalysis/``）：test-host 上真跑出来的 Al(111)+O 与
  原生 NEB 目录的切片，钉住"数字对不对"；
* **合成样本**：改写夹具里的 INCAR 造出"设置不一致""弛豫未收敛"等情形，只钉判据。

吸附能的真实值（4 层、4×4×1、EDIFF=1e-6 的静态单点）：
板层 −56.96306126 eV、O/板层（fcc）−65.82119552 eV、O₂ −9.83058543 eV、O −1.54663374 eV。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from assayer.cli.main import app

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "catalysis"
ADS = FIXTURES / "adsorption"
NEB = FIXTURES / "neb_h2"

runner = CliRunner()


def _run(*args: str) -> tuple[int, str]:
    result = runner.invoke(app, list(args))
    return result.exit_code, result.output


def _payload(output: str) -> dict:
    return json.loads(output[output.index("{") :])


def _copy(source: Path, target: Path) -> Path:
    shutil.copytree(source, target)
    return target


# --------------------------------------------------------------------------- 吸附能


def test_adsorption_refuses_ediif_mismatch(tmp_path) -> None:
    """勾对的真实数据里，弛豫用 EDIFF=1e-5、气相参考是 1e-6 的静态值 ⇒ 必须拒绝。

    这正是门限存在的理由：三项的 SCF 精度不一致时，差里混着 SCF 噪声，
    而结果看起来完全正常。做法是三项都取同一精度的单点（或用同一 EDIFF 重算参考）。
    """
    code, output = _run(
        "adsorption",
        "--slab",
        str(ADS / "al111_slab"),
        "--total",
        str(ADS / "al111_o_fcc"),
        "-r",
        f"O2={ADS / 'o2_gas'}",
        "--json",
    )
    assert code == 2, output
    payload = _payload(output)
    assert any("EDIFF" in item for item in payload["refusals"])
    # 数值照样算出来（拒绝≠没算出），只是不许当结论
    assert payload["points"][0]["energy"] == pytest.approx(-4.3305, abs=1e-3)


def test_adsorption_values_when_settings_match(tmp_path) -> None:
    """把两个参考的 INCAR 改成同一 EDIFF 后：fcc 位的 O₂ 参考 −4.331 eV、原子 O 参考 −7.699 eV。"""
    slab = _copy(ADS / "al111_slab", tmp_path / "slab")
    total = _copy(ADS / "al111_o_fcc", tmp_path / "total")
    o2 = _copy(ADS / "o2_gas", tmp_path / "o2")
    atom = _copy(ADS / "o_atom", tmp_path / "atom")
    for directory in (o2, atom):
        text = (directory / "INCAR").read_text(encoding="utf-8")
        (directory / "INCAR").write_text(
            text.replace("EDIFF = 1.0E-6", "EDIFF = 1.0E-5"), encoding="utf-8"
        )
    code, output = _run(
        "adsorption",
        "--slab",
        str(slab),
        "--total",
        str(total),
        "-r",
        f"O2={o2}",
        "-r",
        f"O={atom}",
        "--json",
    )
    assert code == 0, output
    payload = _payload(output)
    points = {point["reference"]["label"]: point for point in payload["points"]}
    assert points["O2"]["energy"] == pytest.approx(-4.3305, abs=2e-3)
    assert points["O"]["energy"] == pytest.approx(-7.6992, abs=2e-3)
    # 结合能不依赖参考态：两个点必须相同
    assert points["O2"]["binding_energy"] == pytest.approx(points["O"]["binding_energy"])
    assert points["O2"]["binding_energy"] == pytest.approx(-9.2458, abs=2e-3)
    # O₂ 的 GGA 结合能诊断（多原子参考 − 原子参考）
    assert any("每原子能量差" in item for item in payload["notes"])


def test_adsorption_refuses_non_converged_relaxation(tmp_path) -> None:
    total = _copy(ADS / "al111_o_fcc", tmp_path / "total")
    text = (total / "OUTCAR").read_text(encoding="utf-8")
    (total / "OUTCAR").write_text(
        text.replace("reached required accuracy - stopping structural energy minimisation", ""),
        encoding="utf-8",
    )
    code, output = _run(
        "adsorption",
        "--slab",
        str(ADS / "al111_slab"),
        "--total",
        str(total),
        "-r",
        f"O2={ADS / 'o2_gas'}",
        "--json",
    )
    assert code == 2
    assert any("reached required accuracy" in item for item in _payload(output)["refusals"])


def test_adsorption_refuses_unfinished_outcar(tmp_path) -> None:
    total = _copy(ADS / "al111_o_fcc", tmp_path / "total")
    text = (total / "OUTCAR").read_text(encoding="utf-8")
    (total / "OUTCAR").write_text(
        text.replace("General timing and accounting", "KILLED"), encoding="utf-8"
    )
    code, output = _run(
        "adsorption",
        "--slab",
        str(ADS / "al111_slab"),
        "--total",
        str(total),
        "-r",
        f"O2={ADS / 'o2_gas'}",
        "--json",
    )
    assert code != 0
    assert "正常收尾" in output


def test_adsorption_refuses_reference_with_wrong_composition(tmp_path) -> None:
    """参考态配不上吸附质（这里用只有一个 Al 的板层当参考）必须拒绝，不能算出个负数。"""
    reference = tmp_path / "bad_reference"
    reference.mkdir()
    source = ADS / "o2_gas"
    for name in ("INCAR", "KPOINTS", "OUTCAR"):
        shutil.copy2(source / name, reference / name)
    (reference / "POSCAR").write_text(
        "Al\n1.0\n5 0 0\n0 5 0\n0 0 5\nAl\n1\nDirect\n0 0 0\n", encoding="utf-8"
    )
    code, output = _run(
        "adsorption",
        "--slab",
        str(ADS / "al111_slab"),
        "--total",
        str(ADS / "al111_o_fcc"),
        "-r",
        f"Al={reference}",
        "--json",
    )
    assert code == 2
    assert any("元素" in item or "比例" in item for item in _payload(output)["refusals"])


def test_adsorption_refuses_when_incar_is_missing(tmp_path) -> None:
    """三个目录缺 INCAR ⇒ 没法核对 ENCUT/EDIFF/IVDW，"缺证据就不判定"。

    这条是被实测抓出来的：拉回作业时只拉了 OUTCAR/CONTCAR，结果 EDIFF 一致性门限
    **静默通过**（两边都没有标签 ⇒ distinct 为空）。缺证据必须变成拒绝，不能默认一致。
    """
    total = _copy(ADS / "al111_o_fcc", tmp_path / "total")
    (total / "INCAR").unlink()
    code, output = _run(
        "adsorption",
        "--slab",
        str(ADS / "al111_slab"),
        "--total",
        str(total),
        "-r",
        f"O2={ADS / 'o2_gas'}",
        "--json",
    )
    assert code == 2, output
    assert any("没有 INCAR" in item for item in _payload(output)["refusals"])


def test_adsorption_requires_a_reference() -> None:
    code, output = _run(
        "adsorption", "--slab", str(ADS / "al111_slab"), "--total", str(ADS / "al111_o_fcc")
    )
    assert code != 0
    assert "参考" in output


# --------------------------------------------------------------------------- 位点标签


def test_hollow_site_labels_follow_the_stacking_definition() -> None:
    """fcc hollow 的正下方是**第 3 层**、hcp 的是**第 2 层**（ASE 的 'fcc'/'hcp' 同此定义）。

    这个约定写错过一次：第一版按"第 2 层 = fcc"建模型，于是两个位点的标签整体对调，
    连"fcc 比 hcp 低 0.39 eV"这个与文献一致的结论都会讲反。样本人为钉住它。
    """
    import numpy as np
    from ase.io import read

    def layer_below(path: Path) -> float:
        atoms = read(str(path))
        oxygen = next(atom for atom in atoms if atom.symbol == "O")
        top = max(atom.position[2] for atom in atoms if atom.symbol == "Al")
        point = oxygen.position.copy()
        point[2] = top + 1.8
        cell = np.array(atoms.cell)
        inverse = np.linalg.inv(cell)
        depths = []
        for atom in atoms:
            if atom.symbol != "Al" or atom.position[2] >= top - 1e-6:
                continue
            fractional = (atom.position - point) @ inverse
            fractional[2] = 0.0
            if np.linalg.norm(fractional @ cell) < 0.05:
                depths.append(float(atom.position[2] - top))
        assert depths, f"{path}：正下方没有 Al，这不是空心位"
        return min(depths)

    fcc = layer_below(ADS / "al111_o_fcc" / "POSCAR")
    hcp = layer_below(ADS / "al111_o_hcp" / "POSCAR")
    assert fcc < -3.5, f"fcc hollow 的正下方应在第 3 层（≈ -4.7 Å），实测 {fcc:.2f}"
    assert -3.5 < hcp < -1.5, f"hcp hollow 的正下方应在第 2 层（≈ -2.5 Å），实测 {hcp:.2f}"


# --------------------------------------------------------------------------- NEB 分析


def test_neb_analysis_needs_endpoint_energies() -> None:
    """原生 NEB 不算端点（00/03 没有 OUTCAR）⇒ 不给 --initial/--final 就必须拒绝。"""
    code, output = _run("neb", f"dir:{NEB}", "--json")
    assert code == 2, output
    payload = _payload(output)
    assert any("--initial" in item for item in payload["refusals"])


def test_neb_analysis_with_endpoints_reports_barrier_and_forces(tmp_path) -> None:
    """端点能量来自"弛豫作业"：值不物理（夹具是 H₂ 探针），但接线与判据是真的。

    镜像能量 −6.6808 / −6.6069，端点给 −6.75 / −6.80 ⇒ 鞍点在镜像 2：
    E_a = 0.1431 eV、ΔE = −0.05 eV；力 1.92 eV/Å 远超门限 ⇒ 必须拒绝。
    """
    initial = _endpoint(tmp_path / "initial", -6.75)
    final = _endpoint(tmp_path / "final", -6.80)
    code, output = _run(
        "neb",
        f"dir:{NEB}",
        "--initial",
        str(initial),
        "--final",
        str(final),
        "--json",
    )
    assert code == 2, output
    payload = _payload(output)
    path = payload["paths"]["2"]
    assert path["barrier"] == pytest.approx(0.1431, abs=2e-3)
    assert path["reaction_energy"] == pytest.approx(-0.05, abs=1e-6)
    assert path["converged"] is False
    force = max(image["max_force"] for image in path["images"] if image["max_force"] is not None)
    assert force > 1.0
    assert any("超过门限" in item for item in payload["refusals"])


def test_neb_analysis_refuses_saddle_at_endpoint(tmp_path) -> None:
    """末态比中间镜像都高 ⇒ 端点没弛豫到极小，"活化能"是假的。"""
    initial = _endpoint(tmp_path / "initial", -6.75)
    final = _endpoint(tmp_path / "final", -6.50)
    code, output = _run(
        "neb", f"dir:{NEB}", "--initial", str(initial), "--final", str(final), "--json"
    )
    assert code == 2
    payload = _payload(output)
    assert any("端点上" in item for item in payload["refusals"])
    assert payload["paths"]["2"]["barrier"] == pytest.approx(0.25, abs=1e-6)


def _endpoint(directory: Path, energy: float) -> Path:
    """造一个"端点的弛豫作业"目录：只要 OUTCAR（带收尾块与能量）+ POSCAR。"""
    directory.mkdir(parents=True)
    (directory / "OUTCAR").write_text(
        "\n".join(
            [
                " vasp.6.5.0 16Dec24 (build Dec 11 2025 13:43:48) complex",
                f"  free  energy   TOTEN  =       {energy:.8f} eV",
                " reached required accuracy - stopping structural energy minimisation",
                " General timing and accounting informations for this job:",
                "",
            ]
        ),
        encoding="utf-8",
    )
    shutil.copy2(NEB / "00" / "POSCAR", directory / "POSCAR")
    return directory


def test_neb_write_creates_directories_and_reports_idpp(tmp_path) -> None:
    out = tmp_path / "neb"
    code, output = _run(
        "neb",
        "--from",
        str(ADS / "al111_o_hcp"),
        "--to",
        str(ADS / "al111_o_fcc"),
        "--images",
        "2",
        "--write",
        str(out),
        "--json",
    )
    assert code == 0, output
    payload = _payload(output)
    assert payload["method"] == "idpp"
    assert payload["images"] == 2
    for index in range(4):
        assert (out / f"{index:02d}" / "POSCAR").is_file()
    incar = (out / "INCAR").read_text(encoding="utf-8")
    assert " IMAGES = 2" in incar
    assert " SPRING = -5" in incar
    assert "IBRION = 3" in incar
    # 最近原子间距必须 > 1 Å（否则第一步就吃到发散力）
    assert min(payload["min_pair_distance_angstrom"]) > 1.0


def test_neb_write_linear_reports_shorter_contact(tmp_path) -> None:
    """linear 与 idpp 的对照：这里的反应只是 O 平移，两者几乎相同（记录成事实）。"""
    out = tmp_path / "neb_linear"
    code, output = _run(
        "neb",
        "--from",
        str(ADS / "al111_o_hcp"),
        "--to",
        str(ADS / "al111_o_fcc"),
        "--images",
        "1",
        "--method",
        "linear",
        "--write",
        str(out),
        "--json",
    )
    assert code == 0, output
    payload = _payload(output)
    assert payload["min_pair_distance_angstrom"] == payload["linear_min_pair_distance_angstrom"]


def test_neb_write_rejects_unknown_method(tmp_path) -> None:
    code, output = _run(
        "neb",
        "--from",
        str(ADS / "al111_o_hcp"),
        "--to",
        str(ADS / "al111_o_fcc"),
        "--images",
        "2",
        "--write",
        str(tmp_path / "x"),
        "--method",
        "magic",
    )
    assert code != 0
    assert "method" in output.lower() or "idpp" in output


def test_neb_write_requires_images(tmp_path) -> None:
    code, output = _run(
        "neb",
        "--from",
        str(ADS / "al111_o_hcp"),
        "--to",
        str(ADS / "al111_o_fcc"),
        "--write",
        str(tmp_path / "x"),
    )
    assert code != 0
    assert "--images" in output
