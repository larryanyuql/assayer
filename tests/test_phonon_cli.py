"""给 `assayer phonon` 写回归测试（P3-04）。

测试用**合成数据集**（1 维弹簧链的解析力常数），不碰集群：
把"构型 → 力常数（含对称性展开/ASR）→ 动力学矩阵 → 色散/DOS/热学 → 退出码"
这条链钉死。真实数值的验收（Si 64 原子、Cv/S 对实验）在内部验收记录里，
不在单元测试里。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from rich.console import Console

from assayer.cli.commands.phonon import EXIT_UNSTABLE, run_phonon
from assayer.cli.context import build_context
from assayer.cli.spec import SpecError

SPRING = 1.0
N_ATOMS = 4


def chain_hessian() -> np.ndarray:
    """4 原子一维弹簧链（a = 1 Å），力常数 F = −H·d 的 H。"""
    hessian = np.zeros((3 * N_ATOMS, 3 * N_ATOMS))
    for atom in range(N_ATOMS):
        left = (atom - 1) % N_ATOMS
        right = (atom + 1) % N_ATOMS
        hessian[3 * atom, 3 * atom] = 2.0 * SPRING
        hessian[3 * atom, 3 * left] -= SPRING
        hessian[3 * atom, 3 * right] -= SPRING
    return hessian


def poscar_text(positions: np.ndarray, lattice: np.ndarray | None = None) -> str:
    """写一份只含笛卡尔坐标的 POSCAR（1 维链：4 Å × 1 Å × 1 Å 的盒子）。"""
    lattice = (
        np.array([[4.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        if lattice is None
        else lattice
    )
    lines = ["chain", "1.0"]
    lines += ["  " + "  ".join(f"{value:.10f}" for value in row) for row in lattice]
    lines += ["H", str(len(positions)), "Cartesian"]
    lines += ["  " + "  ".join(f"{value:.10f}" for value in row) for row in positions]
    return "\n".join(lines) + "\n"


def outcar_block(positions: np.ndarray, forces: np.ndarray) -> str:
    """一段 POSITION / TOTAL-FORCE 块（与真实 OUTCAR 同排版）。"""
    lines = [
        " POSITION                                       TOTAL-FORCE (eV/Angst)",
        " " + "-" * 83,
    ]
    for position, force in zip(positions, forces, strict=True):
        lines.append(
            "  ".join(f"{value:12.6f}" for value in position)
            + "   "
            + "  ".join(f"{value:12.6f}" for value in force)
        )
    lines.append(" " + "-" * 83)
    lines.append("    total drift:                                0.000000    0.000000    0.000000")
    return "\n".join(lines) + "\n"


@pytest.fixture()
def context(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    return build_context(project_dir=project, home=home)


def build_dataset(
    root: Path, *, hessian: np.ndarray, directions: int = 3, unwrapped: bool = True
) -> Path:
    """写一个完整数据集：参考构型 + 每个原子每个方向（±δ）的位移构型。"""
    root.mkdir(parents=True, exist_ok=True)
    positions = np.zeros((N_ATOMS, 3))
    positions[:, 0] = np.arange(N_ATOMS, dtype=float)
    (root / "POSCAR").write_text(poscar_text(positions), encoding="utf-8")

    reference_dir = root / "disp_000"
    reference_dir.mkdir()
    (reference_dir / "OUTCAR").write_text(
        outcar_block(positions, np.zeros_like(positions)), encoding="utf-8"
    )

    index = 1
    delta = 0.015
    for atom in range(N_ATOMS):
        for axis in range(directions):
            for sign in (1.0, -1.0):
                vector = np.zeros(3 * N_ATOMS)
                vector[3 * atom + axis] = sign * delta
                forces = (-hessian @ vector).reshape(N_ATOMS, 3)
                moved = positions + vector.reshape(N_ATOMS, 3)
                if not unwrapped:
                    # 模拟 POSCAR 把坐标绕回 [0,1)：−0.015 Å 会变成 3.985 Å
                    moved = moved % np.array([4.0, 1.0, 1.0])
                directory = root / f"disp_{index:03d}"
                directory.mkdir()
                (directory / "OUTCAR").write_text(outcar_block(moved, forces), encoding="utf-8")
                index += 1
    return root


def _run(context, spec: str, **kwargs) -> int:
    return run_phonon(context, console=Console(record=True, width=140), spec=spec, **kwargs)


def test_complete_dataset_returns_stable(context, tmp_path, capsys):
    """完整位移集 → 力常数满秩、无虚频、退出码 0，JSON 字段齐全。"""
    root = build_dataset(tmp_path / "ds", hessian=chain_hessian())
    out = tmp_path / "result.json"
    code = _run(context, f"dataset:{root}", mesh=4, out=str(out))

    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == "assayer.phonon/1"
    assert payload["force_constants"]["complete"] is True
    assert payload["force_constants"]["rank"] == 3 * N_ATOMS
    assert payload["stability"]["stable"] is True
    assert payload["input"]["n_atoms_supercell"] == N_ATOMS
    assert payload["input"]["n_atoms_primitive"] == 1
    assert payload["thermal"]["points"]
    assert payload["dispersion"]["frequencies_thz"]
    printed = capsys.readouterr().out
    assert "声子稳定" not in printed  # 结果在 JSON 里，人看的是表格
    assert "高对称点频率" in printed


def test_reference_forces_are_subtracted(context, tmp_path):
    """参考构型带残余力时，必须减掉它（否则 H 整体偏移、频率失真）。"""
    root = build_dataset(tmp_path / "ds", hessian=chain_hessian())
    reference = root / "disp_000" / "OUTCAR"
    text = reference.read_text(encoding="utf-8")
    # 给参考构型加一个 0.01 eV/Å 的残余力：不改位移、只改力
    shifted = text.replace(
        "    0.000000      0.000000      0.000000",
        "    0.010000      0.000000      0.000000",
    )
    reference.write_text(shifted, encoding="utf-8")
    out = tmp_path / "result.json"
    code = _run(context, f"dataset:{root}", mesh=3, out=str(out))
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0
    assert payload["input"]["reference_force_max_ev_per_a"] == pytest.approx(0.01)


def test_wrapped_coordinates_do_not_inflate_displacement(context, tmp_path):
    """坐标绕回 [0,1) 时位移要按最近像取（−0.015 Å 不是 3.985 Å）。"""
    root = build_dataset(tmp_path / "ds", hessian=chain_hessian(), unwrapped=False)
    out = tmp_path / "result.json"
    code = _run(context, f"dataset:{root}", mesh=3, out=str(out))
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0
    assert payload["input"]["max_displacement_a"] == pytest.approx(0.015, abs=1e-6)
    assert payload["force_constants"]["complete"] is True


def test_unstable_hessian_returns_three(context, tmp_path):
    """把 H 取负（虚频）→ 退出码 3，这是结论不是错误。"""
    root = build_dataset(tmp_path / "ds", hessian=-chain_hessian())
    code = _run(context, f"dataset:{root}", mesh=3)
    assert code == EXIT_UNSTABLE == 3


def test_rank_deficient_displacements_are_refused(context, tmp_path, capsys):
    """只位移 x 方向的一维链：横向力常数没有信息 → 拒绝判定（退出码 2）。"""
    root = build_dataset(tmp_path / "ds", hessian=chain_hessian(), directions=1)
    code = _run(context, f"dataset:{root}", mesh=3)
    assert code == 2
    printed = capsys.readouterr().out
    assert "秩" in printed


def test_dataset_without_poscar_is_rejected(context, tmp_path):
    root = build_dataset(tmp_path / "ds", hessian=chain_hessian())
    (root / "POSCAR").unlink()
    with pytest.raises(SpecError, match="POSCAR"):
        _run(context, f"dataset:{root}", mesh=3)


def test_missing_directory_is_a_spec_error(context, tmp_path):
    with pytest.raises(SpecError, match="不存在"):
        _run(context, f"dataset:{tmp_path / 'nope'}", mesh=3)


def test_setup_writes_dataset_skeleton(tmp_path):
    """phonon-setup：按对称性约化写出 POSCAR 骨架与 phonon.json，且用 LF 换行。"""
    import json

    from assayer.cli.commands.phonon import run_phonon_setup

    structure = tmp_path / "POSCAR"
    structure.write_text(
        "Si\n1.0\n 0.0 2.715 2.715\n 2.715 0.0 2.715\n 2.715 2.715 0.0\n"
        "Si\n2\nDirect\n 0.0 0.0 0.0\n 0.25 0.25 0.25\n",
        encoding="utf-8",
    )
    out = tmp_path / "dataset"
    code = run_phonon_setup(
        console=Console(record=True, width=140),
        structure_path=str(structure),
        out=str(out),
        supercell=(2, 2, 2),
        delta=0.015,
    )
    assert code == 0
    manifest = json.loads((out / "phonon.json").read_text(encoding="utf-8"))
    assert manifest["n_atoms_supercell"] == 16
    assert manifest["n_displacements"] == 1, "金刚石结构只有一个不等价位移"
    assert len(manifest["cases"]) == 3, "参考 + 正负各一次"
    assert (out / "disp_000" / "POSCAR").is_file()
    assert (out / "disp_002" / "POSCAR").is_file()
    assert b"\r\n" not in (out / "POSCAR").read_bytes()
