"""P3-11：**真实算例的关键值**回归（不是"解析器能读"，是"数值对得上"）。

这些断言用入库的真实集群产物（`tests/fixtures/`）重算 P3 各任务记录里的关键值，
容差写在断言里。它们是覆盖度矩阵（`coverage.yaml`）里 `key_values` 的"能落地的
那一部分"：矩阵里其余类型的关键值由各自的真实样本用例断言（能带/DOS/光学/弹性/
声子/磁性/输运/催化/表面），这里只补两块原本没有真实数值回归的：

* **稳定性**：NiAl 的形成能（三个真实 OUTCAR 切片相减，见
  `tests/fixtures/stability/formation_NiAl/README.md`）；
* **vdW**：石墨 AB 与石墨烯/h-BN 双层的层间距（真实结构文件，几何口径）。

改解析器/分析函数时这些数会跟着变——那正是我们要的报警方式；如果是**有意的**
口径变化，同时改断言与 `coverage.yaml` 的 key_values，别只改一个。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pymatgen.core import Structure

from assayer.analysis.stability import formation_energy
from assayer.analysis.vdw import layered_stack
from assayer.engines.vasp.parser import parse_outcar

FIXTURES = Path(__file__).parent / "fixtures"
STABILITY = FIXTURES / "stability" / "formation_NiAl"


def _real_energy(name: str) -> float:
    """从真实 OUTCAR 切片里取终态能量，并核对它确实是"算完的静态步"。"""
    facts = parse_outcar((STABILITY / f"{name}.OUTCAR").read_text(encoding="utf-8"))
    assert facts["failure_markers"] == []
    assert facts["nsw"] == 0, "静态步的判据是 NSW=0 + 电子步收敛"
    assert facts["edi_f_reached"] is True
    energy = facts["energy_ev"]
    assert energy is not None
    return float(energy)


def test_formation_energy_from_real_cluster_outcar_slices():
    energies = {name: _real_energy(name) for name in ("NiAl", "Ni", "Al")}
    assert energies["NiAl"] == pytest.approx(-10.55098913, abs=1e-8)
    assert energies["Ni"] == pytest.approx(-5.49116484, abs=1e-8)
    assert energies["Al"] == pytest.approx(-3.74636854, abs=1e-8)

    result = formation_energy(
        energy_ev=energies["NiAl"],
        composition={"Ni": 1, "Al": 1},
        references={"Ni": energies["Ni"], "Al": energies["Al"]},
        label="NiAl",
    )
    assert result.formation_energy_ev == pytest.approx(-1.31345575, abs=1e-8)
    assert result.formation_energy_per_atom_ev == pytest.approx(-0.656727875, abs=1e-9)
    assert result.stable_vs_elements is True


def _stack(path: Path):
    structure = Structure.from_file(str(path))
    return layered_stack(
        structure.lattice.matrix,
        structure.frac_coords,
        [str(species) for species in structure.species],
    )


def test_graphite_ab_spacing_is_the_experimental_value():
    """石墨 AB：c=6.708 Å ⇒ 层心距 3.354 Å（真实结构，几何口径）。"""
    stack = _stack(FIXTURES / "structures" / "graphite_AB.POSCAR")
    assert stack.n_layers == 2
    assert stack.mean_spacing_ang == pytest.approx(3.354, abs=1e-6)
    # 单原子层：层心距与"最近原子平面间隙"必须相等（两者不等就说明分层错了）
    for spacing in stack.spacings:
        assert spacing.center_distance_ang == pytest.approx(spacing.gap_ang, abs=1e-6)


def test_graphene_on_hbn_bilayer_spacing_round_trips():
    """异质结拼接器生成的 20 Å 真空双层：层间距 = 请求的 3.35 Å。"""
    stack = _stack(FIXTURES / "structures" / "grhbn_bilayer.POSCAR")
    assert stack.n_layers == 2
    assert stack.mean_spacing_ang == pytest.approx(3.35, abs=1e-6)
    assert stack.notes == () or all("真空" in note for note in stack.notes)
