"""P3-02 出图：形成能凸包图与缺陷跃迁能级图的"文件真的生成"回归。

图片内容与像素不做断言（字体、抗锯齿、matplotlib 版本都会让它随环境漂移）；
这里只钉住三件事：返回值是 ``Path``、文件落在调用方给的目录里、PNG 非空且
能被 PIL 打开。图里的物理口径由 ``analysis/stability.py`` 的单元测试负责，
出图层只负责"能画出来且不崩"。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from assayer.analysis.plots import plot_defect_transition_levels, plot_formation_hull
from assayer.analysis.stability import (
    DefectFormationEnergyResult,
    HullEntry,
    TransitionLevel,
    defect_formation_energy,
)

# ---------------------------------------------------------------------------
# 二元形成能凸包
# ---------------------------------------------------------------------------


def _binary_entries() -> list[HullEntry]:
    """Al–Ni 的最小二元数据：两个元素基态 + 一个稳定化合物 + 一个亚稳化合物。

    成分里 Ni 是排序后的第二种元素，所以横轴是 Ni 分数：Al=0、Ni=1、
    NiAl=0.5、Ni3Al=0.75。亚稳相 Ni3Al 高于凸包 0.075 eV/atom（NiAl→Ni 的
    连线在 x=0.75 处是 −0.25）——这个数与 pymatgen 的口径一致。
    """
    return [
        HullEntry(
            label="Al",
            composition={"Al": 1.0},
            energy_per_atom_ev=-3.75,
            formation_energy_per_atom_ev=0.0,
            energy_above_hull_ev_per_atom=0.0,
            is_stable=True,
        ),
        HullEntry(
            label="Ni",
            composition={"Ni": 1.0},
            energy_per_atom_ev=-5.5,
            formation_energy_per_atom_ev=0.0,
            energy_above_hull_ev_per_atom=0.0,
            is_stable=True,
        ),
        HullEntry(
            label="NiAl",
            composition={"Ni": 1.0, "Al": 1.0},
            energy_per_atom_ev=-5.125,
            formation_energy_per_atom_ev=-0.5,
            energy_above_hull_ev_per_atom=0.0,
            is_stable=True,
        ),
        HullEntry(
            label="Ni3Al",
            composition={"Ni": 3.0, "Al": 1.0},
            energy_per_atom_ev=-5.2375,
            formation_energy_per_atom_ev=-0.175,
            energy_above_hull_ev_per_atom=0.075,
            is_stable=False,
            decomposition={"Ni": 0.25, "NiAl": 0.75},
        ),
    ]


def _assert_png(path: Path, directory: Path) -> None:
    assert isinstance(path, Path)
    assert path.parent == directory
    assert path.is_file()
    payload = path.read_bytes()
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(payload) > 5_000
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.size[0] > 0 and image.size[1] > 0


def test_plot_formation_hull_writes_nonempty_png(tmp_path):
    target = plot_formation_hull(_binary_entries(), "Ni3Al", tmp_path / "hull.png")
    _assert_png(target, tmp_path)


def test_formation_hull_notes_entries_without_formation_energy(tmp_path):
    entries = [
        *_binary_entries(),
        HullEntry(
            label="NiAl2（未收敛）",
            composition={"Ni": 1.0, "Al": 2.0},
            energy_per_atom_ev=-4.2,
        ),
    ]
    target = plot_formation_hull(entries, None, tmp_path / "hull_missing.png")
    _assert_png(target, tmp_path)


def _ternary_entries() -> list[HullEntry]:
    """Ni–Al–Ti 的最小三元数据：三个端元 + 两个稳定化合物 + 一个亚稳相。"""
    return [
        HullEntry(
            label="Al",
            composition={"Al": 1.0},
            energy_per_atom_ev=-3.75,
            formation_energy_per_atom_ev=0.0,
            energy_above_hull_ev_per_atom=0.0,
            is_stable=True,
        ),
        HullEntry(
            label="Ni",
            composition={"Ni": 1.0},
            energy_per_atom_ev=-5.5,
            formation_energy_per_atom_ev=0.0,
            energy_above_hull_ev_per_atom=0.0,
            is_stable=True,
        ),
        HullEntry(
            label="Ti",
            composition={"Ti": 1.0},
            energy_per_atom_ev=-7.9,
            formation_energy_per_atom_ev=0.0,
            energy_above_hull_ev_per_atom=0.0,
            is_stable=True,
        ),
        HullEntry(
            label="NiAl",
            composition={"Ni": 1.0, "Al": 1.0},
            energy_per_atom_ev=-5.125,
            formation_energy_per_atom_ev=-0.5,
            energy_above_hull_ev_per_atom=0.0,
            is_stable=True,
        ),
        HullEntry(
            label="TiAl",
            composition={"Ti": 1.0, "Al": 1.0},
            energy_per_atom_ev=-6.2,
            formation_energy_per_atom_ev=-0.375,
            energy_above_hull_ev_per_atom=0.0,
            is_stable=True,
        ),
        HullEntry(
            label="NiTi2（亚稳）",
            composition={"Ni": 1.0, "Ti": 2.0},
            energy_per_atom_ev=-6.3,
            formation_energy_per_atom_ev=-0.1,
            energy_above_hull_ev_per_atom=0.2,
            is_stable=False,
            decomposition={"Ti": 0.5, "NiTi": 0.5},
        ),
    ]


def test_plot_ternary_hull_writes_nonempty_png(tmp_path):
    target = plot_formation_hull(_ternary_entries(), "NiAl", tmp_path / "ternary.png")
    _assert_png(target, tmp_path)


def test_ternary_hull_notes_entries_without_formation_energy(tmp_path):
    entries = [
        *_ternary_entries(),
        HullEntry(
            label="Ni2AlTi（未收敛）",
            composition={"Ni": 2.0, "Al": 1.0, "Ti": 1.0},
            energy_per_atom_ev=-6.0,
        ),
    ]
    target = plot_formation_hull(entries, None, tmp_path / "ternary_missing.png")
    _assert_png(target, tmp_path)


def test_formation_hull_rejects_quaternary_system(tmp_path):
    """三元有三角投影；四元在二维图上真的没有可画的成分截面。"""
    entries = [
        HullEntry(
            label=element,
            composition={element: 1.0},
            energy_per_atom_ev=0.0,
            formation_energy_per_atom_ev=0.0,
            energy_above_hull_ev_per_atom=0.0,
            is_stable=True,
        )
        for element in ("Al", "Ni", "Ti", "O")
    ]
    output = tmp_path / "quaternary.png"
    with pytest.raises(ValueError, match="只支持二元/三元体系"):
        plot_formation_hull(entries, None, output)
    assert not output.exists()


# ---------------------------------------------------------------------------
# 缺陷跃迁能级
# ---------------------------------------------------------------------------


def _defects() -> list[DefectFormationEnergyResult]:
    """Al 空位的中性态与 +1 态（经 ``defect_formation_energy`` 构造，字段必然合法）。

    bulk Al4Ni4、缺陷 Al3Ni4 ⇒ Δn(Al) = −1、ΣΔn·μ = −2 eV。取
    ``E_def − E_bulk = 0`` 时中性缺陷 E_f(0) = 2.0；+1 态再低 1 eV，加上
    ΔV = 0.5 eV 的势能对齐项，得到 base = 1.5 eV（正是测试要的两个锚点）。
    """
    common = {
        "bulk_energy_ev": 60.0,
        "bulk_composition": {"Al": 4.0, "Ni": 4.0},
        "defect_composition": {"Al": 3.0, "Ni": 4.0},
        "mu": {"Al": 2.0, "Ni": 3.0},
        "potential_alignment_ev": 0.5,
    }
    neutral = defect_formation_energy(defect_energy_ev=60.0, charge=0, label="V_Al^0", **common)
    charged = defect_formation_energy(defect_energy_ev=59.0, charge=1, label="V_Al^+", **common)
    return [neutral, charged]


def test_defect_energy_anchors_are_as_designed():
    """先钉住出图依赖的两个截距，避免测试数据本身漂移。"""
    neutral, charged = _defects()
    assert neutral.base_formation_energy_ev == pytest.approx(2.0)
    assert charged.base_formation_energy_ev == pytest.approx(1.5)
    assert charged.formation_energy_at(0.5) == pytest.approx(2.0)


def test_plot_defect_transition_levels_writes_nonempty_png(tmp_path):
    levels = [TransitionLevel(charges=(0, 1), energy_ev=0.5, in_gap=True)]
    target = plot_defect_transition_levels(
        _defects(),
        levels,
        tmp_path / "levels.png",
        band_gap_ev=1.1,
    )
    _assert_png(target, tmp_path)


def test_defect_plot_handles_levels_outside_gap(tmp_path):
    levels = [
        TransitionLevel(charges=(0, 1), energy_ev=0.5, in_gap=True),
        TransitionLevel(charges=(0, 1), energy_ev=1.4, in_gap=False),
    ]
    target = plot_defect_transition_levels(
        _defects(),
        levels,
        tmp_path / "levels_outside.png",
        band_gap_ev=1.1,
        e_fermi_max_ev=1.6,
    )
    _assert_png(target, tmp_path)


def test_defect_plot_requires_fermi_range(tmp_path):
    output = tmp_path / "no_range.png"
    with pytest.raises(ValueError, match="横轴范围"):
        plot_defect_transition_levels(_defects(), [], output)
    assert not output.exists()


def test_defect_plot_rejects_empty_defects(tmp_path):
    with pytest.raises(ValueError, match="没有缺陷结果可画"):
        plot_defect_transition_levels([], [], tmp_path / "empty.png", band_gap_ev=1.1)
