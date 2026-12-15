"""P3-01：能带/DOS/PDOS 的解析、带隙判定与出图回归。

覆盖四层，每层都有"看起来对但其实错"的反例：

* ``engines/vasp/eigenval.py``：真实 VASP EIGENVAL（Ga35B1 的等权 k 网格样本）的格式
  回归——来自 pymatgen 的 VASP 测试样本库，参考值与 pymatgen 的独立实现一致；
* ``analysis/band.py``：直接/间接/金属三种判定，用**手工可算**的小能带做断言；
* ``engines/vasp/doscar.py``：LORBIT=11 的 9 列投影、"投影之和 = 总 DOS"恒等式、
  ISPIN=2 的 5 列总 DOS / 18 列投影；未知列数必须**拒绝解析**而不是硬猜轨道；
* ``analysis/plots.py`` 与 ``cli/commands/plot.py``：无显示环境出 PNG，CLI 走真实
  运行目录（临时 SQLite 运行记录 + 拉回的产物）。
"""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from assayer.analysis.band import analyze_band_structure
from assayer.analysis.dos import dos_at_energy, gap_from_dos, summarize_dos
from assayer.analysis.plots import plot_band_structure, plot_dos
from assayer.engines.vasp.doscar import (
    DoscarFormatError,
    parse_doscar,
    parse_doscar_file,
    species_from_poscar,
)
from assayer.engines.vasp.eigenval import (
    EigenvalFormatError,
    parse_efermi_from_outcar,
    parse_eigenval,
    parse_eigenval_file,
    path_distances,
    read_text_auto,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
EIGENVAL_REAL = FIXTURES / "eigenval" / "EIGENVAL.Ga35B1_kmesh.gz"
EIGENVAL_SI = FIXTURES / "eigenval" / "EIGENVAL.Si2_band_line_mode.gz"
EIGENVAL_FE = FIXTURES / "eigenval" / "EIGENVAL.Fe1_band_ispin2_real.gz"
KPOINTS_SI_LINE = FIXTURES / "eigenval" / "KPOINTS.Si2_band_line_mode"
DOSCAR_NONSPIN = FIXTURES / "doscar" / "DOSCAR.Si2_lorbit11"
DOSCAR_SPIN = FIXTURES / "doscar" / "DOSCAR.Si2_ispin2_lorbit11"
DOSCAR_REAL = FIXTURES / "doscar" / "DOSCAR.Si2_lorbit11_real.gz"
DOSCAR_FE = FIXTURES / "doscar" / "DOSCAR.Fe1_lorbit11_ispin2_real.gz"
POSCAR_SI2 = FIXTURES / "structures" / "Si2.POSCAR"

#: 真实样本的系统名与规模（见 fixtures/eigenval/README.md）
REAL_NKPTS = 315
REAL_NBANDS = 12
REAL_NELECT = 16
#: pymatgen ``Eigenval.eigenvalue_band_properties`` 在同一文件上的独立结果
REAL_GAP_EV = 6.415331
REAL_VBM_EV = 1.143414
REAL_CBM_EV = 7.558745

#: 2026-11-22 在 test-host 上用 ``band_structure`` 配方真实跑出的 Si（PBE）结果：
#: 814 个 k 点（11 段 × 74 点）、12 条带、E_F = 5.8586 eV。
SI_NKPTS = 814
SI_NBANDS = 12
SI_NELECT = 8
SI_GAP_EV = 0.610726
SI_VBM_EV = 5.613535
SI_CBM_EV = 6.224261
SI_DIRECT_GAP_EV = 2.55728

#: 2026-11-22 用 ``band_structure`` 配方真跑的 bcc Fe（ISPIN=2，VASP 6.5.0/PBE）：
#: 917 个 k 点（SC 路径）、12 条带、NELECT=8。参考值来自 VASP 自己的占据数。
FE_NKPTS = 917
FE_NBANDS = 12
FE_NELECT = 8
#: Σ occ↑ = 5.1619、Σ occ↓ = 2.8381 ⇒ 总能电子数 8.0000、磁矩 2.3238 μB
#: （PBE bcc Fe 的文献值 2.2–2.3 μB/原子，说明五列占据数是按列读对的）
FE_MOMENT_MU_B = 2.3238
#: Γ 点第 2 条带的交换劈裂（E↑=3.451232、E↓=5.482001）
FE_UP_BAND2_EV = 3.451232
FE_DOWN_BAND2_EV = 5.482001


def make_eigenval(
    kpoints: list[list[float]],
    energies: list[list[float]],
    occupancies: list[list[float]],
    *,
    n_electrons: int,
    energies_down: list[list[float]] | None = None,
    occupancies_down: list[list[float]] | None = None,
) -> str:
    """按 VASP EIGENVAL 的固定格式拼一份最小文本（用于可手算的判定用例）。

    给 ``energies_down``/``occupancies_down`` 时写成 **ISPIN=2 的真实列序**
    ``序号 E↑ E↓ 占据↑ 占据↓``（5 列）；否则写 ISPIN=1 的 3 列。这里刻意不提供
    "4 列自旋"选项——那不是 VASP 的格式，接受它正是 2026-11-22 的解析缺陷。
    """
    n_kpoints = len(kpoints)
    n_bands = len(energies[0])
    ispin = 2 if energies_down is not None else 1
    lines = [
        # VASP 6.5 的真实首行：NIONS NIONS NCDIJ ISPIN（第 4 字段才是 ISPIN）
        f"{2:5d}{2:5d}{1:5d}{ispin:5d}",
        "  0.4000000E+02  0.3000000E+01  0.3000000E+01  0.3000000E+01  0.5000000E-15",
        "  1.0000000E-04",
        "  CAR",
        " test",
        f"{n_electrons:8d}{n_kpoints:8d}{n_bands:8d}",
        "",
    ]
    for k_index, kpoint in enumerate(kpoints):
        lines.append("".join(f"{value:16.8E}" for value in [*kpoint, 1.0 / n_kpoints]))
        for band_index in range(n_bands):
            up_energy = energies[k_index][band_index]
            up_occupancy = occupancies[k_index][band_index]
            if ispin == 2:
                down_energy = energies_down[k_index][band_index]
                down_occupancy = occupancies_down[k_index][band_index]
                lines.append(
                    f"{band_index + 1:5d}{up_energy:14.6f}{down_energy:14.6f}"
                    f"{up_occupancy:12.6f}{down_occupancy:12.6f}"
                )
            else:
                lines.append(f"{band_index + 1:5d}{up_energy:14.6f}{up_occupancy:12.6f}")
    return "\n".join(lines) + "\n"


@pytest.fixture
def real_eigenval():
    return parse_eigenval_file(EIGENVAL_REAL)


# ---------------------------------------------------------------------------
# EIGENVAL 解析（真实样本）
# ---------------------------------------------------------------------------


def test_real_eigenval_header_and_grid(real_eigenval):
    bands = real_eigenval
    assert bands.n_kpoints == REAL_NKPTS
    assert bands.n_bands == REAL_NBANDS
    assert bands.n_electrons == REAL_NELECT
    assert bands.system.startswith("Ga35B1")
    assert bands.spins == ("up",)
    assert len(bands.kpoint_distances) == REAL_NKPTS
    # 没有晶格时如实标注为分数坐标弧长，不能冒充 1/Å
    assert bands.distance_unit == "fractional"
    assert bands.kpoint_distances[0] == 0.0
    assert bands.kpoint_distances[-1] > 0.0


def test_real_eigenval_band_gap_matches_independent_oracle(real_eigenval):
    """带隙三方对齐：本解析器 ↔ pymatgen 的独立实现 ↔ 物理判断（间接）。"""
    gap = analyze_band_structure(real_eigenval)
    assert gap.is_metal is False
    assert gap.gap_ev == pytest.approx(REAL_GAP_EV, abs=1e-3)
    assert gap.vbm_ev == pytest.approx(REAL_VBM_EV, abs=1e-3)
    assert gap.cbm_ev == pytest.approx(REAL_CBM_EV, abs=1e-3)
    assert gap.gap_type == "indirect"
    assert gap.direct_gap_ev is not None and gap.direct_gap_ev > gap.gap_ev
    assert gap.vbm_kpoint_index != gap.cbm_kpoint_index
    assert gap.n_occupied_bands == 8
    assert gap.kpoint_sampling == "mesh"  # 真实样本是等权 k 网格，不是线模式路径
    assert gap.diagnostics == []


def test_si_line_mode_band_gap_from_real_run():
    """真实线模式能带（test-host，2026-11-22）：PBE 的 Si 应是**间接**带隙 ~0.6 eV。

    这条同时守住"KPOINTS 线模式格式"的回归：早先把已插值路径当顶点写，VASP 会
    生成 0 个 k 点（NKPTS=0），带隙变成 None。
    """
    bands = parse_eigenval_file(EIGENVAL_SI)
    assert bands.n_kpoints == SI_NKPTS
    assert bands.n_bands == SI_NBANDS
    assert bands.n_electrons == SI_NELECT
    # EIGENVAL 本身不写费米能（要出图时由 OUTCAR 的 E-fermi 补进来）
    assert bands.efermi is None
    gap = analyze_band_structure(bands)
    assert gap.is_metal is False
    assert gap.gap_ev == pytest.approx(SI_GAP_EV, abs=1e-3)
    assert gap.gap_type == "indirect"
    assert gap.vbm_ev == pytest.approx(SI_VBM_EV, abs=1e-3)
    assert gap.cbm_ev == pytest.approx(SI_CBM_EV, abs=1e-3)
    assert gap.direct_gap_ev == pytest.approx(SI_DIRECT_GAP_EV, abs=1e-3)
    assert gap.vbm_kpoint_index == 0  # VBM 在 Γ
    assert gap.cbm_kpoint_index == 61  # CBM 沿 Γ→X（PBE 的 Si 谷在 ~0.85 X）
    assert gap.kpoint_sampling == "line_path"
    assert gap.n_occupied_bands == 4


def test_doscar_real_si_projections_and_gap():
    """真实 DOSCAR（LORBIT=11）：3000 点、PBE Si 带隙约 0.64 eV、PDOS 三分量。"""
    dos = parse_doscar_file(DOSCAR_REAL, species=["Si", "Si"])
    assert dos.nedos == 3000
    assert dos.efermi == pytest.approx(5.61405851, abs=1e-6)
    assert dos.n_ions == 2
    assert dos.partial is True
    assert set(dos.projection_keys()) == {"Si:s", "Si:p", "Si:d"}
    assert dos.extra.get("projected_ions_read") == 2
    gap = gap_from_dos(dos)
    assert gap.is_metal is False
    assert gap.gap_ev == pytest.approx(0.636, abs=0.05)

    # 物理恒等式：球内投影**不可能超过**总 DOS（间隙区不归属任何原子）。
    # 这一条能抓"把 per-ion 首部行当数据行"这类错位（真实样本第一版就是这样丢了 PDOS）。
    projected = dos.projected["up"]
    for index in range(dos.nedos):
        total = dos.total["up"][index]
        captured = sum(series[index] for series in projected.values())
        assert captured <= total + 1e-6
    peak = max(range(dos.nedos), key=lambda index: dos.total["up"][index])
    captured_at_peak = sum(series[peak] for series in projected.values())
    assert 0.05 < captured_at_peak / dos.total["up"][peak] <= 1.0


def test_si_dos_and_band_gaps_are_consistent():
    """两条独立证据（能带 0.611 eV / DOS 0.636 eV）必须互相印证。"""
    bands_gap = analyze_band_structure(parse_eigenval_file(EIGENVAL_SI))
    dos_gap = gap_from_dos(parse_doscar_file(DOSCAR_REAL, species=["Si", "Si"]))
    assert abs(bands_gap.gap_ev - dos_gap.gap_ev) < 0.1


def test_gzip_fixture_matches_plain_text_input():
    with gzip.open(EIGENVAL_REAL, "rt", encoding="utf-8") as handle:
        text = handle.read()
    from_text = parse_eigenval(text)
    from_file = parse_eigenval_file(EIGENVAL_REAL)
    assert from_text.model_dump() == from_file.model_dump()


# ---------------------------------------------------------------------------
# 带隙判定：直接 / 间接 / 金属（可手算的用例）
# ---------------------------------------------------------------------------


def test_direct_gap_detected():
    # 4 条带、2 条占据（4 个电子）；VBM 与 CBM 都在 k=0
    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 0.5], [0.5, 0.0, 0.0, 0.5]],
        energies=[[-5.0, -2.0, 1.0, 3.0], [-4.0, -2.5, 2.0, 4.0]],
        occupancies=[[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
        n_electrons=4,
    )
    gap = analyze_band_structure(parse_eigenval(text))
    assert gap.gap_ev == pytest.approx(3.0)
    assert gap.gap_type == "direct"
    assert gap.vbm_kpoint_index == gap.cbm_kpoint_index == 0
    assert gap.is_metal is False
    assert gap.kpoint_sampling == "line_path"


def test_indirect_gap_detected():
    # VBM 在 k=0（-2.0），CBM 在 k=1（+1.0）⇒ 基本带隙 3.0 eV；
    # 最小直接跃迁是 4.0 eV ⇒ 间接
    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 0.5], [0.5, 0.0, 0.0, 0.5]],
        energies=[[-5.0, -2.0, 2.0, 3.0], [-5.0, -3.0, 1.0, 4.0]],
        occupancies=[[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
        n_electrons=4,
    )
    gap = analyze_band_structure(parse_eigenval(text))
    assert gap.gap_ev == pytest.approx(3.0)
    assert gap.direct_gap_ev == pytest.approx(4.0)
    assert gap.gap_type == "indirect"
    assert gap.vbm_kpoint_index == 0
    assert gap.cbm_kpoint_index == 1


def test_spin_crossing_band_edges_take_the_global_gap():
    """VBM 与 CBM 分属不同自旋时，总体带隙是 ``min(CBM) − max(VBM)``（P3-12）。

    旧行为取"两个通道各自带隙的较小者"：这里两通道 1.0 / 1.5 eV，旧代码报 1.0；
    跨自旋的真实基态带隙是 1.5 − 1.0 = 0.5 eV。自旋翻转体系（自旋极化半导体/
    绝缘体）会被高估一倍，而 P3 的真实算例碰不到（Si 非极化、Fe 金属）。
    """
    from assayer.models.electronic import BandStructure

    bands = BandStructure(
        n_kpoints=2,
        n_bands=2,
        n_electrons=2,
        system="spin-crossing",
        kpoints=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        kpoint_weights=[0.5, 0.5],
        kpoint_distances=[0.0, 0.5],
        eigenvalues={"up": [[0.0, 2.0], [1.0, 3.0]], "down": [[-1.0, 1.5], [0.0, 2.5]]},
        occupancies={"up": [[1, 0], [1, 0]], "down": [[1, 0], [1, 0]]},
    )
    gap = analyze_band_structure(bands)
    assert gap.gap_ev == pytest.approx(0.5)
    assert gap.vbm_ev == pytest.approx(1.0)  # up 通道 k=1
    assert gap.cbm_ev == pytest.approx(1.5)  # down 通道 k=0
    assert gap.spin == "up/down"
    assert gap.gap_type == "indirect"
    # 每通道的明细保留原样，不因总体口径而丢
    assert gap.per_spin["up"].gap_ev == pytest.approx(1.0)
    assert gap.per_spin["down"].gap_ev == pytest.approx(1.5)


def test_band_overlap_is_metal_not_tiny_gap():
    # k=1 的未占据带（-2.0）低于已占据带（-1.0）：能带重叠 ⇒ 金属，不能报小带隙
    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 0.5], [0.5, 0.0, 0.0, 0.5]],
        energies=[[-5.0, -1.0, 0.5, 2.0], [-5.0, -1.0, -2.0, 0.0]],
        occupancies=[[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
        n_electrons=4,
    )
    gap = analyze_band_structure(parse_eigenval(text))
    assert gap.is_metal is True
    assert gap.gap_ev == 0.0
    assert gap.gap_type is None


def test_fractional_occupancy_is_metal():
    # 展宽法切过费米面：占据数 0.5 是金属的直接证据（无法定义 HOMO/LUMO 分界）
    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 1.0]],
        energies=[[-2.0, 0.0, 1.0]],
        occupancies=[[1.0, 0.5, 0.0]],
        n_electrons=3,
    )
    gap = analyze_band_structure(parse_eigenval(text))
    assert gap.is_metal is True
    assert any("分数占据" in item for item in gap.diagnostics)


def test_spin_polarized_channels_are_parsed_from_five_columns():
    """ISPIN=2 是 5 列（序号 E↑ E↓ 占据↑ 占据↓），两个通道的能量必须各自独立。

    只断言"两个通道都存在"抓不到列序错位：旧解析器按 4 列读，会把 ``E↓`` 当成
    ``占据↑``，让 up/down 共用同一个能量（2026-11-22 真实复现）。所以这里逐值比较
    两个通道的能量与占据数。
    """
    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 1.0]],
        energies=[[-6.0, -3.0, 1.0]],  # ↑：VBM −3、CBM 1 ⇒ 带隙 4
        occupancies=[[1.0, 1.0, 0.0]],
        energies_down=[[-5.0, -4.0, 2.0]],  # ↓：VBM −4、CBM 2 ⇒ 带隙 6
        occupancies_down=[[1.0, 1.0, 0.0]],
        n_electrons=4,
    )
    bands = parse_eigenval(text)
    assert bands.spins == ("up", "down")
    assert bands.eigenvalues["up"] == [[-6.0, -3.0, 1.0]]
    assert bands.eigenvalues["down"] == [[-5.0, -4.0, 2.0]]
    assert bands.occupancies["up"] == [[1.0, 1.0, 0.0]]
    assert bands.occupancies["down"] == [[1.0, 1.0, 0.0]]

    gap = analyze_band_structure(bands)
    assert set(gap.per_spin) == {"up", "down"}
    # 两个通道各自判定：↑ 4.0 / ↓ 6.0，总体取带隙较小的 ↑ 通道
    assert gap.per_spin["up"].gap_ev == pytest.approx(4.0)
    assert gap.per_spin["down"].gap_ev == pytest.approx(6.0)
    assert gap.per_spin["down"].vbm_ev == pytest.approx(-4.0)
    assert gap.per_spin["down"].cbm_ev == pytest.approx(2.0)
    assert gap.gap_ev == pytest.approx(4.0)
    assert gap.spin == "up"
    assert gap.gap_type == "direct"
    # 电子数校验：两通道之和 = 4 = NELECT（自旋数据不再跳过这条检查）
    assert gap.diagnostics == []


def test_spin_occupancy_columns_are_not_swapped():
    """占据↑/占据↓ 必须分别取第 4、5 列：两列内容不同时任何错位都会暴露。"""
    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 1.0]],
        energies=[[-6.0, -3.0, 1.0]],
        occupancies=[[1.0, 1.0, 0.0]],
        energies_down=[[-6.0, -3.0, 1.0]],
        occupancies_down=[[1.0, 0.0, 0.0]],
        n_electrons=3,
    )
    bands = parse_eigenval(text)
    assert bands.occupancies["up"] == [[1.0, 1.0, 0.0]]
    assert bands.occupancies["down"] == [[1.0, 0.0, 0.0]]


def test_spin_electron_count_mismatch_is_flagged():
    """自旋数据的零成本物理校验：两通道占据数之和必须等于 NELECT。"""
    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 1.0]],
        energies=[[-6.0, -3.0, 1.0]],
        occupancies=[[1.0, 0.0, 0.0]],  # 1 个电子
        energies_down=[[-5.0, -2.0, 2.0]],
        occupancies_down=[[1.0, 0.0, 0.0]],  # 1 个电子
        n_electrons=8,  # 但 NELECT=8 ⇒ 对不上
    )
    gap = analyze_band_structure(parse_eigenval(text))
    assert any("期望电子数" in item and "ISPIN=2" in item for item in gap.diagnostics)


# ---------------------------------------------------------------------------
# 真实 ISPIN=2 样本（bcc Fe，2026-11-22 test-host 实跑）
# ---------------------------------------------------------------------------


def test_fe_ispin2_header_uses_the_fourth_field_for_ispin():
    """VASP 6.5 的真实首行是 ``NIONS NIONS NCDIJ ISPIN``——第 3 字段不是 ISPIN。

    按第 3 字段读会把这份文件的 ISPIN 读成 1，然后因为带行是 5 列而整份拒绝
    （2026-11-22 真实撞出来的第二个缺陷；pymatgen 取最后一个字段正是为此）。
    """
    header = read_text_auto(EIGENVAL_FE).splitlines()[0].split()
    assert header[2] == "1", f"第 3 字段（NCDIJ）在自旋极化时仍是 1：{header}"
    assert header[3] == "2", f"第 4 字段才是 ISPIN：{header}"


def test_fe_ispin2_real_run_channels_differ():
    bands = parse_eigenval_file(EIGENVAL_FE)
    assert bands.spins == ("up", "down")
    assert (bands.n_kpoints, bands.n_bands, bands.n_electrons) == (
        FE_NKPTS,
        FE_NBANDS,
        FE_NELECT,
    )
    # 五列布局：两通道的能量必须各自独立（Γ 点第 2 条带相差 ~2 eV）
    assert bands.eigenvalues["up"][0][1] == pytest.approx(FE_UP_BAND2_EV, abs=1e-6)
    assert bands.eigenvalues["down"][0][1] == pytest.approx(FE_DOWN_BAND2_EV, abs=1e-6)


def test_fe_ispin2_real_run_electron_count_and_moment():
    """占据数按列读对的物理校验：两通道之和 = NELECT，通道差 = 磁矩。

    这是"列错位"最灵敏的探针：把 ``E↓`` 当占据↑ 的旧实现会让两个数同时崩掉。
    """
    bands = parse_eigenval_file(EIGENVAL_FE)
    weights = bands.kpoint_weights
    assert bands.occupancies is not None
    totals = {
        spin: sum(
            weight * sum(row) for row, weight in zip(bands.occupancies[spin], weights, strict=True)
        )
        for spin in bands.spins
    }
    # 占据数只有 6 位小数，求和容差按 1e-3 给
    assert totals["up"] + totals["down"] == pytest.approx(float(FE_NELECT), abs=1e-3)
    assert totals["up"] - totals["down"] == pytest.approx(FE_MOMENT_MU_B, abs=1e-3)


def test_fe_ispin2_real_run_is_metal_with_two_spin_channels():
    gap = analyze_band_structure(parse_eigenval_file(EIGENVAL_FE))
    assert gap.is_metal is True
    assert gap.gap_ev == 0.0 and gap.gap_type is None
    assert set(gap.per_spin) == {"up", "down"}
    assert all(item.is_metal for item in gap.per_spin.values())
    assert gap.n_occupied_bands == 5  # ↑ 通道 5 个电子（↓ 通道 3 个）
    # 电子数校验通过：不该再出现"占据数之和与期望电子数不符"
    assert not any("期望电子数" in item for item in gap.diagnostics)


def test_fe_ispin2_doscar_channels_and_projections():
    """真实 Fe 的 DOSCAR：两通道、3000 点、Fe s/p/d 投影（ISPIN=2 的 LORBIT=11）。"""
    dos = parse_doscar_file(DOSCAR_FE, species=["Fe"])
    assert (dos.nedos, dos.n_ions) == (3000, 1)
    assert dos.spins == ("up", "down")
    assert dos.partial is True
    assert dos.efermi == pytest.approx(5.78318557, abs=1e-6)
    assert set(dos.projection_keys()) == {"Fe:s", "Fe:p", "Fe:d"}


def test_fe_ispin2_doscar_pdos_never_exceeds_total():
    """真实 ISPIN=2 的投影列是**按分量交错**的（``s↑ s↓ p↑ p↓ …``）。

    按块读（9 列↑ + 9 列↓）会让 ``ΣPDOS↓`` 比总 DOS↓ 大一倍——这是 2026-11-22
    用真实 Fe 撞出来的第三个缺陷。这里同时钉住"两通道都 ≤ 总 DOS"和"球内捕获率
    落在 0.7–1.0"（LORBIT=11 的投影只统计原子球内贡献）。
    """
    dos = parse_doscar_file(DOSCAR_FE, species=["Fe"])
    for spin in dos.spins:
        total = sum(dos.total[spin])
        projected = sum(sum(values) for values in dos.projected[spin].values())
        assert projected <= total * 1.001, f"{spin} 通道投影之和超过总 DOS"
        assert 0.7 <= projected / total <= 1.0, f"{spin} 通道捕获率 {projected / total:.3f}"


def test_fe_ispin2_doscar_is_metal_and_polarized():
    dos = parse_doscar_file(DOSCAR_FE, species=["Fe"])
    gap = gap_from_dos(dos)
    assert gap.is_metal is True and gap.gap_ev == 0.0
    summary = summarize_dos(dos)
    assert summary["dos_at_efermi"]["up"] == pytest.approx(0.8209, abs=1e-3)
    assert summary["dos_at_efermi"]["down"] == pytest.approx(0.2464, abs=1e-3)
    assert summary["spin_polarization_at_efermi"] == pytest.approx(0.5383, abs=1e-3)


def test_half_metal_dos_is_metal_when_only_one_channel_has_states():
    """半金属：``up`` 通道在 E_F 处为 0、``down`` 有态 ⇒ 必须判金属。

    旧实现只看 ``up`` 通道（``spin or "up"``），这种体系会被误判成绝缘体。
    """
    text = "\n".join(
        [
            "   1   1   1   0",
            "  0.4000000E+02  0.5000000E+01  0.5000000E+01  0.5000000E+01  0.1000000E-15",
            "  1.0000000E-04",
            "  CAR",
            " half metal fixture",
            "   1.0000  -1.0000  3  0.0000  1.0000",
            "   -1.000000     0.000000     0.000000     0.000000     0.000000",
            "    0.000000     0.000000     1.500000     0.000000     1.500000",
            "    1.000000     0.000000     0.000000     1.500000     1.500000",
        ]
    )
    dos = parse_doscar(text, species=["Fe"])
    assert dos.spins == ("up", "down")
    gap = gap_from_dos(dos)
    assert gap.is_metal is True
    # 单通道视图仍可用（显式给 spin 时只看那一个通道）
    # up 通道在整条能量窗口里都没有态（E_F 处为 0、两侧也没有任何态）：按 A-3 的
    # 新契约这是"无法判定"（undetermined），旧断言 is_metal is False 正是把
    # "没有证据"当成"非金属"的那个缺陷。
    up = gap_from_dos(dos, spin="up")
    assert up.undetermined is True and up.is_metal is None
    assert gap_from_dos(dos, spin="down").is_metal is True


def test_kpoint_sampling_detects_uniform_line_path():
    # 30 个等步长的 k 点（Γ→X 直线）：没有跳步 ⇒ 线模式路径
    kpoints = [[index * 0.03, 0.0, 0.0, 1.0] for index in range(30)]
    energies = [[-5.0 + index * 0.01, -1.0 + index * 0.01, 1.0, 2.0] for index in range(30)]
    occupancies = [[1.0, 1.0, 0.0, 0.0] for _ in range(30)]
    text = make_eigenval(kpoints, energies, occupancies, n_electrons=4)
    gap = analyze_band_structure(parse_eigenval(text))
    assert gap.kpoint_sampling == "line_path"


def test_kpoint_path_distance_with_lattice():
    # 立方晶格 a=3 Å：Δk=0.5（分数坐标）沿 x ⇒ |Δk_cart| = 0.5 × 2π/3 ≈ 1.0472 1/Å
    distances, unit = path_distances(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
    )
    assert unit == "1/angstrom"
    assert distances[0] == 0.0
    assert distances[1] == pytest.approx(0.5 * 2.0 * 3.141592653589793 / 3.0, rel=1e-9)


def test_eigenval_rejects_truncated_band_list():
    good = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 1.0]],
        energies=[[-2.0, 0.0, 1.0]],
        occupancies=[[1.0, 0.0, 0.0]],
        n_electrons=2,
    )
    lines = good.splitlines()
    truncated = "\n".join(lines[:-1]) + "\n"  # 去掉最后一条带
    with pytest.raises(EigenvalFormatError):
        parse_eigenval(truncated)


def test_eigenval_rejects_four_column_spin_layout():
    """4 列自旋（E 占据↑ 占据↓）不是 VASP 的格式，必须报错而不是"猜"。

    这是 2026-11-22 缺陷的正面回归：旧解析器接受这种形状，把 ``E↓`` 读成 ``占据↑``、
    两个通道共用能量，而且不报错。
    """
    lines = [
        "    1    1    1    2",
        "  0.4000000E+02  0.3000000E+01  0.3000000E+01  0.3000000E+01  0.5000000E-15",
        "  1.0000000E-04",
        "  CAR",
        " test",
        "       4       1       3",
        "",
        "  0.0000000E+00  0.0000000E+00  0.0000000E+00  1.0000000E+00",
        "    1     -6.000000    1.000000    1.000000",
        "    2     -3.000000    1.000000    1.000000",
        "    3      1.000000    0.000000    0.000000",
    ]
    with pytest.raises(EigenvalFormatError, match="不是 VASP 的 EIGENVAL 带行"):
        parse_eigenval("\n".join(lines) + "\n")


def test_eigenval_rejects_ispin2_header_with_three_columns():
    """首行标着 ISPIN=2、数据却只有 3 列（缺自旋向下通道）：不能当单通道能带用。"""
    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 1.0]],
        energies=[[-2.0, 0.0, 1.0]],
        occupancies=[[1.0, 0.0, 0.0]],
        n_electrons=2,
    ).replace("    2    2    1    1", "    2    2    1    2")
    with pytest.raises(EigenvalFormatError, match="缺了自旋向下通道"):
        parse_eigenval(text)


def test_eigenval_five_columns_win_over_stale_ispin_header():
    """5 列是"两个自旋通道"的铁证：首行字段不可信，数据说了算。

    为什么允许这种"矛盾"：VASP 6.5 的真实输出（bcc Fe，``ISPIN=2``）首行是
    ``1 1 1 2``——第 3 字段是 NCDIJ（自旋极化时仍是 1），第 4 才是 ISPIN。
    按第 3 字段读会把所有真实的自旋文件判成 ISPIN=1 然后整份拒绝。
    """
    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 1.0]],
        energies=[[-6.0, -3.0, 1.0]],
        occupancies=[[1.0, 1.0, 0.0]],
        energies_down=[[-5.0, -4.0, 2.0]],
        occupancies_down=[[1.0, 1.0, 0.0]],
        n_electrons=4,
    ).replace("    2    2    1    2", "    2    2    1    1")
    bands = parse_eigenval(text)
    assert bands.spins == ("up", "down")
    assert bands.eigenvalues["down"] == [[-5.0, -4.0, 2.0]]


def test_eigenval_rejects_noncollinear_ispin4():
    """ISPIN=4（非共线/自旋轨道）不能按标量自旋通道解释。"""
    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 1.0]],
        energies=[[-2.0, 0.0, 1.0]],
        occupancies=[[1.0, 0.0, 0.0]],
        n_electrons=2,
    ).replace("    2    2    1    1", "    2    2    1    4")
    with pytest.raises(EigenvalFormatError, match="ISPIN=4"):
        parse_eigenval(text)


def test_parse_efermi_from_outcar():
    text = " E-fermi :   5.1234     XC(G=0):  -0.1234\n"
    assert parse_efermi_from_outcar(text) == pytest.approx(5.1234)
    assert parse_efermi_from_outcar("") is None


# ---------------------------------------------------------------------------
# DOSCAR / PDOS
# ---------------------------------------------------------------------------


def test_doscar_nonspin_header_and_grid():
    dos = parse_doscar_file(DOSCAR_NONSPIN, species=["Si", "Si"])
    assert dos.nedos == 101
    assert dos.n_ions == 2
    assert dos.spins == ("up",)
    assert dos.partial is True
    assert dos.efermi == pytest.approx(0.0)
    assert dos.energies[0] == pytest.approx(-10.0)
    assert dos.energies[-1] == pytest.approx(10.0)
    assert dos.species == ["Si", "Si"]
    assert set(dos.projection_keys()) == {"Si:s", "Si:p", "Si:d"}


def test_doscar_projection_capture_matches_generator_contract():
    """合成样本的已知构造：两个离子的 s+p 之和 = 0.8 × 总 DOS。

    0.8 是脚本里的 `CAPTURE_FRACTION`（模拟"球内投影 < 总 DOS"的真实关系——
    VASP 的 PDOS 只统计原子球内贡献，间隙区不归属任何原子）。断言这条**已知关系**
    （而不是物理上不成立的"投影 = 总"）同样能抓列错位：把 9 个 lm 分量按错列读，
    和就不可能是 0.8 倍。
    """
    dos = parse_doscar_file(DOSCAR_NONSPIN, species=["Si", "Si"])
    errors = [
        abs(
            dos.projected["up"]["Si:s"][index]
            + dos.projected["up"]["Si:p"][index]
            - 0.8 * dos.total["up"][index]
        )
        for index in range(dos.nedos)
    ]
    assert max(errors) < 1e-5


def test_doscar_spin_polarized_channels():
    dos = parse_doscar_file(DOSCAR_SPIN, species=["Si", "Si"])
    assert dos.spins == ("up", "down")
    assert dos.is_spin_polarized is True
    total = [
        abs(
            dos.projected["down"]["Si:s"][index]
            + dos.projected["down"]["Si:p"][index]
            - 0.8 * dos.total["down"][index]
        )
        for index in range(dos.nedos)
    ]
    assert max(total) < 1e-5
    up_sum = sum(dos.total["up"])
    down_sum = sum(dos.total["down"])
    assert up_sum > down_sum  # 生成样本里向上通道占 60%


def test_doscar_gap_from_dos_is_consistent_with_fixture():
    dos = parse_doscar_file(DOSCAR_NONSPIN, species=["Si", "Si"])
    assert dos_at_energy(dos, 0.0) < 1e-3  # E_F 落在带隙里
    gap = gap_from_dos(dos, tolerance=0.01)
    assert gap.is_metal is False
    assert gap.gap_ev == pytest.approx(1.8, abs=0.4)
    summary = summarize_dos(dos)
    assert summary["partial"] is True
    assert set(summary["projections"]) == {"Si:d", "Si:p", "Si:s"}
    assert summary["gap_from_dos"]["is_metal"] is False


def test_doscar_rejects_ambiguous_projection_layout():
    # 每自旋 5 个分量：既不是 lm 的 spd(9)，也不是 l 分解的 spd(3)，必须拒绝
    lines = [
        "     2     2     1     1",
        "  0.4000000E+02  0.5000000E+01  0.5000000E+01  0.5000000E+01  0.1000000E-15",
        "  1.0000000E-04",
        "  CAR",
        " test",
        "  10.0000  -10.0000  2  0.0000  1.0000",
        "   0.000000    1.000000    0.000000",
        "   1.000000    1.000000    0.500000",
        "   1",
        "   0.000000    0.200000    0.200000    0.200000    0.200000    0.200000",
        "   1.000000    0.200000    0.200000    0.200000    0.200000    0.200000",
    ]
    with pytest.raises(DoscarFormatError):
        parse_doscar("\n".join(lines) + "\n", species=["Si", "Si"])


def test_doscar_rejects_truncated_total_block():
    lines = [
        "     1     1     0     1",
        "  0.4000000E+02  0.5000000E+01  0.5000000E+01  0.5000000E+01  0.1000000E-15",
        "  1.0000000E-04",
        "  CAR",
        " test",
        "  10.0000  -10.0000  5  0.0000  1.0000",
        "   0.000000    1.000000    0.000000",
    ]
    with pytest.raises(DoscarFormatError):
        parse_doscar("\n".join(lines) + "\n")


def test_doscar_without_efermi_refuses_gap_from_dos():
    dos = parse_doscar_file(DOSCAR_NONSPIN, species=["Si", "Si"])
    dos = dos.model_copy(update={"efermi": None})
    with pytest.raises(ValueError):
        gap_from_dos(dos)


def test_species_from_poscar_matches_ion_order():
    species = species_from_poscar(POSCAR_SI2.read_text(encoding="utf-8"))
    assert species == ["Si", "Si"]
    assert species_from_poscar("") is None


# ---------------------------------------------------------------------------
# 出图
# ---------------------------------------------------------------------------


def _assert_png(path: Path) -> None:
    assert path.is_file()
    payload = path.read_bytes()
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(payload) > 20_000  # 不是空白图


def test_plot_band_structure_writes_png(tmp_path, real_eigenval):
    gap = analyze_band_structure(real_eigenval)
    target = plot_band_structure(real_eigenval, gap, tmp_path / "band.png")
    _assert_png(target)


def test_plot_band_structure_for_metal(tmp_path):
    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 0.5], [0.5, 0.0, 0.0, 0.5]],
        energies=[[-5.0, -1.0, 0.5, 2.0], [-5.0, -1.0, -2.0, 0.0]],
        occupancies=[[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
        n_electrons=4,
    )
    bands = parse_eigenval(text)
    gap = analyze_band_structure(bands)
    target = plot_band_structure(bands, gap, tmp_path / "band_metal.png")
    _assert_png(target)


# ---------------------------------------------------------------------------
# 高对称点标签（KPOINTS 线模式 → 能带图横轴）
# ---------------------------------------------------------------------------


def test_parse_line_mode_vertices_reads_names_and_order():
    from assayer.engines.vasp.kpoints import parse_line_mode_vertices

    vertices = parse_line_mode_vertices(KPOINTS_SI_LINE.read_text(encoding="utf-8"))
    # Γ→X→W→K→Γ→L→U→W→L→K→U→X：11 段 ⇒ 12 个顶点（衔接处重复顶点只留一次）
    assert len(vertices) == 12
    assert vertices[0] == ([0.0, 0.0, 0.0], "Gamma")
    assert [label for _, label in vertices[:5]] == ["Gamma", "X", "W", "K", "Gamma"]
    assert vertices[-1][1] == "X"


def test_parse_line_mode_vertices_rejects_label_first_form():
    """标签在前（`Gamma 0 0 0`）不是 VASP 的线模式格式：VASP 会读成 0 个 k 点。"""
    from assayer.engines.vasp.kpoints import KpointsValidationError, parse_line_mode_vertices

    broken = "Si\n74\nLine_mode\nReciprocal\nGamma  0.0 0.0 0.0\nX  0.5 0.0 0.5\n"
    with pytest.raises(KpointsValidationError, match="坐标在前"):
        parse_line_mode_vertices(broken)


def test_parse_line_mode_vertices_rejects_grid_file():
    from assayer.engines.vasp.kpoints import KpointsValidationError, parse_line_mode_vertices

    with pytest.raises(KpointsValidationError, match="Line_mode"):
        parse_line_mode_vertices("Si\n0\nGamma\n8 8 8\n0 0 0\n")


def test_kpoint_labels_align_with_real_line_mode_eigenval():
    from assayer.analysis.band import with_kpoint_labels
    from assayer.engines.vasp.kpoints import parse_line_mode_vertices

    bands = parse_eigenval_file(EIGENVAL_SI)
    vertices = parse_line_mode_vertices(KPOINTS_SI_LINE.read_text(encoding="utf-8"))
    labelled, notes = with_kpoint_labels(bands, vertices)
    assert notes == []
    labels = labelled.kpoint_labels
    assert len(labels) == bands.n_kpoints
    assert labels[0] == "Gamma"
    # 11 段 × 74 点/段 = 814。VASP 的线模式每段写 74 个点，**不含段终点**，
    # 所以顶点落在第 73、147、… 个点上（下一段的起点紧接其后），最后一点是 X。
    named = [index for index, name in enumerate(labels) if name]
    assert len(named) == 12
    assert named == [0, *[73 + 74 * index for index in range(10)], 813]
    # 标签不改变任何物理结论
    assert analyze_band_structure(labelled).gap_ev == pytest.approx(
        analyze_band_structure(bands).gap_ev
    )


def test_kpoint_labels_do_not_match_a_different_calculation():
    from assayer.analysis.band import with_kpoint_labels

    with pytest.raises(ValueError, match="一个都对不上"):
        with_kpoint_labels(
            parse_eigenval_file(EIGENVAL_SI),
            [([0.25, 0.25, 0.25], "Q"), ([0.125, 0.125, 0.125], "P")],
        )


def test_band_plot_marks_high_symmetry_points():
    """刻度上出现 Γ/X 这些名字（用假 axes 抓 set_xticks/set_xticklabels 的实参）。"""
    from assayer.analysis.band import with_kpoint_labels
    from assayer.analysis.plots import _apply_kpoint_labels
    from assayer.engines.vasp.kpoints import parse_line_mode_vertices

    bands, _ = with_kpoint_labels(
        parse_eigenval_file(EIGENVAL_SI),
        parse_line_mode_vertices(KPOINTS_SI_LINE.read_text("utf-8")),
    )

    class FakeAxes:
        def __init__(self) -> None:
            self.ticks: list[float] = []
            self.labels: list[str] = []

        def set_xticks(self, values) -> None:
            self.ticks = list(values)

        def set_xticklabels(self, values, **kwargs) -> None:
            self.labels = list(values)

    axes = FakeAxes()
    _apply_kpoint_labels(axes, bands=bands, distances=bands.kpoint_distances)
    assert axes.labels[:5] == ["Γ", "X", "W", "K", "Γ"]
    assert axes.ticks[0] == bands.kpoint_distances[0]
    assert axes.ticks[-1] == pytest.approx(bands.kpoint_distances[-1])


def test_band_plot_without_labels_keeps_default_ticks():
    from assayer.analysis.plots import _apply_kpoint_labels

    class FakeAxes:
        def set_xticks(self, values) -> None:  # pragma: no cover - 不该被调用
            raise AssertionError("没有标签时不应该改刻度")

        def set_xticklabels(self, values, **kwargs) -> None:  # pragma: no cover
            raise AssertionError("没有标签时不应该改刻度")

    _apply_kpoint_labels(FakeAxes(), bands=parse_eigenval_file(EIGENVAL_SI), distances=[0.0, 1.0])


def test_plot_command_reads_kpoints_and_writes_labelled_band(tmp_path):
    """``assayer plot band`` 的接线：产物目录里有 KPOINTS 就自动标顶点。"""
    import gzip

    from assayer.cli.commands.plot import _plot_band

    outputs = tmp_path / "Si_band" / "outputs"
    outputs.mkdir(parents=True)
    (outputs / "EIGENVAL").write_bytes(gzip.decompress(EIGENVAL_SI.read_bytes()))
    (outputs / "KPOINTS").write_text(KPOINTS_SI_LINE.read_text(encoding="utf-8"), encoding="utf-8")
    (outputs / "CONTCAR").write_text(POSCAR_SI2.read_text(encoding="utf-8"), encoding="utf-8")
    errors: list[str] = []
    warnings: list[str] = []
    skipped: list[str] = []
    row = _plot_band(outputs, tmp_path, "Si", 6.0, 120, errors, warnings, skipped)
    assert errors == []
    assert warnings == []
    assert skipped == []
    assert row is not None
    _assert_png(tmp_path / "band_Si.png")


def test_plot_skips_steps_without_band_artifacts_but_still_exits_zero(tmp_path):
    """混合步骤的运行（relax/scf 步没有 EIGENVAL）不能把"跳过"算成失败（P3-12）。

    旧行为：每个缺 EIGENVAL 的步骤都进 ``errors``，最后 ``return 1``——图已经写出，
    脚本却以为出错了。
    """
    import gzip
    import io
    from types import SimpleNamespace

    from rich.console import Console

    from assayer.cli.commands.plot import run_plot

    run_dir = tmp_path / "Si-abc"
    band_dir = run_dir / "Si_band_structure_band" / "outputs"
    band_dir.mkdir(parents=True)
    (band_dir / "EIGENVAL").write_bytes(gzip.decompress(EIGENVAL_SI.read_bytes()))
    (band_dir / "CONTCAR").write_text(POSCAR_SI2.read_text(encoding="utf-8"), encoding="utf-8")
    relax_dir = run_dir / "Si_relax_ions" / "outputs"
    relax_dir.mkdir(parents=True)
    (relax_dir / "OUTCAR").write_text("dummy\n", encoding="utf-8")

    record = SimpleNamespace(local_dir=str(run_dir))
    context = SimpleNamespace(store=SimpleNamespace(load_run=lambda run_id: record))
    console = Console(file=io.StringIO(), width=140)
    code = run_plot(
        context,
        console=console,
        run_id="Si-abc",
        kinds=["band"],
        out_dir=str(tmp_path / "figs"),
    )
    assert code == 0
    assert (tmp_path / "figs" / "band_Si_band_structure_band.png").is_file()
    assert "跳过 1 个" in console.file.getvalue()


def test_plot_dos_with_projections(tmp_path):
    dos = parse_doscar_file(DOSCAR_NONSPIN, species=["Si", "Si"])
    target = plot_dos(dos, tmp_path / "dos.png", projections=["Si:s", "Si:p"])
    _assert_png(target)


def test_plot_dos_without_efermi_raises(tmp_path):
    dos = parse_doscar_file(DOSCAR_NONSPIN, species=["Si", "Si"])
    with pytest.raises(ValueError):
        plot_dos(dos.model_copy(update={"efermi": None}), tmp_path / "dos.png")


# ---------------------------------------------------------------------------
# 三源判定：非自洽（ICHARG=11）步的证据
# ---------------------------------------------------------------------------


def _non_scf_outcar(icharg: int = 11) -> str:
    """能带/DOS 步的 OUTCAR：回显 ICHARG，但**没有** "reached required accuracy"。"""
    return (
        " vasp.6.5.0 16Apr2025 (build Nov 12 2025 14:19:23) complex\n"
        f"  ICHARG =   {icharg}\n"
        "  NSW    =      0    IBRION =     -1\n"
        " General timing and accounting informations for this run:\n"
        "  Elapsed time (sec):              95.0\n"
    )


def test_non_scf_band_job_converges_on_eigenval_evidence():
    from assayer.engines.vasp.parser import convergence_report_from_outputs

    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 0.5], [0.5, 0.0, 0.0, 0.5]],
        energies=[[-5.0, -2.0, 1.0, 3.0], [-4.0, -2.5, 2.0, 4.0]],
        occupancies=[[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
        n_electrons=4,
    )
    report = convergence_report_from_outputs(
        {
            "OUTCAR": _non_scf_outcar(11),
            ".assayer_status": "EXIT_CODE=0\nVASP_VERSION=6.5.0\n",
            "scheduler_state": "COMPLETED",
            "EIGENVAL": text,
        }
    )
    assert report.converged is True
    assert "eigenval" in report.sources_used
    assert report.is_cross_checked is True
    assert "非自洽" in report.reason


def test_non_scf_job_without_electronic_outputs_stays_unconverged():
    from assayer.engines.vasp.parser import convergence_report_from_outputs

    report = convergence_report_from_outputs(
        {
            "OUTCAR": _non_scf_outcar(11),
            ".assayer_status": "EXIT_CODE=0\n",
            "scheduler_state": "COMPLETED",
        }
    )
    assert report.converged is False


def test_scf_job_cannot_bypass_convergence_with_eigenval():
    """ICHARG≠11 的静态 SCF 作业写了 EIGENVAL 也不能算"收敛"（防止静默放行）。"""
    from assayer.engines.vasp.parser import convergence_report_from_outputs

    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 1.0]],
        energies=[[-2.0, 0.0, 1.0]],
        occupancies=[[1.0, 0.0, 0.0]],
        n_electrons=2,
    )
    report = convergence_report_from_outputs(
        {
            "OUTCAR": _non_scf_outcar(2),
            ".assayer_status": "EXIT_CODE=0\n",
            "scheduler_state": "COMPLETED",
            "EIGENVAL": text,
        }
    )
    assert report.converged is False


def test_fatal_marker_blocks_electronic_evidence():
    """OUTCAR 有致命错误时，即使 EIGENVAL 完整也不能判收敛（先看错误证据）。"""
    from assayer.engines.vasp.parser import convergence_report_from_outputs

    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 1.0]],
        energies=[[-2.0, 0.0, 1.0]],
        occupancies=[[1.0, 0.0, 0.0]],
        n_electrons=2,
    )
    report = convergence_report_from_outputs(
        {
            "OUTCAR": _non_scf_outcar(11) + " LAPACK: Routine ZPOTRF failed\n",
            ".assayer_status": "EXIT_CODE=0\n",
            "scheduler_state": "COMPLETED",
            "EIGENVAL": text,
        }
    )
    assert report.converged is False


def test_truncated_eigenval_is_negative_evidence_not_missing():
    from assayer.engines.vasp.parser import convergence_report_from_outputs

    good = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 1.0]],
        energies=[[-2.0, 0.0, 1.0]],
        occupancies=[[1.0, 0.0, 0.0]],
        n_electrons=2,
    )
    report = convergence_report_from_outputs(
        {
            "OUTCAR": _non_scf_outcar(11),
            ".assayer_status": "EXIT_CODE=0\n",
            "scheduler_state": "COMPLETED",
            "EIGENVAL": "\n".join(good.splitlines()[:-1]),
        }
    )
    assert report.converged is False
    assert any("EIGENVAL 不可解析" in item.detail for item in report.evidence)


# ---------------------------------------------------------------------------
# fetch 的电子结构富化 + CLI 注册
# ---------------------------------------------------------------------------


def _parsed_result():
    from assayer.models.result import ParsedResult

    return ParsedResult(step_id="Si/band:band", cache_key="abc", converged=True)


def test_static_scf_converges_on_ediff_marker():
    """静态 SCF（NSW=0）没有离子收敛标记：电子步达到 EDIFF 就是它的收敛证据。

    真实算例（2026-11-22 test-host）里 band 配方的 scf 步正是这么被误判成 FAILED 的。
    """
    from assayer.engines.vasp.parser import convergence_report_from_outputs

    outcar = (
        " vasp.6.5.0 16Dec24\n"
        "  IBRION =     -1    NSW = 0\n"
        "--------------------- aborting loop because EDIFF is reached ---------\n"
        "  free  energy   TOTEN  =       -10.84437567 eV\n"
    )
    report = convergence_report_from_outputs(
        {
            "OUTCAR": outcar,
            ".assayer_status": "EXIT_CODE=0\n",
            "scheduler_state": "COMPLETED",
        }
    )
    assert report.converged is True
    assert "NSW=0" in report.reason


def test_relaxation_with_ediff_marker_is_still_not_converged():
    """弛豫（NSW>0）的中间离子步也会打 EDIFF 行——它不能当离子收敛的证明。"""
    from assayer.engines.vasp.parser import convergence_report_from_outputs

    outcar = (
        " vasp.6.5.0 16Dec24\n"
        "  IBRION =      2    NSW = 100\n"
        "--------------------- aborting loop because EDIFF is reached ---------\n"
        "  FORCES: max atom, RMS\n"
        "   1  0.4123456  0.1034567\n"
    )
    report = convergence_report_from_outputs(
        {
            "OUTCAR": outcar,
            ".assayer_status": "EXIT_CODE=0\n",
            "scheduler_state": "COMPLETED",
        }
    )
    assert report.converged is False


def test_fetch_enrichment_sets_gap_and_type():
    from assayer.cli.commands.fetch import _with_electronic_structure

    text = make_eigenval(
        kpoints=[[0.0, 0.0, 0.0, 0.5], [0.5, 0.0, 0.0, 0.5]],
        energies=[[-5.0, -2.0, 1.0, 3.0], [-4.0, -2.5, 2.0, 4.0]],
        occupancies=[[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
        n_electrons=4,
    )
    result = _with_electronic_structure(
        _parsed_result(), {"EIGENVAL": text, "OUTCAR": "", "CONTCAR": ""}
    )
    assert result.band_gap_ev == pytest.approx(3.0)
    assert result.band_gap_type == "direct"
    electronic = result.properties["electronic_structure"]
    assert electronic["source"] == "eigenval_band"
    assert electronic["n_kpoints"] == 2
    assert electronic["gap_type"] == "direct"


def test_fetch_enrichment_records_dos_summary():
    from assayer.cli.commands.fetch import _with_electronic_structure

    result = _with_electronic_structure(
        _parsed_result(),
        {
            "DOSCAR": DOSCAR_NONSPIN.read_text(encoding="utf-8"),
            "CONTCAR": POSCAR_SI2.read_text(encoding="utf-8"),
        },
    )
    assert result.band_gap_ev is None
    summary = result.properties["dos"]
    assert summary["nedos"] == 101
    assert summary["partial"] is True
    assert summary["gap_from_dos"]["is_metal"] is False


def test_dos_step_does_not_fetch_procar_by_default(context):
    """PROCAR 目前没有任何解析器（真实样本 16.75 MB，是 DOSCAR 的 21 倍）：别默认拉。

    PDOS 全部来自 DOSCAR 的 LORBIT=11 投影块。等真要用 fat band 时，先把解析器写出来
    再接进清单；"先拉不用"只是白占带宽、白增加断线概率。

    P5-01 起"某一步要多拉什么"是**引擎事实**（``EngineAdapter.fetch_step_files``），
    所以这里既查兼容常量（VASP 真源的 re-export），也查引擎自己的回答。
    """
    from assayer.cli.commands.fetch import DEFAULT_FILES, STEP_OUTPUT_FILES, _files_for_job

    engine = context.engine("vasp", platform="local")
    assert STEP_OUTPUT_FILES["band"] == ["EIGENVAL", "KPOINTS"]
    assert "DOSCAR" in STEP_OUTPUT_FILES["dos"]
    assert "PROCAR" not in STEP_OUTPUT_FILES["dos"]
    # 输运步骤也必须拉 EIGENVAL：旧映射只认 "band"，boltztrap 真跑时 fetch 完
    # 本地没有 EIGENVAL（作业成功、`assayer transport` 报"没有 EIGENVAL"）。
    assert "EIGENVAL" in STEP_OUTPUT_FILES["transport_mesh"]
    assert "EIGENVAL" in STEP_OUTPUT_FILES["band_patch"]
    assert "LOCPOT" in STEP_OUTPUT_FILES["potential"]
    # 引擎侧与常量必须一致（否则两条路径会分叉）
    assert engine.fetch_step_files("band") == STEP_OUTPUT_FILES["band"]
    assert engine.fetch_step_files("dos") == STEP_OUTPUT_FILES["dos"]
    transport_job_files = _files_for_job(
        engine, "Si/boltztrap:transport_mesh", list(DEFAULT_FILES), explicit=False
    )
    assert "EIGENVAL" in transport_job_files
    dos_job_files = _files_for_job(engine, "Si/scf:dos", list(DEFAULT_FILES), explicit=False)
    assert "DOSCAR" in dos_job_files
    assert "PROCAR" not in dos_job_files
    # 显式 --files 仍然原样使用：真要 PROCAR 时拿得到
    assert _files_for_job(engine, "Si/scf:dos", ["DOSCAR", "PROCAR"], explicit=True) == [
        "DOSCAR",
        "PROCAR",
    ]


def test_every_parser_with_extra_artifact_has_a_step_mapping():
    """解析器需要的额外产物，必须有某个步骤名把它拉回来（P3-12）。

    手工白名单的老毛病是"新配方、新步骤不会自动进表"：boltztrap 的
    ``transport_mesh`` 就漏过一次。这条测试从 ``recipes/builtin/*.yaml`` 的
    ``parsers`` 反查：配方只要声明了需要非默认产物的解析器，它的某个步骤名就必须在
    ``STEP_OUTPUT_FILES`` 里出现（或产物本来就在 ``DEFAULT_FILES`` 里）。
    """
    import yaml

    from assayer.cli.commands.fetch import DEFAULT_FILES, STEP_OUTPUT_FILES

    required = {
        "eigenval_band": "EIGENVAL",
        "doscar_projected": "DOSCAR",
        "locpot_vasp": "LOCPOT",
    }
    recipes_dir = Path(__file__).resolve().parent.parent / "recipes" / "builtin"
    missing: list[str] = []
    for path in sorted(recipes_dir.glob("*.yaml")):
        spec = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        engines = spec.get("engines") or {}
        steps = (engines.get("vasp") or {}).get("steps") or []
        pulled = set(DEFAULT_FILES)
        for step in steps:
            pulled.update(STEP_OUTPUT_FILES.get(step.get("name"), []))
        for parser in spec.get("parsers") or []:
            filename = required.get(parser)
            if filename and filename not in pulled:
                missing.append(
                    f"{spec.get('id')}：解析器 {parser} 需要 {filename}，但没有任何步骤把它拉回来"
                )
    assert missing == [], "\n".join(missing)


def test_cli_registers_plot_command():
    from assayer.cli.main import app

    assert "plot" in {command.name for command in app.registered_commands}
