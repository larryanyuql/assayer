"""P3-02 稳定性评估：形成能 / 表面能 / 缺陷形成能 / 跃迁能级 / 相图凸包（任务 P3-02）。

判据的写法遵循一条原则：**数字由手算给出**（两个大数相减的公式，容差里的错一项就会
让结论失真），而不是"跑一遍看输出没报错"。所以这里每个用例都先写出"应该是多少"，
再断言函数给出的值。

CLI 侧走 ``dir:<path>`` 这条 SPEC 通道（与 ``run:<run_id>`` 共用后面所有解析/相减代码，
只是能量来源不同）：测试里造两个含 OUTCAR/CONTCAR 的目录即可，不需要集群。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from rich.console import Console

from assayer.analysis.stability import (
    EV_PER_ANG2_TO_J_PER_M2,
    CalculationSignature,
    PhaseEntry,
    check_consistency,
    defect_formation_energy,
    formation_energy,
    formula_units,
    makov_payne_correction,
    phase_hull,
    surface_energy,
    transition_levels,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
BASE_OUTCAR = (FIXTURES / "outcar" / "Si2_relaxed_converged.OUTCAR").read_text(encoding="utf-8")
SI2_POSCAR = (FIXTURES / "structures" / "Si2.POSCAR").read_text(encoding="utf-8")

console = Console(stderr=True, width=100, force_terminal=False)


# ---------------------------------------------------------------------------
# 形成能
# ---------------------------------------------------------------------------


def test_formation_energy_hand_computed():
    """NiAl（1:1，2 原子）：E_f = E_cell − (μ_Ni + μ_Al)。"""
    result = formation_energy(
        energy_ev=-19.0,
        composition={"Ni": 1, "Al": 1},
        references={"Ni": -5.4, "Al": -3.7},
        label="NiAl",
    )
    # 参考项 −9.1 eV ⇒ 总形成能 −9.9 eV，每原子 −4.95 eV（数值是构造的，只验算术）
    assert result.reference_total_ev == pytest.approx(-9.1)
    assert result.formation_energy_ev == pytest.approx(-9.9)
    assert result.formation_energy_per_atom_ev == pytest.approx(-4.95)
    assert result.formula_units == 1
    assert result.stable_vs_elements is True


def test_formation_energy_per_formula_unit_and_sign():
    """4 原子胞 = 2 个 f.u.：每 f.u. 值必须是每原子值的 2 倍。"""
    result = formation_energy(
        energy_ev=-30.0,
        composition={"Ti": 2, "O": 4},
        references={"Ti": -7.8, "O": -4.4},
        label="TiO2",
    )
    assert result.formula_units == 2
    assert result.formation_energy_ev == pytest.approx(-30.0 + 15.6 + 17.6)
    assert result.formation_energy_per_formula_unit_ev == pytest.approx(
        result.formation_energy_ev / 2
    )
    assert result.stable_vs_elements is (result.formation_energy_per_atom_ev < 0)


def test_formation_energy_requires_every_element_reference():
    with pytest.raises(ValueError, match="参考化学势"):
        formation_energy(energy_ev=-10.0, composition={"Ni": 1, "Al": 1}, references={"Ni": -5.4})


def test_formation_energy_rejects_non_finite_energy():
    with pytest.raises(ValueError, match="有限数"):
        formation_energy(
            energy_ev=float("nan"),
            composition={"Ni": 1},
            references={"Ni": -5.4},
        )


def test_formula_units_of_non_stoichiometric_composition_is_one():
    assert formula_units({"Fe": 0.5, "O": 0.5}) == 1
    assert formula_units({"Fe": 2, "O": 3}) == 1
    assert formula_units({"Fe": 4, "O": 6}) == 2


# ---------------------------------------------------------------------------
# 表面能
# ---------------------------------------------------------------------------


def test_surface_energy_hand_computed():
    """Al 板层 8 原子、体相 4 原子、A = 7 Å²、两个表面。

    μ_Al = −15/4 = −3.75；多余能 = −30 − 8×(−3.75) = 0 ⇒ γ = 0（构造值）。
    """
    result = surface_energy(
        slab_energy_ev=-30.0,
        slab_composition={"Al": 8},
        reference_energy_ev=-15.0,
        reference_composition={"Al": 4},
        area_ang2=7.0,
    )
    assert result.reference_energy_per_atom_ev == pytest.approx(-3.75)
    assert result.excess_energy_ev == pytest.approx(0.0, abs=1e-12)
    assert result.gamma_ev_per_ang2 == pytest.approx(0.0, abs=1e-12)
    assert result.n_surfaces == 2
    assert result.stoichiometric is True


def test_surface_energy_scales_with_number_of_surfaces():
    """单面模型的分母少一半 ⇒ γ 恰好翻倍（最常见的 2 倍误差就在这里）。"""
    common = {
        "slab_energy_ev": -31.0,
        "slab_composition": {"Al": 8},
        "reference_energy_ev": -15.0,
        "reference_composition": {"Al": 4},
        "area_ang2": 6.0,
    }
    two = surface_energy(**common, n_surfaces=2)
    one = surface_energy(**common, n_surfaces=1)
    assert two.gamma_ev_per_ang2 == pytest.approx(one.gamma_ev_per_ang2 / 2)
    assert one.gamma_j_per_m2 == pytest.approx(one.gamma_ev_per_ang2 * EV_PER_ANG2_TO_J_PER_M2)


def test_surface_energy_non_stoichiometric_warns():
    # 二元板层：Al3Ni1 与体相 AlNi 不成比例（Al:Ni = 3:1 vs 1:1）
    result = surface_energy(
        slab_energy_ev=-30.0,
        slab_composition={"Al": 3, "Ni": 1},
        reference_energy_ev=-15.0,
        reference_composition={"Al": 1, "Ni": 1},
        area_ang2=7.0,
    )
    assert result.stoichiometric is False
    assert any("不成比例" in message for message in result.diagnostics)


def test_surface_energy_negative_gamma_is_flagged():
    """γ < 0 在物理上不可能：必须给诊断，而不是安静地报一个负数。"""
    result = surface_energy(
        slab_energy_ev=-40.0,
        slab_composition={"Al": 8},
        reference_energy_ev=-15.0,
        reference_composition={"Al": 4},
        area_ang2=7.0,
    )
    assert result.gamma_ev_per_ang2 < 0
    assert any("为负" in message for message in result.diagnostics)


def test_surface_energy_rejects_bad_area_and_surface_count():
    with pytest.raises(ValueError, match="表面积"):
        surface_energy(
            slab_energy_ev=-30.0,
            slab_composition={"Al": 8},
            reference_energy_ev=-15.0,
            reference_composition={"Al": 4},
            area_ang2=0.0,
        )
    with pytest.raises(ValueError, match="n_surfaces"):
        surface_energy(
            slab_energy_ev=-30.0,
            slab_composition={"Al": 8},
            reference_energy_ev=-15.0,
            reference_composition={"Al": 4},
            area_ang2=7.0,
            n_surfaces=3,
        )


def test_surface_energy_accepts_explicit_mu():
    result = surface_energy(
        slab_energy_ev=-30.0,
        slab_composition={"Al": 8},
        reference_energy_ev=-15.0,
        reference_composition={"Al": 4},
        area_ang2=7.0,
        mu={"Al": -3.0},
    )
    # 多余能 = −30 − 8×(−3.0) = −6 eV
    assert result.excess_energy_ev == pytest.approx(-6.0)
    assert result.mu_ev_per_atom == {"Al": -3.0}


# ---------------------------------------------------------------------------
# 缺陷形成能
# ---------------------------------------------------------------------------


def _defect(**kwargs):
    base = {
        "defect_energy_ev": -300.0,
        "bulk_energy_ev": -305.0,
        "defect_composition": {"Si": 63},
        "bulk_composition": {"Si": 64},
        "mu": {"Si": -5.5},
    }
    base.update(kwargs)
    return defect_formation_energy(**base)


def test_defect_delta_atoms_are_derived_from_compositions():
    result = _defect()
    assert result.delta_atoms == {"Si": -1}
    # E_f = −300 − (−305) − (−1 × −5.5) = 5 − 5.5 = −0.5
    assert result.base_formation_energy_ev == pytest.approx(-0.5)


def test_defect_substitution_has_plus_and_minus():
    result = _defect(
        defect_composition={"Si": 63, "P": 1},
        mu={"Si": -5.5, "P": -5.0},
    )
    assert result.delta_atoms == {"P": 1, "Si": -1}
    assert result.delta_mu_ev == pytest.approx(1 * -5.0 + (-1) * -5.5)


def test_defect_charge_term_scales_with_fermi_energy():
    result = _defect(charge=1, potential_alignment_ev=0.2, correction_ev=0.1, e_fermi_ev=0.5)
    base = result.base_formation_energy_ev
    # 电荷项 q(E_F + ΔV)：ΔV 已进 base，E_F 单独线性；
    # correction_ev 是镜像修正的**大小** |E_corr|（正值），在 base 里**减去**：
    # base = −0.5（缺陷能差）+ q·ΔV(+0.2) − |E_corr|(0.1) = −0.4
    assert base == pytest.approx(-0.4)
    # E_f = base + q·E_F = −0.4 + 0.5 = +0.1（旧口径会得 +0.3：旧断言把负修正加了上去）
    assert result.formation_energy_ev == pytest.approx(base + 1 * 0.5)
    assert result.correction_ev == pytest.approx(0.1)  # 存的是大小，正值
    assert result.formation_energy_at(0.0) == pytest.approx(result.base_formation_energy_ev)


def test_defect_neutral_ignores_potential_alignment():
    result = _defect(charge=0, potential_alignment_ev=0.3)
    assert result.base_formation_energy_ev == pytest.approx(-0.5)
    assert any("中性缺陷不需要势能对齐" in message for message in result.diagnostics)


def test_defect_without_alignment_for_charged_is_flagged():
    result = _defect(charge=1)
    assert any("ΔV=0" in message for message in result.diagnostics)
    assert any("镜像" in message for message in result.diagnostics)


def test_defect_requires_mu_for_changed_elements():
    with pytest.raises(ValueError, match="化学势"):
        _defect(mu={})


def test_defect_rejects_identical_compositions():
    with pytest.raises(ValueError, match="不是缺陷"):
        _defect(defect_composition={"Si": 64})


def test_makov_payne_correction_hand_computed():
    """返回的是**大小** |E_corr| = q²·14.399645·2.837297/(2·ε·L)，正值。

    q=1、ε=11.9、L=10 Å 手算：40.8560696/(238) ≈ 0.1717 eV。物理修正项
    ``E_corr = −|E_corr|``，形成能里由 ``defect_formation_energy`` 减去（审查 B-6）；
    这里只钉住大小与 q² 标度，方向由 tests/test_p0_defect_sign.py 钉住。
    """
    correction = makov_payne_correction(1, epsilon=11.9, cell_length_ang=10.0)
    assert correction == pytest.approx(14.399645 * 2.837297 / (2 * 11.9 * 10.0))
    assert correction > 0.0
    assert makov_payne_correction(2, epsilon=11.9, cell_length_ang=10.0) == pytest.approx(
        4 * correction
    )
    with pytest.raises(ValueError, match="介电常数"):
        makov_payne_correction(1, epsilon=0.0, cell_length_ang=10.0)


# ---------------------------------------------------------------------------
# 跃迁能级
# ---------------------------------------------------------------------------


def test_transition_level_hand_computed():
    """ε(0/+1) = [E_f(0,0) − E_f(+1,0)] / (1 − 0)。"""
    neutral = _defect(charge=0, defect_energy_ev=-300.0)  # base 0
    charged = _defect(charge=1, defect_energy_ev=-300.5)  # base −0.5
    levels = transition_levels([neutral, charged], band_gap_ev=1.1)
    assert len(levels) == 1
    level = levels[0]
    assert level.charges == (0, 1)
    assert level.energy_ev == pytest.approx(0.5)
    assert level.in_gap is True
    assert level.label == "(0/1)"


def test_transition_level_outside_gap_is_flagged():
    neutral = _defect(charge=0)
    charged = _defect(charge=1, defect_energy_ev=-297.0)  # base 3.0
    level = transition_levels([neutral, charged], band_gap_ev=1.1)[0]
    assert level.energy_ev == pytest.approx(-3.0)
    assert level.in_gap is False
    assert level.diagnostics


def test_transition_levels_reject_duplicate_charge():
    with pytest.raises(ValueError, match="同一电荷态"):
        transition_levels([_defect(charge=1), _defect(charge=1)])


# ---------------------------------------------------------------------------
# 相图凸包
# ---------------------------------------------------------------------------


def _entries(metastable: bool = False) -> list[PhaseEntry]:
    nial_energy = -19.0 if not metastable else -9.0
    return [
        PhaseEntry(label="Ni", composition={"Ni": 1}, energy_ev=-5.4),
        PhaseEntry(label="Al", composition={"Al": 1}, energy_ev=-3.7),
        PhaseEntry(label="NiAl", composition={"Ni": 1, "Al": 1}, energy_ev=nial_energy),
    ]


def test_hull_stable_compound_has_zero_energy_above_hull():
    result = phase_hull(_entries(), target="NiAl")
    assert result.stable_labels == ["Ni", "Al", "NiAl"]
    assert result.target_energy_above_hull_ev_per_atom == pytest.approx(0.0, abs=1e-9)
    assert result.target_decomposition == {}


def test_hull_metastable_compound_decomposes_into_elements():
    result = phase_hull(_entries(metastable=True), target="NiAl")
    target = next(item for item in result.entries if item.label == "NiAl")
    assert target.is_stable is False
    # 凸包在 x=0.5 处是 −9.1/2 = −4.55 eV/atom；NiAl 的 −9.0/2 = −4.5 ⇒ 高于凸包 0.05
    assert target.energy_above_hull_ev_per_atom == pytest.approx(0.05)
    # pymatgen 的 decomposition 是"每原子里的化学式单位数"（各相之和 = 1），
    # 所以 1:1 分解成 0.5 Ni + 0.5 Al（不是 1 个 Ni + 1 个 Al）
    assert target.decomposition == {"Ni": 0.5, "Al": 0.5}
    assert result.mu_vertices_ev_per_atom == []
    assert any("高于凸包" in message or "稳定相" in message for message in result.diagnostics)


def test_hull_chemical_potential_bounds():
    """稳定二元化合物：μ 的上下界由两个共存条件（富 Ni / 富 Al）给出。"""
    result = phase_hull(_entries(), target="NiAl")
    bounds = result.mu_bounds_ev_per_atom
    # 富 Al：μ_Al = E_Al = −3.7 ⇒ μ_Ni = E_NiAl − μ_Al = −19.0 + 3.7 = −15.3
    assert bounds["Al"] == pytest.approx((-13.6, -3.7))
    assert bounds["Ni"] == pytest.approx((-15.3, -5.4))
    # 每个顶点都必须满足"目标相的总能 = Σ μ"
    for vertex in result.mu_vertices_ev_per_atom:
        assert vertex["Ni"] + vertex["Al"] == pytest.approx(-19.0)


def test_hull_requires_elemental_references():
    entries = [
        PhaseEntry(label="NiAl", composition={"Ni": 1, "Al": 1}, energy_ev=-19.0),
        PhaseEntry(label="Ni", composition={"Ni": 1}, energy_ev=-5.4),
    ]
    with pytest.raises(ValueError, match="相图"):
        phase_hull(entries)


def test_hull_rejects_duplicate_labels():
    entries = _entries()
    with pytest.raises(ValueError, match="label 重复"):
        phase_hull([*entries, entries[-1]])


def test_phase_entry_rejects_empty_label_and_negative_counts():
    with pytest.raises(ValidationError):
        PhaseEntry(label="  ", composition={"Ni": 1}, energy_ev=-5.4)
    with pytest.raises(ValidationError):
        PhaseEntry(label="Ni", composition={"Ni": -1}, energy_ev=-5.4)


# ---------------------------------------------------------------------------
# 口径一致性（形成能的可信度判据）
# ---------------------------------------------------------------------------


def _sig(**kwargs) -> CalculationSignature:
    base = {
        "label": "x",
        "encut_ev": 400.0,
        "gga": "PE",
        "ismear": 0,
        "sigma": 0.05,
        "ispin": 1,
        "lda_u": False,
    }
    base.update(kwargs)
    return CalculationSignature(**base)


def test_consistency_clean_set_has_no_diagnostics():
    assert check_consistency([_sig(), _sig()]) == []


def test_consistency_flags_encut_functional_ldau_and_potcar():
    messages = check_consistency(
        [
            _sig(label="a"),
            _sig(label="b", encut_ev=520.0),
            _sig(label="c", gga="PS"),
            _sig(label="d", lda_u=True),
            _sig(label="e", potcar_hash="deadbeef"),
            _sig(label="f", potcar_hash="cafebabe"),
        ]
    )
    joined = "\n".join(messages)
    assert "ENCUT 不一致" in joined
    assert "泛函不一致" in joined
    assert "+U 开关不一致" in joined
    assert "POTCAR 哈希不一致" in joined


def test_consistency_smearing_difference_is_only_a_note():
    messages = check_consistency([_sig(ismear=-5), _sig(ismear=0)])
    assert len(messages) == 1
    assert "展宽" in messages[0]


def test_consistency_ignores_sigma_under_tetrahedron():
    """ISMEAR=-5 下 SIGMA 无意义：VASP 忽略它，不该因为 SIGMA 不同报展宽不一致。"""
    assert check_consistency([_sig(ismear=-5, sigma=0.05), _sig(ismear=-5, sigma=0.2)]) == []


def test_consistency_does_not_compare_potcar_across_different_elements():
    """Ni 与 Al 的 POTCAR 本来就不一样：跨元素集合比哈希只会产生假警报。"""
    messages = check_consistency(
        [
            _sig(label="Al", elements=("Al",), potcar_hash="aaa"),
            _sig(label="Ni", elements=("Ni",), potcar_hash="bbb"),
            _sig(label="NiAl", elements=("Al", "Ni"), potcar_hash="ccc"),
        ]
    )
    assert not any("POTCAR" in message for message in messages)


def test_consistency_flags_potcar_change_for_the_same_elements():
    messages = check_consistency(
        [
            _sig(label="a", elements=("Al", "Ni"), potcar_hash="aaa"),
            _sig(label="b", elements=("Al", "Ni"), potcar_hash="bbb"),
        ]
    )
    assert any("POTCAR" in message for message in messages)


def test_consistency_without_signatures_says_so():
    assert "口径指纹" in check_consistency([])[0]


# ---------------------------------------------------------------------------
# CLI：SPEC 解析与端到端相减
# ---------------------------------------------------------------------------


def _write_calc(root: Path, name: str, energy: float, poscar: str = SI2_POSCAR) -> Path:
    """造一个"已拉回"的作业目录：OUTCAR（含收敛标记与指定总能）+ CONTCAR。"""
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "CONTCAR").write_text(poscar, encoding="utf-8")
    outcar = BASE_OUTCAR.replace("-10.84624567", f"{energy:.8f}")
    (directory / "OUTCAR").write_text(outcar, encoding="utf-8")
    return directory


def test_cli_parse_spec_variants(tmp_path):
    from assayer.cli.commands.stability import SpecError, parse_spec

    assert parse_spec("run:Si-abcd1234").kind == "run"
    assert parse_spec("run:Si-abcd1234@static").step == "static"
    assert parse_spec("Si-abcd1234").run_id == "Si-abcd1234"
    assert parse_spec("-5.4").value == pytest.approx(-5.4)
    assert parse_spec(f"dir:{tmp_path}").path == tmp_path
    with pytest.raises(SpecError, match="无法解析"):
        parse_spec("!!")
    with pytest.raises(SpecError, match="缺少 run id"):
        parse_spec("run:")


def test_cli_formation_from_directories(tmp_path, context):
    """相 = 2 原子 −10.0 eV；参考 = 2 原子 −10.5 eV ⇒ μ=−5.25，E_f=+0.5 eV=+0.25 eV/atom。"""
    from assayer.cli.commands.stability import run_stability_formation

    phase = _write_calc(tmp_path, "phase", -10.0)
    reference = _write_calc(tmp_path, "ref", -10.5)
    code = run_stability_formation(
        context,
        console=console,
        phase=f"dir:{phase}",
        references=[f"Si=dir:{reference}"],
        expect_per_atom=0.25,
        tolerance=0.01,
        json_output=True,
    )
    assert code == 0


def test_cli_formation_json_payload(tmp_path, context, capsys):
    from assayer.cli.commands.stability import run_stability_formation

    phase = _write_calc(tmp_path, "phase", -10.0)
    reference = _write_calc(tmp_path, "ref", -10.5)
    out = tmp_path / "result.json"
    run_stability_formation(
        context,
        console=console,
        phase=f"dir:{phase}",
        references=[f"Si=dir:{reference}"],
        expect_per_atom=None,
        tolerance=0.05,
        json_output=True,
        out=str(out),
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == "assayer.stability/1"
    assert payload["kind"] == "formation"
    assert payload["result"]["formation_energy_per_atom_ev"] == pytest.approx(0.25)
    assert payload["inputs"][0]["n_atoms"] == 2


def test_cli_formation_rejects_value_spec_as_phase(tmp_path, context):
    from assayer.cli.commands.stability import SpecError, run_stability_formation

    with pytest.raises(SpecError, match="不允许直接给能量"):
        run_stability_formation(
            context,
            console=console,
            phase="-10.0",
            references=["Si=-5.25"],
            expect_per_atom=None,
            tolerance=0.05,
        )


def test_cli_formation_external_reference_is_flagged(tmp_path, context):
    from assayer.cli.commands.stability import run_stability_formation

    phase = _write_calc(tmp_path, "phase", -10.0)
    out = tmp_path / "r.json"
    run_stability_formation(
        context,
        console=console,
        phase=f"dir:{phase}",
        references=["Si=-5.25"],
        expect_per_atom=None,
        tolerance=0.05,
        json_output=True,
        out=str(out),
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert any("外部给定" in message for message in payload["diagnostics"])


def _si1_poscar() -> str:
    """单原子 Si 胞（缺陷超胞的极简替身）：与 Si2 比 Δn_Si = −1。"""
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.vasp import Poscar

    structure = Structure(Lattice.cubic(5.43), ["Si"], [[0.0, 0.0, 0.0]])
    return Poscar(structure).get_str()


def test_cli_defect_from_directories_with_alignment_window(tmp_path, context):
    """带电缺陷：ΔV 由命令行给定，形成能要含 q·ΔV，并且能排出跃迁能级。"""
    from assayer.cli.commands.stability import run_stability_defect

    bulk = _write_calc(tmp_path, "bulk", -10.0)
    defect0 = _write_calc(tmp_path, "defect0", -4.0, poscar=_si1_poscar())
    defect1 = _write_calc(tmp_path, "defect1", -4.0, poscar=_si1_poscar())
    out = tmp_path / "d.json"
    run_stability_defect(
        context,
        console=console,
        bulk=f"dir:{bulk}",
        defects=[f"0=dir:{defect0}", f"1=dir:{defect1}"],
        mu=["Si=-5.0"],
        e_fermi=0.0,
        vbm_ev=5.6,
        align_window=None,
        alignment_ev=0.3,
        epsilon=None,
        band_gap=1.1,
        json_output=True,
        out=str(out),
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    neutral, charged = payload["defects"]
    # E_f(0) = −4 − (−10) − (−1×−5) = 1.0 ⇒ 每原子…（这里给的是整胞值）
    assert neutral["delta_atoms"] == {"Si": -1}
    assert neutral["base_formation_energy_ev"] == pytest.approx(1.0)
    assert charged["potential_alignment_ev"] == pytest.approx(0.3)
    # base = 1.0（缺陷能差）+ q·ΔV(0.3) + q·E_VBM(5.6) = 6.9
    assert charged["base_formation_energy_ev"] == pytest.approx(6.9)
    # ε(0/+1) = (1.0 − 6.9)/(1 − 0) = −5.9（数据是构造的，只验公式链路）
    assert payload["transition_levels"][0]["charges"] == [0, 1]
    assert payload["transition_levels"][0]["energy_ev"] == pytest.approx(-5.9)


def test_cli_defect_rejects_identical_composition(tmp_path, context):
    from assayer.cli.commands.stability import run_stability_defect

    bulk = _write_calc(tmp_path, "bulk", -10.0, poscar=SI2_POSCAR)
    with pytest.raises(ValueError, match="不是缺陷"):
        run_stability_defect(
            context,
            console=console,
            bulk=f"dir:{bulk}",
            defects=["1=dir:" + str(bulk)],
            mu=["Si=-5.0"],
            e_fermi=0.0,
            vbm_ev=5.6,
            align_window=None,
            alignment_ev=None,
            epsilon=None,
            band_gap=None,
        )


def test_cli_surface_from_directories(tmp_path, context):
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.vasp import Poscar

    from assayer.cli.commands.stability import run_stability_surface

    # 4 原子板层：a=b=3.0、c=20（含真空）、两层原子
    slab = Structure(
        Lattice.orthorhombic(3.0, 3.0, 20.0),
        ["Si"] * 4,
        [[0, 0, 0.02], [0.5, 0.5, 0.02], [0.5, 0, 0.12], [0, 0.5, 0.12]],
    )
    slab_text = Poscar(slab).get_str()
    slab_dir = _write_calc(tmp_path, "slab", -40.0, poscar=slab_text)
    bulk_dir = _write_calc(tmp_path, "bulk", -20.0, poscar=slab_text)  # 4 原子 ⇒ μ=−5
    out = tmp_path / "s.json"
    run_stability_surface(
        context,
        console=console,
        slab=f"dir:{slab_dir}",
        bulk=f"dir:{bulk_dir}",
        surfaces=2,
        mu=[],
        expect_j_per_m2=None,
        tolerance=0.2,
        vacuum_min=15.0,
        json_output=True,
        out=str(out),
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    # 多余能 = −40 − 4×(−5) = −20；A = 9 Å²、两个表面 ⇒ γ = −20/18 eV/Å²
    assert payload["result"]["area_ang2"] == pytest.approx(9.0)
    assert payload["result"]["gamma_ev_per_ang2"] == pytest.approx(-20.0 / 18.0)
    assert payload["surface_normal_axis"] == "c"
    assert payload["vacuum_ang"] > 15.0
