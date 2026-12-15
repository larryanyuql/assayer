"""VASP 渲染器与最小校验集（任务 P0-05 的验收标准）。

P0-05 的两条验收：

1. **渲染出 INCAR/POSCAR/KPOINTS/POTCAR 四个文件**；
2. **ENCUT 低于 ENMAX 时被拦截**（``encut_sufficiency`` 校验器）。
"""

from __future__ import annotations

import pytest

from assayer.engines.base import ValidationContext
from assayer.engines.vasp.incar import (
    IncarValidationError,
    format_value,
    render_incar,
    tag_spec,
)
from assayer.engines.vasp.kpoints import (
    densify_grid,
    parse_grid_from_text,
    reciprocal_lengths,
    render_kpoints,
)
from assayer.engines.vasp.poscar import magnetic_moments_for, render_poscar
from assayer.engines.vasp.potcar import (
    PotcarError,
    default_variants,
    enmax_for,
    load_enmax_index,
    read_enmax_from_potcar,
    render_potcar,
    zval_for,
)
from assayer.engines.vasp.validators.encut import validate_encut_sufficiency
from assayer.engines.vasp.validators.kpoints import validate_kpoint_density
from assayer.models.material import MagneticOrder, MaterialSpec
from assayer.models.plan import PlanStep, Severity

# ---------------------------------------------------------------------------
# INCAR
# ---------------------------------------------------------------------------


def test_incar_render_is_deterministic():
    parameters = {"ENCUT": 400, "EDIFF": 1e-6, "ISMEAR": 0, "SIGMA": 0.05}
    first = render_incar(parameters)
    second = render_incar(parameters)
    assert first.text == second.text
    assert "ENCUT        = 400" in first.text


def test_incar_rejects_unknown_tag():
    with pytest.raises(IncarValidationError) as excinfo:
        render_incar({"ENCUUT": 400})
    assert "未知 INCAR 标签" in str(excinfo.value)


def test_incar_suggests_close_tag_name():
    with pytest.raises(IncarValidationError) as excinfo:
        render_incar({"ENCU": 400})
    assert "ENCUT" in str(excinfo.value)


def test_incar_formats_booleans_and_lists():
    assert format_value(tag_spec("LWAVE"), True) == ".TRUE."
    assert format_value(tag_spec("LWAVE"), "false") == ".FALSE."
    assert format_value(tag_spec("LDAUL"), [2, 3]) == "2 3"
    assert format_value(tag_spec("MAGMOM"), [1.5, -1.5]) == "1.5 -1.5"


def test_incar_rejects_out_of_range_value():
    with pytest.raises(IncarValidationError):
        render_incar({"ISMEAR": 42})


def test_incar_drops_sigma_when_ismear_is_minus5():
    result = render_incar({"ISMEAR": -5, "SIGMA": 0.05})
    assert "SIGMA" not in result.tags
    assert result.ignored
    assert any(d.code == "incar_ignored_tags" for d in result.diagnostics)


def test_incar_renders_hubbard_u_from_semantic_block():
    result = render_incar(
        {"LDAU": False},
        semantic={"lda_u": True, "hubbard_u": {"Fe": 4.0}, "ldaul": [2]},
    )
    assert "LDAU         = .TRUE." in result.text
    assert "LDAUU        = 4" in result.text
    assert "LDAUL        = 2" in result.text


# ---------------------------------------------------------------------------
# KPOINTS
# ---------------------------------------------------------------------------


def test_kpoints_density_scales_with_reciprocal_lengths(si_material):
    coarse = densify_grid(si_material.structure, 20)
    fine = densify_grid(si_material.structure, 60)
    assert all(f >= c for f, c in zip(fine.grid, coarse.grid, strict=True))
    assert fine.effective_density >= 20


def test_kpoints_render_gamma_scheme(si_material):
    result = render_kpoints({"scheme": "gamma"}, si_material)
    assert result.grid == (1, 1, 1)
    assert "Gamma" in result.text


def test_kpoints_render_auto_density_and_parse_back(si_material):
    result = render_kpoints({"scheme": "auto_density", "density": 40}, si_material)
    assert result.grid is not None
    assert parse_grid_from_text(result.text) == result.grid


def test_kpoints_generated_block_line_order_matches_vasp(si_material):
    """生成式 KPOINTS 的**行序**必须合规，否则 VASP 直接拒绝这个作业。

    2026-10-01 在 test-host 上实测：位移行与 ``Gamma`` 行写反时，vasp_std 报
    ``Error reading KPOINTS file. The error occurred at line: 4.`` 并退出
    （``EXIT_CODE=1``，作业白跑 6 秒）。合法行序是：

    ``Rk N1 N2 N3 s1 s2 s3`` 之后才写 ``Gamma`` / ``Monkhorst-Pack``。
    """
    result = render_kpoints({"scheme": "auto_density", "density": 40}, si_material)
    # 行号（1-based）：1=注释、2=N、3=Rk、4=网格、5=位移、6=生成方式。
    # VASP 报错时说的是 **1-based** 行号，所以这里按 1-based 注释，索引相应 -1。
    lines = result.text.splitlines()
    # 生成式布局：标题 / 0 / Gamma / 网格 / 位移（共 5 行）
    assert len(lines) == 5, f"应是 5 行，实际 {len(lines)}：{lines!r}"
    assert "scheme=auto_density" in lines[0], f"第 1 行应是标题：{lines[0]!r}"
    # **第 2 行必须是 0**（自动生成模式）。2026-10-01 在 test-host 上定标：
    # 写成 k 点条数（4）时 vasp_std 直接报
    # `Error reading KPOINTS file. The error occurred at line: 4.`
    assert lines[1] == "0", f"第 2 行必须是 0，实际 {lines[1]!r}"
    assert lines[2] == "Gamma", f"第 3 行应是生成方式：{lines[2]!r}"
    assert lines[3].split() == [str(v) for v in result.grid], f"第 4 行应是网格：{lines[3]!r}"
    assert len(lines[4].split()) == 3, f"第 5 行应是三个位移：{lines[4]!r}"


def test_kpoints_gamma_scheme_line_order(si_material):
    """Γ-only 方案同样是 ``Rk`` → ``1 1 1`` → ``0 0 0`` → ``Gamma``。"""
    lines = render_kpoints({"scheme": "gamma"}, si_material).text.splitlines()
    assert "gamma" in lines[0], f"第 1 行是标题：{lines[0]!r}"
    assert lines[1] == "0", "第 2 行必须是 0（自动生成模式）"
    assert lines[2] == "Gamma"
    assert lines[3] == "1 1 1"  # Γ-only：网格写 1
    assert lines[4] == "0 0 0"


def test_kpoints_rejects_unknown_scheme(si_material):
    with pytest.raises(Exception):
        render_kpoints({"scheme": "telepathy"}, si_material)


def test_kpoints_line_scheme_builds_a_real_path(si_material):
    """线模式必须写"高对称顶点 + 每段插值点数"，而不是整条已插值路径。

    2026-10-11 复现过三个静默失败，2026-11-22 在 test-host 上又踩到第四个：

    1. ``HighSymmKpath.get_kpoints()`` 的返回顺序是 ``(coords, labels)``；
    2. 传 ``line_density=0`` 会让 pymatgen 返回**空**列表；
    3. 表头写的 ``Reciprocal`` 就必须给分数坐标；
    4. **不能把 ``get_kpoints()`` 的整条路径（461 个点）当顶点写进 KPOINTS**：
       第 2 行的数字是"每段插值点数"，VASP 会报
       ``Generated 461 points on each line segment, for a total of 0 k-points``
       并以 ``NKPTS=0`` 跑完——能带图全空，而作业退出码是 0。
    """
    result = render_kpoints(
        {"scheme": "line", "path": "auto_high_symmetry", "line_density": 60}, si_material
    )
    lines = result.text.splitlines()
    assert lines[2] == "Line_mode"
    assert lines[3] == "Reciprocal"
    n_points = int(lines[1])
    assert n_points >= 2, f"每段插值点数太少：{n_points}"
    point_lines = [line.split() for line in lines[4:] if line.strip()]
    # 线模式按"段"成对出现：v0,v1 / v1,v2 / v2,v3 …（段与段之间可有空行）
    assert len(point_lines) % 2 == 0, f"点数必须是段的 2 倍，实际 {len(point_lines)}"
    assert len(point_lines) <= 24, f"顶点数应当很少（4–12 量级），实际 {len(point_lines) // 2} 段"
    for index in range(0, len(point_lines) - 2, 2):
        # 本段终点必须等于下一段起点（VASP 按 (1,2)(3,4)… 配对成段）
        assert point_lines[index + 1][:3] == point_lines[index + 2][:3], "相邻段没有首尾相接"
    for parts in point_lines:
        coords = parts[:3]
        values = [float(value) for value in coords]
        assert all(-1.5 <= value <= 1.5 for value in values), parts
        if len(parts) == 4:
            # 标签必须在坐标**之后**（VASP 先按浮点读前三个字段）；也必须是纯文本，
            # 不能是 pymatgen 的 LaTeX ``\Gamma``。
            assert parts[3].isalpha(), parts
            assert "\\" not in parts[3], parts
    assert any(len(parts) == 4 for parts in point_lines), "高对称点应带标签（如 Gamma）"


def test_reciprocal_lengths_positive(si_material):
    lengths = reciprocal_lengths(si_material.structure)
    assert all(length > 0 for length in lengths)


# ---------------------------------------------------------------------------
# POSCAR
# ---------------------------------------------------------------------------


def test_poscar_render_contains_lattice_and_species(si_material):
    result = render_poscar(si_material, title="Si2 test")
    assert "Si2 test" in result.text
    assert "Si" in result.text
    assert result.selective_dynamics is False


def test_poscar_magnetic_moments_follow_material(si_poscar):
    material = MaterialSpec.from_poscar(
        str(si_poscar),
        magnetic=True,
        magnetic_moments={"Si": 0.6},
    )
    moments = magnetic_moments_for(material)
    assert moments == [0.6, 0.6]
    result = render_poscar(material)
    assert result.magnetic_moments == [0.6, 0.6]


def test_poscar_warns_when_magnetic_but_zero_moments(si_poscar):
    material = MaterialSpec.from_poscar(str(si_poscar), magnetic=True)
    result = render_poscar(material)
    assert any(d.code == "poscar_zero_magmom" for d in result.diagnostics)


def test_poscar_rejects_magmom_length_mismatch(si_poscar):
    material = MaterialSpec.from_poscar(str(si_poscar))
    with pytest.raises(Exception):
        magnetic_moments_for(material, override=[1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# POTCAR
# ---------------------------------------------------------------------------


def test_enmax_index_covers_common_elements():
    """索引里的 ENMAX 是**从真实赝势抬头读出来的**（2026-11-22 起，不再是近似表）。

    所以这里断言的是"能读到、量级对、变体对"，而不是某个手抄的整数：
    数值精确值属于赝势库版本，换个库版本就会变，硬编码整数只会变成新的腐烂点。
    """
    index = load_enmax_index()
    values = enmax_for(["Si", "O"], index)
    assert values["Si"] == pytest.approx(245.345, abs=0.01)
    assert values["O"] == pytest.approx(400.0, abs=0.01)
    assert default_variants(["Fe"], index) == {"Fe": "Fe_pv"}
    # 带电缺陷要用 ZVAL（价电子数），缺失必须报错而不是猜
    assert zval_for(["Si", "Al"], index) == {"Si": 4.0, "Al": 3.0}
    assert zval_for(["Fe"], index) == {"Fe": 14.0}  # Fe_pv 含 3p 半芯态，不是 8


def test_enmax_index_missing_element_raises():
    index = load_enmax_index()
    with pytest.raises(PotcarError):
        enmax_for(["Zz"], index)


def test_potcar_without_local_library_produces_manifest_only(si_material):
    """设计文档 §8.2：本地没有赝势库时只出清单，真实文件留在集群。"""
    result = render_potcar(
        list(si_material.elements),
        potcar_root=None,
        require_local=False,
    )
    assert result.text is None
    assert result.assembled_remotely is True
    assert result.combined_hash is None
    assert [entry.element for entry in result.entries] == ["Si"]


def test_potcar_require_local_fails_with_clear_message(si_material):
    with pytest.raises(PotcarError) as excinfo:
        render_potcar(list(si_material.elements), potcar_root="/nonexistent", require_local=True)
    assert "POTCAR_ROOT" in str(excinfo.value)
    assert "许可证" in str(excinfo.value)


def test_potcar_reads_enmax_from_real_format(tmp_path):
    potcar = tmp_path / "POTCAR"
    potcar.write_text(
        "  PAW_PBE Si 05Jan2001\n   8.00000000000000\n   ENMAX  =  245.345; ENMIN  =  184.009 eV\n",
        encoding="utf-8",
    )
    assert read_enmax_from_potcar(potcar.read_text(encoding="utf-8")) == pytest.approx(245.345)


def test_write_enmax_index_records_hash_only(tmp_path):
    from assayer.engines.vasp.potcar import write_enmax_index

    root = tmp_path / "pot"
    (root / "PAW_PBE" / "Si").mkdir(parents=True)
    (root / "PAW_PBE" / "Si" / "POTCAR").write_text(
        "  PAW_PBE Si 05Jan2001\n   ENMAX  =  245.345; ENMIN  =  184.009 eV\n",
        encoding="utf-8",
    )
    target = write_enmax_index(root, tmp_path / "index.yaml")
    text = target.read_text(encoding="utf-8")
    assert "Si" in text
    assert "245.345" in text
    # 只写索引与哈希：不得包含赝势正文的特征串
    assert "PAW_PBE Si 05Jan2001" not in text


# ---------------------------------------------------------------------------
# 校验器：encut_sufficiency（P0-05 的拦截验收）
# ---------------------------------------------------------------------------


def _context(material, parameters, *, render_doc=None, enmax=None):
    return ValidationContext(
        material=material,
        parameters=parameters,
        render_doc=render_doc,
        enmax={"Si": 245.0} if enmax is None else enmax,
        kpoint_density_target=None,
    )


def test_encut_below_enmax_is_blocked(si_material):
    """P0-05 验收：ENCUT 低于 ENMAX 时被拦截（Severity.ERROR）。"""
    diagnostics = validate_encut_sufficiency(_context(si_material, {"ENCUT": 200, "ISIF": 3}))
    assert diagnostics
    assert diagnostics[0].severity is Severity.ERROR
    assert "低于赝势推荐值" in diagnostics[0].message


def test_encut_above_enmax_passes(si_material):
    diagnostics = validate_encut_sufficiency(_context(si_material, {"ENCUT": 400, "ISIF": 3}))
    assert not any(d.severity is Severity.ERROR for d in diagnostics)


def test_encut_relaxation_margin_warns_between_enmax_and_1_3x(si_material):
    diagnostics = validate_encut_sufficiency(_context(si_material, {"ENCUT": 260, "ISIF": 3}))
    assert any(d.code == "encut_relax_margin" for d in diagnostics)
    assert all(d.severity is not Severity.ERROR for d in diagnostics)


def test_encut_unresolved_auto_is_blocked(si_material):
    diagnostics = validate_encut_sufficiency(_context(si_material, {"ENCUT": "auto"}))
    assert diagnostics[0].code == "encut_unresolved"
    assert diagnostics[0].severity is Severity.ERROR


def test_encut_without_enmax_data_warns_not_passes(si_material):
    diagnostics = validate_encut_sufficiency(_context(si_material, {"ENCUT": 300}, enmax={}))
    assert diagnostics
    assert diagnostics[0].severity is Severity.WARNING
    assert diagnostics[0].code == "encut_no_enmax_reference"


# ---------------------------------------------------------------------------
# 校验器：kpoint_density
# ---------------------------------------------------------------------------


def test_kpoint_density_flags_coarse_grid(si_material):
    context = ValidationContext(
        material=si_material,
        parameters={"kpoints_density": 40},
        render_doc={
            "files": [
                {
                    "filename": "KPOINTS",
                    "sections": [
                        {
                            "kind": "kpoints",
                            "payload": {"scheme": "auto_density", "grid": [1, 1, 1], "density": 5},
                        }
                    ],
                }
            ]
        },
        kpoint_density_target=40,
    )
    diagnostics = validate_kpoint_density(context)
    assert diagnostics
    assert diagnostics[0].code == "kpoint_density"


def test_kpoint_density_accepts_dense_grid(si_material):
    context = ValidationContext(
        material=si_material,
        parameters={"kpoints_density": 40},
        render_doc={
            "files": [
                {
                    "filename": "KPOINTS",
                    "sections": [
                        {
                            "kind": "kpoints",
                            "payload": {
                                "scheme": "auto_density",
                                "grid": [24, 24, 24],
                                "density": 40,
                            },
                        }
                    ],
                }
            ]
        },
        kpoint_density_target=40,
    )
    assert validate_kpoint_density(context) == []


def test_kpoint_density_skips_line_mode(si_material):
    context = ValidationContext(
        material=si_material,
        parameters={},
        render_doc={
            "files": [
                {
                    "filename": "KPOINTS",
                    "sections": [{"kind": "kpoints", "payload": {"scheme": "line"}}],
                }
            ]
        },
        kpoint_density_target=40,
    )
    assert validate_kpoint_density(context) == []


# ---------------------------------------------------------------------------
# 适配器级：四个文件都渲染出来
# ---------------------------------------------------------------------------


def test_adapter_renders_four_vasp_files(context, si_material):
    """P0-05 验收：渲染出 INCAR/POSCAR/KPOINTS/POTCAR 四文件。"""
    from assayer.cli.context import build_context  # noqa: F401 - 文档化组合根
    from assayer.engines.vasp.adapter import VaspAdapter

    adapter = VaspAdapter(potcar_root=None, require_local_potcar=False)
    step = PlanStep(
        id="Si2/opt:relax_ions",
        recipe_id="structure_optimization",
        recipe_version="1.0.0",
        step_name="relax_ions",
        engine="vasp",
        resolved_parameters={},
    )
    parameters = adapter.resolve_parameters(
        {"ENCUT": "auto", "ISPIN": 2, "kpoints_scheme": "auto_density", "kpoints_density": 40},
        si_material,
        step_name="relax_ions",
    )
    assert parameters["ENCUT"] >= 245
    step.resolved_parameters = parameters
    step.extra["render_doc"] = {
        "schema": "assayer.render_doc/1",
        "engine": "vasp",
        "step_name": "relax_ions",
        "parameters": parameters,
        "material": si_material,
        "files": [
            {"filename": "INCAR", "sections": [{"kind": "incar", "payload": {"parameters": {}}}]},
            {
                "filename": "KPOINTS",
                "sections": [{"kind": "kpoints", "payload": {"scheme": "auto_density"}}],
            },
            {"filename": "POSCAR", "sections": [{"kind": "poscar", "payload": {}}]},
            {"filename": "POTCAR", "sections": [{"kind": "potcar", "payload": {}}]},
        ],
    }
    output = adapter.render(
        step,
        ValidationContext(material=si_material, step=step, parameters=parameters),
    )
    assert {"INCAR", "POSCAR", "KPOINTS"} <= set(output.files)
    assert "POTCAR.manifest.json" in output.files
    assert all(output.hashes.values())


def test_adapter_resolves_spin_from_material(si_poscar):
    from assayer.engines.vasp.adapter import VaspAdapter

    adapter = VaspAdapter(potcar_root=None, require_local_potcar=False)
    nonmagnetic = MaterialSpec.from_poscar(str(si_poscar))
    magnetic = MaterialSpec.from_poscar(str(si_poscar), magnetic=True, magnetic_moments={"Si": 1.0})
    assert adapter.resolve_parameters({}, nonmagnetic)["ISPIN"] == 1
    resolved = adapter.resolve_parameters({}, magnetic)
    assert resolved["ISPIN"] == 2
    assert resolved["MAGMOM"] == [1.0, 1.0]


def test_adapter_maps_dispersion_to_ivdw(si_material):
    from assayer.engines.vasp.adapter import VaspAdapter

    adapter = VaspAdapter(potcar_root=None, require_local_potcar=False)
    assert adapter.resolve_parameters({"dispersion": "D3"}, si_material)["IVDW"] == 11
    assert adapter.resolve_parameters({"dispersion": "D4"}, si_material)["IVDW"] == 13
    with pytest.raises(IncarValidationError):
        adapter.resolve_parameters({"dispersion": "magic"}, si_material)


def test_adapter_spin_orbit_sets_lsorbit(si_material):
    from assayer.engines.vasp.adapter import VaspAdapter

    adapter = VaspAdapter(potcar_root=None, require_local_potcar=False)
    resolved = adapter.resolve_parameters({"spin_orbit": True}, si_material)
    assert resolved["LSORBIT"] is True
    assert resolved["ISPIN"] == 2


def test_poscar_selective_dynamics_from_site_properties(si_poscar):
    material = MaterialSpec.from_poscar(str(si_poscar))
    for site in material.structure:
        site.properties["selective_dynamics"] = [True, True, False]
    result = render_poscar(material)
    assert result.selective_dynamics is True
    assert "Selective dynamics" in result.text


def test_magnetic_order_enum_used_in_poscar(si_poscar):
    material = MaterialSpec.from_poscar(
        str(si_poscar), magnetic=True, magnetic_order=MagneticOrder.FM
    )
    assert render_poscar(material).magnetic_moments == [0.0, 0.0]
