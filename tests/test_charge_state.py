"""带电缺陷的"可运行性"判据（任务 P3-02）。

这组测试盯的是三件**不当心就会静默错**的事：

1. **配方选择**：完整晶体 / 中性缺陷 / 带电缺陷必须各走各的配方。以前
   ``charge_state: +1`` 会让 ``defect_charged`` 与 ``formation_energy`` 打平手、
   要求 ``--select recipe=``；而 ``charge_state`` 未声明时两者都无法区分。
2. **NELECT**：带电就是"增删电子"。不给 NELECT，VASP 永远算中性体系——形成能
   照样有数。这里钉住 ``NELECT = Σ n·ZVAL − q``（ZVAL 是**赝势**的价电子数：
   Ni_pv=16、Fe_pv=14，不是周期表的主族价电子数）。
3. **POTCAR 清单**：远端拼装只认清单里的相对路径。清单缺字段时退化成"按元素名猜
   变体"，会把 ``Fe_pv`` 换成一字之差的 ``Fe``（2026-11-22 在真实作业的 POTCAR
   抬头里抓到过：清单写 Fe_pv，实际 ZVAL=8 的裸 Fe）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from assayer.engines.vasp.adapter import VaspAdapter
from assayer.engines.vasp.incar import IncarValidationError
from assayer.engines.vasp.potcar import load_enmax_index, render_potcar
from assayer.models.material import Dimensionality, MaterialSpec, Metallicity
from assayer.registry.registry import default_registry

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SI2 = FIXTURES / "structures" / "Si2.POSCAR"


def _si(charge_state: int | None = None) -> MaterialSpec:
    return MaterialSpec.from_poscar(
        str(SI2), metallicity=Metallicity.SEMICONDUCTOR, charge_state=charge_state
    )


def _applicable(recipe_id: str, material: MaterialSpec) -> bool:
    registry = default_registry()
    recipe = next(item for item in registry.all() if item.id == recipe_id)
    return registry.explain_exclusion(recipe, material, engine="vasp") == []


# ---------------------------------------------------------------------------
# 配方选择：三条路互斥
# ---------------------------------------------------------------------------


def test_perfect_crystal_goes_to_formation_energy():
    material = _si(None)
    assert _applicable("formation_energy", material)
    assert not _applicable("defect_neutral", material)
    assert not _applicable("defect_charged", material)
    # 板层配方也不该抢：它要求 2D
    assert not _applicable("surface_energy", material)


def test_neutral_defect_goes_to_defect_neutral():
    material = _si(0)
    assert _applicable("defect_neutral", material)
    assert not _applicable("formation_energy", material)
    assert not _applicable("defect_charged", material)


def test_charged_defect_goes_to_defect_charged():
    material = _si(1)
    assert _applicable("defect_charged", material)
    assert not _applicable("formation_energy", material)
    assert not _applicable("defect_neutral", material)


def test_exclusion_reason_mentions_the_condition():
    """淘汰原因要能让用户看懂"为什么不选我"，而不是只说"不适用"。"""
    registry = default_registry()
    recipe = next(item for item in registry.all() if item.id == "formation_energy")
    reasons = registry.explain_exclusion(recipe, _si(1), engine="vasp")
    assert reasons
    assert reasons[0]["rule"] == "condition_not_met"
    assert "charge_state_declared" in str(reasons[0]["field"])


def test_slab_recipe_requires_two_dimensionality():
    slab = MaterialSpec.from_poscar(
        str(SI2),
        dimensionality=Dimensionality.LAYER_2D,
        metallicity=Metallicity.SEMICONDUCTOR,
    )
    assert _applicable("surface_energy", slab)


# ---------------------------------------------------------------------------
# NELECT = Σ n·ZVAL − q
# ---------------------------------------------------------------------------


def test_charged_defect_resolves_nelect_from_zval():
    adapter = VaspAdapter()
    resolved = adapter.resolve_parameters({"NELECT": "auto"}, _si(1))
    # Si2：2 × ZVAL(Si)=4 = 8，q=+1 ⇒ 7
    assert resolved["NELECT"] == pytest.approx(7.0)
    resolved = adapter.resolve_parameters({"NELECT": "auto"}, _si(-1))
    assert resolved["NELECT"] == pytest.approx(9.0)
    resolved = adapter.resolve_parameters({"NELECT": "auto"}, _si(0))
    assert resolved["NELECT"] == pytest.approx(8.0)


def test_perfect_crystal_has_no_nelect():
    adapter = VaspAdapter()
    resolved = adapter.resolve_parameters({"NELECT": "auto"}, _si(None))
    assert "NELECT" not in resolved
    # 显式给了数值就照用（用户自己的账）
    explicit = adapter.resolve_parameters({"NELECT": 6}, _si(None))
    assert explicit["NELECT"] == 6


def test_explicit_nelect_is_not_overwritten():
    adapter = VaspAdapter()
    resolved = adapter.resolve_parameters({"NELECT": 5.5}, _si(1))
    assert resolved["NELECT"] == 5.5


def test_nelect_missing_zval_raises_with_actionable_message(monkeypatch):
    """ZVAL 缺失时必须报错（而不是按主族价电子数猜）。"""
    import assayer.engines.vasp.adapter as adapter_module

    def _boom(elements, index):
        raise adapter_module.PotcarError(f"索引里缺少元素 {elements} 的 ZVAL")

    monkeypatch.setattr(adapter_module, "zval_for", _boom)
    adapter = VaspAdapter()
    with pytest.raises(IncarValidationError, match="ZVAL"):
        adapter.resolve_parameters({"NELECT": "auto"}, _si(1))


# ---------------------------------------------------------------------------
# 偶极修正：语义参数 → LDIPOL/IDIPOL
# ---------------------------------------------------------------------------


def test_bulk_charged_cell_rejects_dipole_correction():
    """体相带电超胞靠 VASP 的自动背景电荷；LDIPOL 在体相里没有物理意义。"""
    adapter = VaspAdapter()
    with pytest.raises(IncarValidationError, match="dipole_correction"):
        adapter.resolve_parameters({"dipole_correction": True}, _si(1))


def test_slab_gets_ldipol_along_the_vacuum_axis():
    from pymatgen.core import Lattice, Structure

    slab = Structure(
        Lattice.orthorhombic(3.0, 3.0, 25.0),
        ["Si", "Si"],
        [[0.0, 0.0, 0.02], [0.0, 0.0, 0.08]],
    )
    material = MaterialSpec(
        structure=slab,
        dimensionality=Dimensionality.LAYER_2D,
        metallicity=Metallicity.SEMICONDUCTOR,
    )
    adapter = VaspAdapter()
    resolved = adapter.resolve_parameters({"dipole_correction": True}, material)
    assert resolved["LDIPOL"] is True
    assert resolved["IDIPOL"] == 3  # 真空在 c 轴


# ---------------------------------------------------------------------------
# POTCAR 清单与远端拼装
# ---------------------------------------------------------------------------


def test_remote_manifest_carries_posix_relative_path():
    # 根目录**故意不存在**且写成 POSIX 形式：本用例只验"本地没有赝势库时的远端清单"，
    # 不能依赖本机恰好有没有 /opt/vasp/6.5.0/pot——那会让用例在装了 VASP 的
    # 机器上失败（2026-12-05 在 test-host 上演练时实测：同一份代码在 GitHub CI 绿、在集群节点红）。
    index = load_enmax_index()
    result = render_potcar(
        ["Fe"],
        potcar_root="/nonexistent/assayer-pot",
        index=index,
        require_local=False,
    )
    entry = result.entries[0]
    assert entry.variant == "Fe_pv"
    assert entry.relative_path == "PAW_PBE/Fe_pv/POTCAR"
    assert "\\" not in entry.path
    manifest = result.manifest
    assert manifest["entries"][0]["relative_path"] == "PAW_PBE/Fe_pv/POTCAR"


def test_local_library_uses_the_index_family_not_the_alphabetically_first(tmp_path):
    """库根下同名变体散在多个家族里：必须按索引 source 取 PAW_PBE。

    PAW_LDA / PAW_PBE / PAW_PW91 里都可能有 Fe_pv；按目录名排序第一个是 PAW_LDA
    （错泛函），而 VASP 不会因此报错——这是最典型的"算了但算错"。
    """
    root = tmp_path / "pot"
    for family, zval in (("PAW_LDA", 10.0), ("PAW_PBE", 14.0), ("PAW_PW91", 8.0)):
        entry = root / family / "Fe_pv"
        entry.mkdir(parents=True)
        (entry / "POTCAR").write_text(
            f"  {family} Fe_pv\n   ZVAL = {zval:.3f}\n   ENMAX = 293.238; ENMIN = 219.928 eV\n",
            encoding="utf-8",
        )
    result = render_potcar(["Fe"], potcar_root=str(root), index=load_enmax_index())
    chosen = Path(result.entries[0].path).as_posix()
    assert chosen == (root / "PAW_PBE" / "Fe_pv" / "POTCAR").as_posix()
    assert result.text is not None
    assert result.text.startswith("  PAW_PBE Fe_pv")


def _run_assembly(tmp_path: Path, monkeypatch, manifest_entries: list[dict]) -> str:
    """在临时目录里**原地执行**远端拼装程序（不 spawn 子进程，避免沙箱管道限制）。"""
    from assayer.platforms.potcar_assembly import potcar_assembly_program

    root = tmp_path / "pot"
    for entry in manifest_entries:
        relative = entry.get("relative_path") or f"PAW_PBE/{entry.get('variant')}/POTCAR"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"  PAW_PBE {entry['element']}\n   ZVAL = 4.0\n", encoding="utf-8")
    (tmp_path / "POTCAR.manifest.json").write_text(
        json.dumps(
            {
                "schema": "assayer.potcar_manifest/1",
                "potcar_root": str(root),
                "entries": manifest_entries,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("POTCAR_ROOT", str(root))
    program = potcar_assembly_program()
    exec(compile(program, "<potcar_assembly>", "exec"), {"__name__": "__main__"})
    return (tmp_path / "POTCAR").read_text(encoding="utf-8")


def test_assembly_uses_relative_path(tmp_path, monkeypatch):
    text = _run_assembly(
        tmp_path,
        monkeypatch,
        [{"element": "Si", "variant": "Si", "relative_path": "PAW_PBE/Si/POTCAR"}],
    )
    assert "PAW_PBE Si" in text


def test_assembly_falls_back_to_variant_not_element(tmp_path, monkeypatch):
    """清单只有 variant 时必须用它：``Fe_pv`` → ``PAW_PBE/Fe_pv/POTCAR``。

    这是真实事故的回归：旧实现在缺 ``relative_path`` 时按**元素名**拼路径，
    于是 ``Fe_pv`` 被换成了 ``Fe``，作业照常收敛、POTCAR 却不一样。
    """
    text = _run_assembly(
        tmp_path,
        monkeypatch,
        [{"element": "Ni", "variant": "Ni_pv"}],
    )
    assert "PAW_PBE Ni" in text


def test_assembly_fails_loudly_when_variant_path_missing(tmp_path, monkeypatch):
    from assayer.platforms.potcar_assembly import potcar_assembly_program

    (tmp_path / "POTCAR.manifest.json").write_text(
        json.dumps(
            {
                "schema": "assayer.potcar_manifest/1",
                "potcar_root": str(tmp_path / "nope"),
                "entries": [{"element": "Si", "variant": "Si_sv"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("POTCAR_ROOT", str(tmp_path / "nope"))
    with pytest.raises(SystemExit) as excinfo:
        exec(
            compile(potcar_assembly_program(), "<potcar_assembly>", "exec"),
            {"__name__": "__main__"},
        )
    assert excinfo.value.code == 3
    status = (tmp_path / ".assayer_status").read_text(encoding="utf-8")
    assert "POTCAR_MISSING=" in status
    assert "EXIT_CODE=3" in status
