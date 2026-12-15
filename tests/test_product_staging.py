"""步骤间产物传递（P3-01 真实算例逼出来的缺口）。

真实链路在 test-host 上跑到 ``band_structure`` 时暴露的问题：

* ``band`` 步声明了 ``restart_from: {poscar: CONTCAR, chgcar: CHGCAR}``，但
  ``planner/dag.py`` 只接了"配方间"的产物绑定，"配方内"从未接进
  ``inputs_from``——于是 band 作业目录里没有 CHGCAR，``ICHARG=11`` 直接
  ``ERROR: charge density could not be read``；
* 更糟的是 VASP 会在读失败时留下一个 **0 字节 CHGCAR**，看起来"文件在那儿"。

这里把三件事钉住：DAG 接线、脚本里的等待/复制块、以及"缺产物必须明确失败"。
"""

from __future__ import annotations

from pathlib import Path

from assayer.models.calc import CalcPolicy, CalcSpec, Request
from assayer.models.material import MaterialSpec
from assayer.planner.plan import Planner
from assayer.platforms.base import render_staging_script, staged_products


def _band_plan(context, si_poscar, *, platform: str = "local"):
    material = MaterialSpec.from_poscar(str(si_poscar))
    request = Request(
        material=material,
        calculations=[
            CalcSpec(
                calculation_type="electronic_structure",
                requested_properties=["band_structure"],
                policy=CalcPolicy(select_recipe="band_structure"),
            )
        ],
        platform=platform,
    )
    return Planner(
        context.registry,
        context.platform(platform),
        context.engine("vasp", platform=platform),
    ).plan(request, request_id="staging-test")


def _step(plan, name: str):
    for step in plan.steps:
        if step.step_name == name:
            return step
    raise AssertionError(f"计划里没有 {name} 步：{[s.step_name for s in plan.steps]}")


def test_restart_from_is_wired_into_inputs_from(context, si_poscar):
    """band 步的 CHGCAR/CONTCAR 必须指到同配方的 scf 步，否则下游拿不到断点。"""
    band = _step(_band_plan(context, si_poscar), "band")
    assert set(band.inputs_from) >= {"poscar", "chgcar"}
    chgcar_sources = band.inputs_from["chgcar"]
    assert chgcar_sources == ["Si/band_structure:scf:CHGCAR"]
    assert band.inputs_from["poscar"] == ["Si/band_structure:scf:CONTCAR"]


def test_staged_products_map_semantic_names_to_filenames(context, si_poscar):
    band = _step(_band_plan(context, si_poscar), "band")
    pairs = {(item.upstream_step, item.product, item.local_name) for item in staged_products(band)}
    assert ("Si_band_structure_scf", "CHGCAR", "CHGCAR") in pairs
    # 语义名 poscar，落到 POSCAR；上游用**目录名**（step_dir_name(step.id)），
    # 否则两个配方里的同名步骤会互相覆盖
    assert ("Si_band_structure_scf", "CONTCAR", "POSCAR") in pairs
    # OUTCAR/vasprun 这类"产物"不该在作业之间搬运
    assert all(item.product not in {"OUTCAR", "vasprun.xml"} for item in staged_products(band))


def test_local_run_script_waits_for_upstream_and_copies(context, si_poscar, submit_script):
    band = _step(_band_plan(context, si_poscar), "band")
    script, _files = submit_script(context, "local", band)
    assert "上游产物就位" in script
    assert 'assayer_stage_product "Si_band_structure_scf" "CHGCAR" "CHGCAR"' in script
    assert 'assayer_stage_product "Si_band_structure_scf" "CONTCAR" "POSCAR"' in script
    # 缺产物/上游未收敛必须显式失败并以 4 退出，而不是拿空文件开跑
    assert "STAGING_FAILED=" in script
    assert "exit 4" in script


def test_first_step_has_no_staging_block(context, si_poscar, submit_script):
    relax = _step(_band_plan(context, si_poscar), "relax_ions")
    assert staged_products(relax) == []
    assert render_staging_script(relax) == []
    script, _files = submit_script(context, "local", relax)
    assert "上游产物就位" not in script


def test_slurm_script_contains_the_same_staging_block(context, si_poscar, submit_script):
    band = _step(_band_plan(context, si_poscar, platform="generic_slurm"), "band")
    script, _files = submit_script(context, "generic_slurm", band)
    assert "ASSAYER_STAGE_TIMEOUT" in script
    assert 'assayer_stage_product "Si_band_structure_scf" "CHGCAR" "CHGCAR"' in script
    # 静态计算的收敛判据也要在 SLURM 脚本里（否则静态 SCF 永远 CONVERGED=0）。
    # P5-01 起它来自**引擎的运行规范**（renderc 出的 assayer.job.json），而不是
    # 平台模板里写死的 VASP 片段。
    assert "NSW[[:space:]]*=[[:space:]]*0" in script


def test_remote_dir_is_keyed_by_step_id_not_step_name(context):
    """同名步骤（两个配方各有 relax_ions）必须落到**不同**远端目录。

    真实事故（2026-11-22，Al 的 P3-02 请求）：`formation_energy` 新增了自己的
    relax_ions/relax_cell，与依赖的 `structure_optimization` 同名；按 step_name
    建远端目录会让两个作业写同一个目录，下游拿到别人的 CONTCAR，而两边都"成功"。
    """
    from assayer.cli.commands.submit import remote_dir_for
    from assayer.models.calc import CalcPolicy, CalcSpec, Request
    from assayer.models.material import MaterialSpec
    from assayer.planner.plan import Planner

    material = MaterialSpec.from_poscar(
        str(Path(__file__).resolve().parent / "fixtures" / "structures" / "Al1.POSCAR")
    )
    request = Request(
        material=material,
        calculations=[
            CalcSpec(
                calculation_type="stability",
                requested_properties=["formation_energy"],
                policy=CalcPolicy(select_recipe="formation_energy"),
            )
        ],
        platform="local",
    )
    plan = Planner(
        context.registry, context.platform("local"), context.engine("vasp", platform="local")
    ).plan(request, request_id="dir-test")
    spec = context.platform("local")
    relax_steps = [step for step in plan.steps if step.step_name == "relax_ions"]
    assert len(relax_steps) == 2, [step.id for step in plan.steps]
    directories = {remote_dir_for(spec, plan.request_id, step) for step in relax_steps}
    assert len(directories) == 2, f"同名步骤共用远端目录：{directories}"
    # 目录名里带配方，出问题时一眼能看出是哪个作业
    assert all("relax_ions" in name for name in directories)
    assert any("formation_energy" in name for name in directories)
    assert any("structure_optimization" in name for name in directories)
