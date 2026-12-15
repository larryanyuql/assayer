"""QE 两步链：上游结构写回 ``qe.in``（P5-04 修 P5-01 的缺陷）。

**缺陷是什么**：`structure_optimization` 在 VASP 上是"先弛豫离子、再放开晶胞"，
第二步读上游的 ``CONTCAR``；QE 移植过来时只写了 ``depends_on_step``，没写
``restart_from`` ⇒ 没有 ``inputs_from`` ⇒ 平台既没有就位等待块、也没有调度器依赖,
**两步并行跑，第二步从原始构型起算**（2026-12-04 容器真跑时两个作业的
``STARTED_AT`` 只差 1 秒，才被发现）。

而且"照 VASP 那样拷个 POSCAR"解决不了：QE 的几何**内联**在 ``qe.in`` 的
``ATOMIC_POSITIONS``/``CELL_PARAMETERS`` 里，没有任何文件能被 ``pw.x`` 直接读。
所以修法分两半：

1. 配方声明 ``restart_from: {structure: pw.out}`` ⇒ 平台生成"等上游成功 + 把 pw.out
   拷成 ``ASSAYER_STRUCTURE``"的就位块；
2. 引擎在运行规范里声明 ``prepare: [geometry]`` + 一段自包含程序 ⇒ 平台在跑
   ``pw.x`` 之前把它执行掉，把 ``Begin final coordinates`` 里的晶格与坐标写回本步
   ``qe.in``。

这组用例分别钉住这两半，以及"VASP 那条链一个字节没变"。
"""

from __future__ import annotations

import subprocess
import sys

import pytest
from pydantic import ValidationError

from assayer.cli.common import files_from_render_output, render_step
from assayer.engines.plugins.qe.geometry import geometry_patch_program
from assayer.models.calc import CalcSpec, Request
from assayer.models.jobspec import GeometryPatch, JobSpec, job_spec_from_files
from assayer.models.material import MaterialSpec
from assayer.models.plan import STAGED_INPUT_FILENAMES
from assayer.planner.plan import Planner
from assayer.platforms.base import prepare_lines, staged_products, step_dir_name
from assayer.platforms.registry import create_adapter
from fake_remote import FakeTransport

#: 真实 ``pw.out`` 的尾部（2026-12-04 ``Si-c64d21f5`` 的 relax_ions，QE 7.6）。
#: 只留 "Begin final coordinates" 那一段，其余无关。
REAL_RELAX_TAIL = """\
     End of BFGS Geometry Optimization

     Final energy             =     -22.8398161018 Ry
Begin final coordinates

ATOMIC_POSITIONS (crystal)
Si               0.0000000000        0.0000000000        0.0000000000
Si               0.2500000000        0.2500000000        0.2500000000
End final coordinates
"""

#: ``vc-relax`` 的尾部多一个 CELL_PARAMETERS（同一次真跑，relax_cell 那一步）。
REAL_VC_RELAX_TAIL = """\
     End of BFGS Geometry Optimization

     Final enthalpy           =     -22.8402143933 Ry

     File ./tmp/Si.bfgs deleted, as requested
Begin final coordinates
     new unit-cell volume =    276.02400 a.u.^3 (    40.90254 Ang^3 )
     density =      2.28040 g/cm^3

CELL_PARAMETERS (angstrom)
   0.000000000   2.734681493   2.734681493
   2.734681493   0.000000000   2.734681493
   2.734681493   2.734681493   0.000000000

ATOMIC_POSITIONS (crystal)
Si               0.0000000000       -0.0000000000       -0.0000000000
Si               0.2500000000        0.2500000000        0.2500000000
End final coordinates
"""

#: 渲染出来的 ``qe.in``（与 ``engines/plugins/qe/input.py`` 同形状，只留几何相关的卡）
RENDERED_INPUT = """\
&CONTROL
  calculation = 'vc-relax'
  prefix = 'Si'
/
&SYSTEM
  ibrav = 0
  nat = 2
  ntyp = 1
/
ATOMIC_SPECIES
  Si    28.0855  Si.pbe-n-rrkjus_psl.1.0.0.UPF
CELL_PARAMETERS angstrom
  0.000000000000 2.715000000000 2.715000000000
  2.715000000000 0.000000000000 2.715000000000
  2.715000000000 2.715000000000 0.000000000000
ATOMIC_POSITIONS crystal
  Si  0.000000000000 0.000000000000 0.000000000000
  Si  0.250000000000 0.250000000000 0.250000000000
K_POINTS automatic
  13 13 13 0 0 0
"""


def _plan(context, platform: str, si_poscar, *, request_id: str = "chain"):
    material = MaterialSpec.from_poscar(str(si_poscar))
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform=platform,
    )
    spec = context.platform(platform)
    plan = Planner(context.registry, spec, context.engine(spec.engine, platform=platform)).plan(
        request, request_id=request_id
    )
    return plan


def _render(context, platform: str, step, *, transport=None):
    spec = context.platform(platform)
    engine = context.engine(spec.engine, platform=platform)
    files = files_from_render_output(render_step(engine, step), step)
    adapter = create_adapter(spec, transport=transport)
    return adapter.render_submit_script(step, files=dict(files)), files, spec


def _run_program(tmp_path, source_text: str, input_text: str = RENDERED_INPUT):
    """像远端作业那样跑程序：``python3 - SOURCE INPUT < program``。"""
    (tmp_path / "pw.out").write_text(source_text, encoding="utf-8")
    (tmp_path / "qe.in").write_text(input_text, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-", "pw.out", "qe.in"],
        input=geometry_patch_program(),
        text=True,
        capture_output=True,
        cwd=tmp_path,
        check=False,
    )
    return result, (tmp_path / "qe.in").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1) 配方 + 平台：就位块真的出现了
# ---------------------------------------------------------------------------


def test_qe_relax_cell_stages_the_upstream_output(context, si_poscar):
    plan = _plan(context, "qe_local", si_poscar)
    relax_cell = plan.steps[1]
    relax_ions = plan.steps[0]

    staged = staged_products(relax_cell)

    assert [(item.upstream_step, item.product, item.local_name) for item in staged] == [
        (step_dir_name(relax_ions.id), "pw.out", "ASSAYER_STRUCTURE")
    ]
    assert relax_cell.inputs_from == {"structure": [f"{relax_ions.id}:pw.out"]}


def test_vasp_chain_is_not_affected(context, si_poscar):
    """VASP 走的是 ``poscar/wavecar`` 两条，而且**不该**出现 geometry 块。"""
    plan = _plan(context, "local", si_poscar)
    relax_cell = plan.steps[1]

    assert set(relax_cell.inputs_from) == {"poscar", "wavecar"}
    assert relax_cell.inputs_from["poscar"] == [f"{plan.steps[0].id}:CONTCAR"]

    script, files, _ = _render(context, "local", relax_cell)

    assert "ASSAYER_GEOMETRY" not in script
    assert job_spec_from_files(files).prepare == ["potcar"]


def test_qe_script_waits_for_upstream_then_patches_the_input(context, si_poscar):
    plan = _plan(context, "qe_local", si_poscar)
    script, _files, _spec = _render(context, "qe_local", plan.steps[1])

    # ① 就位块：等上游 EXIT_CODE/CONVERGED，再拷成 ASSAYER_STRUCTURE
    assert "assayer_stage_product" in script
    assert '"ASSAYER_STRUCTURE"' in script
    # ② 几何写回：在跑引擎**之前**
    assert "ASSAYER_GEOMETRY" in script
    assert "python3 - ASSAYER_STRUCTURE qe.in" in script
    assert script.index("ASSAYER_GEOMETRY") < script.index("$ASSAYER_LAUNCH $ASSAYER_EXEC")


def test_the_jinja_platforms_render_the_same_block(context, si_poscar):
    """SLURM 用的是共用的 ``_body.j2``：同一个 ``prepare_lines``，不能只在 local 上有。"""
    plan = _plan(context, "qe_local", si_poscar)
    step = plan.steps[1]
    engine = context.engine("qe", platform="qe_local")
    files = files_from_render_output(render_step(engine, step), step)

    # 借 generic_slurm 的模板，但把 QE 的可执行名补进去（平台与引擎本来就无关）
    base = context.platform("generic_slurm")
    env = base.env.model_copy(update={"executables": {**base.env.executables, "qe": "pw.x"}})
    adapter = create_adapter(base.model_copy(update={"env": env}))
    script = adapter.render_submit_script(step, files=dict(files))

    assert "assayer_stage_product" in script
    assert "python3 - ASSAYER_STRUCTURE qe.in" in script
    assert "STAGING_FAILED=geometry:patch-failed" in script


def test_qe_job_spec_declares_the_geometry_step(context, si_poscar):
    plan = _plan(context, "qe_local", si_poscar)
    engine = context.engine("qe", platform="qe_local")
    spec = engine.job_spec(plan.steps[1])

    assert spec.prepare == ["geometry"]
    assert spec.geometry is not None
    assert spec.geometry.source_file == STAGED_INPUT_FILENAMES["structure"]
    assert spec.geometry.input_file == "qe.in"
    assert "Begin final coordinates" in spec.geometry.program

    # 第一步没有上游结构可写回
    assert engine.job_spec(plan.steps[0]).geometry is None


def test_prepare_lines_puts_staging_before_geometry(context, si_poscar):
    plan = _plan(context, "qe_local", si_poscar)
    step = plan.steps[1]
    spec = context.engine("qe", platform="qe_local").job_spec(step)

    lines = prepare_lines(spec, step)
    text = "\n".join(lines)

    assert text.index("assayer_stage_product") < text.index("ASSAYER_GEOMETRY")


# ---------------------------------------------------------------------------
# 2) 程序本体：真跑一遍（子进程，与远端同一种调用方式）
# ---------------------------------------------------------------------------


def test_program_text_is_ascii_only():
    """程序是从**标准输入**喂给解释器的，源码默认编码取决于远端 locale。

    正文里只要有一个中文字符，``LANG=C`` 的机器上就直接
    ``SyntaxError: Non-UTF-8 code``——2026-12-04 在本机（中文 Windows，cp936）
    先暴露了一次。这条用例把它钉死。
    """
    program = geometry_patch_program()

    assert program.isascii(), [
        (number, line) for number, line in enumerate(program.splitlines(), 1) if not line.isascii()
    ]


def test_program_writes_the_relaxed_cell_and_positions(tmp_path):
    result, patched = _run_program(tmp_path, REAL_VC_RELAX_TAIL)

    assert result.returncode == 0, result.stderr
    assert "ASSAYER_GEOMETRY_OK cell=1 atoms=2" in result.stdout
    # 晶格换成了弛豫后的（2.734681493 而不是输入的 2.715）
    assert "CELL_PARAMETERS angstrom" in patched
    assert "2.734681493" in patched
    assert "2.715000000000" not in patched
    # 其余卡片一字不动
    assert "K_POINTS automatic" in patched
    assert "Si.pbe-n-rrkjus_psl.1.0.0.UPF" in patched
    assert patched.count("ATOMIC_POSITIONS") == 1
    assert patched.count("CELL_PARAMETERS") == 1


def test_program_keeps_the_cell_when_upstream_was_fixed_cell(tmp_path):
    """``relax``（固定晶胞）的上游没有 CELL_PARAMETERS：只换坐标，别把晶格删掉。"""
    result, patched = _run_program(tmp_path, REAL_RELAX_TAIL)

    assert result.returncode == 0, result.stderr
    assert "ASSAYER_GEOMETRY_OK cell=0 atoms=2" in result.stdout
    assert "2.715000000000" in patched  # 晶格保持本步输入的样子
    assert "0.2500000000" in patched  # 坐标来自上游（10 位小数，不是渲染时的 12 位）


@pytest.mark.parametrize(
    ("source", "marker"),
    [
        ("     no markers here\n", "no-final-coordinates"),
        ("Begin final coordinates\n\nEnd final coordinates\n", "no-atomic-positions"),
    ],
)
def test_program_fails_loudly(tmp_path, source, marker):
    """拿不到上游结构就**非零退出**：平台会把作业停在 4，绝不用原始构型继续算。"""
    result, _ = _run_program(tmp_path, source)

    assert result.returncode != 0
    assert marker in result.stderr


def test_program_fails_when_the_input_has_no_positions_card(tmp_path):
    broken = (
        RENDERED_INPUT.replace("ATOMIC_POSITIONS crystal\n", "")
        .replace("  Si  0.000000000000 0.000000000000 0.000000000000\n", "")
        .replace("  Si  0.250000000000 0.250000000000 0.250000000000\n", "")
    )
    result, _ = _run_program(tmp_path, REAL_RELAX_TAIL, broken)

    assert result.returncode != 0
    assert "target-has-no-atomic-positions" in result.stderr


# ---------------------------------------------------------------------------
# 3) 规范自洽：prepare 与 geometry 同进同出
# ---------------------------------------------------------------------------


def test_geometry_without_prepare_is_rejected():
    with pytest.raises(ValidationError, match="prepare 里没有 'geometry'"):
        JobSpec(
            prepare=[],
            geometry=GeometryPatch(source_file="X", input_file="qe.in", program="print(1)"),
        )


def test_prepare_geometry_without_patch_is_rejected():
    with pytest.raises(ValidationError, match="没有 geometry 段"):
        JobSpec(prepare=["geometry"])


# ---------------------------------------------------------------------------
# 4) 顺带修的坑：作业还在跑时 fetch 不许判死
# ---------------------------------------------------------------------------


def test_fetch_does_not_judge_a_still_running_job(context, tmp_path):
    """无调度器平台的 ``query()`` 只会说 UNKNOWN，**不能**拿它去判定。

    2026-12-04 真实撞到：扰动 Si2 的 vc-relax 跑了 7 分钟，在第 6 分钟时一次
    ``fetch`` 把它判成"未通过三源判定"并落 FAILED（终态，退不回来）。原因是
    ``_scheduler_state_for`` 在心跳还没有 ``EXIT_CODE=`` 时退回了"上次轮询的证据"
    ——那个字符串是 ``UNKNOWN``，非空、骗过了调用方的空串闸门。
    """
    from assayer.cli.commands.fetch import _scheduler_state_for
    from assayer.models.records import JobRecord
    from assayer.models.state import JobState
    from assayer.platforms.registry import create_adapter as _create

    root = tmp_path / "remote"
    (root / "runs" / "step1").mkdir(parents=True)
    (root / "runs" / "step1" / ".assayer_status").write_text(
        "STARTED_AT=2026-12-04T11:02:19Z\nSTAGED=a:pw.out->ASSAYER_STRUCTURE\n", encoding="utf-8"
    )
    adapter = _create(context.platform("local"), transport=FakeTransport(root))
    job = JobRecord(
        run_id="r",
        step_id="Si/x:relax_cell",
        state=JobState.QUEUED,
        remote_job_id="local-1",
        remote_dir="runs/step1",
        evidence={"scheduler_state": "UNKNOWN"},
    )

    state, note = _scheduler_state_for(adapter, job)

    assert state == "", "还在跑的作业不能给出任何调度器状态"
    assert "仍在运行" in note
