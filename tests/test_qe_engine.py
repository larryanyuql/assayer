"""P5-01：QE 适配器（插件位）的验收。

这份测试要同时钉住**两件事**，缺一不可：

1. **QE 能跑**：参数解析、输入渲染、作业脚本、三源判定、结果解析、端到端 fetch；
2. **加引擎没动核心**：``engines/plugins/qe`` 的 import 图里没有 ``selector/``
   ``planner/`` ``state/`` ``platforms/`` ``cli/`` ``analysis/``——这是设计文档 §13
   "新增引擎只落 ``engines/``"的可执行断言（``lint-imports`` 管真实导入图，
   这里再加一条"插件目录里也不许出现"的静态断言，防止有人绕道）。

样本口径见 ``tests/fixtures/qe/README.md``：``Si2_*`` 是**测试主机（占位名 ``test-host``）上
QE 7.6 的真实输出**（2026-12-03，``mpirun -np 4 pw.x``，6×6×6、40/320 Ry，见该 README 的
日期/命令/路径归一说明），
不再是手工构造的样本。解析器的断言仍然锚在真实量纲换算上（Ry→eV、Ry/bohr→eV/Å、kbar→GPa）。
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from rich.console import Console
from tests.fake_remote import FakeTransport

from assayer.engines.base import ValidationContext
from assayer.engines.plugins.qe.adapter import QEAdapter
from assayer.engines.plugins.qe.input import QEInputError, render_qe_input
from assayer.engines.plugins.qe.output import (
    RY_IN_EV,
    convergence_report_from_outputs,
    parse_pw_output,
    parse_qe_outputs,
)
from assayer.engines.plugins.qe.pseudos import PseudoEntry, pseudo_hash_for
from assayer.engines.registry import EngineNotAvailable, available_engines, create_engine
from assayer.models.calc import CalcSpec, Request
from assayer.models.material import Dimensionality, MaterialSpec, Metallicity
from assayer.models.render_doc import SectionKind
from assayer.planner.plan import Planner
from assayer.platforms.local.adapter import LocalAdapter

QE_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "qe"

#: fixture 里那次 vc-relax 的总能（Ry）与它换算成 eV 后的值
ENERGY_RY = -22.83838507
ENERGY_EV = ENERGY_RY * RY_IN_EV

#: 未收敛样本（nstep=3）的终态能量（Ry）：只用来核对"解析到了、但没被当成结果"
ENERGY_RY_NOT_CONVERGED = -22.83837859


# ---------------------------------------------------------------------------
# 插件位：注册、边界
# ---------------------------------------------------------------------------


def test_engine_registry_creates_qe_from_platform_config(context):
    from assayer.cli.context import build_context

    qe_context = build_context(platform="qe_local")
    engine = qe_context.engine("qe", platform="qe_local")

    assert isinstance(engine, QEAdapter)
    assert engine.name == "qe"
    assert engine.required_executables() == ["pw.x"]
    # 平台配置进了引擎：PSEUDO_ROOT 与截断能余量都来自 qe_local.yaml
    assert engine.pseudo_root == "/opt/qe-7.6/pseudo"
    assert engine.ecutwfc_factor == 1.2
    # 同一个平台上 vasp 与 qe 是两个独立的适配器实例（按 <引擎>@<平台> 缓存）
    assert qe_context.engine("qe", platform="qe_local") is engine
    assert {"qe", "vasp"} <= set(available_engines())


def test_unknown_engine_lists_what_exists(context):
    with pytest.raises(EngineNotAvailable) as excinfo:
        create_engine("cp2k", context.platform("local"))
    message = str(excinfo.value)
    assert "cp2k" in message and "qe" in message and "vasp" in message


def test_qe_plugin_does_not_import_core_packages():
    """插件目录的 import 图里不许出现 selector/planner/state/platforms/cli/analysis。

    ``lint-imports`` 按**真实导入图**判定（这是权威）；这条静态断言是补一道
    "符号都没出现"的闸门：它能在"import 了但没用到、被 lint 忽略"之前就报出来。
    """
    forbidden = {"selector", "planner", "state", "platforms", "cli", "analysis"}
    offenders: list[str] = []
    package = (
        Path(__file__).resolve().parent.parent / "src" / "assayer" / "engines" / "plugins" / "qe"
    )
    for path in sorted(package.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            for module in modules:
                parts = module.split(".")
                if len(parts) >= 2 and parts[0] == "assayer" and parts[1] in forbidden:
                    offenders.append(f"{path.name}: {module}")
    assert offenders == [], f"QE 插件依赖了核心包：{offenders}"


# ---------------------------------------------------------------------------
# 规划：同一份配方、换一个引擎
# ---------------------------------------------------------------------------


@pytest.fixture
def qe_plan(context):
    from assayer.cli.context import build_context

    qe_context = build_context(platform="qe_local")
    material = MaterialSpec.from_poscar(
        str(Path(__file__).resolve().parent / "fixtures" / "structures" / "Si2.POSCAR")
    )
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="qe_local",
    )
    engine = qe_context.engine("qe", platform="qe_local")
    plan = Planner(qe_context.registry, qe_context.platform("qe_local"), engine).plan(
        request, request_id="qe-plan"
    )
    return qe_context, plan


def test_qe_plan_uses_the_same_recipe_with_a_qe_render_document(qe_plan):
    _context, plan = qe_plan

    assert [step.step_name for step in plan.steps] == ["relax_ions", "relax_cell"]
    assert {step.engine for step in plan.steps} == {"qe"}
    assert not plan.blocking_diagnostics, [d.message for d in plan.blocking_diagnostics]

    first = plan.steps[0]
    render_doc = first.extra["render_doc"]
    assert render_doc["engine"] == "qe"
    assert [document["filename"] for document in render_doc["files"]] == ["qe.in"]
    kinds = {section["kind"] for section in render_doc["files"][0]["sections"]}
    assert {SectionKind.CONTROL.value, SectionKind.SYSTEM.value} <= kinds

    params = first.resolved_parameters
    assert params["calculation"] == "relax"
    assert params["executable"] == "qe"
    # 截断能由赝势索引 × 平台的 ecutwfc_factor 解析：
    # Si.pbe-n-rrkjus_psl.1.0.0.UPF 抬头 wfc_cutoff=43.74 Ry（真实库核对值）→ ×1.2 = 52.5 → 53
    assert params["ecutwfc"] == 53
    assert params["ecutrho"] == 424  # ceil(53 × max(8, 174.97/53))
    assert params["kpoints_grid"] == [13, 13, 13]
    # k 密度是**同一个公式**：与 VASP 侧的 effective_density 口径一致
    assert 39.0 <= params["kpoints_effective_density"] <= 41.0
    assert params["pseudo_files"] == {"Si": "Si.pbe-n-rrkjus_psl.1.0.0.UPF"}
    assert params["pseudopotential_hash"], "赝势哈希绝不能为空（否则换赝势会命中缓存）"


def test_qe_and_vasp_plans_have_different_cache_keys(context):
    """同一份材料/请求换引擎，cache_key 必须不同（否则 QE 的算例会命中 VASP 的缓存）。"""
    material = MaterialSpec.from_poscar(
        str(Path(__file__).resolve().parent / "fixtures" / "structures" / "Si2.POSCAR")
    )
    vasp_plan = Planner(
        context.registry, context.platform("local"), context.engine("vasp", platform="local")
    ).plan(
        Request(
            material=material,
            calculations=[CalcSpec(calculation_type="structure_optimization")],
            platform="local",
        ),
        request_id="vasp-plan",
    )

    from assayer.cli.context import build_context

    qe_context = build_context(platform="qe_local")
    qe_plan = Planner(
        qe_context.registry,
        qe_context.platform("qe_local"),
        qe_context.engine("qe", platform="qe_local"),
    ).plan(
        Request(
            material=material,
            calculations=[CalcSpec(calculation_type="structure_optimization")],
            platform="qe_local",
        ),
        request_id="qe-plan-2",
    )
    assert vasp_plan.steps[0].cache_key != qe_plan.steps[0].cache_key


# ---------------------------------------------------------------------------
# 渲染：qe.in 的每一段
# ---------------------------------------------------------------------------


def test_rendered_qe_input_carries_every_block_and_unit_conversion(qe_plan):
    context, plan = qe_plan
    engine = context.engine("qe", platform="qe_local")
    step = plan.steps[0]
    material = MaterialSpec.from_poscar(
        str(Path(__file__).resolve().parent / "fixtures" / "structures" / "Si2.POSCAR")
    )
    output = engine.render(
        step,
        ValidationContext(
            material=material,
            step=step,
            parameters=step.resolved_parameters,
            render_doc=step.extra["render_doc"],
        ),
    )
    text = output.files["qe.in"]
    assert isinstance(text, str)

    for block in ("&CONTROL", "&SYSTEM", "&ELECTRONS", "&IONS"):  # relax → 有 &IONS
        assert block in text
    assert "&CELL" not in text, "relax 不是 vc-relax：多一个 &CELL 会被 pw.x 拒绝"
    assert "calculation = 'relax'" in text
    assert "ecutwfc = 53" in text and "ecutrho = 424" in text
    # k 网格与位移：QE 的位移单位是半格（VASP 的 0.5 在这里是 1）
    assert "K_POINTS automatic\n  13 13 13 0 0 0" in text
    assert "ATOMIC_SPECIES\n  Si    28.0855  Si.pbe-n-rrkjus_psl.1.0.0.UPF" in text
    # 这个 POSCAR 没有声明 metallicity ⇒ 配方的金属/半导体 modifiers 都不命中，
    # 于是 occupations 落到默认 fixed（QE 对绝缘体的合理默认）
    assert "occupations = 'fixed'" in text
    # EDIFF（eV）→ conv_thr（Ry），EDIFFG=-0.01（eV/Å，负值=力判据）→ forc_conv_thr（Ry/bohr）
    # 注意用整行匹配：``forc_conv_thr`` 里也含 ``conv_thr`` 这个子串
    conv_thr = float(re.search(r"^  conv_thr = (\S+)$", text, re.M).group(1))
    assert conv_thr == pytest.approx(1e-6 / RY_IN_EV, rel=1e-6)
    forc = float(re.search(r"^  forc_conv_thr = (\S+)$", text, re.M).group(1))
    assert forc == pytest.approx(0.01 * 0.0388944, rel=1e-4)
    assert "nstep = 200" in text
    # 赝势目录来自平台配置（不是硬编码路径）
    assert "pseudo_dir = '/opt/qe-7.6/pseudo'" in text


def test_vc_relax_step_renders_ions_and_cell_blocks(qe_plan):
    context, plan = qe_plan
    engine = context.engine("qe", platform="qe_local")
    step = plan.steps[1]
    material = MaterialSpec.from_poscar(
        str(Path(__file__).resolve().parent / "fixtures" / "structures" / "Si2.POSCAR")
    )
    output = engine.render(
        step,
        ValidationContext(
            material=material,
            step=step,
            parameters=step.resolved_parameters,
            render_doc=step.extra["render_doc"],
        ),
    )
    text = output.files["qe.in"]
    assert isinstance(text, str)
    assert "calculation = 'vc-relax'" in text
    assert "&IONS" in text and "&CELL" in text
    assert "cell_dynamics = 'bfgs'" in text


#: QE 7.6 各 namelist 认的变量（``Modules/input_parameters.f90`` 的 ``NAMELIST`` 声明）。
#: 只列渲染器**可能**写到的那些；带下标的形式（``starting_magnetization(1)``、
#: ``Hubbard_U(1)``）比较前先去掉括号。
QE_NAMELIST_VARIABLES: dict[str, frozenset[str]] = {
    "CONTROL": frozenset(
        {
            "calculation",
            "prefix",
            "outdir",
            "pseudo_dir",
            "tprnfor",
            "tstress",
            "disk_io",
            "verbosity",
            "nstep",
            "forc_conv_thr",
            "etot_conv_thr",
            "max_seconds",
            "restart_mode",
        }
    ),
    "SYSTEM": frozenset(
        {
            "ibrav",
            "nat",
            "ntyp",
            "ecutwfc",
            "ecutrho",
            "occupations",
            "smearing",
            "degauss",
            "nspin",
            "starting_magnetization",
            "lda_plus_u",
            "lda_plus_u_kind",
            "U_projection_type",
            "Hubbard_U",
            "vdw_corr",
            "dftd3_version",
            "london_rcut",
            "tot_charge",
            "assume_isolated",
            "nbnd",
            "input_dft",
        }
    ),
    "ELECTRONS": frozenset(
        {
            "conv_thr",
            "mixing_beta",
            "mixing_mode",
            "electron_maxstep",
            "diagonalization",
            "startingpot",
            "startingwfc",
        }
    ),
    "IONS": frozenset(
        {"ion_dynamics", "ion_temperature", "delta_t", "ion_velocities", "ion_maxstep"}
    ),
    "CELL": frozenset({"cell_dynamics", "cell_dofree", "press", "press_conv_thr", "cell_factor"}),
}


def _namelist_variables(text: str) -> dict[str, list[str]]:
    """把渲染出的 ``qe.in`` 拆成 ``{namelist: [变量名, ...]}``（只认 ``&NAME`` … ``/`` 之间）。"""
    blocks: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("&"):
            current = stripped[1:].split()[0].upper()
            blocks[current] = []
        elif stripped == "/":
            current = None
        elif current and "=" in stripped:
            blocks[current].append(stripped.split("=", 1)[0].strip())
    return blocks


def test_rendered_namelists_only_use_variables_qe_knows(qe_plan):
    """**真跑撞出来的回归**：``nstep``/``forc_conv_thr`` 曾经被写进 ``&IONS``，
    QE 7.6 直接 ``Error in routine read_namelists: bad line in namelist &ions``
    退出（2026-12-03 第一次真提交，两个作业都 FAILED）。

    这类错误在离线渲染验收里**完全看不见**——文件长得对、字段也对，只是放错了
    namelist。所以这里按 7.6 的 ``NAMELIST`` 声明做白名单校验：渲染器只能写
    QE 认的变量名，写错位置会立刻红。
    """
    context, plan = qe_plan
    engine = context.engine("qe", platform="qe_local")
    material = MaterialSpec.from_poscar(
        str(Path(__file__).resolve().parent / "fixtures" / "structures" / "Si2.POSCAR")
    )
    for step in plan.steps:
        output = engine.render(
            step,
            ValidationContext(
                material=material,
                step=step,
                parameters=step.resolved_parameters,
                render_doc=step.extra["render_doc"],
            ),
        )
        text = output.files["qe.in"]
        assert isinstance(text, str)
        blocks = _namelist_variables(text)
        assert blocks, "没解析到任何 namelist"
        for name, variables in blocks.items():
            assert name in QE_NAMELIST_VARIABLES, f"未知 namelist &{name}"
            allowed = QE_NAMELIST_VARIABLES[name]
            unknown = [var for var in variables if var.split("(")[0] not in allowed]
            assert not unknown, f"&{name} 里出现 QE 不认的变量：{unknown}"

    # 具体到这一次：离子步数/力判据在 &CONTROL，&IONS 里只留动力学变量
    relax_blocks = _namelist_variables(
        engine.render(
            plan.steps[0],
            ValidationContext(
                material=material,
                step=plan.steps[0],
                parameters=plan.steps[0].resolved_parameters,
                render_doc=plan.steps[0].extra["render_doc"],
            ),
        ).files["qe.in"]
    )
    assert "nstep" in relax_blocks["CONTROL"]
    assert "forc_conv_thr" in relax_blocks["CONTROL"]
    assert relax_blocks["IONS"] == ["ion_dynamics"]


def test_qe_input_rejects_an_unresolved_cutoff(si_material):
    with pytest.raises(QEInputError, match="ecutwfc"):
        render_qe_input(
            {"calculation": "scf", "ecutwfc": "auto", "ecutrho": 100, "kpoints_grid": [4, 4, 4]},
            si_material,
            pseudos=[PseudoEntry(element="Si", name="Si.pbe-n-rrkjus_psl.1.0.0.UPF")],
        )


def test_qe_input_rejects_an_unknown_calculation(si_material):
    with pytest.raises(QEInputError, match="calculation"):
        render_qe_input(
            {"calculation": "geometry-optimization", "ecutwfc": 40, "ecutrho": 320},
            si_material,
            pseudos=[PseudoEntry(element="Si", name="Si.UPF")],
        )


def test_selective_dynamics_becomes_if_pos(si_material):
    result = render_qe_input(
        {
            "calculation": "relax",
            "ecutwfc": 40,
            "ecutrho": 320,
            "kpoints_grid": [4, 4, 4],
            "selective_dynamics": ["T T T", "F F F"],
        },
        si_material,
        pseudos=[PseudoEntry(element="Si", name="Si.UPF")],
    )
    # 只取 ATOMIC_POSITIONS 卡片之后的行（ATOMIC_SPECIES 里也有 "Si"）
    positions = result.text.split("ATOMIC_POSITIONS crystal", 1)[1]
    position_lines = [line for line in positions.splitlines() if line.strip().startswith("Si ")]
    assert position_lines[0].endswith("1 1 1"), position_lines[0]
    assert position_lines[1].endswith("0 0 0"), position_lines[1]


def test_qe_hubbard_values_are_converted_to_ry(qe_plan):
    """``hubbard_u``（eV，来自平台 U 表）→ ``Hubbard_U(i)``（Ry）。"""
    context, _plan = qe_plan
    engine = context.engine("qe", platform="qe_local")
    material = MaterialSpec.from_poscar(
        str(Path(__file__).resolve().parent / "fixtures" / "structures" / "Si2.POSCAR")
    )
    resolved = engine.resolve_parameters(
        {"functional": "PBE", "lda_u": True, "hubbard_u": {"Si": 2.0}, "kpoints_density": 40},
        material,
    )
    assert resolved["lda_plus_u"] is True
    assert resolved["hubbard_u_ry"] == [pytest.approx(2.0 / RY_IN_EV, rel=1e-6)]
    result = render_qe_input(
        resolved,
        material,
        pseudos=[PseudoEntry(element="Si", name="Si.UPF")],
    )
    assert "lda_plus_u = .true." in result.text
    assert "U_projection_type = 'ortho-atomic'" in result.text
    assert "Hubbard_U(1) = " in result.text


# ---------------------------------------------------------------------------
# 作业运行规范：平台照它生成脚本
# ---------------------------------------------------------------------------


def test_vasp_style_occupations_are_translated_to_qe(si_material):
    """共享 modifier 的 VASP 语义（ISMEAR/SIGMA）→ QE 的 occupations/smearing/degauss。

    这是"同一份配方喂两个引擎"的关键翻译：``sigma`` 是 eV，QE 的 ``degauss`` 是 Ry。
    """
    engine = QEAdapter()
    resolved = engine.resolve_parameters(
        {
            "functional": "PBE",
            "ismear": 0,
            "sigma": 0.05,
            "kpoints_density": 40,
        },
        si_material,
    )
    assert resolved["occupations"] == "smearing"
    assert resolved["smearing"] == "mv"
    assert resolved["degauss"] == pytest.approx(0.05 / RY_IN_EV, rel=1e-9)

    result = render_qe_input(
        resolved, si_material, pseudos=[PseudoEntry(element="Si", name="Si.UPF")]
    )
    assert "occupations = 'smearing'" in result.text
    assert "smearing = 'mv'" in result.text
    assert "degauss = " in result.text


def test_tetrahedra_is_downgraded_for_ionic_relaxation(si_material):
    """``ISMEAR=-5`` 在弛豫上会被降级为 smearing（QE 直接拒绝四面体弛豫）。"""
    engine = QEAdapter()
    resolved = engine.resolve_parameters(
        {"functional": "PBE", "ismear": -5, "calculation": "vc-relax", "kpoints_density": 40},
        si_material,
    )
    assert resolved["occupations"] == "smearing"
    # 静态计算保留四面体法
    static = engine.resolve_parameters(
        {"functional": "PBE", "ismear": -5, "calculation": "scf", "kpoints_density": 40},
        si_material,
    )
    assert static["occupations"] == "tetrahedra"


def test_dispersion_maps_to_qe_vdw_variables(si_material):
    """VASP 的 IVDW 编号与 QE 的 dftd3_version 是两套：不能照抄（P3-10 撞过）。"""
    engine = QEAdapter()
    d3bj = engine.resolve_parameters(
        {"functional": "PBE", "dispersion": "D3BJ", "kpoints_density": 40}, si_material
    )
    assert d3bj["vdw_corr"] == "grimme-d3"
    assert d3bj["dftd3_version"] == 4
    d3 = engine.resolve_parameters(
        {"functional": "PBE", "dispersion": "D3", "kpoints_density": 40}, si_material
    )
    assert d3["dftd3_version"] == 3


def test_qe_job_spec_drives_the_run_script(qe_plan):
    context, plan = qe_plan
    engine = context.engine("qe", platform="qe_local")
    step = plan.steps[0]
    material = MaterialSpec.from_poscar(
        str(Path(__file__).resolve().parent / "fixtures" / "structures" / "Si2.POSCAR")
    )
    files = dict(
        engine.render(
            step,
            ValidationContext(
                material=material,
                step=step,
                parameters=step.resolved_parameters,
                render_doc=step.extra["render_doc"],
            ),
        ).files
    )
    assert "assayer.job.json" in files

    script = context.platform_adapter("qe_local").render_submit_script(step, files=files)

    # 命令与输出文件来自运行规范（不是平台里写死的 vasp.out）
    assert 'ASSAYER_EXEC="pw.x"' in script
    assert "-in qe.in > pw.out 2>&1" in script
    # QE 的 UPF 由 pseudo_dir 直接引用：**没有** POTCAR 拼装块
    assert "POTCAR.manifest.json" not in script
    assert "ASSAYER_POTCAR_BLOCK" not in script
    # 收敛判据：静态按 SCF、弛豫按 bfgs converged（两条都写进脚本）
    assert "convergence has been achieved" in script
    assert "bfgs converged" in script
    assert 'echo "CONVERGED=$ASSAYER_CONVERGED"' in script
    # 版本探测与摘要落在 pw.out 上
    assert "Program" in script and "PWSCF" in script
    assert "ASSAYER_ENGINE=qe" in script
    assert "PSEUDO_ROOT" in script


def test_vasp_job_spec_still_asks_for_potcar_assembly(context, si_material):
    """对照：VASP 的运行规范里有 POTCAR 前置步骤，QE 没有——这就是"引擎知识回引擎"。"""
    from assayer.cli.common import files_from_render_output, render_step

    plan = Planner(
        context.registry, context.platform("local"), context.engine("vasp", platform="local")
    ).plan(
        Request(
            material=si_material,
            calculations=[CalcSpec(calculation_type="structure_optimization")],
            platform="local",
        ),
        request_id="vasp-spec",
    )
    files = files_from_render_output(
        render_step(context.engine("vasp", platform="local"), plan.steps[0]), plan.steps[0]
    )
    script = context.platform_adapter("local").render_submit_script(
        plan.steps[0], files=dict(files)
    )
    assert "ASSAYER_POTCAR_BLOCK" in script
    assert 'ASSAYER_EXEC="vasp_std"' in script
    assert "> vasp.out 2>&1" in script


def test_platform_refuses_to_guess_when_the_job_spec_is_missing(context, si_material):
    from assayer.platforms.base import PlatformError

    plan = Planner(
        context.registry, context.platform("local"), context.engine("vasp", platform="local")
    ).plan(
        Request(
            material=si_material,
            calculations=[CalcSpec(calculation_type="structure_optimization")],
            platform="local",
        ),
        request_id="no-spec",
    )
    with pytest.raises(PlatformError, match=r"assayer\.job\.json"):
        context.platform_adapter("local").render_submit_script(plan.steps[0])


# ---------------------------------------------------------------------------
# 输出解析与三源判定
# ---------------------------------------------------------------------------


def _read(name: str) -> str:
    return (QE_FIXTURES / name).read_text(encoding="utf-8")


def _outputs(
    stdout_name: str,
    *,
    status: str | None = None,
    scheduler: str | None = "COMPLETED",
    qe_in: str = "Si2_relax_converged.qe.in",
):
    outputs = {
        "pw.out": _read(stdout_name),
        "qe.in": _read(qe_in),
        ".assayer_status": status if status is not None else _read("Si2_ok.assayer_status"),
    }
    if scheduler is not None:
        outputs["scheduler_state"] = scheduler
    return outputs


def test_parse_pw_output_reads_energy_forces_stress_and_time():
    facts = parse_pw_output(_read("Si2_relax_converged.pw.out"))

    assert facts["version"] == "7.6"
    assert facts["completed"] is True
    assert facts["scf_converged"] is True and facts["scf_iterations"] == 5
    assert facts["bfgs_converged"] is True and facts["bfgs_steps"] == 3
    assert facts["energy_ry"] == pytest.approx(ENERGY_RY)
    assert facts["energy_ev"] == pytest.approx(ENERGY_EV, rel=1e-9)
    # 真实收敛末步的力是 0.000000（打印精度 8 位小数）
    assert facts["max_force_ev_per_ang"] == pytest.approx(0.0, abs=1e-6)
    assert facts["forces_count"] == 2
    assert facts["walltime_seconds"] == pytest.approx(4.84)
    assert facts["nkpts"] == 16
    # 应力：kbar → GPa（每行 6 个数，前 3 个是 Ry/bohr³）；末步 P = 0.01 kbar
    assert facts["stress_gpa"] == pytest.approx([0.001, 0.0, 0.0, 0.0, 0.001, 0.0, 0.0, 0.0, 0.001])
    assert facts["failure_markers"] == []


def test_walltime_with_minutes_is_parsed():
    """真实 7.6 的墙钟超过 1 分钟会印成 ``3m35.12s``——旧正则只认 ``[0-9.]+s``，
    于是长作业的 walltime 静默变成 None（这正是拿真实输出才暴露的那类缺陷）。"""
    text = "     PWSCF        :   3m12.14s CPU   3m35.12s WALL\n"
    facts = parse_pw_output(text)
    assert facts["walltime_seconds"] == pytest.approx(215.12)

    text_hours = "     PWSCF        :  1h 5m12.50s CPU  1h 7m 3.25s WALL\n"
    assert parse_pw_output(text_hours)["walltime_seconds"] == pytest.approx(4023.25)


def test_bfgs_steps_are_read_even_when_the_run_did_not_converge():
    """没有 ``bfgs converged`` 行时也要能说清"走了几步"（失败原因里要用），
    否则报告里只能写 ``已走 None 步``。"""
    facts = parse_pw_output(_read("Si2_relax_not_converged.pw.out"))
    assert facts["bfgs_converged"] is False
    assert facts["bfgs_steps"] == 2


def test_converged_relax_uses_three_sources():
    report = convergence_report_from_outputs(_outputs("Si2_relax_converged.pw.out"))
    assert report.converged is True
    assert report.is_cross_checked is True
    assert set(report.sources_used) == {"scheduler", "exit_code", "output"}
    assert "vc-relax" in report.reason


def test_relax_that_only_converged_electronically_is_not_converged():
    """**最关键的一条**：有 JOB DONE、有 "convergence has been achieved"，但没有
    ``bfgs converged`` —— 离子步没收敛，不许判成功（这正是静默失败那一类）。"""
    inputs = {"qe_in": "Si2_relax_not_converged.qe.in"}
    report = convergence_report_from_outputs(_outputs("Si2_relax_not_converged.pw.out", **inputs))
    result = parse_qe_outputs(
        _outputs("Si2_relax_not_converged.pw.out", **inputs),
        step_id="Si/structure_optimization:relax_ions",
    )
    assert report.converged is False
    assert "离子步未收敛" in report.reason
    # 走了几步要说清（真实未收敛输出里没有 ``bfgs converged`` 行）
    assert "已走 2 步" in report.reason
    assert result.converged is False
    # 未收敛不许带能量进结果库（全局判据 4）——即使解析器读到了能量
    assert result.energy_ev is None
    assert result.properties["energy_ry"] == pytest.approx(ENERGY_RY_NOT_CONVERGED)
    assert result.failure_reason


def test_engine_error_block_blocks_convergence():
    report = convergence_report_from_outputs(_outputs("Si2_error.pw.out", qe_in="Si2_error.qe.in"))
    assert report.converged is False
    assert "Error in routine" in report.reason
    assert "readpp" in report.reason


def test_missing_exit_code_or_scheduler_refuses_to_judge():
    no_status = convergence_report_from_outputs(_outputs("Si2_relax_converged.pw.out", status=""))
    assert no_status.converged is False
    assert "exit_code" in no_status.incomplete_sources

    no_scheduler = convergence_report_from_outputs(
        _outputs("Si2_relax_converged.pw.out", scheduler=None)
    )
    assert no_scheduler.converged is False
    assert "scheduler" in no_scheduler.incomplete_sources


def test_missing_job_done_marks_the_output_as_truncated():
    """被杀在半路：有能量行、有 SCF 收敛行，但没有 JOB DONE → 拒绝判定。"""
    truncated = _read("Si2_relax_converged.pw.out").split("   JOB DONE.")[0]
    outputs = {
        "pw.out": truncated,
        "qe.in": _read("Si2_relax_converged.qe.in"),
        ".assayer_status": _read("Si2_ok.assayer_status"),
        "scheduler_state": "COMPLETED",
    }
    report = convergence_report_from_outputs(outputs)
    assert report.converged is False
    assert "JOB DONE" in report.reason


def test_parse_qe_outputs_reports_provenance_and_properties():
    result = parse_qe_outputs(
        _outputs("Si2_relax_converged.pw.out"),
        step_id="Si/structure_optimization:relax_ions",
        cache_key="abc123",
    )
    assert result.step_id == "Si/structure_optimization:relax_ions"
    assert result.cache_key == "abc123"
    assert result.energy_ev == pytest.approx(ENERGY_EV, rel=1e-9)
    assert result.walltime_seconds == pytest.approx(4.84)
    assert result.provenance is not None and result.provenance.engine == "qe"
    assert result.provenance.engine_version == "7.6"
    assert result.properties["calculation"] == "vc-relax"
    assert result.properties["scf_converged"] is True


# ---------------------------------------------------------------------------
# 校验器（QE 特有 + 共享）
# ---------------------------------------------------------------------------


def _context_for(material: MaterialSpec, parameters: dict, step=None):
    return ValidationContext(
        material=material,
        step=step,
        parameters=parameters,
        pseudopotentials={"Si": "Si.pbe-n-rrkjus_psl.1.0.0.UPF"},
        kpoint_density_target=parameters.get("kpoints_density"),
    )


def test_ecutwfc_below_the_recommended_value_is_an_error(si_material):
    from assayer.engines.plugins.qe.validators import validate_ecutwfc_sufficiency

    context = _context_for(si_material, {"ecutwfc": 30.0, "pseudo_ecutwfc": 40.0, "ecutrho": 240})
    diagnostics = validate_ecutwfc_sufficiency(context)
    assert [d.code for d in diagnostics] == ["qe_ecutwfc_sufficiency"]
    assert diagnostics[0].severity.value == "error"


def test_metallic_fixed_occupations_is_an_error(si_material):
    from assayer.engines.plugins.qe.validators import validate_occupations_sanity

    metal = si_material.model_copy(update={"metallicity": Metallicity.METAL})
    context = _context_for(metal, {"occupations": "fixed"})
    codes = [d.code for d in validate_occupations_sanity(context)]
    assert "qe_metallic_fixed_occupations" in codes


def test_tetrahedra_with_ionic_relaxation_is_an_error(si_material):
    from assayer.engines.plugins.qe.validators import validate_occupations_sanity

    context = _context_for(si_material, {"occupations": "tetrahedra", "calculation": "vc-relax"})
    codes = [d.code for d in validate_occupations_sanity(context)]
    assert "qe_tetrahedra_with_ionic_relax" in codes


def test_pseudopotential_functional_mismatch_is_an_error(si_material):
    from assayer.engines.plugins.qe.validators import validate_pseudo_functional_match

    context = ValidationContext(
        material=si_material,
        parameters={"functional": "PBE"},
        pseudopotentials={"Si": "Si.lda-n-rrkjus_psl.1.0.0.UPF"},
    )
    diagnostics = validate_pseudo_functional_match(context)
    assert [d.code for d in diagnostics] == ["qe_pseudo_functional_mismatch"]
    assert diagnostics[0].severity.value == "error"


def test_vdw_df_family_is_reported_as_unsupported(si_material):
    """vdW-DF 家族在 QE 里要换 `input_dft`（不是加校正项）：必须报错，不能静默少一项。"""
    from assayer.engines.plugins.qe.validators import validate_dispersion_supported

    engine = QEAdapter()
    resolved = engine.resolve_parameters(
        {"functional": "PBE", "dispersion": "optB86b-vdW", "kpoints_density": 40}, si_material
    )
    assert "vdw_corr" not in resolved, "不能把 vdW-DF 当成累计色散校正塞进 vdw_corr"
    diagnostics = validate_dispersion_supported(
        ValidationContext(material=si_material, parameters=resolved)
    )
    assert [d.code for d in diagnostics] == ["qe_dispersion_requires_input_dft"]
    assert diagnostics[0].severity.value == "error"


def test_dipole_correction_wires_assume_isolated_for_2d(si_material):
    """板层开 dipole_correction → QE 必须写 assume_isolated='2D'（与 LDIPOL 同位不同物）。"""
    from assayer.engines.plugins.qe.validators import validate_dipole_correction

    slab = si_material.model_copy(update={"dimensionality": Dimensionality.LAYER_2D})
    engine = QEAdapter()
    resolved = engine.resolve_parameters(
        {"functional": "PBE", "dipole_correction": True, "kpoints_density": 40}, slab
    )
    assert resolved["assume_isolated"] == "2D"
    assert validate_dipole_correction(ValidationContext(material=slab, parameters=resolved)) == []

    # 体相：不做修正，但要说出来（WARNING，不阻断）
    bulk = engine.resolve_parameters(
        {"functional": "PBE", "dipole_correction": True, "kpoints_density": 40}, si_material
    )
    assert "assume_isolated" not in bulk
    codes = [
        d.code
        for d in validate_dipole_correction(
            ValidationContext(material=si_material, parameters=bulk)
        )
    ]
    assert codes == ["qe_dipole_correction_bulk"]


def test_shared_validators_are_used_by_both_engines():
    """k 密度、板层真空、机时配额：两个引擎必须是**同一份实现**（不是各抄一份）。"""
    from assayer.engines.plugins.qe.adapter import VALIDATORS as QE_VALIDATORS
    from assayer.engines.validators.cost import validate_cost_guard
    from assayer.engines.validators.kpoints import validate_kpoint_density
    from assayer.engines.validators.slab import validate_slab_vacuum
    from assayer.engines.vasp.adapter import VALIDATORS as VASP_VALIDATORS

    for shared in (validate_cost_guard, validate_kpoint_density, validate_slab_vacuum):
        assert shared in QE_VALIDATORS
        assert shared in VASP_VALIDATORS


def test_kpoint_density_gate_works_for_qe(qe_plan):
    """QE 也吃同一道 k 密度闸门（网格太稀必须被拦下）。"""
    from assayer.engines.validators.kpoints import validate_kpoint_density

    _context, plan = qe_plan
    step = plan.steps[0]
    material = MaterialSpec.from_poscar(
        str(Path(__file__).resolve().parent / "fixtures" / "structures" / "Si2.POSCAR")
    )
    parameters = dict(step.resolved_parameters)
    parameters["kpoints_grid"] = [1, 1, 1]
    diagnostics = validate_kpoint_density(
        ValidationContext(
            material=material,
            step=step,
            parameters=parameters,
            # 不给 render_doc：走"从已解析参数读网格"那条路（QE 的骨架里
            # k_points 截面也用同一份参数，两条路的结论必须一致）
            render_doc=None,
            kpoint_density_target=40.0,
        )
    )
    assert "kpoint_density" in [d.code for d in diagnostics]


def test_pseudo_hash_is_order_and_name_sensitive():
    a = [PseudoEntry(element="Si", name="Si.pbe-n-rrkjus_psl.1.0.0.UPF", ecutwfc=40.0)]
    b = [PseudoEntry(element="Si", name="Si.pbe-n-rrkjus_psl.1.0.0.UPF", ecutwfc=40.0)]
    c = [PseudoEntry(element="Si", name="Si.lda-n-rrkjus_psl.1.0.0.UPF", ecutwfc=40.0)]
    assert pseudo_hash_for(a) == pseudo_hash_for(b)
    assert pseudo_hash_for(a) != pseudo_hash_for(c), "换赝势必须换 cache_key"


# ---------------------------------------------------------------------------
# 端到端：submit → 远端产出 → fetch（离线假远端）
# ---------------------------------------------------------------------------


def test_qe_end_to_end_fetch_writes_the_result(monkeypatch, tmp_path):
    """QE 也能走完"渲染 → 上传 → 远端产出 → 拉回 → 三源判定 → 结果入库"。"""
    from assayer.cli.commands.fetch import run_fetch
    from assayer.cli.common import files_from_render_output, render_step
    from assayer.cli.context import build_context
    from assayer.models.records import RunRecord
    from assayer.models.state import JobState
    from assayer.state.machine import JobStateMachine

    remote_root = tmp_path / "qe-remote"
    transport = FakeTransport(remote_root)
    original = LocalAdapter.__init__

    def patched_init(self, spec, *, name="local", transport=None):
        original(self, spec, name=name, transport=FakeTransport(remote_root))

    monkeypatch.setattr(LocalAdapter, "__init__", patched_init, raising=True)

    qe_context = build_context(platform="qe_local")
    material = MaterialSpec.from_poscar(
        str(Path(__file__).resolve().parent / "fixtures" / "structures" / "Si2.POSCAR")
    )
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="qe_local",
    )
    engine = qe_context.engine("qe", platform="qe_local")
    plan = Planner(qe_context.registry, qe_context.platform("qe_local"), engine).plan(
        request, request_id="qe-e2e"
    )
    step = plan.steps[0]
    machine = JobStateMachine("qe-e2e", qe_context.store, platform="qe_local")
    machine.transition(step.id, JobState.PLANNED, reason="计划已产出")
    record = machine.record(step.id)
    record.cache_key = step.cache_key
    qe_context.store.upsert_job(record)

    files = dict(files_from_render_output(render_step(engine, step), step))
    remote_dir = f"runs/qe-e2e/{step.step_name}"
    adapter = qe_context.platform_adapter("qe_local")
    files["run.sh"] = adapter.render_submit_script(step, files=dict(files))
    machine.transition(step.id, JobState.RENDERED, reason="渲染完成")
    adapter.upload_files(remote_dir, files)
    machine.transition(step.id, JobState.UPLOADED, reason="上传完成")
    uploaded = machine.record(step.id)
    uploaded.remote_dir = remote_dir
    qe_context.store.upsert_job(uploaded)
    machine.transition(step.id, JobState.QUEUED, reason="已提交", remote_job_id="local-fake-1")

    # 远端"跑完"：把真实格式的 pw.x 输出与心跳写进作业目录
    directory = transport._resolve(remote_dir)
    (directory / "pw.out").write_text(_read("Si2_relax_converged.pw.out"), encoding="utf-8")
    (directory / ".assayer_status").write_text(_read("Si2_ok.assayer_status"), encoding="utf-8")

    qe_context.store.save_run(
        RunRecord(
            run_id="qe-e2e",
            platform="qe_local",
            material_fingerprint=plan.material_fingerprint,
            plan_fingerprint=plan.fingerprint,
            local_dir=str(qe_context.runs("qe-e2e")),
            plan=plan.model_dump(mode="json"),
            metadata={},
        )
    )

    exit_code = run_fetch(qe_context, console=Console(), run_id="qe-e2e")
    assert exit_code == 0

    results = qe_context.store.list_results("qe-e2e")
    assert len(results) == 1
    assert results[0].energy_ev == pytest.approx(ENERGY_EV, rel=1e-6)
    assert results[0].convergence.get("converged") is True
    # 收敛结果必须进 CAS（下次能复用）
    assert qe_context.cache.has(step.cache_key)
