"""基准算例（任务 P0-11 的"进 CI"部分）。

设计文档 §12 的验证策略：「每个配方必须配套一个**小体系基准算例**（如 2 原子原胞），
纳入 CI，断言能量/带隙在容差内。这是防止"参数改动悄悄算错"的唯一有效手段。」

本文件实现该策略的**三级**：

1. `test_benchmark_*`（默认跑，不需要集群）：钉住"**交给了 VASP 什么**"——
   渲染出的 INCAR/KPOINTS 与 cache_key 在同一输入下逐字节可复现。
   参数被悄悄改动（ENCUT 掉了、k 网格稀了、赝势哈希变了）会立刻红。
2. `test_benchmark_tracked_evidence_*`（默认跑，不需要集群）：仓库里跟踪了一份
   **真实运行**（测试主机脱敏占位名 `test-host`）的输出切片（`fixtures/benchmark/Si2_relax_ions/`），
   用真实的 VASP 输出格式回归解析器，并核对参考值确实来自那次运行。
   这样克隆仓库的人不接集群也能验证"参考值 ↔ 证据 ↔ 解析"三者一致。
3. `test_benchmark_real_run_against_cluster`（``-m network``，默认不跑）：
   在真实集群上跑一次 2 原子 Si 原胞并断言能量/受力/晶格在容差内。平台名默认
   ``test-host``（脱敏占位主机名），可用 ``ASSAYER_BENCH_PLATFORM`` 覆盖；平台配置
   不随包分发，没有就 skip。

**为什么第 1 级也有价值**：DFT 的"算错"绝大多数不是求解器出错，而是
输入被悄悄改掉。把输入钉死，等于把绝大多数事故挡在提交之前。

**P0-11 的口径（2026-11-20 修正）**：原用例把 8×8×8 的手工验收值当成断言目标，
而配方默认渲染成 **13×13×13**；两者相差 3.8 meV、恰好落在 ±5 meV 容差内，
断言分不清两种网格。现在参考值钉 13×13×13 的实跑值，并在两处先断言 k 网格；
8×8×8 的值只作历史对照保留在本文件里。
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from assayer.models.calc import CalcSpec, Request
from assayer.models.material import MaterialSpec
from assayer.planner.plan import Planner

pytestmark = pytest.mark.benchmark

#: 2 原子 Si 原胞的参考值（本文件用于"输入侧"断言）
SI_LATTICE_A = 5.43
SI_REFERENCE_ENCUT = 400  # max(encut_min=400, 1.3×ENMAX(Si)=318.5)
SI_REFERENCE_KGRID_MIN = 8  # 每个方向至少 8×8×8，低于此值视为 k 点不足
#: 配方默认 k 网格（40 Å⁻¹ 密度在 a=5.43 的 2 原子原胞上算出 13×13×13）。
#: 参考能量必须与这个网格绑定，否则 8×8×8 / 13×13×13 两种结果无法区分。
SI_REFERENCE_KGRID = (13, 13, 13)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REAL_RUN_FIXTURE = FIXTURES / "benchmark" / "Si2_relax_ions"

#: 真实算例用的平台名。平台配置**不随包分发**（自建平台配置放到项目层
#: .assayer/config/platforms/ 或 ~/.assayer/config/platforms/）；``test-host`` 是脱敏占位名，
#: 换机器用 ASSAYER_BENCH_PLATFORM 覆盖。
NETWORK_PLATFORM = os.environ.get("ASSAYER_BENCH_PLATFORM", "test-host")

#: 真实算例的参考值（2026-10-01 在测试主机上用 vasp_std 6.5.0 实测；证据切片随仓库跟踪）
#:
#: 体系：2 原子 Si 原胞（a = 5.43 Å）；PBE；ENCUT = 400 eV；Γ 居中 **13×13×13**
#: （84 个不可约 k 点，配方默认）；NBANDS = 12；ISIF = 2 离子弛豫；EDIFFG = -0.01。
#: 同网格实测值见 `fixtures/benchmark/Si2_relax_ions/README.md`。
REAL_RUN_REFERENCE = {
    "energy_ev": -10.84437567,
    "tolerance_ev": 0.005,  # 5 meV：远严于"参数写错"的量级（0.1–1 eV）
    "kpoints_grid": SI_REFERENCE_KGRID,
    "max_force_ev_per_ang": 0.0,  # 金刚石原胞在平衡位置，力≈0
    "force_tolerance": 0.01,
    "elapsed_seconds": 5.4,  # 单核
    "pseudopotential": "PAW_PBE Si 05Jan2001",
    "potcar_sha256": "2a6df1c19701e5d97aaa59e5470b14653ddbd76935b76dacdd8792eb2eba252c",
    "lattice_abc_angstrom": 3.839589822,  # fcc 原胞 |a/2·(0,1,1)| = a/√2
    "lattice_tolerance_angstrom": 1e-5,
    "cell_volume_angstrom3": 40.0258,
    "cell_volume_tolerance_angstrom3": 0.01,
}

#: 2026-10-01 手工验收的 8×8×8 值（**历史对照，不是断言对象**）。
#: 与上面的 13×13×13 值差 3.8 meV，正好在 ±5 meV 容差内——这就是"断言分不清网格"的成因。
HISTORICAL_8X8X8_ENERGY_EV = -10.84056064


def _poscar_structure(text: str):
    """把 POSCAR/CONTCAR 文本解析成 pymatgen Structure（测试内小工具）。"""
    from pymatgen.core import Structure

    return Structure.from_str(text, fmt="poscar")


def _kpoints_grid(text: str) -> tuple[int, int, int]:
    """从 KPOINTS 文本里取 Γ 居中网格的三整数（跳过末尾的 shift 全零行）。"""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 3 and all(part.isdigit() and int(part) > 0 for part in parts):
            return (int(parts[0]), int(parts[1]), int(parts[2]))
    raise AssertionError("KPOINTS 里找不到三整数网格行")


@pytest.fixture
def si_plan(context, si_poscar):
    material = MaterialSpec.from_poscar(str(si_poscar), metallicity=None, band_gap_ev=1.17)
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="local",
    )
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    return Planner(context.registry, spec, engine).plan(request)


def test_benchmark_cell_is_the_expected_size(si_poscar):
    """基准体系自身先要正确：2 原子 Si 原胞，a = 5.43 Å。"""
    material = MaterialSpec.from_poscar(str(si_poscar))
    assert material.num_sites == 2
    assert material.reduced_formula == "Si"
    lengths = sorted(material.structure.lattice.abc)
    assert lengths[-1] == pytest.approx(SI_LATTICE_A / 2**0.5, abs=1e-6)
    volume = material.structure.lattice.volume
    assert volume == pytest.approx(SI_LATTICE_A**3 / 4, rel=1e-6)


def test_benchmark_resolved_parameters_are_pinned(si_plan):
    """参数钉死：ENCUT/ISPIN/ISMEAR/k 网格/赝势哈希都必须是确定值。"""
    for step in si_plan.steps:
        parameters = step.resolved_parameters
        assert parameters["ENCUT"] == pytest.approx(SI_REFERENCE_ENCUT), (
            "ENCUT 变了：要么 ENMAX 索引改了，要么 encut_factor/encut_min 改了——"
            "两者都会让历史结果不可复现"
        )
        assert parameters["ENCUT"] >= parameters["enmax"]["Si"]
        assert parameters["NCORE"] != "auto", "渲染前不允许残留 auto"
        assert parameters["ISPIN"] in (1, 2)
        assert parameters["ISMEAR"] == 0  # Si 是半导体 → 高斯展宽
        grid = tuple(parameters["kpoints_grid"])
        assert min(grid) >= SI_REFERENCE_KGRID_MIN, f"k 网格 {grid} 过稀"
        # P0-11：参考值与网格必须绑定——网格一变，参考能量就不再可比
        assert grid == SI_REFERENCE_KGRID, (
            f"k 网格从 {SI_REFERENCE_KGRID} 变成了 {grid}："
            "参考值 -10.84437567 eV 只在 13×13×13 下成立（8×8×8 是 -10.84056064）"
        )
        assert len(parameters["pseudopotential_hash"]) == 64


def test_benchmark_cache_key_is_reproducible(context, si_poscar):
    """同一输入两次规划 → cache_key 完全一致（缓存正确性的前提）。"""
    import copy

    material = MaterialSpec.from_poscar(str(si_poscar))
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="local",
    )
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    planner = Planner(context.registry, spec, engine)
    first = planner.plan(copy.deepcopy(request), request_id="bench")
    second = planner.plan(copy.deepcopy(request), request_id="bench")
    assert [s.cache_key for s in first.steps] == [s.cache_key for s in second.steps]
    assert first.fingerprint == second.fingerprint


def test_benchmark_rendered_inputs_are_byte_stable(context, si_plan):
    """渲染出的 INCAR/KPOINTS/POSCAR 逐字节可复现（同输入同输出）。"""
    from assayer.engines.base import ValidationContext

    engine = context.engine("vasp", platform="local")
    for step in si_plan.steps:
        material = MaterialSpec.model_validate(step.extra["render_doc"]["material"])
        validation = ValidationContext(
            material=material,
            step=step,
            parameters=step.resolved_parameters,
            render_doc=step.extra["render_doc"],
            enmax=dict(step.resolved_parameters.get("enmax") or {}),
            kpoint_density_target=step.resolved_parameters.get("kpoints_density"),
        )
        first = engine.render(step, validation)
        second = engine.render(step, validation)
        for name in ("INCAR", "KPOINTS", "POSCAR"):
            assert first.files[name] == second.files[name], f"{name} 渲染不可复现"
        # 每个渲染产物都有 sha256 指纹（上传校验与 provenance 都用它）
        assert set(first.hashes) >= {"INCAR", "KPOINTS", "POSCAR"}
        assert all(len(digest) == 64 for digest in first.hashes.values())


def test_benchmark_tracked_evidence_matches_reference(si_poscar):
    """仓库跟踪的真实运行输出切片（测试主机占位名 `test-host`）：解析器 + 参考值 + 晶格/k 网格三者对齐。

    本地验收目录被 gitignore，克隆后只剩文档叙述——这个用例把"能复验的最小证据集"
    固化进 `tests/fixtures/benchmark/`，所以它在默认测试里就能跑。
    """
    from assayer.engines.vasp.parser import (
        convergence_report_from_outputs,
        parse_assayer_status,
        parse_outcar,
        parse_vasp_outputs,
    )

    outcar_text = (REAL_RUN_FIXTURE / "OUTCAR").read_text(encoding="utf-8")
    status_text = (REAL_RUN_FIXTURE / ".assayer_status").read_text(encoding="utf-8")
    outputs = {
        "OUTCAR": outcar_text,
        ".assayer_status": status_text,
        "scheduler_state": "COMPLETED",
    }

    # 1) 三源交叉判定：真实输出必须判"收敛"，且解析出 VASP 版本
    report = convergence_report_from_outputs(outputs)
    assert report.converged, report.reason
    facts = parse_outcar(outcar_text)
    assert facts["vasp_version"] == "6.5.0"

    # 2) 参考值来自这份证据：能量/受力/赝势哈希
    result = parse_vasp_outputs(outputs, step_id="Si/structure_optimization:relax_ions")
    assert result.energy_ev == pytest.approx(
        REAL_RUN_REFERENCE["energy_ev"], abs=REAL_RUN_REFERENCE["tolerance_ev"]
    )
    assert result.max_force_ev_per_ang == pytest.approx(
        REAL_RUN_REFERENCE["max_force_ev_per_ang"], abs=REAL_RUN_REFERENCE["force_tolerance"]
    )
    assert parse_assayer_status(status_text)["potcar_sha256"] == REAL_RUN_REFERENCE["potcar_sha256"]

    # 3) k 网格与晶格：参考值只在 13×13×13 + a=5.43 Å 下成立
    assert _kpoints_grid((REAL_RUN_FIXTURE / "KPOINTS").read_text(encoding="utf-8")) == tuple(
        REAL_RUN_REFERENCE["kpoints_grid"]
    )
    contcar = _poscar_structure((REAL_RUN_FIXTURE / "CONTCAR").read_text(encoding="utf-8"))
    assert contcar.lattice.volume == pytest.approx(
        REAL_RUN_REFERENCE["cell_volume_angstrom3"],
        abs=REAL_RUN_REFERENCE["cell_volume_tolerance_angstrom3"],
    )
    # ISIF=2：离子弛豫不改晶胞 → CONTCAR 晶格必须与输入 POSCAR 一致（晶格容差断言）
    input_structure = _poscar_structure(Path(si_poscar).read_text(encoding="utf-8"))
    for actual, expected in zip(
        sorted(contcar.lattice.abc), sorted(input_structure.lattice.abc), strict=True
    ):
        assert actual == pytest.approx(
            expected, abs=REAL_RUN_REFERENCE["lattice_tolerance_angstrom"]
        )
    assert contcar.lattice.volume == pytest.approx(input_structure.lattice.volume, rel=1e-6)


def test_benchmark_grid_comparison_is_what_the_tolerance_was_built_on():
    """8×8×8 与 13×13×13 的差值（3.8 meV）必须小于容差，并留档在文件里。

    这条断言本身不是物理验证，而是防止有人把容差改小到"两种网格分不清"或把历史值删掉。
    """
    difference_ev = abs(REAL_RUN_REFERENCE["energy_ev"] - HISTORICAL_8X8X8_ENERGY_EV)
    assert difference_ev == pytest.approx(0.0038, abs=1e-4)
    assert difference_ev < REAL_RUN_REFERENCE["tolerance_ev"]


@pytest.mark.network
def test_benchmark_real_run_against_cluster(si_poscar, tmp_path):
    """真实算例：在验收集群上跑一次 2 原子 Si 原胞，断言能量/力/晶格在容差内。

    **默认不跑**（需要集群、VASP 许可证、POTCAR 库与 SSH 连通）。跑法：

    ```powershell
    $env:ASSAYER_BENCH_NETWORK = "1"
    .\\assayer\\.venv\\Scripts\\python.exe -m pytest -q -m network
    ```

    参考值（2026-10-01 实测，见 ``REAL_RUN_REFERENCE``）：
    总能 **-10.84437567 eV**（Γ 居中 13×13×13），最大受力 ≈ 0 eV/Å，晶胞保持 a = 5.43 Å。

    ⚠️ **k 点依赖**（2026-10-01 实测，务必知道）：同一个小原胞

    ==================  ==================
    k 网格               总能
    ==================  ==================
    Γ 居中 8×8×8        -10.84056064 eV
    Γ 居中 13×13×13     -10.84437567 eV
    ==================  ==================

    相差 **3.8 meV**，正好卡在 ±5 meV 容差里——所以这个容差是**紧的**，
    改网格或改 ENCUT 时先看这条注释，别把它当成"回归"。
    配方默认按 40 Å⁻¹ 密度算出 13×13×13；本用例先断言网格就是这个值（P0-11）。

    **本机注意**：assayer 进程内的 ssh 目前拿不到 ssh-agent
    （DSH 沙箱：`ssh_get_authentication_socket: Permission denied`），
    所以在沙箱里跑的 assayer 连不上验收机。绕过办法有两条，任选其一：
      1. 在沙箱之外的用户终端里跑这个用例（`ASSAYER_BENCH_NETWORK=1`）；
      2. 不接集群：默认套件里的 ``test_benchmark_tracked_evidence_matches_reference``
         已用仓库跟踪的真实输出切片覆盖了同一组断言。
    """
    if os.environ.get("ASSAYER_BENCH_NETWORK") != "1":
        pytest.skip("真实算例需要集群：设 ASSAYER_BENCH_NETWORK=1 且平台可用后再跑")

    from assayer.cli.context import build_context
    from assayer.engines.vasp.parser import convergence_report_from_outputs, parse_vasp_outputs

    context = build_context(platform=NETWORK_PLATFORM)
    try:
        adapter = context.platform_adapter(NETWORK_PLATFORM)
    except Exception as exc:  # 平台配置不存在：公开克隆里没有内网机器配置
        pytest.skip(
            f"平台 {NETWORK_PLATFORM!r} 不可用（{exc}）；平台配置不随包分发，"
            "把自建平台配置放到项目层 .assayer/config/platforms/ 或 ~/.assayer/config/platforms/"
        )
    probe = adapter.probe_environment()
    if not probe.ok:
        pytest.skip(
            f"{NETWORK_PLATFORM} 不可用（"
            + "；".join(probe.errors + probe.warnings)
            + "）；若在 DSH 沙箱内，见本用例 docstring 的绕过办法"
        )

    # 真实链路：先把基准输入渲染出来 → 上传 → 跑 → 拉回证据 → 三源判定
    from assayer.models.calc import CalcSpec, Request
    from assayer.models.material import MaterialSpec
    from assayer.planner.plan import Planner

    material = MaterialSpec.from_poscar(str(si_poscar))
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform=NETWORK_PLATFORM,
    )
    plan = Planner(
        context.registry,
        context.platform(NETWORK_PLATFORM),
        context.engine("vasp", platform=NETWORK_PLATFORM),
    ).plan(request, request_id="benchmark-cluster")
    step = plan.steps[0]
    # P0-11：先钉网格，再谈能量容差
    assert tuple(step.resolved_parameters["kpoints_grid"]) == tuple(
        REAL_RUN_REFERENCE["kpoints_grid"]
    ), "k 网格与参考能量不再对应，先更新 REAL_RUN_REFERENCE 再放宽/收紧容差"

    remote_dir = f"benchmark/{plan.request_id}/{step.step_name}"
    files = dict(
        context.engine("vasp", platform=NETWORK_PLATFORM)
        .render(
            step,
            __import__("assayer.engines.base", fromlist=["ValidationContext"]).ValidationContext(
                material=material,
                step=step,
                parameters=step.resolved_parameters,
                render_doc=step.extra["render_doc"],
                enmax=dict(step.resolved_parameters.get("enmax") or {}),
                kpoint_density_target=step.resolved_parameters.get("kpoints_density"),
            ),
        )
        .files
    )
    files["run.sh"] = adapter.render_submit_script(step, files=files)
    adapter.upload_files(remote_dir, files)
    handle = adapter.submit(remote_dir, "run.sh")

    states = adapter.query([handle.remote_job_id])
    assert states, "至少要有一个状态返回"
    evidence = adapter.fetch_text_files(
        remote_dir, ["OUTCAR", ".assayer_status", "CONTCAR"], full=True
    )
    payload = {**evidence, "scheduler_state": "COMPLETED"}
    report = convergence_report_from_outputs(payload)
    result = parse_vasp_outputs(payload, step_id=step.id, cache_key=step.cache_key)
    assert report.converged, f"基准算例必须收敛：{report.reason}"
    assert result.energy_ev == pytest.approx(
        REAL_RUN_REFERENCE["energy_ev"], abs=REAL_RUN_REFERENCE["tolerance_ev"]
    )
    assert result.max_force_ev_per_ang == pytest.approx(
        REAL_RUN_REFERENCE["max_force_ev_per_ang"], abs=REAL_RUN_REFERENCE["force_tolerance"]
    )
    # 晶格容差（ISIF=2 不该改晶胞；改了说明输入被换或计算异常）
    contcar = _poscar_structure(payload["CONTCAR"])
    for actual, expected in zip(
        sorted(contcar.lattice.abc), sorted(material.structure.lattice.abc), strict=True
    ):
        assert actual == pytest.approx(
            expected, abs=REAL_RUN_REFERENCE["lattice_tolerance_angstrom"]
        )
