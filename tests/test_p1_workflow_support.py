"""P1 工作流批次（C-1…C-4）的测试脚手架。

这里只放**三个用例文件共用的最小辅助**：夹具路径、假远端、批量化构造、CLI 调用。
与 ``tests/test_workflow.py`` 的同名辅助是"复制最小集"而不是 import——那个文件属
别的批次，不能改；直接 import 会把它 50 多个用例一起拉进来，也更容易与它的改动
互相绊住。

假远端的口径与 ``tests/test_workflow.py`` 一致：``FakeTransport`` 把远端实现成
``tmp_path`` 下的目录树；``CompletingTransport`` 在"提交"后立刻写回
OUTCAR/``.assayer_status``/CONTCAR（VASP），``CompletingQETransport`` 写回
``pw.out``/``.assayer_status``（QE）。这样"阶段 1 跑完 → 筛选 → 阶段 2 提交"
整条链路能在离线测试里真的走一遍。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml
from typer.testing import CliRunner

from assayer.cli.main import app
from assayer.platforms.local.adapter import LocalAdapter
from fake_remote import FakeTransport

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FIXTURES = HERE / "fixtures"
STRUCTURES = FIXTURES / "structures"
OUTCAR = FIXTURES / "outcar" / "Si2_relaxed_converged.OUTCAR"
STATUS = FIXTURES / "outcar" / "Si2_ok.assayer_status"
QE_FIXTURES = FIXTURES / "qe"
BUILTIN_WORKFLOW = REPO / "recipes" / "builtin" / "workflows" / "high_throughput.yaml"

SLURM = "generic_slurm"
QE_LOCAL = "qe_local"

#: 一个不会触发任何阻断诊断的默认夹具组合（半导体 + 金属各一条）
DEFAULT_ENTRIES: list[tuple[str, str, dict[str, Any]]] = [
    ("Si2.POSCAR", "silicon", {"metallicity": "semiconductor"}),
    ("Al1.POSCAR", "aluminium", {"metallicity": "metal"}),
]

runner = CliRunner()


# ---------------------------------------------------------------------------
# 结构/夹具
# ---------------------------------------------------------------------------


def copy_structure(source: str, target: Path) -> Path:
    """把 ``tests/fixtures/structures/<source>`` 拷到 ``target``。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text((STRUCTURES / source).read_text(encoding="utf-8"), encoding="utf-8")
    return target


def relaxed_contcar(poscar: Path, *, scale: float = 1.004) -> str:
    """把结构"弛豫"一点：晶格整体缩放，指纹因此与原结构不同（升级输入必须换指纹）。"""
    lines = poscar.read_text(encoding="utf-8").splitlines()
    scale_factor = float(lines[1].split()[0])
    lattice = [
        [float(value) * scale * scale_factor for value in lines[index].split()]
        for index in (2, 3, 4)
    ]
    rebuilt = [
        lines[0].replace("POSCAR", "CONTCAR"),
        "1.00000000000000",
        *("  ".join(f"{value:.10f}" for value in row) for row in lattice),
        *lines[5:],
    ]
    return "\n".join(rebuilt) + "\n"


def simple_cif(symbol: str, *, a: float, positions: list[tuple[float, float, float]]) -> str:
    """最小 P1 CIF（给 ``.mcif`` 用；pymatgen ``CifParser`` 能直接读）。"""
    lines = [
        f"data_{symbol}",
        f"_cell_length_a {a}",
        f"_cell_length_b {a}",
        f"_cell_length_c {a}",
        "_cell_angle_alpha 90",
        "_cell_angle_beta 90",
        "_cell_angle_gamma 90",
        "_symmetry_space_group_name_H-M 'P 1'",
        "loop_",
        "_symmetry_equiv_pos_as_xyz",
        "'x, y, z'",
        "loop_",
        "_atom_site_type_symbol",
        "_atom_site_label",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
    ]
    for index, (x, y, z) in enumerate(positions, start=1):
        lines.append(f"{symbol} {symbol}{index} {x} {y} {z}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 工作流/批次文件
# ---------------------------------------------------------------------------


def workflow_file(tmp_path: Path, *, name: str = "high_throughput") -> Path:
    """把内置工作流复制到临时目录（测试不写仓库里的 recipes/）。"""
    target = tmp_path / "workflows" / f"{name}.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(BUILTIN_WORKFLOW.read_text(encoding="utf-8"), encoding="utf-8")
    return target


def tight_screen_workflow(tmp_path: Path, *, max_force: float) -> Path:
    """同一份工作流，把粗筛的受力门槛收紧（用来验证"筛掉就不升级"）。"""
    document = yaml.safe_load(BUILTIN_WORKFLOW.read_text(encoding="utf-8"))
    document["id"] = "high_throughput_tight"
    document["stages"][0]["screen"]["max_force_ev_per_ang"] = max_force
    target = tmp_path / "workflows" / "high_throughput_tight.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(document, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return target


def three_stage_workflow(tmp_path: Path) -> Path:
    """coarse → medium → upgrade 的三阶段工作流（C-1c：``upgraded`` 不许重复计）。"""
    document = yaml.safe_load(BUILTIN_WORKFLOW.read_text(encoding="utf-8"))
    document["id"] = "high_throughput_three"
    upgrade = dict(document["stages"][1])
    upgrade["id"] = "upgrade"
    upgrade["description"] = "第三阶段升级（生产精度）"
    medium = dict(upgrade)
    medium["id"] = "medium"
    medium["description"] = "第二阶段（中间精度）"
    medium["calculations"] = json.loads(json.dumps(upgrade["calculations"]))
    for calculation in medium["calculations"]:
        calculation["options"] = {**calculation.get("options", {}), "EDIFF": 1.0e-5}
    medium.pop("screen", None)
    document["stages"] = [document["stages"][0], medium, upgrade]
    target = tmp_path / "workflows" / "high_throughput_three.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(document, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return target


def batch_file(
    tmp_path: Path,
    *,
    entries: list[tuple[str, str, dict[str, Any]]] | None = None,
    materials: list[dict[str, Any]] | None = None,
    workflow: Path | None = None,
    platform: str = SLURM,
    policy: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    name: str = "batch.yaml",
) -> Path:
    """写一份批次文件。``materials`` 给了就原样用（测目录扫描/单文件路径时用）。"""
    if materials is None:
        materials = []
        for source, entry_id, properties in entries or DEFAULT_ENTRIES:
            copy_structure(source, tmp_path / "structures" / source)
            materials.append(
                {"path": f"structures/{source}", "id": entry_id, "properties": properties}
            )
    block: dict[str, Any] = {
        "materials": materials,
        "platform": platform,
        "policy": policy or {"max_parallel_jobs": 8, "on_error": "continue"},
    }
    if workflow is not None or platform == SLURM:
        block["workflow"] = str(workflow or workflow_file(tmp_path))
    block.update(extra or {})
    path = tmp_path / name
    path.write_text(
        yaml.safe_dump({"batch": block}, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def plain_batch_file(
    tmp_path: Path,
    *,
    materials: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
    name: str = "batch.yaml",
) -> Path:
    """不挂工作流的普通批次（``batch expand`` 用；``materials`` 原样使用）。"""
    block: dict[str, Any] = {
        "materials": materials,
        "platform": SLURM,
        "policy": {"max_parallel_jobs": 4, "on_error": "continue"},
        "calculations": [{"type": "structure_optimization"}],
    }
    block.update(extra or {})
    path = tmp_path / name
    path.write_text(
        yaml.safe_dump({"batch": block}, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


# ---------------------------------------------------------------------------
# 假远端
# ---------------------------------------------------------------------------


def _job_directory(transport: FakeTransport, remote_command: str) -> Path:
    """从 ``cd '<dir>' && …`` 的提交命令里取作业目录。"""
    match = re.match(r"^cd\s+('(?:[^']*)'|\S+)\s+&&\s+", remote_command)
    return transport._resolve(match.group(1)) if match else transport.root


class CompletingTransport(FakeTransport):
    """假远端加强版：一提交就"跑完"并写回 OUTCAR/心跳/**CONTCAR**（VASP）。"""

    def __init__(self, root: Path, **kwargs: Any) -> None:
        super().__init__(root, **kwargs)
        self._outcar = OUTCAR.read_text(encoding="utf-8")
        self._status = STATUS.read_text(encoding="utf-8")

    def run(self, remote_command, options=None, *, timeout=None):  # type: ignore[override]
        result = super().run(remote_command, options, timeout=timeout)
        if ("sbatch" in remote_command or "setsid" in remote_command) and result.ok:
            if "sbatch" in remote_command:
                # 调度器状态也要"跑完"：否则 drain 会一直看到"未终态"（轮询不失败，
                # 因此也不触发 STALL_ROUNDS 的放弃闸门），测试会挂死。
                job_id = result.stdout.strip().split(";")[0]
                if job_id.isdigit():
                    self.scheduler_states[job_id] = "COMPLETED"
            directory = _job_directory(self, remote_command)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "OUTCAR").write_text(self._outcar, encoding="utf-8")
            (directory / ".assayer_status").write_text(self._status, encoding="utf-8")
            poscar = directory / "POSCAR"
            if poscar.is_file():
                # 从**本次作业的输入结构**弛豫出 CONTCAR：多阶段链里每一阶段的几何
                # 才会逐级变化（否则阶段 3 的材料与阶段 2 完全相同，会命中 CAS）。
                (directory / "CONTCAR").write_text(relaxed_contcar(poscar), encoding="utf-8")
        return result


class CompletingQETransport(FakeTransport):
    """假远端：一提交就"跑完"并写回真实的 ``pw.out``（QE，含 ``Begin final coordinates``）。"""

    def __init__(self, root: Path, **kwargs: Any) -> None:
        super().__init__(root, **kwargs)
        self._pwo = (QE_FIXTURES / "Si2_relax_converged.pw.out").read_text(encoding="utf-8")
        self._status = "STARTED_AT=2026-12-03T11:27:04Z\nEXIT_CODE=0\nCONVERGED=true\n"

    def run(self, remote_command, options=None, *, timeout=None):  # type: ignore[override]
        result = super().run(remote_command, options, timeout=timeout)
        if ("sbatch" in remote_command or "setsid" in remote_command) and result.ok:
            directory = _job_directory(self, remote_command)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "pw.out").write_text(self._pwo, encoding="utf-8")
            (directory / ".assayer_status").write_text(self._status, encoding="utf-8")
        return result


def patch_transport(monkeypatch, transport: FakeTransport) -> FakeTransport:
    """把所有调度器适配器（都继承 ``LocalAdapter``）的传输层换成假远端。"""
    original = LocalAdapter.__init__
    injected = transport

    def fake_init(self, spec, *, name="local", transport=None):
        original(self, spec, name=name, transport=transport or injected)

    monkeypatch.setattr(LocalAdapter, "__init__", fake_init, raising=True)
    return transport


# ---------------------------------------------------------------------------
# CLI 调用与断言辅助
# ---------------------------------------------------------------------------


def run_workflow(batch: Path, report: Path, *extra: str):
    return runner.invoke(
        app,
        [
            "workflow",
            "run",
            str(batch),
            "--yes",
            "--poll-interval",
            "0",
            "--report",
            str(report),
            *extra,
        ],
    )


def plan_workflow(batch: Path, report: Path, *extra: str):
    return runner.invoke(app, ["workflow", "plan", str(batch), "--report", str(report), *extra])


def load_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def decision_by_entry(stage: dict[str, Any], entry_id: str) -> dict[str, Any]:
    for decision in stage.get("decisions") or []:
        if str(decision.get("entry_id")) == str(entry_id):
            return decision
    raise AssertionError(f"阶段 {stage.get('id')} 没有 {entry_id} 的判定：{stage.get('decisions')}")


def outputs_dir(context, run_id: str, step_id: str) -> Path:
    """``<runs>/<run_id>/<step_dir>/outputs``（与 ``commands/workflow._outputs_dir`` 同口径）。"""
    from assayer.cli.spec import step_dir_name

    return context.runs(run_id) / step_dir_name(step_id) / "outputs"


class FetchSpy:
    """把 ``commands/workflow.run_fetch`` 包一层，记录每次调用的 run_id 与返回码。"""

    def __init__(self, monkeypatch, *, return_code: int | None = None) -> None:
        from assayer.cli.commands import workflow as workflow_commands

        self.calls: list[str] = []
        self._original = workflow_commands.run_fetch
        self._return_code = return_code

        def spy(context, **kwargs):
            self.calls.append(str(kwargs.get("run_id") or ""))
            if self._return_code is not None:
                return self._return_code
            return self._original(context, **kwargs)

        monkeypatch.setattr(workflow_commands, "run_fetch", spy)

    @property
    def count(self) -> int:
        return len(self.calls)
