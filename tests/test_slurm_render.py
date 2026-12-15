"""SLURM 提交脚本渲染回归（P0-06）。

背景（2026-11-18 修复）：模板原先用 ``{%- if %}`` 做空白控制，而
:class:`~assayer.platforms.slurm.adapter.SlurmAdapter` 的 Jinja 环境是
``trim_blocks=True`` + ``lstrip_blocks=True``。两者叠加会把换行吃掉：

* ``#SBATCH --partition=compute#SBATCH --nodes=1`` —— 一行多条指令，
  partition 值被污染，nodes/time/output 全部失效；
* ``} > .assayer_statusmodule purgesource ~/.env/env.shmodule load …``
  —— 环境准备整段被拼成一行，提交脚本根本无法执行。

为什么长期没被发现：真实集群链路（``test-host``）没有调度器、走的是 ``local``
适配器，SLURM 渲染从未被真实提交验证过，也没有任何用例引用 ``SlurmAdapter``。
这组用例把"生成物必须是合法的 sbatch 脚本"钉住，防止空白控制再被改坏。
"""

from __future__ import annotations

import re

from assayer.platforms.slurm.adapter import SlurmAdapter

#: 一条可被 sbatch 解析的指令：``#SBATCH --opt=value``（value 里允许除空白外的任意字符）。
_SBATCH_LINE = re.compile(r"^#SBATCH --[a-z][a-z0-9-]*(?:=\S*)?$")


def _slurm_step(context, si_poscar, *, request_id: str = "slurm-render"):
    """用真实的 generic_slurm 平台配置规划出一步作业（离线，不连任何主机）。"""
    from assayer.models.calc import CalcSpec, Request
    from assayer.models.material import MaterialSpec
    from assayer.planner.plan import Planner

    material = MaterialSpec.from_poscar(str(si_poscar))
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="generic_slurm",
    )
    plan = Planner(
        context.registry,
        context.platform("generic_slurm"),
        context.engine("vasp", platform="generic_slurm"),
    ).plan(request, request_id=request_id)
    return plan.steps[0]


def test_sbatch_directives_are_one_per_line(context, si_poscar, submit_script):
    """每条 ``#SBATCH`` 必须独立成行、逐条可解析，且关键指令齐全。"""
    step = _slurm_step(context, si_poscar)
    script, _files = submit_script(context, "generic_slurm", step)
    sbatch_lines = [line for line in script.splitlines() if "#SBATCH" in line]

    assert sbatch_lines, "渲染结果里没有 #SBATCH 指令"
    for line in sbatch_lines:
        assert line.count("#SBATCH") == 1, f"一行里有多条 #SBATCH：{line!r}"
        assert _SBATCH_LINE.match(line), f"不是可解析的单条 #SBATCH：{line!r}"

    options = {line.split("=", 1)[0].split()[-1] for line in sbatch_lines}
    assert {
        "--job-name",
        "--partition",
        "--nodes",
        "--ntasks-per-node",
        "--cpus-per-task",
        "--time",
        "--output",
        "--error",
    } <= options


def test_environment_setup_lines_are_not_glued(context, si_poscar, submit_script):
    """``module`` / ``export`` / 环境自检块必须各自独立成行。"""
    step = _slurm_step(context, si_poscar)
    script, _files = submit_script(context, "generic_slurm", step)
    lines = script.splitlines()

    assert "module purge" in lines
    assert any(line.startswith("module load ") for line in lines)
    assert any(line.startswith("export ") for line in lines)
    assert "} > .assayer_status" in lines

    # 修前的坏形态：环境准备整段粘在重定向行后面（见模块 docstring）
    assert not any("assayer_statusmodule" in line for line in lines)
    assert not any("purgesource" in line for line in lines)


def test_optional_sbatch_directives_use_own_lines(context, si_poscar, submit_script):
    """``--account`` / ``--qos`` 配了之后也必须各自独立成行。"""
    spec = context.platform("generic_slurm").model_copy(deep=True)
    spec.resources.account = "proj123"
    spec.resources.qos = "normal"
    adapter = SlurmAdapter(spec, name="generic_slurm")

    script, _files = submit_script(context, "generic_slurm", _slurm_step(context, si_poscar))
    # 上面那次渲染用的是原始平台；这里换成配了 account/qos 的适配器重渲染同一份产物
    step = _slurm_step(context, si_poscar, request_id="slurm-render-account")
    from assayer.cli.common import files_from_render_output, render_step

    engine = context.engine("vasp", platform="generic_slurm")
    files = files_from_render_output(render_step(engine, step), step)
    script = adapter.render_submit_script(step, files=dict(files))
    lines = script.splitlines()

    assert "#SBATCH --account=proj123" in lines
    assert "#SBATCH --qos=normal" in lines
    for line in lines:
        assert line.count("#SBATCH") <= 1, f"一行里有多条 #SBATCH：{line!r}"


def test_script_ends_with_the_real_exit_code(context, si_poscar, submit_script):
    """提交脚本必须把引擎的退出码传回去（三源判定里的 exit_code 来源）。"""
    step = _slurm_step(context, si_poscar)
    script, _files = submit_script(context, "generic_slurm", step)

    assert "set -u" in script.splitlines()
    assert "exit $ASSAYER_EXIT" in script.splitlines()
    assert script.rstrip().endswith("exit $ASSAYER_EXIT")
