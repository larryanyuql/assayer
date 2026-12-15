"""P1 回归：无调度器（``local``）平台的脚本与探针（PL-1…PL-4）。

这批缺陷的共同点是"本地拼出来的远端命令/脚本**看着对、跑起来错**"：

* PL-1 ``probe_environment`` 先 ``shlex.quote`` 了**未展开**的路径：``~/assayer_runs``
  被单引号钉死，远端 ``mkdir -p`` 后 ``test -w`` 测到的是当前目录下的字面量
  ``~/assayer_runs``（假报可写），``/scratch/$USER`` 则永远假告警；
  复核还发现"探针展开、执行路径不展开"的口径分裂——``remote_workdir: /scratch/$USER/x``
  会探针绿、作业落字面量目录；``potcar_root: ~/potcars`` 会探针绿、脚本导出字面量
  ``~/potcars``（双引号内 ``~`` 不展开）⇒ POTCAR 拼装 ``EXIT_CODE=3``。
  本文件用同一组配置同时断言**探针命令**与**渲染脚本/执行路径**的展开结果；
* PL-2 ``prepare: [geometry]`` 失败只写 ``STAGING_FAILED`` 不写 ``EXIT_CODE``，
  ``read_heartbeat`` 只认后者 ⇒ 作业被永远当成"仍在运行"；
* PL-3 POTCAR 拼装块 ``bash -s`` 的退出码被丢弃 ⇒ 失败后继续跑一个没有 POTCAR 的引擎；
  拼装失败还缺 ``FINISHED_AT``（心跳终态审计字段缺失）；
* PL-4 提交命令末尾 ``; echo job_id`` 掩盖 ``cd/chmod/setsid`` 的失败 ⇒ 假"已提交"。

断言口径：用**内置平台配置**（``config/platforms/*.yaml``）真实渲染/生成命令，
只对远端传输注入可控返回（不 mock 掉被修的那几段拼接逻辑）；有 bash 时至少一条
用例**真正执行**渲染出的脚本（否则退回结构化分支断言）。
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest

from assayer.cli.common import files_from_render_output, read_heartbeat, render_step
from assayer.models.calc import CalcSpec, Request
from assayer.models.material import MaterialSpec
from assayer.planner.plan import Planner
from assayer.platforms.base import CommandResult, PlatformError
from assayer.platforms.local.adapter import _probe_path_expr
from assayer.platforms.registry import create_adapter

#: 远端变量查询命令（`_expand_remote_path` 对路径里的 `$VAR` 只查一次）
_REMOTE_VAR_QUERY = re.compile(r'printf %s "\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)\}"')


def _ok(command: str) -> CommandResult:
    return CommandResult(command=command, exit_code=0)


class ScriptedTransport:
    """按命令内容返回可控结果的假远端（不连任何主机，记录每条命令）。

    ``absolute()`` 像真实传输后端一样展开 ``~``（用固定假家目录）；``$VAR`` 的查询
    由 :meth:`run` 直接回答（模拟远端 ``printf %s "${VAR}"``）。
    """

    def __init__(self, handler=_ok, *, home: str = "/home/tester", variables=None) -> None:
        self.commands: list[str] = []
        self.home = home
        self.variables = dict(
            variables if variables is not None else {"HOME": home, "USER": "tester"}
        )
        self._handler = handler

    def absolute(self, path: str) -> str:
        from assayer.platforms.ssh.base import expand_remote_path

        return expand_remote_path(path, self.home)

    def run(self, command: str, timeout: float | None = None) -> CommandResult:
        self.commands.append(command)
        match = _REMOTE_VAR_QUERY.fullmatch(command.strip())
        if match:
            return CommandResult(
                command=command, exit_code=0, stdout=self.variables.get(match.group("name"), "")
            )
        return self._handler(command)


class _StatusAdapter:
    """只把一段 ``.assayer_status`` 文本喂给 ``read_heartbeat`` 的假适配器。"""

    def __init__(self, text: str) -> None:
        self._text = text

    def fetch_text_files(self, remote_dir: str, files, *, full: bool = False):
        del remote_dir, files, full
        return {".assayer_status": self._text}


@lru_cache(maxsize=1)
def _bash_binary() -> str | None:
    """找一个**真的能跑**脚本的 bash（本机 Windows 上是 Git for Windows 的 bash）。

    只 ``which`` 到不够：某些受限环境里 bash 进程能启动却初始化失败（实测从 Python
    子进程拉起 Git bash 会 ``0xC0000142`` + DLL 列表，从 pwsh 拉起则正常）。这里用
    ``printf ok`` 实际探一次，失败就返回 ``None``，让依赖真实执行的用例 skip。
    """
    candidates = [shutil.which("bash")]
    program_files = os.environ.get("PROGRAMFILES", "")
    if program_files:
        candidates.append(str(Path(program_files) / "Git" / "bin" / "bash.exe"))
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file():
            continue
        try:
            probe = subprocess.run(
                [candidate, "-c", "printf ok"],
                encoding="utf-8",
                capture_output=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):  # pragma: no cover - 环境相关
            continue
        if probe.returncode == 0 and probe.stdout.strip() == "ok":
            return candidate
    return None


def _posix_python() -> str:
    """``sys.executable`` 的 MSYS/POSIX 写法（给 bash 里的 python3 shim 用）。"""
    path = sys.executable.replace("\\", "/")
    if re.match(r"^[A-Za-z]:/", path):
        return "/" + path[0].lower() + path[2:]
    return path


def _probe(context, platform: str, handler=_ok):
    transport = ScriptedTransport(handler)
    adapter = create_adapter(context.platform(platform), transport=transport)
    return adapter.probe_environment(), transport.commands


def _plan(context, platform: str, si_poscar, *, request_id: str = "p1-platform"):
    material = MaterialSpec.from_poscar(str(si_poscar))
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform=platform,
    )
    spec = context.platform(platform)
    return Planner(context.registry, spec, context.engine(spec.engine, platform=platform)).plan(
        request, request_id=request_id
    )


def _render(context, platform: str, step, *, spec=None) -> str:
    spec = spec or context.platform(platform)
    engine = context.engine(spec.engine, platform=platform)
    files = files_from_render_output(render_step(engine, step), step)
    adapter = create_adapter(spec)
    return adapter.render_submit_script(step, files=dict(files))


def _with_connection(spec, *, workdir: str):
    connection = spec.connection.model_copy(update={"remote_workdir": workdir})
    return spec.model_copy(update={"connection": connection})


def _with_env(spec, **overrides):
    return spec.model_copy(update={"env": spec.env.model_copy(update=overrides)})


# ---------------------------------------------------------------------------
# PL-1：探针与执行路径必须用**同一套展开结果**
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("platform", ["generic_slurm", "generic_pbs", "generic_lsf"])
@pytest.mark.parametrize("writable", [True, False])
def test_builtin_probe_uses_the_expanded_path_that_execution_will_use(context, platform, writable):
    """三份内置平台默认配置（``~/assayer_runs``、``/scratch/$USER``）的探针口径。"""

    def handler(command: str) -> CommandResult:
        if "mkdir -p" in command:
            return CommandResult(command=command, exit_code=0 if writable else 1)
        return CommandResult(command=command, exit_code=0)

    probe, commands = _probe(context, platform, handler)

    workdir_command = next(command for command in commands if "mkdir -p" in command)
    # before（缺陷）：mkdir -p '~/assayer_runs' && test -w '~/assayer_runs'（假报可写）
    assert "~/assayer_runs" not in workdir_command
    assert "/home/tester/assayer_runs" in workdir_command
    assert 'mkdir -p "$ASSAYER_WD"' in workdir_command

    scratch_command = next(command for command in commands if "test -d" in command)
    # before（缺陷）：test -d '/scratch/$USER'（永远假告警）
    assert "/scratch/tester" in scratch_command
    assert "$USER" not in scratch_command

    assert probe.workdir_writable is writable
    assert probe.scratch_writable is True
    if writable:
        assert not any("工作目录不可写" in item for item in probe.errors)
    else:
        assert any("工作目录不可写" in item for item in probe.errors)
    assert not any("scratch 不可写" in item for item in probe.warnings)


@pytest.mark.parametrize(
    ("configured", "expanded"),
    [
        ("~/assayer_runs", "/home/tester/assayer_runs"),
        ("$HOME/assayer_runs", "/home/tester/assayer_runs"),
        ("${HOME}/assayer_runs", "/home/tester/assayer_runs"),
        ("/scratch/$USER/runs", "/scratch/tester/runs"),
        ("/scratch/${USER}/runs", "/scratch/tester/runs"),
    ],
)
def test_probe_and_execution_agree_on_the_expanded_workdir(context, configured, expanded):
    """``~``/``$HOME``/``$USER`` 三态：探针测的字符串 == ``_absolute_dir`` 用的字符串。"""
    spec = _with_connection(context.platform("local"), workdir=configured)
    transport = ScriptedTransport(_ok)
    adapter = create_adapter(spec, transport=transport)

    probe = adapter.probe_environment()
    workdir_command = next(command for command in transport.commands if "mkdir -p" in command)

    assert expanded in workdir_command
    assert adapter._absolute_dir(configured) == expanded
    assert probe.workdir_writable is True
    # 提交命令（真正的执行路径）用的是同一个字符串
    adapter.submit(configured, "run.sh")
    assert f"cd {shlex.quote(expanded)}" in transport.commands[-1]


def test_unresolvable_remote_variable_stays_literal_in_both_paths(context):
    """查不到的远端变量保持字面量：探针按字面量判断，执行路径也按字面量使用。"""
    spec = _with_connection(context.platform("local"), workdir="/scratch/$SCRATCH/runs")
    # SCRATCH 不在 variables 里 ⇒ 远端查询返回空 ⇒ 保持字面量
    transport = ScriptedTransport(_ok, variables={"HOME": "/home/tester", "USER": "tester"})
    adapter = create_adapter(spec, transport=transport)

    probe = adapter.probe_environment()
    workdir_command = next(command for command in transport.commands if "mkdir -p" in command)

    assert adapter._absolute_dir("/scratch/$SCRATCH/runs") == "/scratch/$SCRATCH/runs"
    assert shlex.quote("/scratch/$SCRATCH/runs") in workdir_command
    assert probe.workdir_writable is True


def test_potcar_and_scratch_exports_expand_tilde_in_the_rendered_script(context, si_poscar):
    """``~/potcars`` 不能被写进双引号导出（``~`` 不展开）——与探针的展开值一致。"""
    plan = _plan(context, "local", si_poscar)
    spec = _with_env(
        context.platform("local"),
        potcar_root="~/potcars",
        scratch_dir="/scratch/$USER/scratch",
    )
    script = _render(context, "local", plan.steps[0], spec=spec)

    assert 'export POTCAR_ROOT="$HOME/potcars"' in script
    # `$USER` 在双引号内本来就会展开，保持原样即可（与探针解析值等价）
    assert 'export ASSAYER_SCRATCH="/scratch/$USER/scratch"' in script
    assert '"~/potcars"' not in script

    # 探针侧解析成同样语义的绝对路径（同一假家目录）
    transport = ScriptedTransport(_ok)
    adapter = create_adapter(spec, transport=transport)
    probe = adapter.probe_environment()
    probe_commands = "\n".join(transport.commands)
    assert "/home/tester/potcars" in probe_commands
    assert "/scratch/tester/scratch" in probe_commands
    assert probe.potcar_readable is True
    assert probe.scratch_writable is True


@pytest.mark.parametrize("platform", ["generic_slurm", "generic_pbs", "generic_lsf"])
def test_jinja_templates_expand_tilde_in_exports(context, si_poscar, platform):
    """``_body.j2`` 的 POTCAR_ROOT/PSEUDO_ROOT/ASSAYER_SCRATCH 也必须把 ``~`` 换成 ``$HOME``。"""
    plan = _plan(context, "local", si_poscar)
    spec = _with_env(
        context.platform(platform),
        potcar_root="~/potcars",
        pseudo_root="~/upf",
        scratch_dir="~/scratch",
    )
    engine = context.engine("vasp", platform="local")
    files = files_from_render_output(render_step(engine, plan.steps[0]), plan.steps[0])
    script = create_adapter(spec).render_submit_script(plan.steps[0], files=dict(files))

    assert 'export POTCAR_ROOT="$HOME/potcars"' in script
    assert 'export PSEUDO_ROOT="$HOME/upf"' in script
    assert 'export ASSAYER_SCRATCH="$HOME/scratch"' in script
    assert '"~/potcars"' not in script


def test_workdir_with_spaces_stays_a_single_word(context):
    """路径含空格也不能破：字面段本地转义成一个词，远端再用 ``"$ASSAYER_WD"`` 引用。"""
    spec = _with_connection(context.platform("local"), workdir="/tmp/assayer runs")
    transport = ScriptedTransport(_ok)
    adapter = create_adapter(spec, transport=transport)

    probe = adapter.probe_environment()

    workdir_command = next(command for command in transport.commands if "mkdir -p" in command)
    assert "ASSAYER_WD='/tmp/assayer runs'" in workdir_command
    assert 'mkdir -p "$ASSAYER_WD" && test -w "$ASSAYER_WD"' in workdir_command
    assert probe.workdir_writable is True


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        # `~` 与 `$HOME` 等价；变量名外包双引号（防词分割，但仍展开）
        ("~/assayer_runs", '"${HOME}"/assayer_runs'),
        ("~", '"${HOME}"'),
        ("/scratch/$USER", '/scratch/"${USER}"'),
        ("/scratch/${USER}", '/scratch/"${USER}"'),
        # 字面量里的空白/`$` 不含变量名时按字面量转义，不交给 shell 乱展开
        ("/tmp/a b", "'/tmp/a b'"),
        ("/tmp/$5", "'/tmp/$5'"),
        # 带默认值的变量展开不支持：整段按字面量处理，绝不拼出半截命令
        ("/tmp/${USER:-nobody}", "'/tmp/${USER:-nobody}'"),
    ],
)
def test_probe_path_expression_escapes_locally_and_expands_remotely(path, expected):
    assert _probe_path_expr(path) == expected


def test_probe_path_expression_can_treat_dollars_as_literal():
    """``expand_variables=False``：执行侧按字面量的路径，探针也必须按字面量。"""
    assert _probe_path_expr("/home/tester/runs", expand_variables=False) == "/home/tester/runs"
    assert (
        _probe_path_expr("/scratch/$USER/runs", expand_variables=False) == "'/scratch/$USER/runs'"
    )


@pytest.mark.parametrize("path", ["/tmp/a\n", "/tmp/a\rb", "/tmp/a\x00b", "abc\n$USER"])
def test_probe_path_expression_rejects_control_characters(path):
    """``$`` 也匹配末尾换行：安全判定必须 fullmatch，控制字符一律拒绝（不能断行注入）。"""
    with pytest.raises(PlatformError, match="控制字符"):
        _probe_path_expr(path)


@pytest.mark.skipif(_bash_binary() is None, reason="本机没有可用的 bash")
def test_probe_expression_really_expands_in_a_shell():
    """真正交给 shell 展开一次，钉住"本机只转义、远端展开"的语义。"""
    bash = _bash_binary()
    assert bash is not None

    home_result = subprocess.run(
        [bash, "-c", f"printf %s {_probe_path_expr('~/assayer_runs')}"],
        encoding="utf-8",
        capture_output=True,
        env={**os.environ, "HOME": "/home/tester"},
        check=False,
    )
    assert home_result.stdout == "/home/tester/assayer_runs"

    user_result = subprocess.run(
        [bash, "-c", f"printf %s {_probe_path_expr('/scratch/$USER/runs')}"],
        encoding="utf-8",
        capture_output=True,
        env={**os.environ, "USER": "alice"},
        check=False,
    )
    assert user_result.stdout == "/scratch/alice/runs"


# ---------------------------------------------------------------------------
# PL-2：geometry 失败必须同时写状态与退出码
# ---------------------------------------------------------------------------


def _assert_failure_branch(script: str, marker: str) -> None:
    """失败分支里 ``STAGING_FAILED`` 与 ``EXIT_CODE`` 必须写进同一个 ``.assayer_status``。"""
    lines = script.splitlines()
    index = next(number for number, line in enumerate(lines) if marker in line)
    window = "\n".join(lines[index : index + 3])
    assert ">> .assayer_status" in window
    assert 'echo "EXIT_CODE=4"' in window
    assert "exit 4" in window
    assert window.index(marker) < window.index("EXIT_CODE=4")


def test_geometry_failure_writes_exit_code_in_the_local_script(context, si_poscar):
    """``prepare: [geometry]`` 的两条失败路径（源缺失 / 写回失败）都要写 ``EXIT_CODE``。"""
    plan = _plan(context, "qe_local", si_poscar)
    script = _render(context, "qe_local", plan.steps[1])

    _assert_failure_branch(script, "STAGING_FAILED=geometry:missing-source")
    _assert_failure_branch(script, "STAGING_FAILED=geometry:patch-failed")


def test_geometry_failure_writes_exit_code_in_the_jinja_platforms(context, si_poscar):
    """SLURM/PBS/LSF 共用 ``_body.j2`` + 同一个 ``prepare_lines``：不能只在 local 上修。"""
    plan = _plan(context, "qe_local", si_poscar)
    step = plan.steps[1]
    engine = context.engine("qe", platform="qe_local")
    files = files_from_render_output(render_step(engine, step), step)
    # 借 generic_slurm 的模板，把 QE 的可执行名补进去（平台与引擎本来就无关）
    base = context.platform("generic_slurm")
    env = base.env.model_copy(update={"executables": {**base.env.executables, "qe": "pw.x"}})
    script = create_adapter(base.model_copy(update={"env": env})).render_submit_script(
        step, files=dict(files)
    )

    _assert_failure_branch(script, "STAGING_FAILED=geometry:missing-source")
    _assert_failure_branch(script, "STAGING_FAILED=geometry:patch-failed")


def test_heartbeat_needs_exit_code_which_is_why_geometry_must_write_it():
    """根因留证：只有 ``STAGING_FAILED`` 时 ``read_heartbeat`` 仍报"仍在运行"。"""
    started_only = "STARTED_AT=2026-12-13T00:00:00Z\nSTAGING_FAILED=geometry:patch-failed\n"
    content, note = read_heartbeat(_StatusAdapter(started_only), "runs/x")
    assert content == ""
    assert "仍在运行" in note

    finished = started_only + "EXIT_CODE=4\nFINISHED_AT=2026-12-13T00:00:01Z\n"
    content, note = read_heartbeat(_StatusAdapter(finished), "runs/x")
    assert "EXIT_CODE=4" in content
    assert note == ""


# ---------------------------------------------------------------------------
# PL-3：POTCAR 拼装失败必须中止，引擎调用不可达；且留下 FINISHED_AT 终态证据
# ---------------------------------------------------------------------------


def test_potcar_assembly_failure_aborts_before_the_engine_in_the_local_script(context, si_poscar):
    """``bash -s`` 的退出码必须被检查：失败即 ``exit 3``，后面的引擎调用不可达。"""
    plan = _plan(context, "local", si_poscar)
    script = _render(context, "local", plan.steps[0])
    lines = script.splitlines()

    # heredoc 结束行（等于标记本身的那一行）之后紧跟退出码闸门
    block_end = max(
        number for number, line in enumerate(lines) if line.strip() == "ASSAYER_POTCAR_BLOCK"
    )
    guard = "\n".join(lines[block_end + 1 : block_end + 10])
    assert "ASSAYER_POTCAR_EXIT=$?" in guard
    assert '"$ASSAYER_POTCAR_EXIT" -ne 0' in guard
    assert "exit 3" in guard
    # 保留拼装程序自己写的 EXIT_CODE=3 证据；只在它没写成时才补写（不重复写）
    assert 'grep -q "^EXIT_CODE=" .assayer_status' in guard
    assert 'echo "EXIT_CODE=3"' in guard

    engine_line = next(
        number for number, line in enumerate(lines) if "$ASSAYER_LAUNCH $ASSAYER_EXEC" in line
    )
    assert engine_line > block_end + 9


def test_potcar_assembly_failure_aborts_before_the_engine_in_the_jinja_platforms(
    context, si_poscar
):
    """``_body.j2`` 走的是直嵌 ``python3``：同样要有退出码闸门。"""
    plan = _plan(context, "local", si_poscar)
    step = plan.steps[0]
    engine = context.engine("vasp", platform="local")
    files = files_from_render_output(render_step(engine, step), step)
    script = create_adapter(context.platform("generic_slurm")).render_submit_script(
        step, files=dict(files)
    )
    lines = script.splitlines()

    block_end = max(
        number for number, line in enumerate(lines) if line.strip() == "ASSAYER_POTCAR_ASSEMBLY"
    )
    guard = "\n".join(lines[block_end + 1 : block_end + 10])
    assert "ASSAYER_POTCAR_EXIT=$?" in guard
    assert '"$ASSAYER_POTCAR_EXIT" -ne 0' in guard
    assert "exit 3" in guard
    assert 'grep -q "^EXIT_CODE=" .assayer_status' in guard

    engine_line = next(
        number for number, line in enumerate(lines) if "$ASSAYER_LAUNCH $ASSAYER_EXEC" in line
    )
    assert engine_line > block_end + 9


def test_potcar_assembly_failure_writes_finished_at_and_heartbeat_is_terminal(tmp_path):
    """拼装程序失败时必须写 ``EXIT_CODE=3`` **和** ``FINISHED_AT``（否则 finished_at=None）。"""
    from assayer.platforms.potcar_assembly import potcar_assembly_program

    # 没有 POTCAR.manifest.json ⇒ fail('no-manifest')
    result = subprocess.run(
        [sys.executable, "-"],
        input=potcar_assembly_program(),
        encoding="utf-8",
        capture_output=True,
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 3, result.stderr
    status = (tmp_path / ".assayer_status").read_text(encoding="utf-8")
    assert "POTCAR_MISSING=no-manifest" in status
    assert "EXIT_CODE=3" in status
    assert "FINISHED_AT=" in status

    content, note = read_heartbeat(_StatusAdapter(status), "runs/x")
    assert "EXIT_CODE=3" in content
    assert note == ""


@pytest.mark.skipif(_bash_binary() is None, reason="本机没有可用的 bash")
def test_rendered_local_potcar_script_really_aborts(context, si_poscar, tmp_path):
    """真正执行渲染出的 run.sh：拼装失败退 3、留双证据、且从未启动引擎。"""
    bash = _bash_binary()
    assert bash is not None
    plan = _plan(context, "local", si_poscar)
    work = tmp_path / "step"
    work.mkdir()
    (work / "run.sh").write_text(_render(context, "local", plan.steps[0]), encoding="utf-8")
    # Git bash 里不一定有可用的 python3：用一个指向当前解释器的 shim
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    shim = bin_dir / "python3"
    shim.write_text(f'#!/bin/sh\nexec "{_posix_python()}" "$@"\n', encoding="utf-8")
    shim.chmod(0o755)

    result = subprocess.run(
        [bash, "run.sh"],
        cwd=work,
        encoding="utf-8",
        capture_output=True,
        env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
        timeout=120,
        check=False,
    )

    assert result.returncode == 3, result.stdout + result.stderr
    status = (work / ".assayer_status").read_text(encoding="utf-8")
    assert "POTCAR_MISSING=no-manifest" in status
    assert "EXIT_CODE=3" in status
    assert "FINISHED_AT=" in status
    assert not (work / "vasp.out").exists(), "引擎不该在拼装失败后被启动"


# ---------------------------------------------------------------------------
# PL-4：提交命令失败时非零，submit 报错而不是记 job_id
# ---------------------------------------------------------------------------


def test_submit_command_chains_with_and_so_failures_are_not_masked(context):
    transport = ScriptedTransport(_ok)
    adapter = create_adapter(context.platform("local"), transport=transport)

    handle = adapter.submit("runs/run/scf", "run.sh")

    command = transport.commands[-1]
    # before（缺陷）：(setsid …); echo job_id —— cd/chmod/setsid 失败被 echo 掩盖
    assert "; echo " not in command
    assert "&& echo " in command
    assert "setsid -f bash -c" in command
    # job_id 只在整条命令（cd/chmod/setsid）都成功后才打印
    assert command.rstrip().endswith(f"echo {shlex.quote(handle.remote_job_id)}")


@pytest.mark.parametrize("exit_code", [1, 2, 127])
def test_submit_raises_instead_of_recording_a_job_id_when_the_launch_fails(context, exit_code):
    """远端返回码非零 → 明确报错，绝不返回一个"已提交"的 JobHandle。"""

    def handler(command: str) -> CommandResult:
        return CommandResult(
            command=command, exit_code=exit_code, stderr="cd: no such file or directory"
        )

    transport = ScriptedTransport(handler)
    adapter = create_adapter(context.platform("local"), transport=transport)

    with pytest.raises(PlatformError, match="启动远端作业失败"):
        adapter.submit("runs/run/scf", "run.sh")

    assert transport.commands, "提交命令确实发出去了（只是失败了）"
