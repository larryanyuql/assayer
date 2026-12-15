"""PBS/Torque 与 LSF 适配器（P5-02）。

**验收判据**（任务清单 P5-02）："新增调度器不改动核心代码"。
所以这组用例钉四件事：

1. **渲染**：``#PBS``/``#BSUB`` 指令一行一条、关键指令齐全；LSF 的墙钟**不带秒**。
2. **三份脚本的主体逐字一致**（``_body.j2`` 共用）：调度器之间只许差头部与工作目录，
   否则"SLURM 上判据齐全、PBS 上收敛判据丢了"这种事故只会出现在某一条路径上。
3. **状态解释**：``C``/``DONE`` 只是"跑完了"，成败看退出码；**没有退出码就说不知道**
   （映射成 ``UNKNOWN``），绝不猜成功——猜成功会写出错的结果库。
4. **命令形状**：``qsub`` 带 ``-W depend=afterok:``、``bsub`` **从标准输入**读脚本
   （``< job.lsf``）、作业号解析（PBS 带 ``.server`` 后缀、LSF 是 ``Job <1234>``）。

真实 PBS/LSF 集群**没有**：本仓库只有 ``test-host``（无调度器），所以这些用例是
"按厂商文档格式构造输入 + 假远端解释命令"，与 ``test_slurm_render.py`` 同一定位。
"""

from __future__ import annotations

import re

import pytest

from assayer.models.calc import CalcSpec, Request
from assayer.models.material import MaterialSpec
from assayer.planner.plan import Planner
from assayer.platforms.base import PlatformError, SchedulerState
from assayer.platforms.lsf.adapter import (
    LsfAdapter,
    lsf_state_from_row,
    lsf_walltime,
    parse_bjobs_rows,
)
from assayer.platforms.lsf.adapter import (
    _dependency_option as _lsf_dependency,
)
from assayer.platforms.pbs.adapter import (
    PbsAdapter,
    parse_qstat_records,
    pbs_state_from_record,
)
from assayer.platforms.pbs.adapter import (
    _dependency_option as _pbs_dependency,
)
from assayer.platforms.pbs.adapter import (
    job_details_from_record as pbs_details,
)
from assayer.platforms.registry import create_adapter
from fake_remote import FakeTransport

#: 一条可被 qsub 解析的指令：``#PBS -opt value`` / ``#PBS -l nodes=1:ppn=32``
_PBS_LINE = re.compile(r"^#PBS -\S+(?: \S+)?$")
#: 一条可被 bsub 解析的指令：``#BSUB -R "span[hosts=1]"``（值里可以有引号与空格）
_LSF_LINE = re.compile(r"^#BSUB -[A-Za-z]+(?: .+)?$")


def _step(context, platform: str, si_poscar, *, request_id: str = "sched-render"):
    """用真实平台配置规划出一步作业（离线，不连任何主机）。"""
    material = MaterialSpec.from_poscar(str(si_poscar))
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform=platform,
    )
    spec = context.platform(platform)
    plan = Planner(
        context.registry,
        spec,
        context.engine(spec.engine, platform=platform),
    ).plan(request, request_id=request_id)
    return plan.steps[0]


def _adapter(context, platform: str, transport=None):
    return create_adapter(context.platform(platform), transport=transport)


# ---------------------------------------------------------------------------
# 1) 渲染：指令形状
# ---------------------------------------------------------------------------


def test_pbs_directives_are_one_per_line_and_complete(context, si_poscar, submit_script):
    step = _step(context, "generic_pbs", si_poscar)
    resources = step.resource_request
    script, _files = submit_script(context, "generic_pbs", step)
    directives = [line for line in script.splitlines() if line.startswith("#PBS")]

    assert directives, "渲染结果里没有 #PBS 指令"
    for line in directives:
        assert line.count("#PBS") == 1, f"一行里有多条 #PBS：{line!r}"
        assert _PBS_LINE.match(line), f"不是可解析的单条 #PBS：{line!r}"

    joined = "\n".join(directives)
    for option in ("-N ", "-q ", "-l nodes=", "-l walltime=", "-j oe"):
        assert option in joined, f"缺少 PBS 指令 {option!r}"
    # 资源申请照作业自己的（规划期算出来的），不是平台默认值
    assert f"#PBS -l nodes={resources.nodes}:ppn={resources.cores_per_node}" in directives
    # PBS 的墙钟就是 HH:MM:SS，不需要换算
    assert f"#PBS -l walltime={resources.walltime}" in directives
    # 不许漏进别的调度器的指令
    assert "#SBATCH" not in script
    assert "#BSUB" not in script


def test_pbs_script_uses_pbs_workdir_and_job_id(context, si_poscar, submit_script):
    step = _step(context, "generic_pbs", si_poscar)
    script, _files = submit_script(context, "generic_pbs", step)

    assert 'ASSAYER_WORKDIR="${PBS_O_WORKDIR:-$(cd "$(dirname "$0")" && pwd)}"' in script
    assert 'echo "PBS_JOBID=${PBS_JOBID:-unknown}"' in script
    assert "ASSAYER_SCHEDULER=pbs" in script
    assert script.rstrip().endswith("exit $ASSAYER_EXIT")


def test_lsf_directives_are_one_per_line_and_complete(context, si_poscar, submit_script):
    step = _step(context, "generic_lsf", si_poscar)
    resources = step.resource_request
    script, _files = submit_script(context, "generic_lsf", step)
    directives = [line for line in script.splitlines() if line.startswith("#BSUB")]

    assert directives, "渲染结果里没有 #BSUB 指令"
    for line in directives:
        assert line.count("#BSUB") == 1, f"一行里有多条 #BSUB：{line!r}"
        assert _LSF_LINE.match(line), f"不是可解析的单条 #BSUB：{line!r}"

    joined = "\n".join(directives)
    for option in ("-J ", "-q ", "-n ", "-W ", "-o ", "-e "):
        assert option in joined, f"缺少 LSF 指令 {option!r}"
    # ``-n`` 是**总槽位**，不是每节点核数
    assert f"#BSUB -n {resources.total_cores}" in directives
    assert "#SBATCH" not in script
    assert "#PBS" not in script


def test_lsf_walltime_never_carries_seconds(context, si_poscar, submit_script):
    """``#BSUB -W`` 只认 ``[hour:]minute``：照抄 ``HH:MM:SS`` 会被 bsub 拒收。"""
    step = _step(context, "generic_lsf", si_poscar)
    script, _files = submit_script(context, "generic_lsf", step)

    walltime = [line for line in script.splitlines() if line.startswith("#BSUB -W ")]
    assert len(walltime) == 1, walltime
    value = walltime[0].split(" ", 2)[2]
    assert len(value.split(":")) == 2, f"LSF 墙钟必须是 [hour:]minute，实际 {value!r}"
    assert value == lsf_walltime(step.resource_request.walltime)


def test_lsf_walltime_rounds_up_to_whole_minutes():
    assert lsf_walltime("24:00:00") == "24:00"
    assert lsf_walltime("01:30:00") == "1:30"
    assert lsf_walltime("00:00:30") == "0:01"  # 向上取整：宁可多排一分钟
    assert lsf_walltime("90") == "1:30"  # 单段数字按分钟（与 SLURM --time 同义）


_SCHEDULER_DIRECTIVE = re.compile(r"^#(SBATCH|PBS|BSUB)\b")
_IDENTITY_ECHO = re.compile(
    r'^\s*echo "(SLURM_JOB_ID|PBS_JOBID|LSB_JOBID|ASSAYER_SCHEDULER)='
)  #: 各模板对"工作目录从哪来"的解释（SLURM 说 $SLURM_SUBMIT_DIR、PBS 说 $PBS_O_WORKDIR……）
_WORKDIR_COMMENT = re.compile(r"^# (sbatch|qsub|LSF)\b")
_HEADER_COMMENT = ("模板真源", "提交方式", "渲染时间")


def _body_lines(script: str) -> list[str]:
    """剥掉"调度器专属"的行，剩下的就是必须逐字一致的公共主体。"""
    kept: list[str] = []
    for line in script.splitlines():
        stripped = line.strip()
        if _SCHEDULER_DIRECTIVE.match(stripped):
            continue
        if _IDENTITY_ECHO.match(line) or stripped.startswith("ASSAYER_WORKDIR="):
            continue
        if stripped.startswith("ASSAYER_LAUNCH="):
            # 并行启动器是**平台**的知识（srun / mpirun），不属于公共主体
            continue
        if _WORKDIR_COMMENT.match(stripped):
            continue
        if any(marker in line for marker in _HEADER_COMMENT):
            continue
        kept.append(line)
    return kept


def test_three_schedulers_share_the_same_body(context, si_poscar, submit_script):
    """SLURM / PBS / LSF 的主体必须逐字一致（``_body.j2`` 共用）。"""
    step = _step(context, "generic_slurm", si_poscar, request_id="body-slurm")
    slurm, _ = submit_script(context, "generic_slurm", step)
    step = _step(context, "generic_pbs", si_poscar, request_id="body-pbs")
    pbs, _ = submit_script(context, "generic_pbs", step)
    step = _step(context, "generic_lsf", si_poscar, request_id="body-lsf")
    lsf, _ = submit_script(context, "generic_lsf", step)

    body = _body_lines(slurm)
    assert body, "剥掉调度器指令后脚本是空的"
    assert _body_lines(pbs) == body, "PBS 的主体与 SLURM 不一致"
    assert _body_lines(lsf) == body, "LSF 的主体与 SLURM 不一致"
    # 主体里必须有这三样：心跳写回、收敛判据、真实退出码
    joined = "\n".join(body)
    assert "EXIT_CODE=$ASSAYER_EXIT" in joined
    assert "CONVERGED=$ASSAYER_CONVERGED" in joined
    assert body[-1] == "exit $ASSAYER_EXIT"


_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?(ASSAYER_[A-Z0-9_]+)=", re.MULTILINE)
_REFERENCE = re.compile(r"\$\{?(ASSAYER_[A-Z0-9_]+)")


def test_every_assayer_variable_is_assigned_before_use(context, si_poscar, submit_script):
    """脚本里每个 ``$ASSAYER_*`` 都必须在脚本里被赋值过。

    2026-12-03 在假 PBS 上**真跑**撞到的：模板写 ``ASSayer_EXIT``（驼峰），而摘要块
    用的是 ``$ASSAYER_EXIT``。脚本开头 ``set -u``，于是摘要那一步让**整个作业以 1 退出**——
    VASP 明明算对了（``.assayer_status`` 里 ``EXIT_CODE=0``/``CONVERGED=1``），
    调度器与三源判定看到的却是失败。渲染测试发现不了这种错，因为两处拼写都"合法"。
    """
    for platform in ("generic_slurm", "generic_pbs", "generic_lsf"):
        step = _step(context, platform, si_poscar, request_id=f"vars-{platform}")
        script, _files = submit_script(context, platform, step)
        assigned = set(_ASSIGNMENT.findall(script))
        referenced = set(_REFERENCE.findall(script))
        missing = sorted(referenced - assigned)
        assert not missing, f"{platform}：引用了未赋值的变量 {missing}（set -u 下会直接退出）"


# ---------------------------------------------------------------------------
# 2) 状态解释
# ---------------------------------------------------------------------------

_QSTAT_F = """\
Job Id: 100.server
    Job_Name = assayer_Si
    job_state = R
    queue = batch
    Exit_status = 0

Job Id: 101.server
    Job_Name = assayer_Si
    job_state = C
    exit_status = 0

Job Id: 102.server
    Job_Name = assayer_Si
    job_state = C
    exit_status = 1
"""


def test_qstat_records_are_parsed():
    records = parse_qstat_records(_QSTAT_F)

    assert set(records) == {"100.server", "101.server", "102.server"}
    assert records["100.server"]["job_state"] == "R"
    assert records["101.server"]["Job_Name"] == "assayer_Si"


def test_pbs_states_follow_the_letter_and_the_exit_code():
    records = parse_qstat_records(_QSTAT_F)

    assert pbs_state_from_record(records["100.server"]) is SchedulerState.RUNNING
    # ``C`` + 0 = 成功；``C`` + 1 = 失败（PBS 的 C 只说明"跑完了"）
    assert pbs_state_from_record(records["101.server"]) is SchedulerState.COMPLETED
    assert pbs_state_from_record(records["102.server"]) is SchedulerState.FAILED


def test_pbs_completed_without_exit_status_is_unknown():
    """没有退出码就**不知道**，不猜成功（猜成功会写出错的结果库）。"""
    record = {"job_state": "C"}

    assert pbs_state_from_record(record) is SchedulerState.UNKNOWN


def test_pbs_queue_letters_map_to_pending():
    for letter in ("Q", "W", "T"):
        assert pbs_state_from_record({"job_state": letter}) is SchedulerState.PENDING
    assert pbs_state_from_record({"job_state": "H"}) is SchedulerState.SUSPENDED
    assert pbs_state_from_record({"job_state": "Z"}) is SchedulerState.UNKNOWN


def test_bjobs_rows_are_parsed():
    rows = parse_bjobs_rows("100 RUN -\n101 DONE 0\n102 DONE 1\nJob <103> is not found\n")

    assert rows == {"100": ("RUN", None), "101": ("DONE", "0"), "102": ("DONE", "1")}


def test_lsf_done_follows_the_exit_code():
    assert lsf_state_from_row("RUN", None) is SchedulerState.RUNNING
    assert lsf_state_from_row("PEND", None) is SchedulerState.PENDING
    assert lsf_state_from_row("DONE", "0") is SchedulerState.COMPLETED
    assert lsf_state_from_row("DONE", "1") is SchedulerState.FAILED
    assert lsf_state_from_row("DONE", None) is SchedulerState.UNKNOWN
    assert lsf_state_from_row("EXIT", "2") is SchedulerState.FAILED


def test_pbs_inspect_job_reports_preemption_from_comment():
    record = {"job_state": "S", "comment": "Job preempted by higher priority job"}

    details = pbs_details(record, job_id="100.server")

    assert details.preempted is True
    assert "preempted" in details.reason
    # 只是挂起、没有任何抢占字面证据时不许猜
    assert pbs_details({"job_state": "S"}).preempted is False


def test_lsf_ssusp_is_the_preemption_marker(context, tmp_path):
    transport = FakeTransport(
        tmp_path / "remote", scheduler_states={"100": "SSUSP"}, exit_codes={"100": 0}
    )
    adapter = LsfAdapter(context.platform("generic_lsf"), name="generic_lsf", transport=transport)

    details = adapter.inspect_job("100")

    assert details is not None
    assert details.preempted is True
    assert adapter.inspect_job("999") is None


# ---------------------------------------------------------------------------
# 3) 提交命令与依赖
# ---------------------------------------------------------------------------


def test_pbs_submit_uses_qsub_and_pins_dependency(context, tmp_path):
    transport = FakeTransport(tmp_path / "remote", job_id_start=100)
    adapter = PbsAdapter(context.platform("generic_pbs"), name="generic_pbs", transport=transport)

    handle = adapter.submit("runs/x/Si", "job.pbs", depends_on=["100.server", "101.server"])

    command = transport.submits[-1]
    assert "qsub" in command
    assert command.endswith("job.pbs")
    assert "-W depend=afterok:100.server:101.server" in command
    assert handle.remote_job_id == "100.fake"


def test_pbs_submit_without_dependency_has_no_depend_flag(context, tmp_path):
    transport = FakeTransport(tmp_path / "remote")
    adapter = PbsAdapter(context.platform("generic_pbs"), name="generic_pbs", transport=transport)

    adapter.submit("runs/x/Si", "job.pbs")

    assert "depend" not in transport.submits[-1]


def test_pbs_dependency_rejects_ids_that_pbs_would_reject():
    assert _pbs_dependency(None) == ""
    assert _pbs_dependency(["42"]) == "-W depend=afterok:42"
    with pytest.raises(PlatformError):
        _pbs_dependency(["local-1699999999"])


def test_lsf_submit_reads_the_script_from_stdin(context, tmp_path):
    """LSF 从**标准输入**读脚本：``bsub job.lsf`` 会被当成"要执行的命令"。"""
    transport = FakeTransport(tmp_path / "remote", job_id_start=700)
    adapter = LsfAdapter(context.platform("generic_lsf"), name="generic_lsf", transport=transport)

    handle = adapter.submit("runs/x/Si", "job.lsf", depends_on=["700", "701"])

    command = transport.submits[-1]
    assert "bsub" in command
    assert command.endswith("< job.lsf")
    assert '-w "done(700) && done(701)"' in command or "-w 'done(700) && done(701)'" in command
    assert handle.remote_job_id == "700"


def test_lsf_dependency_requires_numeric_ids():
    assert _lsf_dependency(["42", "43"]) == "-w 'done(42) && done(43)'"
    with pytest.raises(PlatformError):
        _lsf_dependency(["42.server"])


def test_pbs_query_reads_history_for_finished_jobs(context, tmp_path):
    transport = FakeTransport(
        tmp_path / "remote",
        scheduler_states={"100.server": "R", "101.server": "C"},
        exit_codes={"101.server": 0},
    )
    adapter = PbsAdapter(context.platform("generic_pbs"), name="generic_pbs", transport=transport)

    states = adapter.query(["100.server", "101.server", "999.server"])

    assert states["100.server"] is SchedulerState.RUNNING
    assert states["101.server"] is SchedulerState.COMPLETED
    assert states["999.server"] is SchedulerState.UNKNOWN


def test_lsf_query_reads_bjobs(context, tmp_path):
    transport = FakeTransport(
        tmp_path / "remote",
        scheduler_states={"100": "RUN", "101": "DONE"},
        exit_codes={"101": 1},
    )
    adapter = LsfAdapter(context.platform("generic_lsf"), name="generic_lsf", transport=transport)

    states = adapter.query(["100", "101", "999"])

    assert states["100"] is SchedulerState.RUNNING
    assert states["101"] is SchedulerState.FAILED
    assert states["999"] is SchedulerState.UNKNOWN


def test_pbs_cancel_uses_qdel(context, tmp_path):
    transport = FakeTransport(tmp_path / "remote")
    adapter = PbsAdapter(context.platform("generic_pbs"), name="generic_pbs", transport=transport)

    adapter.cancel("100.server")

    assert transport.cancelled == ["qdel 100.server"]


def test_lsf_cancel_uses_bkill(context, tmp_path):
    transport = FakeTransport(tmp_path / "remote")
    adapter = LsfAdapter(context.platform("generic_lsf"), name="generic_lsf", transport=transport)

    adapter.cancel("100")

    assert transport.cancelled == ["bkill 100"]


# ---------------------------------------------------------------------------
# 4) doctor：调度器一栏必须说真话
# ---------------------------------------------------------------------------


def test_pbs_probe_reports_the_scheduler(context, tmp_path):
    transport = FakeTransport(tmp_path / "remote", binaries={"qsub"})
    adapter = PbsAdapter(context.platform("generic_pbs"), name="generic_pbs", transport=transport)

    probe = adapter.probe_environment()

    assert probe.scheduler_name == "pbs"
    assert probe.scheduler_available is True
    assert not any("没有调度器" in item for item in probe.warnings)


def test_lsf_probe_warns_when_bsub_is_missing(context, tmp_path):
    transport = FakeTransport(tmp_path / "remote", binaries=set())
    adapter = LsfAdapter(context.platform("generic_lsf"), name="generic_lsf", transport=transport)

    probe = adapter.probe_environment()

    assert probe.scheduler_name == "lsf"
    assert probe.scheduler_available is False
    assert any("bsub" in item for item in probe.warnings)
