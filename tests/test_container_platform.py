"""容器化运行环境（P5-03）。

**验收判据**（任务清单 P5-03）："容器内可复现运行"。这组用例钉的是**离线可判定的那一半**：

1. **渲染**：容器前缀套在"启动器 + 引擎"外面，作业脚本、心跳、上游等待仍留在宿主机；
   四个平台（local/slurm/pbs/lsf）用的是同一套拼法（一个函数，不是四份）。
2. **配置**：只有声明式的 ``env.container`` 才生效；``docker`` + ``mpi: outside`` 这种
   在集群上一定会坏的组合，在校验层就拒绝（而不是等作业跑起来才发现）。
3. **证据**：提交前探测运行时/镜像/内容哈希，探不到就**拒绝提交**；探到的进溯源。
   哈希与配置不符是硬错误——那是"可复现"的锚点断了。

"真的在容器里跑出结果"这一半不在这里：验收时在容器机上用真 docker +
真 QE 镜像跑过 ``submit → status → fetch``。
这些用例保证的是命令形状、失败路径与配置边界。
"""

from __future__ import annotations

import pytest

from assayer.models.calc import CalcSpec, Request
from assayer.models.material import MaterialSpec
from assayer.models.platform import ContainerConfig
from assayer.planner.plan import Planner
from assayer.platforms.container import (
    container_digest_command,
    container_prefix,
    launch_prefix,
    normalize_digest,
    parse_container_digest,
)
from assayer.platforms.local.adapter import render_env_probe_script
from assayer.platforms.registry import create_adapter
from fake_remote import FakeTransport

#: 一个"看起来像"的镜像哈希（用例只关心形状与比较逻辑）
_DIGEST_A = "sha256:" + "a" * 64
_DIGEST_B = "sha256:" + "b" * 64


def _step(context, platform: str, si_poscar, *, request_id: str = "container-render"):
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


def _with_container(spec, container: ContainerConfig | None):
    env = spec.env.model_copy(update={"container": container})
    return spec.model_copy(update={"env": env})


def _adapter(context, platform: str, container: ContainerConfig | None, transport=None):
    return create_adapter(
        _with_container(context.platform(platform), container), transport=transport
    )


def _render(context, platform: str, step, container: ContainerConfig | None) -> str:
    from assayer.cli.common import files_from_render_output, render_step

    spec = context.platform(platform)
    engine = context.engine(spec.engine, platform=platform)
    files = files_from_render_output(render_step(engine, step), step)
    adapter = create_adapter(_with_container(spec, container))
    return adapter.render_submit_script(step, files=dict(files))


def _launch_line(script: str) -> str:
    for line in script.splitlines():
        if line.startswith("ASSAYER_LAUNCH="):
            return line
    raise AssertionError("提交脚本里没有 ASSAYER_LAUNCH")


# ---------------------------------------------------------------------------
# 1) 命令形状：容器套在引擎外面
# ---------------------------------------------------------------------------


def test_without_container_the_launcher_is_unchanged(context, si_poscar):
    step = _step(context, "qe_local", si_poscar)
    script = _render(context, "qe_local", step, None)

    line = _launch_line(script)
    cores = step.resource_request.total_cores
    assert line == f'ASSAYER_LAUNCH="mpirun -np {cores}"'
    assert "docker" not in script and "apptainer" not in script


def test_docker_runs_the_launcher_inside_one_container(context, si_poscar):
    step = _step(context, "qe_local", si_poscar)
    container = ContainerConfig(runtime="docker", image="assayer/qe:7.6")
    script = _render(context, "qe_local", step, container)

    cores = step.resource_request.total_cores
    line = _launch_line(script)
    # 前缀里**没有引号**：整串已经在一个双引号里，再套引号会截断
    assert line == (
        'ASSAYER_LAUNCH="docker run --rm --user $(id -u):$(id -g) '
        "-v $PWD:$PWD -w $PWD assayer/qe:7.6 "
        f'mpirun -np {cores}"'
    )
    # 引擎仍然是通过 ASSAYER_EXEC 调用（容器只是前缀），参数在脚本里
    assert "$ASSAYER_LAUNCH $ASSAYER_EXEC" in script


def test_apptainer_runs_one_container_per_rank(context, si_poscar):
    step = _step(context, "qe_local", si_poscar)
    container = ContainerConfig(runtime="apptainer", image="/opt/images/qe-7.6.sif")
    line = _launch_line(_render(context, "qe_local", step, container))

    cores = step.resource_request.total_cores
    assert line == (
        f'ASSAYER_LAUNCH="mpirun -np {cores} '
        'apptainer exec --bind $PWD:$PWD --pwd $PWD /opt/images/qe-7.6.sif"'
    )


def test_extra_binds_env_and_args_are_kept_in_order():
    container = ContainerConfig(
        runtime="docker",
        image="assayer/qe:7.6",
        binds=["/opt/pseudo:/opt/pseudo:ro"],
        env_passthrough=["OMP_NUM_THREADS"],
        extra_args=["--env", "HOME=/tmp"],
    )

    tokens = container_prefix(container, launcher="mpirun -np 4").split()

    assert tokens[:2] == ["docker", "run"]
    assert tokens.index("/opt/pseudo:/opt/pseudo:ro") > tokens.index("-v")
    assert tokens[tokens.index("OMP_NUM_THREADS") - 1] == "-e"
    # extra_args 原样进去，且在镜像**之前**（docker 的选项不能出现在镜像之后）
    assert tokens.index("HOME=/tmp") < tokens.index("assayer/qe:7.6")
    assert tokens[-4:] == ["assayer/qe:7.6", "mpirun", "-np", "4"]


def test_launch_prefix_without_container_is_byte_identical():
    assert launch_prefix(launcher="mpirun", flags="-np 4", container=None) == "mpirun -np 4"
    assert launch_prefix(launcher="srun", flags="", container=None) == "srun"


@pytest.mark.parametrize("platform", ["generic_slurm", "generic_pbs", "generic_lsf"])
def test_every_scheduler_wraps_the_engine_the_same_way(context, si_poscar, platform):
    """四个平台同一套拼法：容器是**平台属性**，不是某条路径的私事。"""
    step = _step(context, platform, si_poscar)
    container = ContainerConfig(runtime="apptainer", image="/opt/images/vasp.sif")
    script = _render(context, platform, step, container)

    line = _launch_line(script)
    assert "apptainer exec --bind $PWD:$PWD --pwd $PWD /opt/images/vasp.sif" in line
    # 调度器指令不受影响（容器只出现在运行引擎的那一条命令里）
    assert "#SBATCH" in script or "#PBS" in script or "#BSUB" in script


# ---------------------------------------------------------------------------
# 2) 配置边界：会在集群上坏掉的组合，在校验层就拒绝
# ---------------------------------------------------------------------------


def test_docker_cannot_run_one_container_per_rank():
    with pytest.raises(ValueError, match="mpi: outside"):
        ContainerConfig(runtime="docker", image="assayer/qe:7.6", mpi="outside")


def test_auto_mpi_follows_the_runtime():
    assert ContainerConfig(runtime="docker", image="x").launcher_inside is True
    assert ContainerConfig(runtime="podman", image="x").launcher_inside is True
    assert ContainerConfig(runtime="apptainer", image="/x.sif").launcher_inside is False
    assert (
        ContainerConfig(runtime="apptainer", image="/x.sif", mpi="inside").launcher_inside is True
    )


@pytest.mark.parametrize(
    "binds",
    [
        ["/opt/pseudo"],  # 没有冒号
        ["relative/path:/opt/pseudo"],  # 宿主侧不是绝对路径
        ["~/pseudo:/opt/pseudo"],  # ~ 在双引号里不展开
        ["/opt/pseudo:/opt/pseudo:rx"],  # 模式只能是 ro/rw
        ["/opt/pse udo:/opt/pseudo"],  # 空白会按词拆开
    ],
)
def test_bind_specs_are_validated(binds):
    with pytest.raises(ValueError):
        ContainerConfig(runtime="docker", image="assayer/qe:7.6", binds=binds)


@pytest.mark.parametrize("image", ["assayer/qe:7.6; rm -rf /", "img$(id)", "img`x`", "a b"])
def test_image_reference_rejects_shell_metacharacters(image):
    with pytest.raises(ValueError, match="镜像引用含不安全字符"):
        ContainerConfig(runtime="docker", image=image)


def test_builtin_platforms_do_not_hardcode_a_container(context):
    """容器是**站点属性**：内置平台一律不带 ``env.container``。

    镜像名、挂载路径、运行时都跟站点绑定（作者机器上的路径对别人没意义），所以
    内置平台只给"怎么配"的说明，用户在**项目层** ``$PROJECT/config/platforms/*.yaml``
    自己声明（用户手册 03 §3.5）。这条用例防的是"把某台机器的容器配置又写回内置"。
    """
    for name in context.platform_names():
        assert context.platform(name).env.container is None, f"{name} 不该内置容器"


def test_builtin_platforms_carry_no_private_site_details(context):
    """内置平台只能用占位主机名或本机：真实站点（内网 IP、域名、账号）放项目/用户层。

    曾经有三份内置平台直接指向作者的验收机（内网私有地址），随 wheel 分发给所有人。
    这条守卫把"内网地址混进发布物"变成可执行的断言。
    """
    for name in context.platform_names():
        host = context.platform(name).connection.host or ""
        assert host == "localhost" or host.endswith(".invalid"), (
            f"内置平台 {name} 的主机 {host!r} 看起来是真实站点；"
            "站点配置应放 $PROJECT/config/platforms/ 或 ~/.assayer/config/platforms/，不进发布物"
        )


# ---------------------------------------------------------------------------
# 3) 内容哈希：两种运行时的口径
# ---------------------------------------------------------------------------


def test_digest_command_matches_the_runtime():
    docker = ContainerConfig(runtime="docker", image="assayer/qe:7.6")
    sif = ContainerConfig(runtime="apptainer", image="/opt/images/qe.sif")
    uri = ContainerConfig(runtime="apptainer", image="docker://ubuntu:24.04")

    assert "image inspect" in (container_digest_command(docker) or "")
    assert (container_digest_command(sif) or "").startswith("sha256sum ")
    # apptainer 直接跑 registry 镜像：没有本地文件可算，如实说"不知道"
    assert container_digest_command(uri) is None


def test_digest_parsing_normalizes_to_sha256_prefix():
    docker = ContainerConfig(runtime="docker", image="assayer/qe:7.6")
    sif = ContainerConfig(runtime="apptainer", image="/opt/images/qe.sif")

    assert parse_container_digest(docker, _DIGEST_A + "\n") == _DIGEST_A
    assert parse_container_digest(sif, "a" * 64 + "  /opt/images/qe.sif") == _DIGEST_A
    assert parse_container_digest(sif, "not-a-hash  /opt/images/qe.sif") is None
    assert parse_container_digest(docker, "") is None


def test_normalize_digest_accepts_both_spellings():
    assert normalize_digest("a" * 64) == _DIGEST_A
    assert normalize_digest(_DIGEST_A.upper()) == _DIGEST_A
    assert normalize_digest(None) is None


# ---------------------------------------------------------------------------
# 4) 探测与溯源：探不到就不许提交
# ---------------------------------------------------------------------------


def test_probe_reports_a_missing_runtime(context, tmp_path):
    container = ContainerConfig(runtime="docker", image="assayer/qe:7.6")
    adapter = _adapter(context, "qe_local", container, FakeTransport(tmp_path / "remote"))

    probe = adapter.probe_container()

    assert probe is not None
    assert probe.runtime_available is False
    assert any("不可用" in item for item in probe.errors)
    assert adapter.container_facts() == {}


def test_probe_reads_the_image_digest(context, tmp_path):
    container = ContainerConfig(runtime="docker", image="assayer/qe:7.6")
    transport = FakeTransport(
        tmp_path / "remote",
        container_runtime="docker",
        container_version="29.9.1",
        container_images={"assayer/qe:7.6": _DIGEST_A},
    )
    adapter = _adapter(context, "qe_local", container, transport)

    probe = adapter.probe_container()

    assert probe is not None and probe.ok
    assert probe.runtime_version == "29.9.1"
    assert probe.digest == _DIGEST_A
    assert adapter.container_facts() == {
        "runtime": "docker",
        "image": "assayer/qe:7.6",
        "digest": _DIGEST_A,
        "runtime_version": "29.9.1",
    }


def test_probe_flags_a_digest_mismatch(context, tmp_path):
    """镜像被重建而配置没改 = 这条平台算出来的结果不可复现，必须硬报。"""
    container = ContainerConfig(runtime="docker", image="assayer/qe:7.6", image_digest=_DIGEST_B)
    transport = FakeTransport(
        tmp_path / "remote",
        container_runtime="docker",
        container_images={"assayer/qe:7.6": _DIGEST_A},
    )
    adapter = _adapter(context, "qe_local", container, transport)

    probe = adapter.probe_container()

    assert probe is not None
    assert probe.ok is False
    assert any("与配置不符" in item for item in probe.errors)


def test_probe_reads_a_sif_file_hash(context, tmp_path):
    container = ContainerConfig(runtime="apptainer", image="/opt/images/qe.sif")
    transport = FakeTransport(
        tmp_path / "remote",
        container_runtime="apptainer",
        container_version="1.3.6",
        container_sif={"/opt/images/qe.sif": "a" * 64},
    )
    adapter = _adapter(context, "qe_local", container, transport)

    probe = adapter.probe_container()

    assert probe is not None and probe.ok
    assert probe.digest == _DIGEST_A


def test_probe_checks_the_engine_inside_the_image(context, tmp_path):
    """宿主机上没有 ``pw.x`` 是正常的；镜像是**不是**真的有它，要进去看。"""
    container = ContainerConfig(runtime="docker", image="assayer/qe:7.6")
    transport = FakeTransport(
        tmp_path / "remote",
        container_runtime="docker",
        container_images={"assayer/qe:7.6": _DIGEST_A},
        container_binaries={"pw.x"},
    )
    adapter = _adapter(context, "qe_local", container, transport)

    probe = adapter.probe_environment()

    assert probe.container is not None and probe.container.ok
    assert probe.executables["qe"] == "pw.x"
    assert not any("找不到" in item for item in probe.warnings)
    assert "容器 docker 可用" in render_env_probe_script(probe)


def test_probe_warns_when_the_image_lacks_the_engine(context, tmp_path):
    container = ContainerConfig(runtime="docker", image="assayer/qe:7.6")
    transport = FakeTransport(
        tmp_path / "remote",
        container_runtime="docker",
        container_images={"assayer/qe:7.6": _DIGEST_A},
        container_binaries=set(),
    )
    adapter = _adapter(context, "qe_local", container, transport)

    probe = adapter.probe_environment()

    assert probe.executables["qe"] == ""
    assert any("找不到 pw.x" in item for item in probe.warnings)


def test_provenance_facts_carry_the_container(context):
    """容器事实是**运行级**的：提交时写进 ``runs.metadata``，结果溯源从这里补。"""
    from assayer.models.records import RunRecord

    context.store.save_run(
        RunRecord(
            run_id="run-container",
            platform="my-container",
            material_fingerprint="fp",
            metadata={
                "container": {
                    "runtime": "docker",
                    "image": "assayer/qe:7.6",
                    "digest": _DIGEST_A,
                }
            },
        )
    )

    facts = context.store.provenance_facts("run-container", "step-1")

    assert facts["platform"] == "my-container"
    assert facts["container"]["digest"] == _DIGEST_A


def test_provenance_facts_do_not_invent_a_container(context):
    """没容器就不填——"这条结果没用容器"与"容器信息丢了"必须能分开。"""
    from assayer.models.records import RunRecord

    context.store.save_run(
        RunRecord(run_id="run-plain", platform="local", material_fingerprint="fp")
    )

    assert "container" not in context.store.provenance_facts("run-plain", "step-1")
