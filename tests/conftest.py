"""pytest 共享 fixture。

两条纪律：

1. **绝不触碰真实状态**：``ASSAYER_HOME`` 与 ``ASSAYER_PROJECT`` 都指向 ``tmp_path``，
   所以 CAS、SQLite、配方覆盖层都落在临时目录里（设计文档 §10.1 的显式覆盖就是为此）。
2. **fixtures 是真实格式样本**：OUTCAR 与 ``.assayer_status`` 按 VASP/提交脚本的
   真实输出格式写（见 ``tests/fixtures/README.md`` 的口径说明），
   解析器回归才有意义。
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import pytest


def _force_utf8_streams() -> None:
    """测试输出统一 UTF-8。

    Windows 控制台/管道的默认代码页是 cp936，用 ``pytest`` 抓取输出时中文会变乱码
    （断言里出现中文的测试会因此失败）。这里只调 Python 侧的流编码。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(ValueError, OSError):  # pragma: no cover
                reconfigure(encoding="utf-8", errors="replace")


_force_utf8_streams()

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path_factory, monkeypatch) -> Path:
    """把用户级与项目级 ``.assayer`` 都指向临时目录（自动作用于全部测试）。"""
    home = tmp_path_factory.mktemp("assayer-home")
    project = tmp_path_factory.mktemp("assayer-project")
    monkeypatch.setenv("ASSAYER_HOME", str(home))
    monkeypatch.setenv("ASSAYER_PROJECT", str(project))
    return home


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def si_poscar() -> Path:
    return FIXTURES / "structures" / "Si2.POSCAR"


@pytest.fixture
def outcar_converged() -> str:
    return (FIXTURES / "outcar" / "Si2_relaxed_converged.OUTCAR").read_text(encoding="utf-8")


@pytest.fixture
def outcar_not_converged() -> str:
    return (FIXTURES / "outcar" / "Si2_not_converged.OUTCAR").read_text(encoding="utf-8")


@pytest.fixture
def assayer_status_ok() -> str:
    return (FIXTURES / "outcar" / "Si2_ok.assayer_status").read_text(encoding="utf-8")


@pytest.fixture
def si_material(si_poscar: Path):
    from assayer.models.material import MaterialSpec

    return MaterialSpec.from_poscar(str(si_poscar))


@pytest.fixture
def context():
    """完整运行上下文（cli/ 是唯一组合根，测试也走同一条装配路径）。

    ``ASSAYER_PROJECT`` 由 ``_isolated_state`` 指向临时目录，所以这里不会
    在仓库里留下任何运行态。
    """
    from assayer.cli.context import build_context

    return build_context(platform="local")


@pytest.fixture
def submit_script():
    """``(platform_name, step) → (提交脚本, 渲染产物)``——P5-01 起的正确调用方式。

    平台层**只**从渲染产物里的 ``assayer.job.json`` 取运行规范（执行什么、输出
    落哪个文件、怎么判收敛），所以测试不能再"只给一个 step"就假装能生成脚本：
    那样等于绕开了引擎与平台之间唯一的交接契约。这个 fixture 先走真实的
    ``engine.render()``，再把产物一起传进去。
    """

    def _render(context, platform_name: str, step, *, engine_name: str | None = None):
        from assayer.cli.common import files_from_render_output, render_step

        spec = context.platform(platform_name)
        engine = context.engine(engine_name or spec.engine, platform=spec.name)
        files = files_from_render_output(render_step(engine, step), step)
        adapter = context.platform_adapter(platform_name)
        return adapter.render_submit_script(step, files=dict(files)), files

    return _render


@pytest.fixture(autouse=True)
def _no_unimplemented_fake_remote_commands() -> None:
    """用例结束后断言：假远端没有吞掉"未实现的远端命令"（V-10 ③）。

    只把兜底改成 127 还不够——适配器的探测路径可能把非零退出码当成"环境不可用"
    吞掉，于是 e2e 仍然绿、远端契约已经漂移。这里在 teardown 统一检查本用例创建过的
    假远端：``unimplemented_commands`` 必须为空；故意测"未知命令失败"逻辑本身的用例
    可以显式设 ``transport.allow_unimplemented_commands = True`` 放行。
    """
    import fake_remote

    start = len(fake_remote.CREATED_TRANSPORTS)
    yield
    offenders = [
        transport
        for transport in fake_remote.CREATED_TRANSPORTS[start:]
        if transport.unimplemented_commands and not transport.allow_unimplemented_commands
    ]
    assert not offenders, (
        "假远端遇到了未建模的远端命令（要么在 tests/fake_remote.py 按真实语义补分支，"
        f"要么修命令形状）：{[t.unimplemented_commands for t in offenders]}"
    )
