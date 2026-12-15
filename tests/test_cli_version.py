"""``--version``：发布包的第一条冒烟断言。

背景（交接记录 §5l.37）：``assayer --version`` 曾经是坏的——打印写在回调函数体里，
而 Click 的组命令先解析子命令，于是"没有子命令"被判成 ``Missing command``，
版本号根本到不了终端。现在打印挂在参数回调（``is_eager=True``）上，在解析阶段就退出。

这里的四类断言各管一件事：

* ``--version`` 真能打印（ClI 层，不依赖子命令）；
* ``python -m assayer --version`` 同样能打印（``__main__`` 入口没被漏掉）；
* 版本号有**唯一真源**：``pyproject.toml`` 与 ``assayer.__version__`` 必须一致；
* 版本号是"发布号"形状（``X.Y.Z``），不是占位符。
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from assayer import __version__
from assayer.cli.main import app

runner = CliRunner()

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_version_option_prints_and_exits_zero() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0, result.output
    assert f"assayer {__version__}" in result.output
    # 曾经的缺陷形态：版本还在，但先被"缺子命令"挡掉了
    assert "Missing command" not in result.output


def test_version_option_does_not_demand_subcommand() -> None:
    """``--version`` 是全局选项，不该要求跟一个子命令，也不该去解析项目配置。"""
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0, result.output
    assert "配置" not in result.output  # 没走到 build_context


@pytest.mark.parametrize("argv", [["--version"], []])
def test_python_m_entry_accepts_version(argv: list[str]) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "assayer", *argv],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(Path(__file__).resolve().parents[1]),
        check=False,
    )
    if argv:  # --version：必须成功并打印版本
        assert completed.returncode == 0, completed.stderr
        assert f"assayer {__version__}" in completed.stdout
    else:  # 无参数：打印帮助（no_args_is_help），退出码 2 是 Click 的既有行为
        assert "Usage" in completed.stdout or "用法" in completed.stdout


def test_version_single_source_of_truth() -> None:
    # 用正则而不是 tomllib：本仓库 ruff 的 target-version 是 py310，那会把 tomllib
    # 归到第三方分组（import 块会说谎）。版本号那一行是固定形状，正则够用且更直白。
    text = PYPROJECT.read_text(encoding="utf-8")
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
    assert match is not None, "pyproject.toml 里找不到 [project] 的 version 行"
    declared = match.group(1)

    assert declared == __version__, (
        f"pyproject.toml 的 version（{declared}）与 assayer.__version__（{__version__}）不一致"
    )


def test_version_looks_like_a_release() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__), f"版本号不是 X.Y.Z 形状：{__version__}"
    assert __version__ != "0.0.1", "0.0.1 是占位号，不该出现在发布包上"
