"""``plan --json`` 的 stdout 必须是纯 JSON（审查报告 §6.2 D-7 / §八 P2）。

修前：JSON 打印完还会往 stdout 追加"计划已写入 …"等人类可读提示，
``json.loads(stdout)`` 直接报 ``Extra data``，脚本消费方永远失败。
修法：``--json`` 时人类可读提示改走 stderr，stdout 只留 JSON。
这里用一条**真的 json.loads** 的断言钉住，而不是只看"有 JSON 字样"。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from assayer.cli.main import app

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
REQUEST = EXAMPLES / "Si2_relax.yaml"


def test_plan_json_stdout_is_pure_json() -> None:
    result = CliRunner().invoke(app, ["plan", str(REQUEST), "--json"])

    assert result.exit_code == 0, result.output
    # 纯 JSON：JSON 后面多一个字符都会在这里抛 JSONDecodeError
    payload = json.loads(result.stdout)
    assert payload["request_id"]
    assert payload["steps"], "--json 的计划里必须有作业清单"
    assert "cache_key" in payload["steps"][0]

    # 人类可读提示没有消失，只是挪到了 stderr
    assert "计划已写入" in result.stderr


def test_plan_without_json_keeps_human_output() -> None:
    """非 ``--json`` 路径不变：人类可读提示仍在 stdout。"""
    result = CliRunner().invoke(app, ["plan", str(REQUEST)])

    assert result.exit_code == 0, result.output
    assert "计划已写入" in result.stdout
    with pytest.raises(json.JSONDecodeError):
        json.loads(result.stdout)  # 人类可读计划必然不是纯 JSON
