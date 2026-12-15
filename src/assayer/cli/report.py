"""结论输出（``--json`` / ``--out`` / 富文本表格）——派生分析类命令共用。

**为什么把这三行单独拎出来**：``--json`` 决定"屏幕上打什么"，``--out`` 决定
"文件里落什么"，两者**互相独立**（脚本里常两个都要）。以前每个命令各写一遍，
结果 ``stability`` 的 ``--out`` 会连带把 JSON 也打到屏幕上——机器读的输出里混进
人看的表格，是自动化里最难查的一类错。所以口径只有一份。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table


def emit_conclusion(
    console: Console,
    payload: dict[str, Any],
    *,
    json_output: bool,
    out: str | None,
    table: Table | None = None,
) -> None:
    """把结论按 ``--json`` / ``--out`` 的约定输出。

    * ``json_output``：JSON 打到 stdout（给脚本消费）；
    * ``out``：JSON 落盘（**单独给也要落**，且不再往屏幕上多打一份 JSON）；
    * 否则：打印人看的富文本表格（``table`` 为 ``None`` 时什么都不打，调用方自己
      已经用 ``console.print`` 打过了）。
    """
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    if out:
        Path(out).write_text(serialized + "\n", encoding="utf-8")
    if json_output:
        console.print_json(serialized)
    elif table is not None:
        console.print(table)
    if out and not json_output:
        console.print(f"结论已写入 [cyan]{out}[/cyan]（JSON，含全部输入与诊断）")
