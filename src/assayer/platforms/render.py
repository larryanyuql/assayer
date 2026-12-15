"""提交脚本模板渲染（SLURM / PBS / LSF 共用一套 Jinja 环境）。

三个调度器的模板都住在 ``platforms/templates/``，主体部分抽在 ``_body.j2`` 里
（用 ``{% include %}`` 引入）。这里集中提供环境构造，避免每个适配器各建一个
``Environment``——那样一旦有人改了 ``trim_blocks``/``StrictUndefined``，就只在
**某一条**调度器路径上生效，而 P0-06 的空白控制事故正是这种不一致造成的
（``#SBATCH --partition=compute#SBATCH --nodes=1``）。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


@lru_cache(maxsize=1)
def template_environment() -> Environment:
    """模板环境（``StrictUndefined``：漏传变量必须当场报错，不能渲染出空指令）。"""
    return Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        undefined=StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )


def render_template(name: str, **context: Any) -> str:
    """渲染 ``platforms/templates/<name>``。"""
    return template_environment().get_template(name).render(**context)


__all__ = ["TEMPLATE_DIR", "render_template", "template_environment"]
