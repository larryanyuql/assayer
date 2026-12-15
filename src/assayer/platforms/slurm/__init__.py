"""SLURM 平台适配器（设计文档 §3.5）。

``TEMPLATE_DIR`` 是三个调度器共用的模板目录（``platforms/templates``），
从 :mod:`assayer.platforms.render` 再导出，保持老的导入路径可用。
"""

from __future__ import annotations

from assayer.platforms.render import TEMPLATE_DIR
from assayer.platforms.slurm.adapter import (
    SUBMIT_SCRIPT_NAME,
    SUBMIT_TEMPLATE,
    SlurmAdapter,
)

__all__ = ["SUBMIT_SCRIPT_NAME", "SUBMIT_TEMPLATE", "TEMPLATE_DIR", "SlurmAdapter"]
