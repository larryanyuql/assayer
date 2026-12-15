"""验收层（任务 P3-11）：覆盖度矩阵的加载与校验。

依赖方向：``acceptance/`` 只依赖 ``models/`` 与 ``registry/``（读配方类型），
不 import ``engines/`` / ``cli/``；CLI 是唯一调用方。矩阵数据在仓库根
``coverage.yaml``，与 ``recipes/`` 同级，便于配方改动时一起审查。
"""

from __future__ import annotations

from assayer.acceptance.coverage import (
    COVERAGE_SCHEMA,
    P3_TYPES,
    CoverageEntry,
    CoverageManifest,
    CoverageReport,
    KeyValue,
    RealCase,
    Regression,
    TypeSummary,
    build_report,
    coverage_path,
    load_coverage,
)

__all__ = [
    "COVERAGE_SCHEMA",
    "P3_TYPES",
    "CoverageEntry",
    "CoverageManifest",
    "CoverageReport",
    "KeyValue",
    "RealCase",
    "Regression",
    "TypeSummary",
    "build_report",
    "coverage_path",
    "load_coverage",
]
