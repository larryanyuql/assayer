"""配置层：内置默认值、打分权重、平台描述与两级 ``.assayer`` 路径规则。

依赖方向：``config/`` 只允许依赖 ``models/``（设计文档 §2.1）。
配置优先级（高 → 低）：CLI/环境变量 > 项目 ``$PROJECT/.assayer/config/`` >
用户 ``~/.assayer/config/`` > 本包内置 ``src/assayer/config/``。

这一优先级由 :func:`assayer.config.loader.load_merged_config` 真正执行（不是只写在这里）：
``defaults.yaml`` / ``scoring.yaml`` 都按内置 → 用户 → 项目三层深合并，合并语义与错误
口径见 :mod:`assayer.config.loader`。
"""

from __future__ import annotations

from pathlib import Path

from assayer.config.loader import (
    CONFIG_FILE_NAMES,
    ConfigKeySource,
    ConfigLayerInfo,
    ConfigLoadError,
    ResolvedConfigPath,
    config_layer_warnings,
    config_path_problem,
    config_sources,
    deep_merge,
    find_config_key,
    inspect_config_layers,
    load_merged_config,
    read_config_mapping,
    resolve_config_path_key,
    resolve_config_relative_path,
)
from assayer.config.paths import (
    BUILTIN_CONFIG_DIR,
    CONFIG_LAYER_BUILTIN,
    CONFIG_LAYER_PROJECT,
    CONFIG_LAYER_USER,
    HOME_ENV_VAR,
    audit_log_path,
    batches_dir,
    config_layers,
    config_search_path,
    default_home,
    default_project_dir,
    ensure_dir,
    project_recipes_dir,
    runs_dir,
    state_db_path,
    user_cache_dir,
    user_config_dir,
    workflows_dir,
)

BUILTIN_PLATFORMS_DIR: Path = BUILTIN_CONFIG_DIR / "platforms"

__all__ = [
    "BUILTIN_CONFIG_DIR",
    "BUILTIN_PLATFORMS_DIR",
    "CONFIG_FILE_NAMES",
    "CONFIG_LAYER_BUILTIN",
    "CONFIG_LAYER_PROJECT",
    "CONFIG_LAYER_USER",
    "HOME_ENV_VAR",
    "ConfigKeySource",
    "ConfigLayerInfo",
    "ConfigLoadError",
    "ResolvedConfigPath",
    "audit_log_path",
    "batches_dir",
    "config_layer_warnings",
    "config_layers",
    "config_path_problem",
    "config_search_path",
    "config_sources",
    "deep_merge",
    "default_home",
    "default_project_dir",
    "ensure_dir",
    "find_config_key",
    "inspect_config_layers",
    "load_merged_config",
    "project_recipes_dir",
    "read_config_mapping",
    "resolve_config_path_key",
    "resolve_config_relative_path",
    "runs_dir",
    "state_db_path",
    "user_cache_dir",
    "user_config_dir",
    "workflows_dir",
]
