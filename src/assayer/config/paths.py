"""两级 ``.assayer`` 路径规则与配置层目录顺序（设计文档 §10.1）。

| 位置 | 内容 | 生命周期 |
|---|---|---|
| ``~/.assayer/``（用户级） | ``cache/`` CAS、``config/``、``audit.log`` | 长期，可整体打包迁移 |
| ``$PROJECT/.assayer/``（项目级） | ``recipes/``、``runs/<run_id>/``、``state.db`` | 随项目走，已被 gitignore |

定位规则：Windows 优先 ``%USERPROFILE%``，其次 ``$XDG_*``/``$HOME``，
并允许 ``ASSAYER_HOME`` **显式覆盖**——测试必须能指向临时目录、绝不留真实状态。

配置文件的三个层目录见 :func:`config_layers`：内置 ``config/``（最低）→ 用户
``~/.assayer/config/`` → 项目 ``$PROJECT/.assayer/config/``（最高）。**后一层覆盖前一层**
（深合并），与配方层的 builtin → user → project 同构。
"""

from __future__ import annotations

import os
from pathlib import Path

#: 用户级根目录的环境变量名（测试与 CI 用它隔离）
HOME_ENV_VAR = "ASSAYER_HOME"
PROJECT_ENV_VAR = "ASSAYER_PROJECT"

#: 本包内置配置文件目录（``src/assayer/config/``，安装后是 ``<site-packages>/assayer/config``）。
#: 定义在这里而不是 ``config/__init__.py``：路径规则在本模块，``loader`` 只读它，避免循环导入。
BUILTIN_CONFIG_DIR: Path = Path(__file__).resolve().parent

#: 配置层名（与设计文档 §10.1 一致；与配方层的 builtin/user/project 同名但各自独立）
CONFIG_LAYER_BUILTIN = "builtin"
CONFIG_LAYER_USER = "user"
CONFIG_LAYER_PROJECT = "project"


def default_home() -> Path:
    """``~/.assayer`` 的解析（可被 ``ASSAYER_HOME`` 覆盖）。"""
    override = os.environ.get(HOME_ENV_VAR)
    if override:
        return Path(override).expanduser()
    for candidate in ("USERPROFILE", "HOME"):
        value = os.environ.get(candidate)
        if value:
            return Path(value).expanduser() / ".assayer"
    return Path.home() / ".assayer"


def user_cache_dir(home: Path | None = None) -> Path:
    return (home or default_home()) / "cache"


def user_config_dir(home: Path | None = None) -> Path:
    return (home or default_home()) / "config"


def audit_log_path(home: Path | None = None) -> Path:
    return (home or default_home()) / "audit.log"


def default_project_dir(start: Path | None = None) -> Path:
    """项目级 ``.assayer``（可用 ``ASSAYER_PROJECT`` 覆盖，便于测试）。"""
    override = os.environ.get(PROJECT_ENV_VAR)
    if override:
        return Path(override).expanduser() / ".assayer"
    return (start or Path.cwd()) / ".assayer"


def runs_dir(project_dir: Path | None = None, run_id: str | None = None) -> Path:
    base = (project_dir or default_project_dir()) / "runs"
    return base / run_id if run_id else base


def batches_dir(project_dir: Path | None = None) -> Path:
    """批量运行清单目录（P4-01：``$PROJECT/.assayer/batches/``）。

    与 ``runs/`` 平级：``runs/<run_id>/`` 是**一次请求**的运行目录，而一个批次
    会展开成多个运行，所以清单单独放一层，绝不覆盖别的批次（文件名带时间戳）。
    """
    return (project_dir or default_project_dir()) / "batches"


def workflows_dir(project_dir: Path | None = None) -> Path:
    """分级筛选工作流报告目录（P4-04：``$PROJECT/.assayer/workflows/``）。

    与 ``batches/`` 平级、同样带时间戳：一份报告记录**整条流水线**（每阶段的
    run_id、粗筛参数、筛选判定、升级去向），是批次清单之外的另一种账。
    """
    return (project_dir or default_project_dir()) / "workflows"


def state_db_path(project_dir: Path | None = None) -> Path:
    return (project_dir or default_project_dir()) / "state.db"


def project_recipes_dir(project_dir: Path | None = None) -> Path:
    return (project_dir or default_project_dir()) / "recipes"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def config_layers(
    project_dir: Path | None = None, home: Path | None = None
) -> list[tuple[str, Path]]:
    """配置文件的分层目录，按**加载顺序**（低 → 高）返回。

    三层与设计文档 §10.1 一致：``builtin``（本包内置）→ ``user``（``~/.assayer/config/``）
    → ``project``（``$PROJECT/.assayer/config/``）。:func:`assayer.config.loader.load_merged_config`
    逐层读同名 YAML 并深合并，后一层覆盖前一层。
    """
    return [
        (CONFIG_LAYER_BUILTIN, BUILTIN_CONFIG_DIR),
        (CONFIG_LAYER_USER, user_config_dir(home)),
        (CONFIG_LAYER_PROJECT, (project_dir or default_project_dir()) / "config"),
    ]


def config_search_path(project_dir: Path | None = None, home: Path | None = None) -> list[Path]:
    """配置文件的**实际加载顺序**（低 → 高，设计文档 §10.1）。

    这是 :func:`assayer.config.loader.load_merged_config` 真正使用的目录列表，不是
    仅供展示的清单：内置 → 用户 → 项目，后面的目录覆盖前面的同名键。要看"优先级
    高 → 低"就反转它（``assayer doctor`` 的输出就是这么排的）。
    """
    return [directory for _, directory in config_layers(project_dir, home)]
