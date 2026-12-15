"""配方加载：YAML 读取、分层覆盖合并、Schema 校验（设计文档 §3.2.1）。

分层覆盖顺序（后加载覆盖前者）：``recipes/builtin/`` → ``recipes/user/`` →
``$PROJECT/.assayer/recipes/``。合并是**深合并**，且遵循三条明确规则：

1. 映射递归合并；
2. 标量与列表整体替换（避免出现"两个配方的 steps 被拼接"这种不可预期行为）；
3. 显式 ``null`` 表示"删掉上一层的这个键"，而不是"把值设为 null"。

规则 2/3 是**有意选择**：配方是物理声明，静默拼接列表会造出没有人写过的配方。

用户层目录（``<安装目录>/recipes/user/``）由 :func:`resolve_user_recipes_dir` 按
**仓库 → wheel 包数据 → 源码同级**的顺序解析，与内置层的定位规则同构；目录不存在时
该层退化为 no-op（注册表跳过不存在的层），不会报错。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from assayer.registry.schema import Recipe, validate_recipe_document

#: 配方层名（与设计文档 §3.2.1 / §10.1 一致）
LAYER_BUILTIN = "builtin"
LAYER_USER = "user"
LAYER_PROJECT = "project"

#: 每个配方层里放**工作流文档**的子目录（设计文档 §10：``recipes/builtin/workflows/``）。
#: 工作流是"阶段 + 筛选规则"的组合声明，不是配方（没有 ``engines``/``provides``），
#: 所以配方扫描必须跳过它——否则每个工作流文件都会变成一条"配方校验失败"告警。
WORKFLOW_SUBDIR = "workflows"


def is_workflow_path(path: Path, root: Path) -> bool:
    """``path`` 是否落在某一层的 ``workflows/`` 子目录里（相对 ``root`` 判定）。"""
    try:
        relative = path.relative_to(root)
    except ValueError:  # pragma: no cover - 调用方传的是同一棵树的路径
        return False
    return WORKFLOW_SUBDIR in relative.parts[:-1]


class RecipeLoadError(ValueError):
    """配方文件层面的错误（读写、YAML 语法、id 与文件不一致）。"""


def _repository_root() -> Path | None:
    """从本文件向上找仓库根（以 ``docs/assayer构建任务清单.md`` 为锚点）。

    只用于**定位仓库内的配方目录**，找不到就返回 ``None``（安装成 wheel 的场合，
    配方来自 wheel 内的包数据，见 :func:`_packaged_recipes_dir`）。
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / "docs" / "assayer构建任务清单.md").is_file():
            return parent
    return None


def _packaged_recipes_dir() -> Path:
    """wheel 内的包数据目录：``<site-packages>/assayer/recipes/builtin``。

    ``recipes/`` 在仓库里位于仓库根（与 ``src/`` 平级），不在 Python 包里；构建 wheel 时由
    ``pyproject.toml`` 的 ``[tool.hatch.build.targets.wheel.force-include]`` 映射进
    ``assayer/recipes/``。没有这一步，装 wheel 后 ``assayer recipes list`` 会是 0 个配方
    （0.1.0 首次发布就是这样，2026-12-05 重打包修掉）。
    """
    return Path(__file__).resolve().parents[1] / "recipes" / "builtin"


def _packaged_user_recipes_dir() -> Path:
    """wheel 内的用户配方层：``<site-packages>/assayer/recipes/user``（可能不存在）。"""
    return Path(__file__).resolve().parents[1] / "recipes" / "user"


def _resolve_builtin_recipes_dir() -> Path:
    """定位内置配方层，按 **仓库 → 包数据 → 源码同级** 的顺序取第一个存在的。

    顺序是有意的：在仓库里开发时改 ``recipes/`` 要立刻生效（仓库优先）；装成 wheel 后
    仓库锚点不存在，改用 wheel 内的包数据；从 sdist 就地运行时用与源码同级的副本。
    """
    root = _repository_root()
    if root is not None:
        candidate = root / "assayer" / "recipes" / "builtin"
        if candidate.is_dir():
            return candidate
    packaged = _packaged_recipes_dir()
    if packaged.is_dir():
        return packaged
    # 回退：与源码同级的 recipes/builtin（sdist / 就地运行）
    return Path(__file__).resolve().parents[3] / "recipes" / "builtin"


def _resolve_user_recipes_dir() -> Path:
    """定位用户配方层，按 **仓库 → 包数据 → 源码同级** 的顺序取第一个存在的。

    顺序与 :func:`_resolve_builtin_recipes_dir` 一致：仓库里开发时改 ``recipes/user/``
    立刻生效；装成 wheel 后用包内数据；sdist 就地运行时用与源码同级的副本。
    都找不到时返回源码同级路径——它会被注册表当作"目录不存在"跳过（no-op），
    ``doctor`` 仍能把这个位置打印出来，方便用户按文档放覆盖文件。
    """
    root = _repository_root()
    if root is not None:
        candidate = root / "assayer" / "recipes" / "user"
        if candidate.is_dir():
            return candidate
    packaged = _packaged_user_recipes_dir()
    if packaged.is_dir():
        return packaged
    return Path(__file__).resolve().parents[3] / "recipes" / "user"


BUILTIN_RECIPES_DIR: Path = _resolve_builtin_recipes_dir()


def resolve_user_recipes_dir() -> Path:
    """用户配方层目录（``<安装目录>/recipes/user``），每次调用按当前安装形态解析。

    做成函数而不是常量：``build_context`` 是组合根，测试可以替换
    ``_repository_root`` 来指到临时安装目录，验证"用户层真的被加载"。
    """
    return _resolve_user_recipes_dir()


# ---------------------------------------------------------------------------
# 合并
# ---------------------------------------------------------------------------


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """深合并两份配方文档（``overlay`` 覆盖 ``base``，返回新字典）。

    规则见模块 docstring：映射递归、标量/列表整体替换、``None`` 删除键。
    """
    if not isinstance(base, dict) or not isinstance(overlay, dict):
        raise TypeError("deep_merge 只接受映射")
    merged: dict[str, Any] = dict(base)
    for key, value in overlay.items():
        if value is None and key in merged:
            merged.pop(key)
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------


def read_yaml_file(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:  # pragma: no cover - 文件系统错误
        raise RecipeLoadError(f"读不到配方文件 {path}：{exc}") from exc
    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise RecipeLoadError(f"配方文件 {path} 的 YAML 语法错误：{exc}") from exc
    if document is None:
        raise RecipeLoadError(f"配方文件 {path} 是空的")
    if not isinstance(document, dict):
        raise RecipeLoadError(f"配方文件 {path} 的顶层必须是映射，得到 {type(document).__name__}")
    return document


def load_recipe_document(
    path: Path,
    *,
    layer: str | None = None,
    base: dict[str, Any] | None = None,
) -> Recipe:
    """读取一个配方文件（可选与 ``base`` 深合并）并校验为 :class:`Recipe`。"""
    document = read_yaml_file(path)
    if base is not None:
        document = deep_merge(base, document)
    recipe = validate_recipe_document(document, source_file=str(path), source_layer=layer)
    _assert_id_matches_filename(recipe, path)
    return recipe


def _assert_id_matches_filename(recipe: Recipe, path: Path) -> None:
    """``id`` 必须等于文件名（去扩展名）——否则 ``recipes list`` 与磁盘会永久错位。"""
    if path.stem != recipe.id:
        raise RecipeLoadError(
            f"配方 id 与文件名不一致：文件 {path.name} 里写的是 id: {recipe.id}；"
            "约定是 id == 文件名（不含扩展名）"
        )


def load_recipe_tree(root: Path, *, layer: str) -> list[tuple[Path, Recipe]]:
    """递归读取一棵配方目录树（``*.yaml``），跳过 ``_`` 开头的文件与 ``workflows/``。"""
    if not root.exists():
        return []
    loaded: list[tuple[Path, Recipe]] = []
    for path in sorted(root.rglob("*.yaml")):
        if path.name.startswith("_"):
            continue
        if is_workflow_path(path, root):
            continue
        loaded.append((path, load_recipe_document(path, layer=layer)))
    return loaded
