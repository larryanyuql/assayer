"""assayer registry —— 配方注册表（设计文档 §3.2.1）。

配方是**纯声明式**的：物理知识住在 ``recipes/*.yaml``，本子包只负责
加载、分层覆盖、Schema 校验与发现（全局判据 1）。

依赖方向：``registry/`` 只允许依赖 ``models/``（设计文档 §2.1）。
"""

from __future__ import annotations

from assayer.registry.loader import (
    BUILTIN_RECIPES_DIR,
    LAYER_BUILTIN,
    LAYER_PROJECT,
    LAYER_USER,
    RecipeLoadError,
    deep_merge,
    load_recipe_document,
    load_recipe_tree,
)
from assayer.registry.registry import RecipeRegistry
from assayer.registry.schema import (
    Applicability,
    EngineRecipe,
    EngineStep,
    Modifier,
    Recipe,
    RecipeValidationError,
    ValidationCheck,
    depends_on_edges,
    match_material_field,
    validate_recipe_document,
    when_matches,
)

__all__ = [
    "BUILTIN_RECIPES_DIR",
    "LAYER_BUILTIN",
    "LAYER_PROJECT",
    "LAYER_USER",
    "Applicability",
    "EngineRecipe",
    "EngineStep",
    "Modifier",
    "Recipe",
    "RecipeLoadError",
    "RecipeRegistry",
    "RecipeValidationError",
    "ValidationCheck",
    "deep_merge",
    "depends_on_edges",
    "load_recipe_document",
    "load_recipe_tree",
    "match_material_field",
    "validate_recipe_document",
    "when_matches",
]
