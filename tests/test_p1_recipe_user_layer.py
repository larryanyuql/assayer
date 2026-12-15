"""P1 用户配方层（S-2 / R-1 / D-6）的验收（审查报告 T8 的 c/e 面）。

设计文档 §3.2.1 / §10.1 与用户手册 §2.3、§3.10 承诺的三层：

``recipes/builtin/`` → ``<安装目录>/recipes/user/`` → ``$PROJECT/.assayer/recipes/``

用户层在**安装目录**里（仓库开发时是 ``assayer/recipes/user/``，装 wheel 后是
``<site-packages>/assayer/recipes/user/``），不是 ``$PROJECT/.assayer/``。测试用
``monkeypatch`` 把安装根指到临时目录，**绝不在仓库里写覆盖文件**；同名配方按高层
覆盖低层，``source_layer`` 如实记录最高贡献层。
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from assayer.cli.commands.recipes import run_recipes_list
from assayer.cli.common import load_request
from assayer.cli.context import build_context
from assayer.cli.main import app
from assayer.planner.plan import Planner
from assayer.registry import loader
from assayer.registry.loader import (
    BUILTIN_RECIPES_DIR,
    RecipeLoadError,
    resolve_user_recipes_dir,
)
from assayer.registry.registry import RecipeRegistry

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
REQUEST = EXAMPLES / "Si2_relax.yaml"

#: 用户层覆盖：只改可观察的字段（版本 + VASP 泛函），没写的字段深合并自内置层
OVERLAY = {
    "schema": "assayer.recipe/1",
    "id": "structure_optimization",
    "version": "9.9.9",
    "engines": {"vasp": {"functional": "PBEsol"}},
}


def _install_user_layer(monkeypatch, tmp_path: Path, documents: dict[str, dict]) -> Path:
    """造一棵临时"安装目录"，把 ``recipes/user`` 指过去（不碰仓库）。"""
    install_root = tmp_path / "install"
    user_dir = install_root / "assayer" / "recipes" / "user"
    user_dir.mkdir(parents=True)
    for recipe_id, document in documents.items():
        (user_dir / f"{recipe_id}.yaml").write_text(
            yaml.safe_dump(document, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
    monkeypatch.setattr(loader, "_repository_root", lambda: install_root)
    return user_dir


def _context(tmp_path: Path, **kwargs):
    project = tmp_path / "project" / ".assayer"
    home = tmp_path / "home"
    return build_context(project_dir=project, home=home, platform="local", **kwargs)


def _plan(context):
    request = load_request(str(REQUEST), platform="local")
    spec = context.platform(request.platform)
    engine = context.engine(spec.engine, platform=spec.name)
    planner = Planner(
        context.registry,
        spec,
        engine,
        scoring=context.scoring,
        cache_lookup=context.cached_result,
    )
    return planner.plan(request, use_cache=False)


def _console() -> Console:
    return Console(file=io.StringIO(), width=200, force_terminal=False)


def _text(console: Console) -> str:
    return console.file.getvalue()  # type: ignore[union-attr]


def _wide_console() -> Console:
    return Console(file=io.StringIO(), width=400, force_terminal=False)


def _project_paths(tmp_path: Path) -> tuple[Path, Path]:
    """``(home, $PROJECT/.assayer)``；配方覆盖放 ``$PROJECT/.assayer/recipes``。"""
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    (project / "recipes").mkdir(parents=True, exist_ok=True)
    return home, project


def _context_for(home: Path, project: Path, **kwargs):
    return build_context(project_dir=project, home=home, platform="local", **kwargs)


# ---------------------------------------------------------------------------
# c) 用户层覆盖同名内置配方 → plan 选中覆盖版，source_layer 正确
# ---------------------------------------------------------------------------


def test_user_recipe_layer_overrides_builtin_and_plan_uses_override(tmp_path, monkeypatch):
    user_dir = _install_user_layer(monkeypatch, tmp_path, {"structure_optimization": OVERLAY})

    context = _context(tmp_path)

    # 1) 层真的被注册表加载了（不是"传了参数但没进 layers"）
    assert ("user", user_dir) in [(name, Path(path)) for name, path in context.registry.layers]
    recipe = context.registry.get("structure_optimization")
    assert recipe.source_layer == "user"
    assert recipe.version == "9.9.9"
    assert [layer for layer, _ in context.registry.layers_of("structure_optimization")] == [
        "builtin",
        "user",
    ]
    # 2) 深合并而不是整份替换：没覆盖的字段仍在（VASP 两步模板来自内置层）
    assert recipe.engines["vasp"].functional == "PBEsol"
    assert [step.name for step in recipe.engines["vasp"].steps] == ["relax_ions", "relax_cell"]

    # 3) 真实规划路径用的是覆盖版：版本与泛函都来自用户层 YAML
    plan = _plan(context)
    step = next(item for item in plan.steps if item.recipe_id == "structure_optimization")
    assert step.recipe_version == "9.9.9"
    assert step.resolved_parameters["functional"] == "PBEsol"
    # 内置模板里的 EDIFF 没有被用户层碰过 → 深合并保留
    assert step.resolved_parameters["EDIFF"] == pytest.approx(1.0e-6)


def test_recipes_list_shows_user_layer_source(tmp_path, monkeypatch):
    user_dir = _install_user_layer(monkeypatch, tmp_path, {"structure_optimization": OVERLAY})
    context = _context(tmp_path)

    console = _console()
    assert run_recipes_list(context, console=console, layer="user") == 0
    output = _text(console)
    assert "层 user" in output
    assert "structure_optimization" in output

    # --show 的"来源层"逐条打印（builtin + user 两个贡献文件）
    detail_console = _console()
    assert run_recipes_list(context, console=detail_console, show="structure_optimization") == 0
    detail = _text(detail_console)
    assert f"来源层 user: {user_dir / 'structure_optimization.yaml'}" in detail
    assert "来源层 builtin:" in detail


# ---------------------------------------------------------------------------
# 安装目录解析规则（仓库 → wheel 包数据 → 源码同级）
# ---------------------------------------------------------------------------


def test_resolve_user_recipes_dir_follows_install_layout(tmp_path, monkeypatch):
    user_dir = _install_user_layer(monkeypatch, tmp_path, {})
    assert resolve_user_recipes_dir() == user_dir


def test_user_recipes_dir_falls_back_to_package_data(tmp_path, monkeypatch):
    packaged = tmp_path / "site-packages" / "assayer" / "recipes" / "user"
    packaged.mkdir(parents=True)
    monkeypatch.setattr(loader, "_repository_root", lambda: None)
    monkeypatch.setattr(loader, "_packaged_user_recipes_dir", lambda: packaged)

    assert resolve_user_recipes_dir() == packaged


# ---------------------------------------------------------------------------
# e) 没有用户层目录 → 与接线前完全一致（no-op）
# ---------------------------------------------------------------------------


def test_missing_user_layer_is_noop(tmp_path):
    context = _context(tmp_path, registry_user=tmp_path / "no-such-user-recipes")

    # 层在清单里（doctor 能显示位置），但目录不存在 → 一个文件都不贡献
    assert ("user", tmp_path / "no-such-user-recipes") in [
        (name, Path(path)) for name, path in context.registry.layers
    ]
    assert not context.registry.errors

    # 与"只装内置层"的注册表逐 id 一致（独立构造，不读实现算出的映射）
    baseline = RecipeRegistry(builtin_dir=BUILTIN_RECIPES_DIR, project_dir=context.project_recipes)
    assert context.registry.ids() == baseline.ids()
    recipe = context.registry.get("structure_optimization")
    assert recipe.source_layer == "builtin"
    builtin_version = yaml.safe_load(
        (BUILTIN_RECIPES_DIR / "structure_optimization.yaml").read_text(encoding="utf-8")
    )["version"]
    assert recipe.version == builtin_version


# ---------------------------------------------------------------------------
# 坏覆盖必须阻断（不可静默回退内置配方）：语法坏 / schema 坏走同一条通道
# ---------------------------------------------------------------------------


def _plan_cli(monkeypatch, home: Path, project: Path):
    """以真实 CLI 路径跑 ``plan``（``sys.argv`` 模拟命令行，供"查看型命令"豁免判断）。"""
    arguments = ["assayer", "--project", str(project), "--home", str(home), "plan", str(REQUEST)]
    monkeypatch.setattr(sys, "argv", arguments)
    return CliRunner().invoke(app, arguments[1:])


def test_broken_yaml_override_blocks_plan_with_path_and_layer(tmp_path, monkeypatch):
    home, project = _project_paths(tmp_path)
    overlay = project / "recipes" / "structure_optimization.yaml"
    overlay.write_text("id: structure_optimization\nengines: [unclosed\n", encoding="utf-8")

    context = _context_for(home, project)
    problems = context.registry.non_builtin_problems
    assert len(problems) == 1
    assert problems[0].layer == "project"
    assert problems[0].path == overlay

    # 依赖注册表的路径（Planner → registry）必须拒绝，而不是静默用内置配方
    with pytest.raises(RecipeLoadError) as excinfo:
        _plan(context)
    message = str(excinfo.value)
    assert str(overlay) in message
    assert "project 层" in message
    assert "YAML" in message
    assert "内置配方" in message  # 明确说明"不会静默回退"

    result = _plan_cli(monkeypatch, home, project)
    assert result.exit_code == 2, result.output
    assert "structure_optimization.yaml" in result.output
    assert "project" in result.output


def test_schema_broken_override_blocks_plan_with_path_and_reason(tmp_path, monkeypatch):
    home, project = _project_paths(tmp_path)
    overlay = project / "recipes" / "structure_optimization.yaml"
    overlay.write_text(
        yaml.safe_dump(
            {
                "schema": "assayer.recipe/1",
                "id": "structure_optimization",
                "accuracy": "ultra-not-a-valid-accuracy",
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    context = _context_for(home, project)
    problems = context.registry.non_builtin_problems
    assert len(problems) == 1
    assert problems[0].layer == "project"
    assert problems[0].path == overlay

    with pytest.raises(RecipeLoadError) as excinfo:
        _plan(context)
    message = str(excinfo.value)
    # 语法坏与 schema 坏同一条通道：消息都必须带文件路径 + 层 + 原因
    assert str(overlay) in message
    assert "project 层" in message
    assert "accuracy" in message

    result = _plan_cli(monkeypatch, home, project)
    assert result.exit_code == 2, result.output
    assert "structure_optimization.yaml" in result.output
    assert "project" in result.output


def test_removing_bad_override_restores_plan(tmp_path, monkeypatch):
    home, project = _project_paths(tmp_path)
    overlay = project / "recipes" / "structure_optimization.yaml"
    overlay.write_text("id: structure_optimization\nengines: [unclosed\n", encoding="utf-8")
    assert _plan_cli(monkeypatch, home, project).exit_code == 2

    overlay.unlink()

    restored = _plan_cli(monkeypatch, home, project)
    assert restored.exit_code == 0, restored.output
    context = _context_for(home, project)
    assert not context.registry.errors
    builtin_version = yaml.safe_load(
        (BUILTIN_RECIPES_DIR / "structure_optimization.yaml").read_text(encoding="utf-8")
    )["version"]
    assert context.registry.get("structure_optimization").version == builtin_version


def test_doctor_and_recipes_list_show_inactive_overrides(tmp_path, monkeypatch):
    from assayer.cli.commands.doctor import run_doctor

    home, project = _project_paths(tmp_path)
    overlay = project / "recipes" / "structure_optimization.yaml"
    overlay.write_text("id: structure_optimization\nengines: [unclosed\n", encoding="utf-8")

    # 查看型命令必须还能跑（否则用户无法自诊断）；它们展示"未生效文件"
    tolerant = _context_for(home, project, tolerate_recipe_layer_errors=True)
    doctor_console = _wide_console()
    assert run_doctor(tolerant, console=doctor_console, platform="local") == 0
    doctor_output = _text(doctor_console)
    assert "配方覆盖未生效" in doctor_output
    assert "1 个文件未生效" in doctor_output
    assert str(overlay) in doctor_output

    recipes_console = _wide_console()
    assert run_recipes_list(tolerant, console=recipes_console) == 0
    recipes_output = _text(recipes_console)
    assert "加载期问题" in recipes_output
    assert str(overlay) in recipes_output
    assert "来自用户/项目配方层" in recipes_output

    # 真实 CLI：doctor 自动进入"查看型命令"豁免（argv 里是 doctor）
    arguments = ["assayer", "--project", str(project), "--home", str(home), "doctor"]
    monkeypatch.setattr(sys, "argv", arguments)
    cli = CliRunner().invoke(app, arguments[1:])
    assert cli.exit_code == 0, cli.output
    assert "配方覆盖未生效" in cli.output


def test_builtin_layer_errors_are_visible_but_do_not_block(tmp_path):
    """内置层坏文件保持既有口径：登记错误、doctor/recipes 可见，但不阻断。"""
    builtin = tmp_path / "builtin"
    builtin.mkdir()
    (builtin / "broken.yaml").write_text("id: broken\n", encoding="utf-8")

    registry = RecipeRegistry(builtin_dir=builtin)

    assert registry.errors
    assert "broken.yaml" in registry.errors[0]
    assert not registry.non_builtin_problems
    assert len(registry) == 0  # 不抛异常（与接线前一致）
