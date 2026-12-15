"""P1 配置批次：三级配置优先级（S-2 / R-2 / D-5）的验收（审查报告 T8 的 a/b/d/e 面）。

设计文档 §10.1 与用户手册 §3.1 承诺的顺序（高 → 低）：

``$PROJECT/.assayer/config/`` → ``~/.assayer/config/`` → 包内置 ``config/``（深合并）。

**断言纪律**：覆盖后的期望值来自测试自己写进临时目录的 YAML 与**直接读内置 YAML**
（``yaml.safe_load``，不经过 ``config.loader``），不引用实现算出来的中间值；这样
"加载器自己算错了"也会被抓到。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from assayer.cli.context import ConfigError, build_context
from assayer.config import BUILTIN_CONFIG_DIR


def _write(path: Path, document: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _builtin(name: str) -> dict:
    """直接读包内置 YAML（独立来源：绕开被测试的加载器）。"""
    return yaml.safe_load((BUILTIN_CONFIG_DIR / name).read_text(encoding="utf-8"))


def _context(home: Path, project: Path, *, allow_missing_enmax_index: bool = False):
    """``project`` 是 ``$PROJECT/.assayer`` 目录（与 ``ASSAYER_PROJECT`` 的拼接语义一致）。

    显式传 ``allow_missing_enmax_index=False``：避免 pytest 命令行里恰好出现 ``doctor``
    字样时把测试带进"自举放行"分支（自举用例自己传 ``True``）。
    """
    return build_context(
        project_dir=project,
        home=home,
        platform="local",
        allow_missing_enmax_index=allow_missing_enmax_index,
    )


# ---------------------------------------------------------------------------
# a) 用户级覆盖内置：真正生效 + 深合并（没写的键保持内置值）
# ---------------------------------------------------------------------------


def test_user_config_overrides_builtin_defaults(tmp_path):
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    _write(home / "config" / "defaults.yaml", {"scf": {"ediff": 5.0e-7}})

    context = _context(home, project)
    builtin = _builtin("defaults.yaml")

    assert context.defaults["scf"]["ediff"] == 5.0e-7  # 覆盖生效
    assert context.defaults["scf"]["nelm"] == builtin["scf"]["nelm"]  # 深合并保留
    assert context.defaults["engine"]["encut_factor"] == builtin["engine"]["encut_factor"]
    assert context.defaults["convergence"] == builtin["convergence"]


def test_user_config_overrides_builtin_scoring_weights(tmp_path):
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    _write(home / "config" / "scoring.yaml", {"weights": {"method_fitness": 42.0}})

    context = _context(home, project)
    builtin = _builtin("scoring.yaml")

    assert context.scoring.weights.method_fitness == 42.0
    # 合并后的模型必须完整：其余权重/决策阈值仍来自内置文件
    assert context.scoring.weights.recipe_coverage == builtin["weights"]["recipe_coverage"]
    assert context.scoring.version == builtin["version"]
    assert (
        context.scoring.decision.confidence_threshold
        == (builtin["decision"]["confidence_threshold"])
    )


def test_user_config_default_platform_takes_effect(tmp_path):
    """``default_platform`` 是代码真正读取的键：覆盖后 ``context.platform(None)`` 用它。"""
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    _write(home / "config" / "defaults.yaml", {"default_platform": "qe_local"})

    context = _context(home, project)

    assert context.default_platform_name() == "qe_local"
    assert context.platform(None).name == "qe_local"


# ---------------------------------------------------------------------------
# b) 项目级再覆盖用户级（三层深合并，逐层留值）
# ---------------------------------------------------------------------------


def test_project_config_overrides_user_config(tmp_path):
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    _write(
        home / "config" / "defaults.yaml",
        {"scf": {"ediff": 1.0e-5, "nelm": 150}},
    )
    _write(
        project / "config" / "defaults.yaml",
        {"scf": {"ediff": 1.0e-7}},
    )
    _write(home / "config" / "scoring.yaml", {"weights": {"method_fitness": 42.0}})
    _write(
        project / "config" / "scoring.yaml",
        {"weights": {"method_fitness": 7.0}, "penalties": {"missing_prerequisite": 5.0}},
    )

    context = _context(home, project)
    builtin = _builtin("scoring.yaml")

    # defaults：项目 > 用户 > 内置
    assert context.defaults["scf"]["ediff"] == 1.0e-7
    assert context.defaults["scf"]["nelm"] == 150
    # scoring：项目覆盖用户，用户没写的惩罚项来自内置
    assert context.scoring.weights.method_fitness == 7.0
    assert context.scoring.penalties.missing_prerequisite == 5.0
    assert (
        context.scoring.penalties.license_or_memory_risk
        == (builtin["penalties"]["license_or_memory_risk"])
    )


def test_null_in_overlay_deletes_inherited_key(tmp_path):
    """文档承诺的 ``null`` = 删键（而不是把值设为 null）。"""
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    _write(project / "config" / "defaults.yaml", {"pseudopotential": None})

    context = _context(home, project)

    assert "pseudopotential" not in context.defaults
    assert "engine" in context.defaults  # 其他段不受影响


# ---------------------------------------------------------------------------
# d) 非法覆盖文件必须明确报错（带文件路径），不能静默忽略
# ---------------------------------------------------------------------------


def test_invalid_yaml_in_project_config_is_fatal(tmp_path):
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    bad = project / "config" / "defaults.yaml"
    bad.parent.mkdir(parents=True)
    bad.write_text("scf: [unclosed\n", encoding="utf-8")

    with pytest.raises(ConfigError) as excinfo:
        _context(home, project)

    message = str(excinfo.value)
    assert str(bad) in message
    assert "YAML" in message


def test_unknown_top_level_key_is_fatal(tmp_path):
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    bad = _write(project / "config" / "defaults.yaml", {"scff": {"ediff": 1.0}})

    with pytest.raises(ConfigError) as excinfo:
        _context(home, project)

    message = str(excinfo.value)
    assert str(bad) in message
    assert "scff" in message


def test_unknown_nested_defaults_key_is_fatal(tmp_path):
    """``defaults.yaml`` 的嵌套键同样按内置模板校验（``scf.edif`` 不能静默忽略）。"""
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    bad = _write(project / "config" / "defaults.yaml", {"scf": {"edif": 1.0e-4}})

    with pytest.raises(ConfigError) as excinfo:
        _context(home, project)

    message = str(excinfo.value)
    assert str(bad) in message
    assert "scf" in message
    assert "edif" in message


def test_unknown_nested_scoring_key_is_fatal(tmp_path):
    """``scoring`` 的嵌套键由合并后的模型校验，错误信息列出参与合并的文件路径。"""
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    bad = _write(project / "config" / "scoring.yaml", {"weights": {"method_fittness": 1.0}})

    with pytest.raises(ConfigError) as excinfo:
        _context(home, project)

    message = str(excinfo.value)
    assert str(bad) in message
    assert "scoring" in message


# ---------------------------------------------------------------------------
# e) 没有任何覆盖目录 → 与接线前完全一致（等于内置文件）
# ---------------------------------------------------------------------------


def test_no_override_directories_matches_builtin(tmp_path):
    # 三层里的用户/项目目录都不存在（home 与 project 甚至没有创建）
    home = tmp_path / "not-created-home"
    project = tmp_path / "not-created-project" / ".assayer"

    context = _context(home, project)

    assert context.defaults == _builtin("defaults.yaml")
    builtin_scoring = _builtin("scoring.yaml")
    assert context.scoring.version == builtin_scoring["version"]
    assert context.scoring.weights.model_dump() == {
        key: float(value) for key, value in builtin_scoring["weights"].items()
    }
    assert context.scoring.penalties.model_dump() == {
        key: float(value) for key, value in builtin_scoring["penalties"].items()
    }


# ---------------------------------------------------------------------------
# 搜索路径就是加载顺序（R-2：config_search_path 不再只是 doctor 的展示串）
# ---------------------------------------------------------------------------


def test_config_search_path_is_the_real_load_order(tmp_path):
    from assayer.config import (
        BUILTIN_CONFIG_DIR,
        config_layers,
        config_search_path,
        inspect_config_layers,
    )

    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    directories = config_search_path(project, home)

    # 低 → 高：内置 → 用户 → 项目（旧实现既缺内置层、顺序还是反的）
    assert directories == [BUILTIN_CONFIG_DIR, home / "config", project / "config"]
    # doctor 展示的目录必须与加载器真正使用的层清单是同一份
    assert [info.directory for info in inspect_config_layers(project, home)] == directories
    assert [layer for layer, _ in config_layers(project, home)] == ["builtin", "user", "project"]


def test_doctor_reports_config_layers_high_to_low(tmp_path):
    """doctor 逐层打印"是否存在/加载了什么/是否生效"，顺序与文档优先级一致（高 → 低）。"""
    from assayer.cli.commands.doctor import _config_layer_checks

    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    _write(project / "config" / "defaults.yaml", {"scf": {"ediff": 1.0e-5}})

    checks = _config_layer_checks(_context(home, project))

    assert [name for name, _, _ in checks] == [
        "配置层 project（最高）",
        "配置层 user（中）",
        "配置层 builtin（最低）",
    ]
    assert [verdict for _, verdict, _ in checks] == ["OK", "INFO", "OK"]
    assert str(project / "config") in checks[0][2]
    assert "defaults.yaml" in checks[0][2]


# ---------------------------------------------------------------------------
# pseudopotential.enmax_index：配置层 → VaspAdapter 的 enmax_index_path
# （"权威索引生成了却没有消费入口"的闭环；E-1/E-3 的产物）
# ---------------------------------------------------------------------------

SI_POSCAR = Path(__file__).resolve().parent / "fixtures" / "structures" / "Si2.POSCAR"


def _enmax_index(elements: dict[str, dict]) -> dict:
    return {"schema": "assayer.enmax_index/1", "elements": elements}


def test_project_config_enmax_index_is_used_by_vasp_adapter(tmp_path):
    """项目层覆盖 → 适配器真的用了该索引（ENCUT 由它算，而不是内置表）。"""
    from assayer.models.material import MaterialSpec

    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    index = _write(
        tmp_path / "authoritative-enmax.yaml",
        _enmax_index({"Si": {"enmax": 999.0, "variant": "Si"}}),
    )
    _write(
        project / "config" / "defaults.yaml",
        {"pseudopotential": {"enmax_index": str(index)}},
    )

    context = _context(home, project)

    assert context.enmax_index_path == index
    assert context.enmax_index_layer == "project"
    adapter = context.engine("vasp", platform="local")
    assert Path(str(adapter.enmax_index_path)) == index
    # 真用到了索引内容：ENCUT = max(400, ceil(999 × 1.3)) = 1299
    material = MaterialSpec.from_poscar(str(SI_POSCAR))
    resolved = adapter.resolve_parameters(
        {"ENCUT": "auto", "encut_factor": 1.3, "encut_min": 400}, material
    )
    assert resolved["ENCUT"] == pytest.approx(1299.0)


def test_relative_enmax_index_resolves_against_declaring_file(tmp_path):
    """相对路径按**声明该值的配置文件所在目录**解析；高层覆盖低层。"""
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    user_index = _write(
        home / "config" / "enmax_user.yaml",
        _enmax_index({"Si": {"enmax": 300.0, "variant": "Si"}}),
    )
    _write(
        home / "config" / "defaults.yaml",
        {"pseudopotential": {"enmax_index": user_index.name}},
    )

    context = _context(home, project)

    assert context.enmax_index_path == user_index.resolve()
    assert context.enmax_index_layer == "user"

    # 项目层绝对路径再覆盖用户层
    project_index = _write(
        tmp_path / "project-enmax.yaml",
        _enmax_index({"Si": {"enmax": 250.0, "variant": "Si"}}),
    )
    _write(
        project / "config" / "defaults.yaml",
        {"pseudopotential": {"enmax_index": str(project_index)}},
    )
    overridden = _context(home, project)
    assert overridden.enmax_index_path == project_index
    assert overridden.enmax_index_layer == "project"


def test_no_enmax_override_does_not_pass_engine_config(tmp_path, monkeypatch):
    """未覆盖 → ``create_engine`` 收到 ``engine_config=None``（行为与接线前一致）。"""
    from assayer.cli import context as context_module

    captured: dict = {}
    real_create_engine = context_module.create_engine

    def spy(name, spec, *, engine_config=None):
        captured["engine_config"] = engine_config
        return real_create_engine(name, spec, engine_config=engine_config)

    monkeypatch.setattr(context_module, "create_engine", spy)
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"

    context = _context(home, project)
    adapter = context.engine("vasp", platform="local")

    assert captured["engine_config"] is None
    assert adapter.enmax_index_path is None
    assert context.resolved_enmax_index() == (None, "builtin")


def test_bad_enmax_index_path_is_a_config_error(tmp_path):
    """覆盖值不存在：普通命令 ConfigError（不静默回退）；自举场景先放行并记错误。"""
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    declared = _write(
        project / "config" / "defaults.yaml",
        {"pseudopotential": {"enmax_index": "no-such-enmax.yaml"}},
    )

    with pytest.raises(ConfigError) as excinfo:
        _context(home, project)

    message = str(excinfo.value)
    assert "no-such-enmax.yaml" in message
    assert "不存在" in message
    assert "project" in message
    assert str(declared) in message

    # doctor --write-enmax-index 自举：build_context 放行，但记录"不可用"；
    # 任何真的要用引擎的命令仍必须明确拒绝（不允许静默回退到包内索引）。
    bootstrap = _context(home, project, allow_missing_enmax_index=True)
    assert bootstrap.enmax_index_error is not None
    assert "no-such-enmax.yaml" in bootstrap.enmax_index_error
    assert any("no-such-enmax.yaml" in warning for warning in bootstrap.warnings)
    with pytest.raises(ConfigError):
        bootstrap.engine("vasp", platform="local")


def test_doctor_reports_actual_enmax_index_and_source(tmp_path):
    """doctor 打印的必须是"实际使用路径 + 来源层"，不是配置项名字。"""
    from assayer.cli.commands.doctor import _enmax_index_check

    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    index = _write(
        tmp_path / "authoritative-enmax.yaml",
        _enmax_index({"Si": {"enmax": 999.0, "variant": "Si"}}),
    )
    _write(
        project / "config" / "defaults.yaml",
        {"pseudopotential": {"enmax_index": str(index)}},
    )

    checks: list[tuple[str, str, str]] = []
    _enmax_index_check(_context(home, project), checks)

    name, verdict, detail = checks[0]
    assert name == "ENMAX 索引"
    assert verdict == "OK"
    assert str(index) in detail
    assert "来源：项目" in detail


# ---------------------------------------------------------------------------
# 边界：null 删父段 vs 子键路径解析（不能出现"合并结果没有、却仍拿低层子键"）
# ---------------------------------------------------------------------------


def test_null_parent_deletes_user_enmax_index_config(tmp_path):
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    user_index = _write(
        home / "config" / "enmax_user.yaml",
        _enmax_index({"Si": {"enmax": 300.0, "variant": "Si"}}),
    )
    _write(
        home / "config" / "defaults.yaml",
        {"pseudopotential": {"enmax_index": user_index.name}},
    )
    # 项目层把整段删掉：用户层声明的子键必须一起作废（最终快照上没有该段）
    _write(project / "config" / "defaults.yaml", {"pseudopotential": None})

    context = _context(home, project)

    assert "pseudopotential" not in context.defaults
    assert context.resolved_enmax_index() == (None, "builtin")
    adapter = context.engine("vasp", platform="local")
    assert adapter.enmax_index_path is None


# ---------------------------------------------------------------------------
# 边界：空配置 / 写错名的配置文件（不能卡死所有命令，也不能静默忽略）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("content", ["", "# 只有注释\n", "  \n\n"])
def test_empty_or_comment_only_config_is_noop_with_warning(tmp_path, content):
    """空/纯注释文件 → no-op（不报错，命令能继续跑）+ WARNING 可查。"""
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    empty = project / "config" / "defaults.yaml"
    empty.parent.mkdir(parents=True)
    empty.write_text(content, encoding="utf-8")

    context = _context(home, project)

    assert context.defaults == _builtin("defaults.yaml")
    assert any(str(empty) in warning and "空" in warning for warning in context.warnings)


def test_misnamed_config_file_warns_without_being_loaded(tmp_path):
    """``scoring.yml``（扩展名错）发 WARNING 且不加载；数据文件（ENMAX 索引）不误报。"""
    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    misnamed = _write(
        project / "config" / "scoring.yml",
        {"weights": {"method_fitness": 1.0}},
    )
    data_file = _write(
        project / "config" / "enmax_authoritative.yaml",
        _enmax_index({"Si": {"enmax": 999.0, "variant": "Si"}}),
    )

    context = _context(home, project)

    builtin = _builtin("scoring.yaml")
    assert context.scoring.weights.method_fitness == builtin["weights"]["method_fitness"]
    assert any(str(misnamed) in warning and "未被加载" in warning for warning in context.warnings)
    assert not any(str(data_file) in warning for warning in context.warnings)


def test_doctor_bootstraps_missing_configured_enmax_index(tmp_path):
    """配置指向的索引不存在时，``doctor --write-enmax-index`` 能先生成、再按新文件校验。"""
    import io

    from rich.console import Console

    from assayer.cli.commands.doctor import run_doctor

    home = tmp_path / "home"
    project = tmp_path / "project" / ".assayer"
    index_path = project / "config" / "enmax_authoritative.yaml"
    _write(
        project / "config" / "defaults.yaml",
        {"pseudopotential": {"enmax_index": index_path.name}},
    )
    # 合成一棵最小赝势树（只写抬头元数据，不是真实 POTCAR 正文）
    potcar_root = tmp_path / "potcar_root"
    potcar = potcar_root / "PAW_PBE" / "Si" / "POTCAR"
    potcar.parent.mkdir(parents=True)
    potcar.write_text(
        "   PAW_PBE Si 01Jan2000\n   ENMAX  =  245.000\n   POMASS = 28.086; ZVAL   =    4.000\n",
        encoding="utf-8",
    )
    _write(
        project / "config" / "platforms" / "my-local.yaml",
        {
            "name": "my-local",
            "engine": "vasp",
            "scheduler": "local",
            "connection": {"host": "localhost"},
            "env": {"POTCAR_ROOT": str(potcar_root)},
        },
    )

    context = _context(home, project, allow_missing_enmax_index=True)
    assert context.enmax_index_error is not None

    console = Console(file=io.StringIO(), width=160, force_terminal=False)
    assert (
        run_doctor(context, console=console, platform="my-local", write_enmax=str(index_path)) == 0
    )
    output = console.file.getvalue()  # type: ignore[union-attr]
    assert "ENMAX 索引生成" in output
    assert "ENMAX 索引生成后校验" in output
    assert index_path.is_file()

    # 生成后重跑严格模式：配置能解析、适配器真的用上这份新索引
    fixed = _context(home, project)
    assert fixed.enmax_index_path == index_path
    assert fixed.enmax_index_layer == "project"
    adapter = fixed.engine("vasp", platform="my-local")
    assert Path(str(adapter.enmax_index_path)) == index_path
