"""assayer 运行上下文：把配置、注册表、引擎、平台、持久层接到一起的**唯一组合根**。

设计文档 §2.1 推论 1：``cli/`` 是唯一允许 import 所有内部包的地方。
``context.py`` 就是这个组合根的具体实现——它负责：

* 按设计文档 §10.1 的优先级解析配置（CLI > 项目 > 用户 > 内置）；
* 构造 :class:`~assayer.registry.registry.RecipeRegistry`（builtin → user → project 分层）；
* 加载平台描述并实例化**平台适配器**（slurm / local）；
* 实例化**引擎适配器**（vasp）并把平台环境里的 POTCAR_ROOT 交给它；
* 打开 SQLite 与 CAS。

因此 ``Planner`` 永远不需要 import ``engines/``——接线在这里完成。

两条"文档承诺过、曾经没接线"的路径都在这里接上：

1. ``defaults.yaml`` / ``scoring.yaml`` 按内置 → 用户 → 项目三层深合并（配置层）；
2. 配方注册表额外加载 ``<安装目录>/recipes/user/``（用户配方层）。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from assayer.config import (
    CONFIG_LAYER_BUILTIN,
    ConfigLoadError,
    audit_log_path,
    config_layer_warnings,
    config_layers,
    config_path_problem,
    config_sources,
    default_home,
    default_project_dir,
    load_merged_config,
    project_recipes_dir,
    resolve_config_path_key,
    runs_dir,
    state_db_path,
    user_cache_dir,
)
from assayer.engines.base import EngineAdapter
from assayer.engines.registry import create_engine
from assayer.models.platform import PlatformSpec
from assayer.planner.plan import CachedResult
from assayer.platforms.base import PlatformAdapter
from assayer.platforms.registry import create_adapter
from assayer.registry.loader import resolve_user_recipes_dir
from assayer.registry.registry import RecipeRegistry
from assayer.selector.score import ScoringConfig, scoring_config_from_mapping
from assayer.state.cache import ResultCache
from assayer.state.store import JobStore


class ConfigError(RuntimeError):
    """配置缺失或不可解析（信息里必须给出"去哪儿改"）。"""


@dataclass
class AppContext:
    """一次 CLI 调用的完整运行上下文。"""

    home: Path
    project_dir: Path
    project_recipes: Path
    registry: RecipeRegistry
    store: JobStore
    cache: ResultCache
    platforms: dict[str, PlatformSpec] = field(default_factory=dict)
    platform_source: dict[str, str] = field(default_factory=dict)
    engine_adapters: dict[str, EngineAdapter] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    defaults: dict[str, Any] = field(default_factory=dict)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    #: 配置层覆盖的权威 ENMAX 索引（``None`` = 未覆盖，引擎用包内 ``config/enmax_index.yaml``）
    enmax_index_path: Path | None = None
    #: 上面路径的生效来源层（``builtin``/``user``/``project``；供 doctor 解释"哪层生效"）
    enmax_index_layer: str = CONFIG_LAYER_BUILTIN
    #: 非 ``None`` = 配置的索引不可用（不存在/不可读）：用到引擎的命令明确拒绝，
    #: 只有 ``doctor --write-enmax-index`` 自举场景允许带着它继续（见 build_context）
    enmax_index_error: str | None = None
    #: 引擎名 → 配置层解析出的构造参数（只有用户/项目层真正覆盖的键才出现）
    engine_config: dict[str, dict[str, Any]] = field(default_factory=dict)

    # ------------------------------------------------------------------ 平台

    def platform_names(self) -> list[str]:
        return sorted(self.platforms)

    def platform(self, name: str | None) -> PlatformSpec:
        resolved = name or self.default_platform_name()
        if resolved not in self.platforms:
            known = ", ".join(self.platform_names()) or "（没有任何平台配置）"
            raise ConfigError(f"平台 {resolved!r} 不存在；已配置：{known}")
        return self.platforms[resolved]

    def default_platform_name(self) -> str:
        if "default_platform" in self.defaults:
            return str(self.defaults["default_platform"])
        if "local" in self.platforms:
            return "local"
        if not self.platforms:
            raise ConfigError(
                "没有任何平台配置；请在 src/assayer/config/platforms/ 下加一份，"
                "或在 $PROJECT/.assayer/config/platforms/ 里覆盖"
            )
        return self.platform_names()[0]

    def platform_adapter(
        self, name: str | None = None, *, transport: Any = None
    ) -> PlatformAdapter:
        """取得平台适配器；**调度器分支住在 ``platforms/registry.py``**（P5-02）。

        组合根以前写的是 ``if spec.scheduler == "slurm": SlurmAdapter(...) else
        LocalAdapter(...)``——加 PBS/LSF 就得改这里。现在只按 ``spec.scheduler``
        查表，提交脚本名也由适配器自己声明（``adapter.submit_script_name``）。
        """
        spec = self.platform(name)
        return create_adapter(spec, transport=transport)

    def engine(self, engine_name: str = "vasp", *, platform: str | None = None) -> EngineAdapter:
        """取得（并缓存）引擎适配器；构造细节由 :func:`assayer.engines.registry.create_engine` 决定。

        组合根**不再有引擎分支**（P5-01）：每个引擎的构造参数不同（VASP 要
        ``POTCAR_ROOT`` 与 U 表，QE 要 ``PSEUDO_ROOT`` 与截断能余量），那是引擎自己的
        知识，住在 ``engines/registry.py`` 的工厂里。这里只做"按平台配置取一个，
        按 ``<引擎>@<平台>`` 缓存"。

        配置层解析出的引擎构造参数（如权威 ENMAX 索引路径）经 ``engine_config``
        明文交给工厂：**未覆盖时不传**，行为与接线前一致。
        """
        spec = self.platform(platform)
        key = f"{engine_name}@{spec.name}"
        if key in self.engine_adapters:
            return self.engine_adapters[key]
        if self.enmax_index_error is not None:
            # 配置写了索引却不可用：明确拒绝，绝不静默回退到包内索引（否则
            # "生成了权威索引却没生效"会以更隐蔽的方式复发）。
            raise ConfigError(self.enmax_index_error)
        adapter = create_engine(
            engine_name, spec, engine_config=self.engine_config.get(engine_name)
        )
        self.engine_adapters[key] = adapter
        return adapter

    def resolved_enmax_index(self) -> tuple[Path | None, str]:
        """ENMAX 索引的最终解析结果：``(路径, 来源层)``。

        ``路径为 None`` + ``来源层 builtin`` 表示用户/项目层**没有覆盖**
        ``pseudopotential.enmax_index``：引擎用包内默认索引，行为与接线前一致。
        """
        return self.enmax_index_path, self.enmax_index_layer

    # ------------------------------------------------------------------ 路径

    def runs(self, run_id: str | None = None) -> Path:
        return runs_dir(self.project_dir, run_id)

    def cached_result(self, cache_key: str) -> CachedResult | None:
        """CAS 命中摘要（P2-01）：``Planner`` 以可调用对象注入它，不 import ``state/``。

        命中判据交给 :meth:`assayer.state.cache.ResultCache.get`——它要求
        ``result.json`` 存在**且**记录为已收敛；未收敛的半个结果永远不命中。
        """
        entry = self.cache.get(cache_key)
        if entry is None:
            return None
        return CachedResult(
            cache_key=cache_key,
            result=entry.result,
            provenance=entry.provenance,
        )

    @property
    def audit_log(self) -> Path:
        return audit_log_path(self.home)

    def describe(self) -> dict[str, Any]:
        return {
            "home": str(self.home),
            "project_dir": str(self.project_dir),
            "project_recipes": str(self.project_recipes),
            "recipes": len(self.registry),
            "platforms": self.platform_names(),
            "state_db": str(state_db_path(self.project_dir)),
            "cache": str(self.cache.root),
            "audit_log": str(self.audit_log),
        }


# ---------------------------------------------------------------------------
# 构造
# ---------------------------------------------------------------------------


def build_context(
    *,
    project_dir: Path | str | None = None,
    home: Path | str | None = None,
    platform: str | None = None,
    registry_builtin: Path | None = None,
    registry_user: Path | None = None,
    allow_missing_enmax_index: bool | None = None,
    tolerate_recipe_layer_errors: bool | None = None,
) -> AppContext:
    """按 §10.1 的优先级装配上下文。

    配置（``defaults.yaml`` / ``scoring.yaml``）走内置 → 用户 → 项目三层深合并
    （:func:`assayer.config.loader.load_merged_config`）：坏 YAML、未知键、非法的
    scoring 值都会在这里抛 :class:`ConfigError`（带文件路径），不静默降级。

    ``pseudopotential.enmax_index`` 也在这里解析成绝对路径（相对路径按声明该值的
    配置文件所在目录）：只有用户/项目层真正覆盖时才会传给引擎工厂。覆盖文件不存在
    或不可读时：普通命令抛 :class:`ConfigError`（不静默回退）；``assayer doctor
    --write-enmax-index`` 自举场景允许先带着该错误继续（否则永远写不出索引）——
    这就是 ``allow_missing_enmax_index``，默认 ``None`` 时按命令行自动判断。

    ``registry_user`` 省略时自动解析 ``<安装目录>/recipes/user/``；传一个不存在的
    目录等于关掉用户配方层（行为与接线前完全一致）。

    ``tolerate_recipe_layer_errors``：``doctor`` / ``recipes list`` 这类**查看型命令**
    需要能把坏覆盖文件展示出来；其它命令（plan/submit/fetch/batch/workflow）保持
    ``False``——用户/项目配方层有加载失败时，访问注册表即拒绝继续（CLI 退出码 2），
    避免"覆盖没生效却静默回退内置配方"。默认 ``None`` 按命令行自动判断。
    """
    resolved_home = Path(home) if home else default_home()
    resolved_project = Path(project_dir) if project_dir else default_project_dir()
    bootstrap = (
        _is_enmax_bootstrap_invocation()
        if allow_missing_enmax_index is None
        else allow_missing_enmax_index
    )
    tolerate_recipe_errors = (
        _allows_tolerant_recipe_registry()
        if tolerate_recipe_layer_errors is None
        else tolerate_recipe_layer_errors
    )
    resolved_registry_user = (
        Path(registry_user) if registry_user is not None else resolve_user_recipes_dir()
    )

    registry = RecipeRegistry(
        builtin_dir=registry_builtin,
        user_dir=resolved_registry_user,
        project_dir=project_recipes_dir(resolved_project),
        tolerate_layer_errors=tolerate_recipe_errors,
    )
    store = JobStore(
        state_db_path(resolved_project),
        # 审计日志是**用户级长期**的（跨项目），与项目级 SQLite 分开（设计文档 §10.1）
        audit_path=audit_log_path(resolved_home),
    )
    cache = ResultCache(user_cache_dir(resolved_home))

    platforms: dict[str, PlatformSpec] = {}
    sources: dict[str, str] = {}
    # 配置层的"不致命但必须让人看见"的问题（空文件、疑似写错名）与平台问题一起
    # 进 CLI 的"配置告警"行，doctor 也逐条打印。
    warnings: list[str] = list(config_layer_warnings(resolved_project, resolved_home))
    for directory in _platform_directories(resolved_project, resolved_home):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.yaml")):
            try:
                document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError as exc:
                warnings.append(f"平台配置 {path} YAML 解析失败：{exc}")
                continue
            try:
                spec = PlatformSpec.model_validate(
                    {**document, "name": document.get("name") or path.stem}
                )
            except Exception as exc:  # pydantic ValidationError → 统一成可读告警
                warnings.append(f"平台配置 {path} 校验失败：{exc}")
                continue
            platforms[spec.name] = spec
            sources[spec.name] = str(path)

    try:
        defaults = load_merged_config(
            "defaults.yaml", project_dir=resolved_project, home=resolved_home
        )
        scoring_document = load_merged_config(
            "scoring.yaml", project_dir=resolved_project, home=resolved_home
        )
    except ConfigLoadError as exc:
        raise ConfigError(str(exc)) from exc
    try:
        # 合并后才校验：部分覆盖（只写 weights 的一段）必须与内置其余段拼成完整
        # 配置再交给模型，避免"半合并状态"被当成合法配置用下去。
        scoring = scoring_config_from_mapping(scoring_document)
    except ValidationError as exc:
        merged_from = ", ".join(
            str(path)
            for path in config_sources(
                "scoring.yaml", project_dir=resolved_project, home=resolved_home
            )
        )
        raise ConfigError(f"scoring 配置校验失败（合并来源：{merged_from}）：{exc}") from exc

    try:
        enmax_index = resolve_config_path_key(
            "defaults.yaml",
            ("pseudopotential", "enmax_index"),
            project_dir=resolved_project,
            home=resolved_home,
        )
    except ConfigLoadError as exc:
        raise ConfigError(str(exc)) from exc
    engine_config: dict[str, dict[str, Any]] = {}
    enmax_index_error: str | None = None
    if enmax_index is not None:
        problem = config_path_problem(enmax_index, label="配置 pseudopotential.enmax_index")
        if problem is None:
            # 配置层只描述"权威索引在哪"；把它作为 VASP 的构造参数交给引擎工厂。
            # 未覆盖（None）时不传 → 适配器用包内默认索引，行为零变化。
            engine_config = {"vasp": {"enmax_index_path": str(enmax_index.path)}}
        else:
            enmax_index_error = (
                f"{problem}；可先运行 "
                f"`assayer doctor --write-enmax-index {enmax_index.path}` 生成它"
            )
            if not bootstrap:
                raise ConfigError(enmax_index_error)
            # 自举（doctor --write-enmax-index）：允许继续，但把问题登记成告警，
            # 不让"文件不存在"看起来像配置成功。
            warnings.append(enmax_index_error)

    context = AppContext(
        home=resolved_home,
        project_dir=resolved_project,
        project_recipes=project_recipes_dir(resolved_project),
        registry=registry,
        store=store,
        cache=cache,
        platforms=platforms,
        platform_source=sources,
        warnings=warnings,
        defaults=defaults,
        scoring=scoring,
        enmax_index_path=enmax_index.path if enmax_index is not None else None,
        enmax_index_layer=(enmax_index.layer if enmax_index is not None else CONFIG_LAYER_BUILTIN),
        enmax_index_error=enmax_index_error,
        engine_config=engine_config,
    )
    if platform is not None:
        context.platform(platform)  # 提前校验名字存在
    return context


def _platform_directories(project_dir: Path, home: Path) -> list[Path]:
    """平台配置搜索顺序：内置 → 用户 → 项目（后加载覆盖前者）。

    目录清单与 :func:`assayer.config.paths.config_layers` 共用同一份规则——平台、
    ``defaults.yaml``、``scoring.yaml`` 的"三层"必须是同一组目录，否则用户会在
    ``doctor`` 里看到两套互相矛盾的搜索路径。
    """
    return [directory / "platforms" for _, directory in config_layers(project_dir, home)]


def _is_enmax_bootstrap_invocation(argv: list[str] | None = None) -> bool:
    """当前进程是否是 ``assayer doctor --write-enmax-index``（权威索引自举场景）。

    为什么允许在这里"看命令行"：``build_context`` 在子命令执行**之前**运行，而生成
    权威索引正是要写配置指向的那个文件。若预检就因"文件还不存在"失败，用户永远无法
    用 ``--write-enmax-index`` 自举。只放宽这一种错误：配置的语法错误、未知键、
    类型错误仍照常报错。
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "doctor" not in arguments:
        return False
    return any(
        item == "--write-enmax-index" or item.startswith("--write-enmax-index=")
        for item in arguments
    )


#: 带取值的全局选项（判断子命令时要连同它的值一起跳过）
_GLOBAL_OPTIONS_WITH_VALUE = ("--project", "--home", "--platform")

#: 查看型命令：必须在坏覆盖存在时也能跑起来（否则用户看不到"哪份文件坏了"）
_TOLERANT_RECIPE_COMMANDS = frozenset({"doctor", "recipes"})


def _invoked_command(argv: list[str] | None = None) -> str | None:
    """命令行里第一个子命令名（跳过全局选项及取值、其余选项）。"""
    arguments = list(sys.argv[1:] if argv is None else argv)
    index = 0
    while index < len(arguments):
        item = arguments[index]
        if item in _GLOBAL_OPTIONS_WITH_VALUE:
            index += 2
            continue
        if item.startswith("-"):
            index += 1
            continue
        return item
    return None


def _allows_tolerant_recipe_registry(argv: list[str] | None = None) -> bool:
    """查看型命令（``doctor`` / ``recipes list``）或 ``--help`` 时允许容忍坏覆盖。

    为什么需要：用户/项目配方层的加载失败必须阻断 plan/submit（不静默回退），但
    ``doctor``/``recipes list`` 正是用来看"哪份覆盖坏了"的——如果它们也被同一个
    错误挡死，用户就无法自诊断。内置层错误不参与这个豁免（它本来就不阻断）。
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--help" in arguments or "-h" in arguments:
        return True
    return _invoked_command(arguments) in _TOLERANT_RECIPE_COMMANDS
