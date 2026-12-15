"""配置文件的分层加载与深合并（设计文档 §10.1）。

配置优先级（高 → 低）：CLI/环境变量 > 项目 ``$PROJECT/.assayer/config/`` >
用户 ``~/.assayer/config/`` > 本包内置 ``src/assayer/config/``。

加载顺序是**低 → 高**（后加载覆盖前者），目录清单由
:func:`assayer.config.paths.config_layers` 给出——``config_search_path()`` 不再只是
"打印给 doctor 看的一条字符串"，它就是本模块真正的输入。

**合并语义**（与配方层 :func:`assayer.registry.loader.deep_merge` 完全相同；配置层
不能依赖 ``registry/``，所以各留一份实现，规则必须同步修改）：

1. 映射递归合并；
2. 标量与列表**整体替换**，列表不拼接——例如 ``convergence.failure_markers`` 若被
   拼接，就会造出一份没人写过的配置；要改列表请在高层写全；
3. 显式 ``null`` 表示"删掉低层的这个键"，而不是把它设成 ``null``。

**错误纪律**：YAML 语法错误、空文件、顶层不是映射、未知键一律抛
:class:`ConfigLoadError`，错误信息带**文件路径**。绝不静默忽略——把文件放错目录、
键名写错时"没生效也没提示"正是本模块要消灭的行为。

未知键的判定口径：

* 两个文件的**顶层键**对照内置模板（内置 YAML 是新配置段的真源）；
  ``defaults.yaml`` 额外允许 ``default_platform``（``cli/context.py`` 读它）；
* ``defaults.yaml`` 的**嵌套键**同样对照内置模板（它是纯数据树，没有动态键表）；
* ``scoring.yaml`` 的嵌套键交给 :class:`~assayer.selector.score.ScoringConfig`
  （pydantic ``extra="forbid"``）在**合并后**校验，避免出现半合并状态。

**路径类配置值的解析规则**（:func:`resolve_config_path_key`）：配置里写的相对路径
按「**声明该值的配置文件所在目录**」解析（绝对路径原样使用）；并且只有用户/项目层
真正覆盖该键时才交给引擎——未覆盖等于"没配置"，引擎继续用包内默认值。存在性由
:func:`config_path_problem` 单独报告（带层名与声明文件路径），组合根据此**拒绝使用**
而不是静默回退；但解析本身不因"文件还没生成"失败，否则
``assayer doctor --write-enmax-index`` 无法先把配置指向的索引写出来。

**空文件与写错名字**：空文件/纯注释文件按 no-op 处理（不报错，否则所有命令都会被
一份空配置卡死），由 :func:`config_layer_warnings` 报 WARNING 让人看见；配置目录里
文件名/扩展名疑似 ``defaults.yaml``/``scoring.yaml`` 写错（如 ``scoring.yml``）也报
WARNING 而不是继续静默忽略——它们**不会被加载**。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import yaml

from assayer.config.paths import (
    BUILTIN_CONFIG_DIR,
    CONFIG_LAYER_BUILTIN,
    config_layers,
)

logger = logging.getLogger(__name__)

#: 参与分层合并的配置文件（新增配置文件时请同步这里与内置模板）
CONFIG_FILE_NAMES: tuple[str, ...] = ("defaults.yaml", "scoring.yaml")

#: 已知配置文件的 stem（用于识别"扩展名/拼写写错"的疑似配置）
_CONFIG_FILE_STEMS: tuple[str, ...] = tuple(Path(name).stem for name in CONFIG_FILE_NAMES)

#: 内置模板之外、但代码会消费的顶层键（``AppContext.default_platform_name`` 读它）
_EXTRA_TOP_LEVEL_KEYS: dict[str, frozenset[str]] = {
    "defaults.yaml": frozenset({"default_platform"}),
    "scoring.yaml": frozenset(),
}


class ConfigLoadError(ValueError):
    """配置文件层面的错误（读写、YAML 语法、未知键、内置模板缺失）。

    组合根会把它翻译成 :class:`assayer.cli.context.ConfigError`（CLI 退出码 2，
    信息里带"去哪个文件改"）。
    """


@dataclass(frozen=True)
class ConfigLayerInfo:
    """一层的体检结果（``doctor`` 用来解释"为什么我的覆盖没生效"）。"""

    layer: str
    directory: Path
    exists: bool
    #: 该层真实存在、会参与合并的配置文件（按 :data:`CONFIG_FILE_NAMES` 的顺序）
    files: tuple[str, ...]


def read_config_mapping(path: Path) -> dict[str, Any]:
    """读取一份配置 YAML，要求顶层是映射；错误信息带文件路径。

    空文件/纯注释文件返回 ``{}``（按 no-op 处理，**不再算坏 YAML**）：否则一份空
    配置会让所有命令（包括负责生成权威索引的 ``doctor --write-enmax-index``）在
    构建上下文时就失败，用户无法自举。这类"空配置"由 :func:`config_layer_warnings`
    报 WARNING。
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:  # pragma: no cover - 文件系统错误
        raise ConfigLoadError(f"读不到配置文件 {path}：{exc}") from exc
    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigLoadError(f"配置文件 {path} 的 YAML 语法错误：{exc}") from exc
    if document is None:
        return {}
    if not isinstance(document, dict):
        raise ConfigLoadError(f"配置文件 {path} 的顶层必须是映射，得到 {type(document).__name__}")
    return document


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """深合并两份配置（``overlay`` 覆盖 ``base``，返回新字典）。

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


_MISSING = object()


def _lookup(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """按嵌套键取值；任何一层不是映射/缺键都返回 :data:`_MISSING`。"""
    current: Any = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return _MISSING
        current = current[key]
    return current


@dataclass(frozen=True)
class ConfigKeySource:
    """某个嵌套键的最终生效声明（层 + 声明文件 + 原始值）。"""

    layer: str
    path: Path
    value: Any


def find_config_key(
    name: str,
    keys: tuple[str, ...],
    *,
    project_dir: Path | None = None,
    home: Path | None = None,
) -> ConfigKeySource | None:
    """该嵌套键**最终生效**的声明（层/文件/值）；从未声明或已删除 → None。

    判定以**逐层深合并后的最终快照**为准：高层写 ``pseudopotential: null`` 时，整段
    连同用户/项目层声明的子键一起被删掉，子键必须视为不存在——否则会出现"合并结果里
    没有该段、却仍拿低层子键去构造引擎"的半合并状态。

    来源（层/声明文件）在快照确认存在后回查：取**最高**一个完整声明了该键的层。
    """
    # 这里只为解析来源，不必重复打"空文件"日志（真正的加载路径会打一次）。
    merged = _load_merged_config(name, project_dir=project_dir, home=home, log_empty=False)
    if _lookup(merged, keys) is _MISSING:
        return None
    declared: ConfigKeySource | None = None
    for layer, directory in config_layers(project_dir, home):
        path = directory / name
        if not path.is_file():
            continue
        layer_value = _lookup(read_config_mapping(path), keys)
        if layer_value is _MISSING or layer_value is None:
            continue
        declared = ConfigKeySource(layer=layer, path=path, value=layer_value)
    return declared


def resolve_config_relative_path(value: str | Path, *, declared_in: Path) -> Path:
    """配置里的相对路径按**声明该值的配置文件所在目录**解析（绝对路径原样）。

    例：项目层 ``$PROJECT/.assayer/config/defaults.yaml`` 里写
    ``pseudopotential.enmax_index: enmax_authoritative.yaml``，解析到
    ``$PROJECT/.assayer/config/enmax_authoritative.yaml``；写绝对路径则原样使用。
    这样覆盖文件可以和它引用的产物放在同一目录，不必在每份配置里重复项目根。
    """
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (declared_in.parent / path).resolve()


@dataclass(frozen=True)
class ResolvedConfigPath:
    """路径类配置键的解析结果：绝对路径 + 生效来源。"""

    path: Path
    layer: str
    #: 声明该值的配置文件（排查"我改的是不是这份"）
    declared_in: Path


def resolve_config_path_key(
    name: str,
    keys: tuple[str, ...],
    *,
    project_dir: Path | None = None,
    home: Path | None = None,
) -> ResolvedConfigPath | None:
    """把配置里的路径键解析成绝对路径（不检查文件是否存在）。

    返回 ``None`` 表示只有内置层声明它（调用方按"未覆盖"处理：不向引擎传参，行为
    与接线前一致——内置默认值本来就是引擎自己的兜底）。用户/项目层覆盖值类型不对时
    抛 :class:`ConfigLoadError`。

    **存在性/可读性不在这里失败**，而由 :func:`config_path_problem` 单独报告：这样
    ``assayer doctor --write-enmax-index`` 能先把配置指向的索引生成出来，而不是在
    "预检文件不存在"时就把命令挡死；其它命令则据同一份报告明确拒绝使用（不静默回退）。
    """
    source = find_config_key(name, keys, project_dir=project_dir, home=home)
    key_label = ".".join(keys)
    if source is None or source.layer == CONFIG_LAYER_BUILTIN:
        return None
    if not isinstance(source.value, (str, Path)) or not str(source.value).strip():
        raise ConfigLoadError(
            f"配置 {key_label} 的值必须是路径字符串，得到 {source.value!r}"
            f"（配置层 {source.layer} 声明于 {source.path}）"
        )
    resolved = resolve_config_relative_path(source.value, declared_in=source.path)
    return ResolvedConfigPath(path=resolved, layer=source.layer, declared_in=source.path)


def config_path_problem(resolved: ResolvedConfigPath, *, label: str = "配置项") -> str | None:
    """路径类配置值"不存在/不可读"的说明（带层与声明文件）；正常返回 ``None``。

    组合根用它决定"拒绝使用该配置"（而不是静默回退）；``doctor`` 用它把问题写成
    WARN 行，并提示可以用 ``--write-enmax-index`` 先生成。
    """
    if not resolved.path.is_file():
        return (
            f"{label} 指向的文件不存在：{resolved.path}"
            f"（配置层 {resolved.layer} 声明于 {resolved.declared_in}；"
            "相对路径按声明文件所在目录解析）"
        )
    try:
        with resolved.path.open("rb") as handle:
            handle.read(1)
    except OSError as exc:
        return (
            f"{label} 指向的文件不可读：{resolved.path}"
            f"（配置层 {resolved.layer} 声明于 {resolved.declared_in}）：{exc}"
        )
    return None


def _validate_known_keys(
    name: str,
    mapping: dict[str, Any],
    *,
    path: Path,
    template: dict[str, Any],
) -> None:
    """未知键报错（顶层 + ``defaults.yaml`` 的嵌套映射）。"""
    allowed = set(template) | _EXTRA_TOP_LEVEL_KEYS.get(name, frozenset())
    unknown = sorted(key for key in mapping if key not in allowed)
    if unknown:
        raise ConfigLoadError(
            f"配置文件 {path} 有未知键 {unknown}；{name} 允许的顶层键："
            f"{sorted(allowed)}（键名对照内置 {BUILTIN_CONFIG_DIR / name}）"
        )
    if name == "defaults.yaml":
        _validate_nested_keys(mapping, template, path=path)


def _validate_nested_keys(
    mapping: dict[str, Any],
    template: dict[str, Any],
    *,
    path: Path,
    prefix: str = "",
) -> None:
    """``defaults.yaml`` 的嵌套映射按内置模板校验键名（``null`` 删键不校验子键）。"""
    for key, value in mapping.items():
        expected = template.get(key)
        if value is None or not isinstance(expected, dict) or not isinstance(value, dict):
            continue
        unknown = sorted(child for child in value if child not in expected)
        if unknown:
            raise ConfigLoadError(
                f"配置文件 {path} 的 {prefix}{key} 段有未知键 {unknown}；"
                f"允许的键：{sorted(expected)}"
            )
        _validate_nested_keys(value, expected, path=path, prefix=f"{prefix}{key}.")


def inspect_config_layers(
    project_dir: Path | None = None, home: Path | None = None
) -> list[ConfigLayerInfo]:
    """逐层体检配置目录（**低 → 高**）；不读取文件内容，不会因坏文件失败。"""
    infos: list[ConfigLayerInfo] = []
    for layer, directory in config_layers(project_dir, home):
        exists = directory.is_dir()
        files = (
            tuple(name for name in CONFIG_FILE_NAMES if (directory / name).is_file())
            if exists
            else ()
        )
        infos.append(ConfigLayerInfo(layer=layer, directory=directory, exists=exists, files=files))
    return infos


def _looks_like_config_filename(stem: str) -> bool:
    """文件名（去扩展名）是否像已知配置名的拼写/扩展名错误（如 ``scoring.yml``）。"""
    normalized = stem.strip().lower()
    if normalized in _CONFIG_FILE_STEMS:
        return True
    return bool(get_close_matches(normalized, _CONFIG_FILE_STEMS, n=1, cutoff=0.8))


def config_layer_warnings(project_dir: Path | None = None, home: Path | None = None) -> list[str]:
    """配置层里"不致命但必须让人看见"的问题（WARNING，不参与合并）。

    1. **空/纯注释配置文件**：按 no-op 处理（否则一份空文件会让所有命令在构建上下文
       时失败，用户连 ``doctor --write-enmax-index`` 都跑不了）；这里报出来，避免
       "我放了文件却什么都没变"。
    2. **疑似写错名/扩展名的配置文件**（``scoring.yml``、``default.yaml`` 这类与已知
       配置名足够接近的 ``*.yaml``/``*.yml``）：它们**不会被加载**，静默忽略正是本批
       要消灭的行为；数据文件（如 ENMAX 索引）名字不像配置，不会误报。
    """
    messages: list[str] = []
    for info in inspect_config_layers(project_dir, home):
        if not info.exists:
            continue
        for name in info.files:
            path = info.directory / name
            try:
                mapping = read_config_mapping(path)
            except ConfigLoadError:
                # 坏文件由真正的加载流程报错（这里是"不致命但可见"的告警收集）
                continue
            if mapping == {}:
                messages.append(
                    f"配置文件 {path} 是空的（按 no-op 处理，不覆盖任何键；可能是纯注释或误触生成）"
                )
        for path in sorted(info.directory.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".yaml", ".yml"}:
                continue
            if path.name in CONFIG_FILE_NAMES:
                continue
            if _looks_like_config_filename(path.stem):
                messages.append(
                    f"配置文件 {path} 未被加载：文件名像"
                    f"（{' / '.join(CONFIG_FILE_NAMES)}）的拼写或扩展名错误；"
                    "要覆盖配置请使用已知文件名"
                )
    return messages


def config_sources(
    name: str, *, project_dir: Path | None = None, home: Path | None = None
) -> list[Path]:
    """该配置文件在各层真实存在、参与合并的文件（低 → 高）。"""
    return [
        info.directory / name
        for info in inspect_config_layers(project_dir, home)
        if name in info.files
    ]


def load_merged_config(
    name: str, *, project_dir: Path | None = None, home: Path | None = None
) -> dict[str, Any]:
    """按内置 → 用户 → 项目的顺序读取 ``name`` 并深合并（返回新字典）。

    内置层是必须存在的最低层（它是键集合的真源）；用户/项目层不存在或没有该文件
    时等于 no-op——这正是"没放覆盖文件就与原来完全一致"的行为。
    """
    return _load_merged_config(name, project_dir=project_dir, home=home, log_empty=True)


def _load_merged_config(
    name: str,
    *,
    project_dir: Path | None,
    home: Path | None,
    log_empty: bool,
) -> dict[str, Any]:
    """:func:`load_merged_config` 的实现；``log_empty`` 控制空文件的 WARNING 日志。"""
    if name not in CONFIG_FILE_NAMES:
        raise ValueError(f"未知配置文件 {name!r}；支持：{', '.join(CONFIG_FILE_NAMES)}")

    merged: dict[str, Any] = {}
    template: dict[str, Any] | None = None
    for layer, directory in config_layers(project_dir, home):
        path = directory / name
        if not path.is_file():
            if layer == CONFIG_LAYER_BUILTIN:
                raise ConfigLoadError(f"内置配置文件 {path} 不存在；配置分层以它为最低层，无法继续")
            continue
        mapping = read_config_mapping(path)
        if not mapping and log_empty:
            logger.warning("配置文件 %s 是空的（按 no-op 处理，不覆盖任何键）", path)
        if layer == CONFIG_LAYER_BUILTIN:
            template = mapping
            merged = deep_merge(merged, mapping)
            continue
        # 内置层一定先行，template 到这里必有值；断言成明确错误而不是静默跳过校验。
        if template is None:  # pragma: no cover - config_layers 的顺序保证
            raise ConfigLoadError(f"内置配置文件 {BUILTIN_CONFIG_DIR / name} 缺失，无法校验 {path}")
        _validate_known_keys(name, mapping, path=path, template=template)
        merged = deep_merge(merged, mapping)
    return merged
