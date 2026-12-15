"""``assayer doctor`` —— 环境与配置自检（设计文档 §11、P0-09）。

检查项（每条都给出"**怎么修**"，而不是只报失败）：

1. 本机：Python 版本、assayer 版本、两级 ``.assayer`` 目录是否可写；
2. 配置：配方数、平台清单、配置搜索路径、加载期问题；
3. 引擎：POTCAR_ROOT 可读性 + ENMAX 索引覆盖（缺失即提示生成权威索引）；
4. 远端（可选 ``--remote``）：SSH 可达、工作目录可写、module、可执行、剩余空间。

**不连接远端**是默认行为：绝大部分问题在本地就能定位，而且远端可能不在线。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console
from rich.table import Table

from assayer import __version__
from assayer.cli.context import AppContext
from assayer.config import (
    BUILTIN_CONFIG_DIR,
    CONFIG_FILE_NAMES,
    CONFIG_LAYER_BUILTIN,
    CONFIG_LAYER_PROJECT,
    CONFIG_LAYER_USER,
    inspect_config_layers,
)
from assayer.engines.vasp.potcar import (
    enmax_for,
    load_enmax_index,
    load_enmax_index_soft,
    write_enmax_index,
)
from assayer.engines.vasp.validators.functional import (
    FUNCTIONAL_POTCAR_FAMILY,
    GW_FUNCTIONALS,
)
from assayer.models.platform import PlatformSpec

#: 配置层在 doctor 里的行名（**高 → 低**打印，与设计文档 §10.1 的优先级顺序一致）
_CONFIG_LAYER_LABELS = {
    CONFIG_LAYER_PROJECT: "配置层 project（最高）",
    CONFIG_LAYER_USER: "配置层 user（中）",
    CONFIG_LAYER_BUILTIN: "配置层 builtin（最低）",
}

#: 配置值的来源层 → 中文（doctor 的"来源：内置/用户/项目"）
_CONFIG_SOURCE_LABELS = {
    CONFIG_LAYER_BUILTIN: "内置",
    CONFIG_LAYER_USER: "用户",
    CONFIG_LAYER_PROJECT: "项目",
}


def run_doctor(
    context: AppContext,
    *,
    console: Console,
    platform: str | None = None,
    remote: bool = False,
    write_enmax: str | None = None,
) -> int:
    checks: list[tuple[str, str, str]] = []  # (检查, 结论, 说明)

    # ── 本机 ──
    checks.append(
        (
            "Python",
            "OK" if sys.version_info >= (3, 10) else "FAIL",
            # 注意不要用 ``platform.python_version()``：本函数的参数名就是 ``platform``，
            # 会把标准库模块遮住（踩过）。
            f"{sys.version.split()[0]}（{sys.executable}）",
        )
    )
    checks.append(("assayer", "OK", f"v{__version__}（{Path(__file__).resolve().parents[3]}）"))

    for name, path in (
        ("用户级 ~/.assayer", context.home),
        ("项目级 .assayer", context.project_dir),
        ("CAS 缓存", context.cache.root),
    ):
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe_file = path / ".assayer_write_probe"
            probe_file.write_text("ok", encoding="utf-8")
            probe_file.unlink()
            checks.append((name, "OK", f"可写：{path}"))
        except OSError as exc:
            checks.append((name, "FAIL", f"不可写：{path}（{exc}）"))

    # 审计日志（P2-04）：提交/取消要能长期追溯。不可写只算 WARN——本地规划/渲染
    # 不依赖它，但"提交了却没有审计"必须让人看见。
    audit_path = context.audit_log
    try:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_path.open("a", encoding="utf-8"):
            pass
        checks.append(("审计日志", "OK", f"可写：{audit_path}（submit/cancel 都追加一行 JSONL）"))
    except OSError as exc:
        checks.append(
            (
                "审计日志",
                "WARN",
                f"不可写：{audit_path}（{exc}）；提交/取消将只留 SQLite 审计",
            )
        )

    # ── 配置 ──
    checks.append(
        (
            "配方注册表",
            "OK" if len(context.registry) else "FAIL",
            f"{len(context.registry)} 个配方，来源层 "
            + ", ".join(f"{layer}={directory}" for layer, directory in context.registry.layers),
        )
    )
    blocking_problems = context.registry.non_builtin_problems
    if blocking_problems:
        checks.append(
            (
                "配方覆盖未生效",
                "WARN",
                f"用户/项目配方层有 {len(blocking_problems)} 个文件未生效：覆盖没有加载，"
                "plan/submit 等命令会被阻断（exit 2）；修好或删掉后重跑。"
                "逐条文件名见下方「配方加载问题」",
            )
        )
    for message in context.registry.errors:
        checks.append(("配方加载问题", "WARN", message))
    checks.append(
        (
            "平台配置",
            "OK" if context.platforms else "FAIL",
            ", ".join(
                f"{name}（{context.platform_source.get(name, '?')}）"
                for name in context.platform_names()
            )
            or "没有任何平台配置",
        )
    )
    checks.extend(_config_layer_checks(context))
    for warning in context.warnings:
        checks.append(("配置告警", "WARN", warning))

    # ── 引擎 / POTCAR ──
    try:
        spec = context.platform(platform)
    except Exception as exc:
        checks.append(("平台", "FAIL", str(exc)))
        _print_checks(console, checks)
        return 1

    index = _enmax_index_check(context, checks)
    checks.extend(_transport_checks(spec))
    potcar_root = spec.env.potcar_root
    if not potcar_root:
        checks.append(
            (
                "POTCAR_ROOT",
                "WARN",
                f"平台 {spec.name} 未配置 POTCAR_ROOT；本地渲染将只产出清单，"
                "由远端作业脚本从集群路径拼装（VASP 许可证约束：assayer 不分发赝势）",
            )
        )
    else:
        root = Path(potcar_root).expanduser()
        if spec.scheduler == "local" and spec.connection.host == "localhost":
            readable = root.is_dir()
        else:
            readable = None  # 远端路径，本地不判定
        if readable is True:
            checks.append(("POTCAR_ROOT", "OK", f"可读：{root}"))
        elif readable is False:
            checks.append(("POTCAR_ROOT", "FAIL", f"不可读：{root}（远端路径？用 --remote 检查）"))
        else:
            checks.append(("POTCAR_ROOT", "INFO", f"远端路径，本地跳过：{root}"))

    if write_enmax:
        if not potcar_root:
            checks.append(
                ("ENMAX 索引生成", "FAIL", "--write-enmax-index 需要平台配置 POTCAR_ROOT")
            )
        else:
            try:
                target, count, source, family_note = _write_enmax_index(
                    context, spec, potcar_root=potcar_root, destination=write_enmax
                )
                checks.append(
                    (
                        "ENMAX 索引生成",
                        "OK",
                        f"{count} 个元素 → {target}（来源：{source}；泛函家族：{family_note}）",
                    )
                )
                # 生成后**按新文件再校验一次**：配置指向的索引本来不存在时，靠这一步
                # 证明"写出来的文件确实能被引擎读到"，而不是只看写入函数的返回值。
                generated, generated_error = load_enmax_index_soft(target)
                checks.append(
                    (
                        "ENMAX 索引生成后校验",
                        "OK" if generated_error is None else "WARN",
                        (
                            f"{len(generated)} 个元素可读：{target}"
                            if generated_error is None
                            else generated_error
                        ),
                    )
                )
            except Exception as exc:
                checks.append(("ENMAX 索引生成", "FAIL", str(exc)))

    # ── 远端（可选） ──
    if remote:
        adapter = context.platform_adapter(spec.name)
        probe = adapter.probe_environment()
        checks.append(
            (
                "远端可达",
                "OK" if probe.reachable else "FAIL",
                spec.connection.target,
            )
        )
        checks.append(
            (
                "远端工作目录",
                "OK" if probe.workdir_writable else "FAIL",
                spec.connection.remote_workdir,
            )
        )
        if probe.potcar_root:
            checks.append(
                (
                    "远端 POTCAR_ROOT",
                    "OK" if probe.potcar_readable else "FAIL",
                    probe.potcar_root,
                )
            )
            try:
                enmax_for(sorted(index)[:1] or ["Si"], index)
            except Exception as exc:
                checks.append(("ENMAX 覆盖", "WARN", str(exc)))
        for name, available in probe.modules_available.items():
            checks.append((f"module {name}", "OK" if available else "WARN", ""))
        for logical, executable in probe.executables.items():
            in_container = probe.container is not None
            checks.append(
                (
                    f"镜像内可执行 {logical}" if in_container else f"可执行 {logical}",
                    "OK" if executable else "WARN",
                    executable or ("未确认（容器不可用）" if in_container else "未找到"),
                )
            )
        if probe.container is not None:
            info = probe.container
            checks.append(
                (
                    "容器运行时",
                    "OK" if info.runtime_available else "FAIL",
                    f"{info.runtime} {info.runtime_version or ''}".strip(),
                )
            )
            checks.append(
                (
                    "容器镜像",
                    "OK" if info.image_present else "FAIL",
                    info.image + (f"（{info.digest}）" if info.digest else "（哈希未知）"),
                )
            )
        if probe.disk_free_gb is not None:
            checks.append(("远端剩余空间", "OK", f"{probe.disk_free_gb} GB"))
        for warning in probe.warnings:
            checks.append(("远端提示", "WARN", warning))
        for error in probe.errors:
            checks.append(("远端错误", "FAIL", error))

    _print_checks(console, checks)
    failed = [check for check in checks if check[1] == "FAIL"]
    if failed:
        console.print(f"\n[bold red]{len(failed)} 项失败[/bold red]")
        return 1
    console.print("\n[green]全部通过[/green]")
    return 0


def _enmax_index_check(
    context: AppContext, checks: list[tuple[str, str, str]]
) -> dict[str, dict[str, Any]]:
    """报告**实际使用**的 ENMAX 索引路径与生效来源层（不是"配置里写了什么"）。

    路径来自 ``AppContext`` 里已解析、并且已经作为 ``engine_config`` 交给引擎工厂的
    同一份结果：未覆盖时显示引擎自己的包内默认索引（``来源：内置``）；用户/项目层
    覆盖后显示解析后的绝对路径（相对路径按声明该值的配置文件所在目录）。

    三种 WARN：配置指向的文件**不存在/不可读**（``build_context`` 只在
    ``--write-enmax-index`` 自举时放行，普通命令会直接拒绝——这里把原因和修复命令
    打出来）、文件存在但**内容损坏**（引擎软加载，``plan`` 诊断里会再报一次）。
    未覆盖时不存在"回退"：引擎用的就是包内默认索引。
    """
    if context.enmax_index_error is not None:
        checks.append(("ENMAX 索引", "WARN", f"配置的索引不可用：{context.enmax_index_error}"))
        return {}
    configured_path, layer = context.resolved_enmax_index()
    actual_path = configured_path or (BUILTIN_CONFIG_DIR / "enmax_index.yaml")
    index, error = load_enmax_index_soft(actual_path)
    label = _CONFIG_SOURCE_LABELS.get(layer, layer)
    if error is None:
        checks.append(
            ("ENMAX 索引", "OK", f"实际使用 {actual_path}（来源：{label}；{len(index)} 个元素）")
        )
    else:
        checks.append(("ENMAX 索引", "WARN", f"实际使用 {actual_path}（来源：{label}；{error}）"))
    return index


def _config_layer_checks(context: AppContext) -> list[tuple[str, str, str]]:
    """配置层的"实际生效"体检（高 → 低，与设计文档 §10.1 的优先级顺序一致）。

    只打印路径是不够的：``config_search_path()`` 以前只出现在这里、却从不参与加载，
    会误导"改了已生效"。现在逐层给出**是否存在 / 加载了哪几个文件 / 是否参与合并**，
    而 ``build_context`` 用的就是同一份层清单（坏文件在进 doctor 之前就会报错）。
    """
    checks: list[tuple[str, str, str]] = []
    for info in reversed(inspect_config_layers(context.project_dir, context.home)):
        label = _CONFIG_LAYER_LABELS.get(info.layer, f"配置层 {info.layer}")
        if info.layer == CONFIG_LAYER_BUILTIN:
            loaded = "、".join(info.files) or "（缺失，无法作为兜底层）"
            checks.append((label, "OK", f"{info.directory}（随包内置；加载 {loaded}）"))
        elif not info.exists:
            checks.append(
                (label, "INFO", f"{info.directory}（目录不存在：该层不参与合并，属正常默认状态）")
            )
        elif not info.files:
            checks.append(
                (
                    label,
                    "INFO",
                    f"{info.directory}（没有 {' / '.join(CONFIG_FILE_NAMES)}：该层不参与合并）",
                )
            )
        else:
            checks.append(
                (
                    label,
                    "OK",
                    f"{info.directory}（参与深合并并覆盖低层：{'、'.join(info.files)}）",
                )
            )
    return checks


def _write_enmax_index(
    context: AppContext,
    spec: PlatformSpec,
    *,
    potcar_root: str,
    destination: str,
) -> tuple[Path, int, str, str]:
    """生成**权威** ENMAX 索引；库在远端时通过 SSH 读取（不复制赝势正文）。

    为什么需要它：内置 ``enmax_index.yaml`` 是近似表（口径写在文件头），而
    ``encut_sufficiency`` 校验器与 ENCUT 解析都依赖 ENMAX。要从"近似"变成"权威"，
    只能去读库里的抬头行——**只读 ENMAX 那一行与算哈希，不搬运正文**（全局判据 5）。

    **泛函家族**（审查报告 E-3）：平台 ``preferences.default_functional`` 决定请求的
    赝势家族（PBE→PAW_PBE、LDA→PAW_LDA、PW91→PAW_PW91、GW→``*_54_GW``…），
    作为 ``family_hint`` 传给本地/远端两套生成逻辑，**绝不跨家族取 ENMAX 最大者**。
    平台泛函没有对应家族时明确回退 ``PAW_PBE`` 并在返回的说明里写清楚用了哪个家族。

    远端实现：``python3 -`` 从 stdin 读一段小脚本，在远端遍历 ``*/POTCAR``，
    逐份抽取 ENMAX/SHA256 后打印 JSON。本机只拿到索引数据。远端脚本与本地
    :func:`assayer.engines.vasp.potcar.write_enmax_index` 同一口径（单字母元素、
    变体后缀、家族分组与默认偏好都一致）。

    返回 ``(写入路径, 元素数, 来源说明, 家族选择说明)``；家族说明会进 ``doctor``
    的输出，保证"用了哪个家族"永远可审计。
    """
    target = Path(destination)
    local_root = Path(potcar_root).expanduser()
    family_hint, family_note = _family_hint_for_platform(spec)
    if spec.scheduler == "local" and spec.connection.host == "localhost":
        written = write_enmax_index(local_root, target, family_hint=family_hint)
        # ``load_enmax_index`` 返回的就是"元素 → 条目"映射（不是外层 document）
        entries = load_enmax_index(written)
        payload = yaml.safe_load(written.read_text(encoding="utf-8")) or {}
        return (
            written,
            len(entries),
            str(local_root),
            _describe_index_families(payload, family_note),
        )

    from assayer.platforms.ssh.transport import SSHTransport

    transport = SSHTransport(spec.connection)
    # 占位符填进的是 **Python 源码**（heredoc 内容，不做 shell 展开），所以必须用
    # Python 字面量而不是 shell 引号：``shlex.quote("/scratch/POTCAR")`` 不会加引号，
    # 会生成 `root = /scratch/POTCAR` 这种语法错误（原实现即如此）。
    script = _REMOTE_ENMAX_SCRIPT.replace("__ROOT__", repr(str(potcar_root))).replace(
        "__FAMILY_HINT__", repr(str(family_hint or ""))
    )
    result = transport.run(f"python3 - <<'ASSAYER_ENMAX'\n{script}\nASSAYER_ENMAX", timeout=300.0)
    if not result.ok:
        raise RuntimeError(
            f"远端读取 POTCAR_ROOT 失败（{potcar_root}）：{result.stderr.strip()[:300]}"
        )
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "# 由 `assayer doctor --write-enmax-index` 从 POTCAR_ROOT 生成（仅索引与哈希）\n"
        "# 来源主机："
        + spec.connection.target
        + f"　库根：{potcar_root}\n"
        + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    entries = payload.get("elements", {})
    return (
        target,
        len(entries),
        f"{spec.connection.target}:{potcar_root}",
        _describe_index_families(payload, family_note),
    )


def _describe_index_families(payload: Any, family_note: str) -> str:
    """doctor 输出用：**实际落盘的家族** + 是否发生 fallback（不只打印 hint）。"""
    document = payload if isinstance(payload, dict) else {}
    entries = document.get("elements") or {}
    actual = sorted(
        {
            str(entry.get("family_class") or entry.get("family") or "?")
            for entry in entries.values()
            if isinstance(entry, dict)
        }
    )
    diagnostics = document.get("diagnostics") or []
    codes = {str(item.get("code") or "") for item in diagnostics if isinstance(item, dict)}
    fallback_codes = {
        "enmax_family_hint_unmatched",
        "enmax_family_hint_fallback",
        "enmax_family_ambiguous",
        "enmax_family_gw_without_hint",
    }
    actual_text = "、".join(actual) if actual else "（无条目）"
    fallback_text = "是（见索引 diagnostics）" if codes & fallback_codes else "否"
    return f"{family_note}；实际落盘家族={actual_text}；fallback={fallback_text}"


def _family_hint_for_platform(spec: PlatformSpec) -> tuple[str | None, str]:
    """平台 ``preferences.default_functional`` → 赝势家族 hint + 人类可读说明（E-3）。

    家族映射复用引擎侧的 ``FUNCTIONAL_POTCAR_FAMILY``（**数据**，不是这里再写一份）：
    PBE/PBESOL/HSE06/SCAN→PAW_PBE，LDA→PAW_LDA，PW91→PAW_PW91，GW 系→``*_54_GW``。
    无法确定时回退 ``PAW_PBE`` 并把原因写进说明——"用了哪个家族"必须可见。
    """
    functional = str(spec.preferences.default_functional or "").strip()
    if not functional:
        return "PAW_PBE", "平台未声明 default_functional → 默认 PAW_PBE"
    normalized = functional.upper()
    family: str | None
    if normalized in GW_FUNCTIONALS:
        family = "PAW_LDA_54_GW" if "LDA" in normalized else "PAW_PBE_54_GW"
        return family, f"平台 default_functional={functional}（GW）→ {family}"
    family = FUNCTIONAL_POTCAR_FAMILY.get(normalized)
    if family is None:
        for prefix, mapped in FUNCTIONAL_POTCAR_FAMILY.items():
            if normalized.startswith(prefix):
                family = mapped
                break
    if family is None:
        return (
            "PAW_PBE",
            f"平台 default_functional={functional} 无对应赝势家族 → 默认 PAW_PBE",
        )
    return family, f"平台 default_functional={functional} → {family}"


#: 远端脚本：遍历 ``<root>/<家族>/<变体>/POTCAR``，只抽取 ENMAX/ZVAL 行与 SHA256。
#: 输出一行 JSON（其余输出都是噪音，调用方取最后一行）。
#:
#: **与本地 ``write_enmax_index`` 同口径**（审查报告 E-1/E-3）：
#:
#: * 元素符号按真实目录名解析——单字母 H/B/C/N/O/F/P/S/K/V/Y/I/W/U 不能丢，
#:   变体后缀（``_s``/``_pv``/``.75``…）不能被当成元素，家族目录不是元素；
#: * 按 ``<家族>/<变体>/POTCAR`` 分组，绝不跨家族取 ENMAX 最大者；
#: * 默认明确优先 ``PAW_PBE``，``__FAMILY_HINT__`` 由平台 ``default_functional``
#:   注入；选择依据与全部候选写进 ``diagnostics``/``families``，消费端可审计。
_REMOTE_ENMAX_SCRIPT = r"""
import hashlib, json, os, re

root = __ROOT__
family_hint = __FAMILY_HINT__

#: VASP POTCAR 叶子目录 = 元素符号 + 可选变体后缀（与本地实现同一份元素表口径）
ELEMENT_SYMBOLS = frozenset(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl "
    "Mc Lv Ts Og".split()
)

ENMAX_RE = re.compile(r"^\s*ENMAX\s*=\s*([0-9.]+)", re.MULTILINE)
ZVAL_RE = re.compile(r"ZVAL\s*=\s*([0-9.]+)")


def element_from_variant(variant):
    # 目录名 -> 元素符号；变体后缀/家族目录/大小写都要处理（同本地实现）。
    text = str(variant or "").strip().replace("\\", "/").strip("/")
    parts = [part for part in text.split("/") if part]
    if parts and parts[-1].upper() == "POTCAR":
        parts = parts[:-1]
    if not parts:
        return None
    token = parts[-1]
    letters = ""
    for char in token:
        if char.isascii() and char.isalpha():
            letters += char
        else:
            break
    if not letters or len(letters) >= 3:
        return None
    if len(letters) == 1:
        symbol = letters.upper()
        return symbol if symbol in ELEMENT_SYMBOLS else None
    candidate = letters[0].upper() + letters[1].lower()
    if candidate in ELEMENT_SYMBOLS:
        return candidate
    single = letters[0].upper()
    return single if single in ELEMENT_SYMBOLS else None


def family_from_path(path):
    parts = os.path.relpath(path, root).replace(os.sep, "/").split("/")
    return parts[-3] if len(parts) >= 3 else None


def compact_family(family):
    return re.sub(r"[^A-Z0-9]", "", str(family or "").upper())


def family_class(family):
    # 官方 potpaw_PBE.54 / potpaw_LDA.54 / PAW_PBE_54_GW -> 规范类别
    compact = compact_family(family)
    if not compact:
        return None
    if "GW" in compact:
        if "LDA" in compact:
            return "PAW_LDA_54_GW"
        if "PBE" in compact:
            return "PAW_PBE_54_GW"
        return None
    if "PW91" in compact:
        return "PAW_PW91"
    if "PBE" in compact:
        return "PAW_PBE"
    if "LDA" in compact:
        return "PAW_LDA"
    return None


def family_matches(family, hint):
    if not hint:
        return False
    family_cls = family_class(family)
    hint_cls = family_class(hint)
    if family_cls is not None and hint_cls is not None:
        return family_cls == hint_cls
    return compact_family(family) == compact_family(hint)


def choose_family(by_family, hint):
    # 请求家族 > PAW_PBE 类 > 唯一/字典序第一个；绝不跨家族混用 ENMAX。
    if not by_family:
        return None
    if hint:
        for family in sorted(by_family):
            if family_matches(family, hint):
                return family
    for family in sorted(by_family):
        if family_class(family) == "PAW_PBE":
            return family
    return sorted(by_family)[0]


paths = []
for dirpath, _dirnames, filenames in os.walk(root):
    if "POTCAR" in filenames:
        paths.append(os.path.join(dirpath, "POTCAR"))

candidates = {}
all_families = set()
for path in sorted(paths):
    variant = os.path.basename(os.path.dirname(path))
    element = element_from_variant(variant)
    if not element:
        continue
    with open(path, encoding="utf-8", errors="replace") as handle:
        content = handle.read()
    match = ENMAX_RE.search(content)
    if not match:
        continue
    family = family_from_path(path)
    if family:
        all_families.add(family)
    zval = ZVAL_RE.search(content)
    entry = {
        "enmax": float(match.group(1)),
        "variant": variant,
        "zval": float(zval.group(1)) if zval else None,
        "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "source": os.path.relpath(path, root).replace(os.sep, "/"),
        "family": family,
    }
    by_family = candidates.setdefault(element, {})
    family_key = family or ""
    previous = by_family.get(family_key)
    if previous is None or previous["enmax"] < entry["enmax"]:
        by_family[family_key] = entry

applied_hint = (family_hint or "").strip() or None
diagnostics = []
if applied_hint and not any(family_matches(family, applied_hint) for family in all_families):
    diagnostics.append({
        "code": "enmax_family_hint_unmatched",
        "message": (
            "请求的赝势家族 %r 在库中不存在；已知家族：%s。已按默认偏好"
            "（PAW_PBE 优先）选择，请核对泛函与赝势家族"
            % (applied_hint, sorted(all_families))
        ),
        "known_families": sorted(all_families),
    })

elements = {}
for element in sorted(candidates):
    by_family = candidates[element]
    chosen = choose_family(by_family, applied_hint)
    if chosen is None:
        continue
    selected = by_family[chosen]
    if applied_hint and not family_matches(chosen, applied_hint):
        diagnostics.append({
            "code": "enmax_family_hint_fallback",
            "element": element,
            "message": "%s 没有请求的家族 %r，已选择 %s：候选 %s"
            % (element, applied_hint, chosen or "（无家族目录）", sorted(by_family)),
            "requested_family": applied_hint,
            "chosen_family": chosen,
            "candidates": sorted(by_family),
        })
    elif not applied_hint and len(by_family) > 1 and family_class(chosen) != "PAW_PBE":
        diagnostics.append({
            "code": "enmax_family_ambiguous",
            "element": element,
            "message": "%s 在多个泛函家族里都有赝势（%s），未指定 family_hint 时按 %s 选择"
            % (element, sorted(by_family), chosen),
            "chosen_family": chosen,
            "candidates": sorted(by_family),
        })
    elif not applied_hint and (family_class(chosen) or "").endswith("_GW"):
        diagnostics.append({
            "code": "enmax_family_gw_without_hint",
            "element": element,
            "message": "%s 只有 GW 版赝势（%s），索引未声明 family_hint：非 GW 泛函用它"
            "会得到与常规 PBE 文献不可比的结果" % (element, chosen),
            "chosen_family": chosen,
            "candidates": sorted(by_family),
        })
    elements[element] = {
        "enmax": selected["enmax"],
        "variant": selected["variant"],
        "zval": selected["zval"],
        "sha256": selected["sha256"],
        "source": selected["source"],
        "family": selected["family"],
        "family_class": family_class(selected["family"]),
        "families": {
            (family or ""): {
                "enmax": candidate["enmax"],
                "variant": candidate["variant"],
                "zval": candidate["zval"],
                "sha256": candidate["sha256"],
                "source": candidate["source"],
            }
            for family, candidate in sorted(by_family.items())
        },
    }

print(json.dumps({
    "schema": "assayer.enmax_index/1",
    "generated_from": root,
    "family_hint": applied_hint,
    "families": sorted(all_families),
    "diagnostics": diagnostics,
    "elements": dict(sorted(elements.items())),
}, ensure_ascii=False))
"""


def _transport_checks(spec: PlatformSpec) -> list[tuple[str, str, str]]:
    """传输后端与密钥口令的体检项。

    这一段存在的理由：沙箱内**系统 ssh 一定失败**（命名管道被拒），而 asyncssh
    后端能成功，前提是"密钥格式 + 口令"。把这两件事直接打出来，就不用再靠
    "Permission denied" 反推原因。
    """
    from assayer.platforms.ssh.credentials import has_key_passphrase
    from assayer.platforms.ssh.factory import asyncssh_available, system_ssh_available

    checks: list[tuple[str, str, str]] = []
    requested = getattr(spec.connection, "transport", "auto")
    ssh_ok, ssh_detail = system_ssh_available()
    asyncssh_ok, asyncssh_detail = asyncssh_available(spec.connection, platform_name=spec.name)

    checks.append(
        (
            "传输后端（配置）",
            "INFO",
            f"transport={requested}；system={'可用' if ssh_ok else '不可用'}（{ssh_detail}）；"
            f"asyncssh={'可用' if asyncssh_ok else '不可用'}（{asyncssh_detail}）",
        )
    )
    if requested == "auto":
        selected = "asyncssh" if asyncssh_ok else ("system" if ssh_ok else "无")
    else:
        selected = requested
    checks.append(
        (
            "传输后端（实际选用）",
            "OK" if selected != "无" else "FAIL",
            selected
            + (
                "（沙箱内不再受 ssh-agent 命名管道限制）"
                if selected == "asyncssh"
                else "（走系统 ssh：沙箱内的子进程会拿不到 ssh-agent）"
                if selected == "system"
                else "（两条都不可用：见上一行的原因）"
            ),
        )
    )

    explicit = has_key_passphrase(spec.connection.keyring_entry)
    checks.append(
        (
            "密钥口令来源",
            "OK" if explicit else "INFO",
            (
                "已能从凭据管理器/环境变量取到（asyncssh 读加密私钥需要它）"
                if explicit
                else "未提供；若私钥有口令，asyncssh 后端会在读钥时报错——"
                f"用 `assayer keyring set {spec.connection.keyring_entry or spec.name + '-key'}` 写入"
            ),
        )
    )
    return checks


def _print_checks(console: Console, checks: list[tuple[str, str, str]]) -> None:
    table = Table(title="assayer doctor")
    for column in ("检查", "结论", "说明"):
        table.add_column(column, overflow="fold")
    style = {"OK": "green", "WARN": "yellow", "FAIL": "bold red", "INFO": "dim"}
    for name, verdict, detail in checks:
        table.add_row(name, f"[{style.get(verdict, 'white')}]{verdict}[/]", detail)
    console.print(table)


def summarise(context: AppContext) -> dict[str, Any]:
    """给脚本消费的自检摘要（``doctor --json``）。"""
    return {
        "assayer_version": __version__,
        "python": sys.version,
        "context": context.describe(),
        "registry_errors": context.registry.errors,
        "warnings": context.warnings,
    }
