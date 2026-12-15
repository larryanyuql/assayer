"""POTCAR 索引与哈希（设计文档 §3.3.2「POTCAR 特别处理」、§8.2 合规）。

**全局判据 5：只维护索引与哈希，不分发、不入库、不打包真实赝势文件。**

因此本模块提供两种模式：

* ``require_local=True``（默认）：本地 ``POTCAR_ROOT`` 可读时读入并拼接真实
  POTCAR，逐文件算 SHA256 记入 provenance；
* ``require_local=False``：本地没有赝势库（常见于"本地只做规划、集群才有许可证"），
  此时**只产出清单**（元素 → 变体 → 远端路径），由远端作业脚本在计算前
  ``cat`` 拼装——真实文件从未离开集群。

无论哪种模式，``hash`` 都是渲染产物的一部分：它进 cache_key，
所以"换了赝势版本却命中缓存"不可能发生。
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from assayer.models.plan import Diagnostic, Severity


class PotcarError(RuntimeError):
    """赝势库缺失或与配方/元素不匹配。"""


#: 元素符号全集（1–118）。POTCAR 目录名是**元素符号**（``O``/``Fe``）+ 可选变体
#: 后缀（``_s``/``_pv``/``_sv``/``_d``/``_h``/``.75``/``_GW``…），解析目录名时
#: 必须拿它校验，不能把变体后缀当元素、也不能把家族目录当元素。
_ELEMENT_SYMBOLS: frozenset[str] = frozenset(
    [
        "H",
        "He",
        "Li",
        "Be",
        "B",
        "C",
        "N",
        "O",
        "F",
        "Ne",
        "Na",
        "Mg",
        "Al",
        "Si",
        "P",
        "S",
        "Cl",
        "Ar",
        "K",
        "Ca",
        "Sc",
        "Ti",
        "V",
        "Cr",
        "Mn",
        "Fe",
        "Co",
        "Ni",
        "Cu",
        "Zn",
        "Ga",
        "Ge",
        "As",
        "Se",
        "Br",
        "Kr",
        "Rb",
        "Sr",
        "Y",
        "Zr",
        "Nb",
        "Mo",
        "Tc",
        "Ru",
        "Rh",
        "Pd",
        "Ag",
        "Cd",
        "In",
        "Sn",
        "Sb",
        "Te",
        "I",
        "Xe",
        "Cs",
        "Ba",
        "La",
        "Ce",
        "Pr",
        "Nd",
        "Pm",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
        "Lu",
        "Hf",
        "Ta",
        "W",
        "Re",
        "Os",
        "Ir",
        "Pt",
        "Au",
        "Hg",
        "Tl",
        "Pb",
        "Bi",
        "Po",
        "At",
        "Rn",
        "Fr",
        "Ra",
        "Ac",
        "Th",
        "Pa",
        "U",
        "Np",
        "Pu",
        "Am",
        "Cm",
        "Bk",
        "Cf",
        "Es",
        "Fm",
        "Md",
        "No",
        "Lr",
        "Rf",
        "Db",
        "Sg",
        "Bh",
        "Hs",
        "Mt",
        "Ds",
        "Rg",
        "Cn",
        "Nh",
        "Fl",
        "Mc",
        "Lv",
        "Ts",
        "Og",
    ]
)


class ElementPseudopotential(BaseModel):
    """一个元素的赝势选择。"""

    model_config = ConfigDict(frozen=True)

    element: str
    variant: str
    path: str
    enmax: float | None = None
    hash: str | None = None
    #: 库根下的**POSIX 相对路径**（``PAW_PBE/Fe_pv/POTCAR``）。远端拼装**只认它**：
    #: 远端是 Linux，而 ``path`` 在 Windows 上规划时会是反斜杠形式，两者不能混用。
    #: 也正因为要显式携带，拼装程序才不会退化成"按元素名猜变体"（那会把 Fe_pv 换成 Fe，
    #: 而 VASP 一声不吭——2026-11-22 在真实 Fe 作业的 POTCAR 抬头里抓到过）。
    relative_path: str | None = None


class PotcarRenderResult(BaseModel):
    """POTCAR 渲染结果（``text`` 为 ``None`` 表示只出清单）。"""

    model_config = ConfigDict(extra="forbid")

    text: str | None = None
    entries: list[ElementPseudopotential] = Field(default_factory=list)
    combined_hash: str | None = None
    assembled_remotely: bool = False
    potcar_root: str | None = Field(default=None, description="库根目录（清单驱动远端拼装时必需）")
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def manifest(self) -> dict[str, Any]:
        """落盘的清单（``POTCAR.manifest.json``）——远端照它精确拼装。"""
        return {
            "schema": "assayer.potcar_manifest/1",
            "potcar_root": self.potcar_root,
            "assembled_remotely": self.assembled_remotely,
            "combined_hash": self.combined_hash,
            "entries": [
                {
                    "element": e.element,
                    "variant": e.variant,
                    "path": e.path,
                    "relative_path": e.relative_path,
                    "enmax": e.enmax,
                    "sha256": e.hash,
                }
                for e in self.entries
            ],
        }


# ---------------------------------------------------------------------------
# ENMAX 索引
# ---------------------------------------------------------------------------


def load_enmax_index(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """读取 ENMAX 索引（元素 → ``{enmax, variant, gw}``）。

    默认读 ``assayer/config/enmax_index.yaml``（内置近似表，口径见该文件注释）。
    调用方可用平台/项目里的同名文件覆盖它（配置优先级 §10.1）。
    """
    if path is None:
        from assayer.config import BUILTIN_CONFIG_DIR

        path = BUILTIN_CONFIG_DIR / "enmax_index.yaml"
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    document = loaded if loaded is not None else {}
    if not isinstance(document, dict):
        raise PotcarError(
            f"ENMAX 索引 {path} 的顶层必须是映射（含 elements 段），"
            f"实际是 {type(document).__name__}"
        )
    elements = document.get("elements") or {}
    if not isinstance(elements, dict):
        raise PotcarError(
            f"ENMAX 索引 {path} 的 elements 段必须是映射，实际是 {type(elements).__name__}"
        )
    index: dict[str, dict[str, Any]] = {}
    for key, value in elements.items():
        if value is None:
            index[str(key)] = {}
        elif isinstance(value, dict):
            index[str(key)] = dict(value)
        else:
            # ``elements: {Si: 245.0}`` 这类形状错误：让调用方看到可解释的错误，
            # 而不是在 ``.get(...)`` 上抛 AttributeError（审查报告 E-2 修复项）。
            raise PotcarError(
                f"ENMAX 索引 {path} 里元素 {key!r} 的条目必须是映射，实际是 {type(value).__name__}"
            )
    return index


def load_enmax_index_soft(
    path: str | Path | None = None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """读取 ENMAX 索引；**读不到不抛异常**，返回 ``(空索引, 原因)``。

    为什么要有软失败：本机没有赝势库/索引是常态（规划在本地、计算在集群），
    ``ENCUT: auto`` 的回退与"索引文件坏了"的可见性不应该让整个 ``plan`` 崩掉。
    调用方（``VaspAdapter``）把原因记进 ``enmax_fallback``，由 ``plan`` 的诊断
    通道报出来；真正需要 ZVAL 的路径（带电缺陷的 ``NELECT``）仍会显式报错。
    """
    try:
        return load_enmax_index(path), None
    except FileNotFoundError as exc:
        return {}, f"ENMAX 索引文件不存在：{exc.filename or path}"
    except (OSError, PotcarError, ValueError, TypeError, AttributeError, yaml.YAMLError) as exc:
        return {}, f"ENMAX 索引不可用（文件缺失或损坏）：{exc}"


def enmax_for(elements: list[str], index: dict[str, dict[str, Any]]) -> dict[str, float]:
    """元素列表 → ENMAX 表；缺失元素不静默填值，而是抛出可解释的错误。"""
    missing = [e for e in elements if e not in index]
    if missing:
        raise PotcarError(
            f"ENMAX 索引里缺少元素 {missing}；请补 assayer/config/enmax_index.yaml，"
            "或用 `assayer doctor --write-enmax-index` 从 POTCAR_ROOT 生成权威索引"
        )
    values: dict[str, float] = {}
    for element in elements:
        entry = index[element]
        if "enmax" not in entry:
            raise PotcarError(f"ENMAX 索引里 {element} 缺少 enmax 字段")
        values[element] = float(entry["enmax"])
    return values


def max_enmax(elements: list[str], index: dict[str, dict[str, Any]]) -> float:
    """体系的 ENMAX 上界（ENCUT 必须 ≥ 它）。"""
    values = enmax_for(elements, index)
    return max(values.values()) if values else 0.0


def zval_for(elements: list[str], index: dict[str, dict[str, Any]]) -> dict[str, float]:
    """元素列表 → 价电子数 ZVAL；缺失即报错，**绝不猜**。

    为什么要它：带电缺陷的电子数是 ``NELECT = Σ n_i·ZVAL_i − q``。VASP 只能从
    POTCAR 自己算中性体系的 NELECT，改了电子数必须显式给 ``NELECT``；这个价电子数
    来自赝势抬头（``POMASS = …; ZVAL = …``），不是周期表的主族价电子数——
    ``Ni_pv`` 是 16 而不是 10，猜错就是几十个电子数、电荷态完全不对的静默事故。
    """
    missing = [e for e in elements if e not in index or index[e].get("zval") is None]
    if missing:
        raise PotcarError(
            f"索引里缺少元素 {missing} 的 ZVAL（价电子数）：带电缺陷的 NELECT = Σ n·ZVAL − q "
            "需要它。请用 `assayer doctor --write-enmax-index` 从 POTCAR_ROOT 重新生成索引，"
            "或在索引里手工补 `zval:`（数值取自赝势抬头的 `ZVAL =`）"
        )
    return {e: float(index[e]["zval"]) for e in elements}


# ---------------------------------------------------------------------------
# 变体选择与拼接
# ---------------------------------------------------------------------------


def default_variants(elements: list[str], index: dict[str, dict[str, Any]]) -> dict[str, str]:
    """元素 → 默认变体名（索引里的 ``variant``）。"""
    variants: dict[str, str] = {}
    for element in elements:
        entry = index.get(element) or {}
        variants[element] = str(entry.get("variant") or element)
    return variants


def remote_variant_path(
    element: str,
    variants: dict[str, str],
    index: dict[str, dict[str, Any]] | None = None,
) -> str:
    """远端 POTCAR 的**相对路径**：``<家族>/<变体>/POTCAR``。

    库的布局是 ``<POTCAR_ROOT>/<家族>/<变体>/POTCAR``（例：``PAW_PBE/Si/POTCAR``）。
    家族优先取索引里的 ``source`` 字段（``write_enmax_index`` 写的正是这种相对路径），
    取不到时回退到 ``PAW_PBE``。

    **为什么必须给出精确路径**：远端脚本一旦用
    ``find "$POTCAR_ROOT" -path "*/Si*/POTCAR" | sort | head -1`` 这样的模糊匹配，
    排在前面的是 ``PAW_LDA/Si_GW/POTCAR``——泛函错了、结果也错了，而且 VASP
    不会报任何错。拼装必须是清单驱动的精确 ``cat``。
    """
    entry = (index or {}).get(element) or {}
    source = str(entry.get("source") or "").strip("/")
    if source.endswith("/POTCAR"):
        return source
    if source:
        return f"{source}/POTCAR"
    return f"PAW_PBE/{variants.get(element, element)}/POTCAR"


def potcar_assembly_manifest(
    elements: list[str],
    *,
    potcar_root: str,
    variants: dict[str, str],
    index: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """远端拼装清单（写进工作目录的 ``POTCAR.manifest.json``）。

    结构与内容都刻意保持"可被 `python3 -c` 直接读"：
    远端作业脚本**不猜路径**，而是照这份清单逐元素 ``cat <root>/<relative>``。
    """
    return {
        "schema": "assayer.potcar_manifest/1",
        "potcar_root": potcar_root,
        "elements": list(elements),
        "entries": [
            {
                "element": element,
                "variant": variants.get(element, element),
                "relative_path": remote_variant_path(element, variants, index),
            }
            for element in elements
        ],
    }


def potcar_index_hash(
    elements: list[str],
    variants: dict[str, str],
    index: dict[str, dict[str, Any]] | None = None,
) -> str:
    """POTCAR **索引**哈希：元素 + 变体 + 索引里的 ENMAX/SHA256。

    它是 cache_key 里的 ``pseudopotential_hash`` 的**规划期取值**——此时还没有
    拉回真实 POTCAR，所以哈希只能覆盖索引（元素顺序、变体名、ENMAX、索引里登记的
    SHA256）。渲染期如果拿到了真实 POTCAR，会用**内容哈希**覆盖它。

    这样做的意义：换了赝势变体（``Fe`` → ``Fe_pv``）或库里换了版本，
    规划期算出的 cache_key 就已经不同了，"换了赝势却命中缓存"不可能发生。
    """
    payload: dict[str, Any] = {"schema": "assayer.potcar_index/1", "entries": []}
    for element in elements:
        variant = variants.get(element, element)
        entry = (index or {}).get(element) or {}
        payload["entries"].append(
            {
                "element": element,
                "variant": variant,
                "enmax": entry.get("enmax"),
                "sha256": entry.get("sha256"),
            }
        )
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _find_potcar_file(
    root: Path,
    element: str,
    variant: str,
    index: dict[str, dict[str, Any]] | None = None,
) -> Path | None:
    """在库根下定位某个变体的 POTCAR（支持 ``<家族>/<变体>/POTCAR`` 与 ``<变体>/POTCAR``）。

    优先用索引里登记的 ``source``（``<家族>/<变体>/POTCAR``）：库根下**同名变体在多
    个家族里都存在**（Fe_pv 这类在 PAW_LDA / PAW_PBE / PAW_PW91 各有一份），按目录名
    排序取第一个会拿到 PAW_LDA——泛函错了、VASP 还不会报错。索引取不到时才退回按目录
    扫，且 PAW_PBE 永远优先。
    """
    source = str(((index or {}).get(element) or {}).get("source") or "").strip("/")
    if source:
        candidate = root / source
        if candidate.is_file():
            return candidate
    direct = root / variant / "POTCAR"
    if direct.is_file():
        return direct
    matches = sorted(
        root.glob(f"*/{variant}/POTCAR"),
        key=lambda path: (path.parent.parent.name != "PAW_PBE", path.as_posix()),
    )
    if matches:
        return matches[0]
    matches = sorted(
        root.glob(f"*/{element}/POTCAR"),
        key=lambda path: (path.parent.parent.name != "PAW_PBE", path.as_posix()),
    )
    if matches:
        return matches[0]
    return None


def render_potcar(
    elements: list[str],
    *,
    potcar_root: str | None,
    index: dict[str, dict[str, Any]] | None = None,
    variants: dict[str, str] | None = None,
    require_local: bool = True,
    remote_root: str | None = None,
) -> PotcarRenderResult:
    """按元素顺序产出 POTCAR（或只产出清单）。

    ``elements`` **必须按结构里的物种顺序**，因为 VASP 要求 POTCAR 顺序与
    POSCAR 的物种顺序严格一致——顺序错了会得到"能跑但全错"的结果。
    """
    index = index if index is not None else load_enmax_index()
    chosen = dict(variants or default_variants(elements, index))
    root = Path(potcar_root).expanduser() if potcar_root else None
    diagnostics: list[Diagnostic] = []

    if root is None or not root.is_dir():
        if require_local:
            raise PotcarError(
                "POTCAR_ROOT 未设置或不可读"
                f"（当前值：{potcar_root!r}）；请在平台配置 env.POTCAR_ROOT 里指定赝势库根目录。"
                "VASP 许可证约束下 assayer 不分发赝势，必须由用户自备"
            )
        remote_base = remote_root or potcar_root or ""
        diagnostics.append(
            Diagnostic(
                code="potcar_remote_assembly",
                severity=Severity.INFO,
                message=(
                    "本地没有赝势库：只产出清单（POTCAR.manifest.json），"
                    "由远端作业脚本按清单在 POTCAR_ROOT 下精确拼装"
                ),
                context={"potcar_root": remote_base, "variants": chosen},
            )
        )
        return PotcarRenderResult(
            text=None,
            entries=[
                ElementPseudopotential(
                    element=element,
                    variant=chosen.get(element, element),
                    # 精确路径（`<root>/<家族>/<变体>/POTCAR`）：远端按它 cat，
                    # **不做模糊 find**——`find -path "*/Si*/POTCAR"` 会命中最先排序的
                    # `PAW_LDA/Si_GW/POTCAR`（错泛函），这是必须避免的静默事故。
                    # 路径一律按 POSIX 拼接：本机是 Windows，远端是 Linux。
                    path=_posix_join(remote_base, remote_variant_path(element, chosen, index)),
                    relative_path=remote_variant_path(element, chosen, index),
                    enmax=_enmax_of(element, index),
                )
                for element in elements
            ],
            assembled_remotely=True,
            potcar_root=remote_base,
            diagnostics=diagnostics,
        )

    entries: list[ElementPseudopotential] = []
    chunks: list[str] = []
    for element in elements:
        variant = chosen.get(element, element)
        path = _find_potcar_file(root, element, variant, index)
        if path is None:
            raise PotcarError(f"在 {root} 下找不到元素 {element} 的赝势（期望变体 {variant!r}）")
        content = path.read_text(encoding="utf-8", errors="replace")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        expected_enmax = _enmax_of(element, index)
        actual_enmax = read_enmax_from_potcar(content)
        if (
            expected_enmax is not None
            and actual_enmax is not None
            and abs(expected_enmax - actual_enmax) > 1.0
        ):
            diagnostics.append(
                Diagnostic(
                    code="potcar_enmax_mismatch",
                    severity=Severity.WARNING,
                    message=(
                        f"{element} 的实际 ENMAX={actual_enmax} 与索引值 {expected_enmax} 不一致；"
                        "ENCUT 解析应以实际值为准，请刷新索引"
                    ),
                    context={"element": element, "index": expected_enmax, "actual": actual_enmax},
                )
            )
        entries.append(
            ElementPseudopotential(
                element=element,
                variant=variant,
                path=str(path),
                enmax=actual_enmax if actual_enmax is not None else expected_enmax,
                hash=digest,
            )
        )
        chunks.append(content if content.endswith("\n") else content + "\n")

    combined = hashlib.sha256("".join(chunks).encode("utf-8")).hexdigest()
    return PotcarRenderResult(
        text="".join(chunks),
        entries=entries,
        combined_hash=combined,
        diagnostics=diagnostics,
    )


def _posix_join(base: str, relative: str) -> str:
    """POSIX 风格拼接（远端是 Linux；本机的 ``pathlib.Path`` 会给出反斜杠）。"""
    base = str(base or "").rstrip("/")
    return f"{base}/{relative}" if base else relative


def _enmax_of(element: str, index: dict[str, dict[str, Any]]) -> float | None:
    entry = index.get(element) or {}
    value = entry.get("enmax")
    return float(value) if value is not None else None


def read_enmax_from_potcar(content: str) -> float | None:
    """从 POTCAR 正文里读 ``ENMAX``（只读一行元数据，不解析赝势本体）。

    这是"从库生成权威索引"的唯一入口：库里每份 POTCAR 的抬头都写着
    ``ENMAX = 400.000; ENMIN = 300.000 eV``。
    """
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("ENMAX"):
            for token in stripped.replace("=", " ").replace(";", " ").split():
                try:
                    return float(token)
                except ValueError:
                    continue
    return None


def read_zval_from_potcar(content: str) -> float | None:
    """从 POTCAR 抬头读 ``ZVAL``（价电子数）。

    真实格式（VASP 5.4/6.x，PAW_PBE）::

        POMASS =   26.981; ZVAL   =    3.000    mass and valenz

    ZVAL 与 POMASS 在同一行，所以不能按"行首是 ZVAL"匹配。
    """
    match = re.search(r"ZVAL\s*=\s*([0-9.]+)", content)
    return float(match.group(1)) if match else None


def write_enmax_index(
    potcar_root: str | Path,
    destination: str | Path,
    *,
    family_hint: str | None = None,
) -> Path:
    """扫描 ``POTCAR_ROOT`` 生成权威 ENMAX 索引（``assayer doctor --write-enmax-index``）。

    只写**索引与哈希**，不复制任何 POTCAR 内容（全局判据 5）。

    泛函家族纪律（审查报告 E-3）：库下同名变体在多个家族里都存在
    （``PAW_PBE/O`` 与 ``PAW_LDA/O`` 的 ENMAX 不同），**跨家族取最大**会让 PBE
    配方拿到 LDA 赝势——泛函错了而 VASP 不报错。因此：

    1. 按 ``<家族>/<变体>/POTCAR`` 的家族分组；
    2. ``family_hint`` 是**请求的家族**（doctor/平台泛函偏好），命中就用它；
    3. 未指定 hint 时明确优先 ``PAW_PBE``；
    4. hint 没命中或同元素多家族且无法确定时**不静默混用**：把全部家族候选写进
       ``families`` 字段，并在 ``diagnostics`` 里记录选择依据与候选清单
       （消费端可按需改选）。
    """
    root = Path(potcar_root).expanduser()
    if not root.is_dir():
        raise PotcarError(f"POTCAR_ROOT 不可读：{root}")

    #: 元素 → 家族（空字符串 = 没有家族目录层）→ 该家族内 ENMAX 最大的候选
    candidates: dict[str, dict[str, dict[str, Any]]] = {}
    all_families: set[str] = set()
    for potcar in sorted(root.glob("**/POTCAR")):
        variant = potcar.parent.name
        content = potcar.read_text(encoding="utf-8", errors="replace")
        enmax = read_enmax_from_potcar(content)
        element = _element_from_variant(variant)
        if not element or enmax is None:
            continue
        family = _family_from_relative_path(potcar, root)
        if family:
            all_families.add(family)
        entry = {
            "enmax": enmax,
            "variant": variant,
            "zval": read_zval_from_potcar(content),
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "source": str(potcar.relative_to(root).as_posix()),
            "family": family,
        }
        by_family = candidates.setdefault(element, {})
        family_key = family or ""
        previous = by_family.get(family_key)
        if previous is not None and float(previous["enmax"]) >= enmax:
            continue
        by_family[family_key] = entry

    applied_hint = (family_hint or "").strip() or None
    diagnostics: list[dict[str, Any]] = []
    if applied_hint and not any(_family_matches(family, applied_hint) for family in all_families):
        diagnostics.append(
            {
                "code": "enmax_family_hint_unmatched",
                "message": (
                    f"请求的赝势家族 {applied_hint!r} 在库中不存在；已知家族："
                    f"{sorted(all_families)}。已按默认偏好（PAW_PBE 优先）选择，"
                    "请核对泛函与赝势家族"
                ),
                "known_families": sorted(all_families),
            }
        )

    elements: dict[str, dict[str, Any]] = {}
    for element in sorted(candidates):
        by_family = candidates[element]
        chosen = _choose_family(by_family, applied_hint)
        if chosen is None:  # pragma: no cover - 至少有库中候选时不会发生
            continue
        selected = by_family[chosen]
        if applied_hint and not _family_matches(chosen, applied_hint):
            diagnostics.append(
                {
                    "code": "enmax_family_hint_fallback",
                    "element": element,
                    "message": (
                        f"{element} 没有请求的家族 {applied_hint!r}，已选择 {chosen or '（无家族目录）'}："
                        f"候选 {sorted(by_family)}"
                    ),
                    "requested_family": applied_hint,
                    "chosen_family": chosen,
                    "candidates": sorted(by_family),
                }
            )
        elif not applied_hint and len(by_family) > 1 and _family_class(chosen) != "PAW_PBE":
            diagnostics.append(
                {
                    "code": "enmax_family_ambiguous",
                    "element": element,
                    "message": (
                        f"{element} 在多个泛函家族里都有赝势（{sorted(by_family)}），"
                        f"未指定 family_hint 时按 {chosen} 选择；改泛函请重新生成索引"
                    ),
                    "chosen_family": chosen,
                    "candidates": sorted(by_family),
                }
            )
        elif not applied_hint and (_family_class(chosen) or "").endswith("_GW"):
            # 库里只有 GW 版赝势时不能默默当成普通 GGA 赝势用：那会让带隙/介电
            # 与常规文献值不可比（E-3）。候选照样写进 ``families`` 供消费端改选。
            diagnostics.append(
                {
                    "code": "enmax_family_gw_without_hint",
                    "element": element,
                    "message": (
                        f"{element} 只有 GW 版赝势（{chosen}），索引未声明 family_hint："
                        "非 GW 泛函用它会得到与常规 PBE 文献不可比的结果，请显式指定家族"
                    ),
                    "chosen_family": chosen,
                    "candidates": sorted(by_family),
                }
            )
        elements[element] = {
            "enmax": selected["enmax"],
            "variant": selected["variant"],
            "zval": selected["zval"],
            "sha256": selected["sha256"],
            "source": selected["source"],
            "family": selected["family"],
            "family_class": _family_class(selected["family"]),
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
    payload = {
        "schema": "assayer.enmax_index/1",
        "generated_from": str(root),
        "family_hint": applied_hint,
        "families": sorted(all_families),
        "diagnostics": diagnostics,
        "elements": dict(sorted(elements.items())),
    }
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "# 由 `assayer doctor --write-enmax-index` 从 POTCAR_ROOT 生成（仅索引与哈希）\n"
        + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return target


def _element_from_variant(variant: str) -> str | None:
    """从 POTCAR 目录名解析元素符号（真实命名约定，审查报告 E-1）。

    VASP 官方 POTCAR 目录的叶子名是 ``<元素符号><可选变体后缀>``：

    * 单字母元素：``O`` / ``H`` / ``C``（**旧实现对单字母一律返回 None**，
      于是 doctor 生成的索引静默缺 H/B/C/N/O/F/P/S/K/V/Y/I/W/U）；
    * 变体后缀：``O_s`` / ``Fe_pv`` / ``Li_sv`` / ``Ga_d`` / ``H.75`` / ``O_GW``；
    * 路径形式：``Fe/POTCAR`` / ``PAW_PBE/Fe_pv/POTCAR``；
    * 大小写：``o`` / ``FE_PV`` 归一成 ``O`` / ``Fe``。

    变体后缀**不得**被当成元素：``O_s`` 是 O（不是锇 ``Os``）、``H.75`` 是 H。
    家族目录（``PAW_PBE`` 等）不是元素，前导字母超过两个直接判否。
    """
    token = _variant_token(variant)
    if token is None:
        return None
    letters = ""
    for char in token:
        if char.isascii() and char.isalpha():
            letters += char
        else:
            break
    if len(letters) == 0 or len(letters) >= 3:
        # 元素符号最多两个字母；``PAW_PBE``/``Fepv`` 这类不是合法变体目录名
        return None
    if len(letters) == 1:
        symbol = letters.upper()
        return symbol if symbol in _ELEMENT_SYMBOLS else None
    candidate = letters[0].upper() + letters[1].lower()
    if candidate in _ELEMENT_SYMBOLS:
        return candidate
    single = letters[0].upper()
    return single if single in _ELEMENT_SYMBOLS else None


def _variant_token(variant: str) -> str | None:
    """取出目录名里的"元素+变体"词元（剥掉路径与 ``POTCAR`` 文件名）。"""
    text = str(variant or "").strip().replace("\\", "/").strip("/")
    if not text:
        return None
    parts = [part for part in text.split("/") if part]
    if parts and parts[-1].upper() == "POTCAR":
        parts = parts[:-1]
    if not parts:
        return None
    return parts[-1]


def _family_from_relative_path(potcar: Path, root: Path) -> str | None:
    """``<root>/PAW_PBE/Fe_pv/POTCAR`` → ``PAW_PBE``；无家族层返回 ``None``。"""
    parts = potcar.relative_to(root).parts
    if len(parts) < 3:
        return None
    return parts[-3]


def _compact_family(family: str | None) -> str:
    """家族名紧凑化（大小写/下划线/点/连字符不敏感）。"""
    return re.sub(r"[^A-Z0-9]", "", str(family or "").upper())


def _family_class(family: str | None) -> str | None:
    """把任意家族目录名归成**规范类别**（E-3 修复项：官方 ``potpaw_PBE.54`` 等）。

    VASP 官方赝势库的家族目录名并不总是 ``PAW_PBE``：常见
    ``potpaw_PBE.54`` / ``potpaw_LDA.54`` / ``potpaw_PW91`` / ``PAW_PBE_54_GW``。
    只做精确 ``PAW_PBE`` 比较会把 ``potpaw_PBE.54`` 当成"未知"，随后按字典序
    可能选中 ``potpaw_LDA.54``——泛函错了 VASP 不报错。这里按 PBE/LDA/PW91/GW
    子串归类（先判 GW，再判半芯/版本后缀），返回规范类别：

    ``PAW_PBE`` / ``PAW_LDA`` / ``PAW_PW91`` / ``PAW_PBE_54_GW`` / ``PAW_LDA_54_GW``；
    无法归类返回 ``None``。
    """
    compact = _compact_family(family)
    if not compact:
        return None
    # 去掉官方库前缀 ``POTPAW``（potpaw_PBE.54）与版本号数字后缀不影响子串判定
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


def _family_matches(family: str | None, hint: str | None) -> bool:
    """家族目录名与请求 hint 是否同一家族（先按规范类别，未知时按紧凑名比较）。"""
    if not hint:
        return False
    family_class = _family_class(family)
    hint_class = _family_class(hint)
    if family_class is not None and hint_class is not None:
        return family_class == hint_class
    return _compact_family(family) == _compact_family(hint)


def _choose_family(by_family: dict[str, dict[str, Any]], hint: str | None) -> str | None:
    """在候选家族里选一个：请求家族 > ``PAW_PBE`` > 唯一候选 > 字典序第一个。

    永远返回**单一家族的候选**（绝不把不同家族的 ENMAX 混在一份索引里）；
    无法确定时调用方会写 ``enmax_family_ambiguous`` 诊断，让选择可见。
    """
    if not by_family:
        return None
    if hint:
        for family in sorted(by_family):
            if _family_matches(family, hint):
                return family
    for family in sorted(by_family):
        if _family_class(family) == "PAW_PBE":
            return family
    return sorted(by_family)[0]
