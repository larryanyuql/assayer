"""QE 赝势（UPF）索引与哈希 —— 与 POTCAR 同一套合规口径（全局判据 5）。

``engines/vasp/potcar.py`` 维护 POTCAR 的"元素 → 变体 → ENMAX/SHA256"，这里维护
"元素 → UPF 文件名 → 推荐截断/SHA256"。**只读元数据、只存哈希**，真实 UPF 文件
留在集群的 ``PSEUDO_ROOT`` 里，输入用 ``pseudo_dir`` 直接引用它。

两处与 VASP 的实质差别（别照抄 POTCAR 的做法）：

* **没有"拼装"这一步**：QE 读的是独立文件，不需要把多份赝势 ``cat`` 成一个
  POTCAR；所以作业脚本里没有 POTCAR 拼装块（``JobSpec.prepare`` 为空）。
* **截断能是 Ry、且是"推荐值"而不是硬下限**：QE 不会像 VASP 那样拒绝一个偏低的
  ``ecutwfc``，它只是安静地算出一个略偏差的总能。因此"够不够"必须由我们自己判
  （见 ``qe/validators.py::validate_ecutwfc_sufficiency``）。

哈希口径：优先用**内容哈希**（索引里 ``sha256`` 有值，说明从真实 UPF 读过）；
没有内容哈希时退回 :func:`pseudo_index_hash`（元素顺序 + 文件名 + 推荐截断），
并留一条诊断说明"这是索引哈希，不是内容哈希"——与 VASP 的
``potcar_hash_unknown`` 完全同构，**绝不置空**（置空会让换了赝势还命中缓存）。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict


class PseudoError(RuntimeError):
    """赝势库/索引缺失，或元素没有可用 UPF。"""


class PseudoEntry(BaseModel):
    """一个元素的 UPF 选择。"""

    model_config = ConfigDict(frozen=True)

    element: str
    name: str
    variant: str = "default"
    #: 推荐截断能（**Ry**，QE 单位）。``None`` = 索引没给，``ecutwfc: auto`` 会报错。
    ecutwfc: float | None = None
    ecutrho: float | None = None
    #: UPF 文件内容的 SHA256（有值才算"内容哈希"）
    hash: str | None = None
    source: str | None = None
    #: 这条推荐值是否在**真实库**上核对过（false 时规划期留诊断）
    verified: bool = False


def pseudo_index_path() -> Path:
    from assayer.config import BUILTIN_CONFIG_DIR

    return BUILTIN_CONFIG_DIR / "qe_pseudo_index.yaml"


def load_pseudo_index(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """读取 UPF 索引（元素 → ``{name, variant, ecutwfc, ecutrho, sha256}``）。

    默认读 ``assayer/config/qe_pseudo_index.yaml``；平台可用
    ``preferences.extra.qe_pseudo_index`` 指向覆盖文件（配置优先级 §10.1）。
    """
    resolved = Path(path) if path else pseudo_index_path()
    if not resolved.is_file():
        raise PseudoError(f"QE 赝势索引不存在：{resolved}")
    document = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict):
        raise PseudoError(f"QE 赝势索引 {resolved} 顶层必须是映射")
    pseudos = document.get("pseudos") or {}
    if not isinstance(pseudos, dict):
        raise PseudoError(f"QE 赝势索引 {resolved} 的 pseudos 段必须是映射")
    return {str(k): dict(v or {}) for k, v in pseudos.items()}


def pseudo_entries(
    elements: list[str],
    index: dict[str, dict[str, Any]],
    *,
    variants: dict[str, str] | None = None,
) -> list[PseudoEntry]:
    """元素列表 → 每个元素的 UPF 条目（顺序 = 结构里的物种出现顺序）。

    缺元素**报错而不是猜**：猜一个相近的 UPF 会静默改掉价电子数与晶格常数
    （VASP 侧真实撞过 ``Fe_pv`` 被换成 ``Fe``）。``variants`` 用来按元素换文件名，
    目前只支持"索引里有这条变体"的形式（``<索引键>/<变体>``），不做模糊匹配。
    """
    entries: list[PseudoEntry] = []
    missing = [element for element in elements if element not in index]
    if missing:
        raise PseudoError(
            f"QE 赝势索引里缺少元素 {missing}；请补 {pseudo_index_path().name}"
            "（或用平台的 preferences.extra.qe_pseudo_index 指向团队索引）"
        )
    for element in elements:
        payload = index[element]
        name = str(payload.get("name") or "").strip()
        if not name:
            raise PseudoError(f"QE 赝势索引里 {element} 缺少 name（UPF 文件名）")
        entry = PseudoEntry(
            element=element,
            name=name,
            variant=str(payload.get("variant") or "default"),
            ecutwfc=_maybe_float(payload.get("ecutwfc")),
            ecutrho=_maybe_float(payload.get("ecutrho")),
            hash=str(payload["sha256"]) if payload.get("sha256") else None,
            source=str(payload["source"]) if payload.get("source") else None,
            verified=bool(payload.get("verified", False)),
        )
        entries.append(entry)
    if variants:
        # 变体覆盖：索引里没有"变体 → 文件名"表，所以只接受"显式文件名"这种说法。
        known = {entry.element: entry for entry in entries}
        for element, variant in variants.items():
            if element not in known:
                continue
            if str(variant).strip().lower().endswith(".upf"):
                known[element] = known[element].model_copy(update={"name": str(variant)})
    return entries


def pseudo_index_hash(entries: list[PseudoEntry]) -> str:
    """规划期的赝势哈希：覆盖"元素顺序 + 文件名 + 推荐截断 + 内容哈希（若有）"。

    与 ``potcar_index_hash`` 同一口径：**有内容哈希就优先用它**，否则用索引哈希。
    返回 ``"content:<sha>"`` 还是 ``"index:<sha>"`` 由 :func:`pseudo_hash_for` 决定。
    """
    payload = {
        "schema": "assayer.qe_pseudo_hash/1",
        "entries": [
            {
                "element": entry.element,
                "name": entry.name,
                "ecutwfc": entry.ecutwfc,
                "ecutrho": entry.ecutrho,
                "sha256": entry.hash,
            }
            for entry in entries
        ],
    }
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pseudo_hash_for(entries: list[PseudoEntry]) -> str:
    """优先内容哈希（拼接各 UPF 的 sha256），否则索引哈希。"""
    if entries and all(entry.hash for entry in entries):
        joined = "|".join(f"{entry.element}:{entry.hash}" for entry in entries)
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()
    return pseudo_index_hash(entries)


def cutoffs_from(entries: list[PseudoEntry]) -> tuple[float | None, float | None]:
    """索引里的推荐截断：``(max ecutwfc, max ecutrho)``（缺失项忽略）。"""
    wfc = [entry.ecutwfc for entry in entries if entry.ecutwfc]
    rho = [entry.ecutrho for entry in entries if entry.ecutrho]
    return (max(wfc) if wfc else None, max(rho) if rho else None)


def _maybe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise PseudoError(f"QE 赝势索引里的数值 {value!r} 不是浮点数") from exc


__all__ = [
    "PseudoEntry",
    "PseudoError",
    "cutoffs_from",
    "load_pseudo_index",
    "pseudo_entries",
    "pseudo_hash_for",
    "pseudo_index_hash",
    "pseudo_index_path",
]
