"""材料侧数据模型（设计文档 §4「材料」）。

``MaterialSpec`` 是驱动选择器的核心输入：既能从 POSCAR/CIF 自动推断，也能手工声明。
本模块只依赖标准库 + pydantic + pymatgen，是 ``models/`` 地基的一部分。
"""

from __future__ import annotations

import hashlib
import json
import math
from enum import Enum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查
    from collections.abc import Iterable

# 镧系 + 锕系（整个 f 区）：用于 contains_f 自动推断。
# ⚠️ f 区 ≠ 有 f 价电子：La 4f⁰、Lu/Yb 4f¹⁴、Ac 6d¹、Th 5f⁰、Lr 5f¹⁴ 都没有
# 部分占据的 f 壳层。contains_f 是"含 f 区元素"这一材料属性，配方用它触发
# +U 通路（LaMnO₃ 的 Mn 3d 也要 +U，而 La 本身没有 f 电子）；"U 加在哪个
# l 通道"由 :data:`F_ELECTRON_ELEMENTS`（或 :func:`ldau_channel_for`）决定。
F_BLOCK_ELEMENTS: frozenset[str] = frozenset(
    {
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
    }
)

#: 有**部分占据 f 壳层**（即 f 价电子）的元素：4f¹–4f¹³ 的 Ce–Tm，
#: 5f²–5f¹³ 的 U–Md（按常见价态，5f⁰ 的 Th/Pa 与 5f¹⁴ 的 No/Lr 不计）。
#:
#: 用途只有一个：给 ``LDAUL`` 挑通道（f→3）。**不要**拿它替代 ``contains_f``：
#: 后者是"含 f 区元素"（触发 +U 通路），前者是"有 f 电子"（选通道），
#: 两者在 La/Lu/Yb/Th 这些元素上故意不同。
F_ELECTRON_ELEMENTS: frozenset[str] = frozenset(
    {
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
    }
)

# d 区元素（3d/4d/5d/6d，周期表第 3–12 族）：+U 的 d 通道（LDAUL=2）对应这些元素
D_BLOCK_ELEMENTS: frozenset[str] = frozenset(
    {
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
        "Hf",
        "Ta",
        "W",
        "Re",
        "Os",
        "Ir",
        "Pt",
        "Au",
        "Hg",
        "Rf",
        "Db",
        "Sg",
        "Bh",
        "Hs",
        "Mt",
        "Ds",
        "Rg",
        "Cn",
    }
)


def ldau_channel_for(element: str) -> int:
    """元素默认的 +U 通道号（VASP ``LDAUL`` 的取值）。

    ``LDAUL`` 是**轨道角量子数 l**：``-1`` = 不加 U、``1`` = p、``2`` = d、``3`` = f。
    本函数只做"元素 → 部分占据的 l 壳层"这一材料属性翻译：

    * 有 f 价电子 → ``3``（f 通道）；
    * d 区元素 → ``2``（d 通道）；
    * 其余 → ``-1``（不加 U；p 通道 ``1`` 只能由配方显式给出，系统不默认打开）。

    ⚠️ ``3`` 是 f 的 **l 量子数**，不是 f 的 ``LMAXMIX=6``——两者曾在本仓库
    被混为一谈（审查报告 B-1）。"该不该加 U、加多少"仍由配方 modifiers 与平台
    U 表决定（全局判据 1），本函数只回答"U 该落在哪个通道"。
    """
    if element in F_ELECTRON_ELEMENTS:
        return 3
    if element in D_BLOCK_ELEMENTS:
        return 2
    return -1


# 5d 重元素 + 部分 4d：需要 SOC 才可靠
HEAVY_ELEMENTS: frozenset[str] = frozenset(
    {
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
    }
)

# 常见铁磁/反铁磁元素：contains_magnetic_element 用
MAGNETIC_ELEMENTS: frozenset[str] = frozenset(
    {
        "V",
        "Cr",
        "Mn",
        "Fe",
        "Co",
        "Ni",
        "Cu",
        "Ce",
        "Pr",
        "Nd",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "U",
        "Np",
    }
)


class Dimensionality(str, Enum):
    """空间维度（决定 k 点采样与真空层判据）。"""

    BULK_3D = "3D"
    LAYER_2D = "2D"
    CHAIN_1D = "1D"
    MOLECULE_0D = "0D"


class Metallicity(str, Enum):
    """金属性（决定 ISMEAR/SIGMA 与泛函阶梯）。"""

    METAL = "metal"
    SEMICONDUCTOR = "semiconductor"
    INSULATOR = "insulator"


class MagneticOrder(str, Enum):
    """磁序。``FiM`` 保持设计文档 §4 的拼写（非 FM 子类）。"""

    NM = "NM"
    FM = "FM"
    AFM = "AFM"
    FIM = "FiM"
    PARA = "para"


class Source(str, Enum):
    """结构来源，写进 provenance 便于复现。"""

    POSCAR = "poscar"
    CIF = "cif"
    MP_ID = "mp_id"
    BUILTIN = "builtin"
    UNKNOWN = "unknown"


class SymmetryTolerance(BaseModel):
    """结构指纹的对称性容差（设计文档 §3.6 / §4 fingerprint）。

    指纹必须把「同一个结构」映射到同一个字符串：pymatgen 的
    ``SpacegroupAnalyzer`` 默认容差是随实现浮动的，所以容差在这里显式声明、
    显式参与哈希——否则解析器升级会让全部缓存键失效。
    """

    model_config = ConfigDict(frozen=True)

    symprec: float = Field(default=0.01, gt=0.0, description="对称性判据（Å）")
    angle_tolerance: float = Field(default=5.0, gt=0.0, description="角度容差（度）")
    site_decimals: int = Field(
        default=4,
        ge=1,
        le=10,
        description="分数坐标量化位数；与 symprec 一起决定「同结构」的判定",
    )


class MaterialSpec(BaseModel):
    """材料性质 —— 驱动选择器的核心输入（设计文档 §4）。

    ``structure`` 是 pymatgen ``Structure``。为让 schema 往返（``model_dump_json`` →
    ``model_validate_json``）可行，序列化用 pymatgen 自带的 dict 形式（``as_dict`` /
    ``from_dict``），这里通过 ``field_serializer`` / ``field_validator`` 实现。
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True)

    structure: Any = Field(description="pymatgen Structure（任意类型，避免 import 期耦合）")
    dimensionality: Dimensionality = Dimensionality.BULK_3D
    elements: tuple[str, ...] = ()
    metallicity: Metallicity | None = None
    band_gap_ev: float | None = None
    magnetic: bool = False
    magnetic_order: MagneticOrder = MagneticOrder.NM
    magnetic_moments: dict[str, float] = Field(default_factory=dict)
    contains_f: bool | None = None
    contains_heavy: bool | None = None
    vdw_dominated: bool = False
    charge_state: int | None = None
    source: Source = Source.UNKNOWN
    source_path: str | None = None
    tolerance: SymmetryTolerance = Field(default_factory=SymmetryTolerance)
    metadata: dict[str, Any] = Field(default_factory=dict)

    # ---------------------------------------------------------------- 校验

    @field_validator("structure", mode="before")
    @classmethod
    def _parse_structure(cls, value: Any) -> Any:
        """接受 pymatgen Structure、其 ``as_dict()``，或任何 PyStruct-like 映射。"""
        if value is None:
            raise ValueError("structure 不能为空（需要 pymatgen Structure 或其 as_dict() 结果）")
        if hasattr(value, "as_dict") and hasattr(value, "lattice"):
            return value
        if isinstance(value, dict):
            from pymatgen.core import Structure

            return Structure.from_dict(value)
        raise ValueError(f"无法解析 structure：{type(value)!r}")

    @field_serializer("structure", when_used="json")
    def _serialize_structure(self, value: Any) -> dict[str, Any]:
        """JSON 序列化时把 Structure 降级成 dict。

        这是 ``plan.json``（以及任何含材料的载荷，例如
        ``PlanStep.extra["render_doc"]["material"]``）能被写盘的前提；
        对应的还原走 :meth:`_parse_structure`（``model_validate_json``）。
        """
        return dict(value.as_dict())

    @field_validator("elements", mode="before")
    @classmethod
    def _normalize_elements(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        return tuple(str(v) for v in value)

    @field_validator("magnetic_moments", mode="before")
    @classmethod
    def _normalize_moments(cls, value: Any) -> dict[str, float]:
        if value is None:
            return {}
        return {str(k): float(v) for k, v in dict(value).items()}

    def model_post_init(self, __context: Any) -> None:
        """补齐可自动推断的字段（元素表、f 区、重元素、磁性）。"""
        if not self.elements:
            object.__setattr__(
                self,
                "elements",
                tuple(sorted({str(site.specie) for site in self.structure})),
            )
        if self.contains_f is None:
            object.__setattr__(
                self, "contains_f", any(e in F_BLOCK_ELEMENTS for e in self.elements)
            )
        if self.contains_heavy is None:
            object.__setattr__(
                self, "contains_heavy", any(e in HEAVY_ELEMENTS for e in self.elements)
            )
        if not self.magnetic and self.magnetic_order is not MagneticOrder.NM:
            object.__setattr__(self, "magnetic", True)

    # ------------------------------------------------------------- 派生属性

    @property
    def num_sites(self) -> int:
        return len(self.structure)

    @property
    def reduced_formula(self) -> str:
        return str(self.structure.composition.reduced_formula)

    @property
    def has_magnetic_element(self) -> bool:
        return any(e in MAGNETIC_ELEMENTS for e in self.elements)

    @property
    def f_electron_elements(self) -> tuple[str, ...]:
        """有部分占据 f 壳层的元素（4f/5f）——``LDAUL`` 的 f 通道（3）据此选。

        **这是材料属性，不是物理决策**：它只说"这个元素的价电子里有 f 电子"，
        至于"该不该加 U、加多少"仍由 ``recipes/*.yaml`` 的 modifiers 决定
        （全局判据 1）。与 :attr:`contains_f`（含 f 区元素）不同：La/Lu/Yb/Th
        在周期表 f 区，但没有 f 价电子，因此不出现在这里。
        """
        return tuple(e for e in self.elements if e in F_ELECTRON_ELEMENTS)

    # ---------------------------------------------------------------- 指纹

    def symmetry_signature(self) -> dict[str, Any]:
        """对称性签名：空间群 + 约化晶格参数 + 不等价位点数。

        容差取自 :class:`SymmetryTolerance`，因此「容差变了 → 指纹变了」是显式行为。
        """
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        analyzer = SpacegroupAnalyzer(
            self.structure,
            symprec=self.tolerance.symprec,
            angle_tolerance=self.tolerance.angle_tolerance,
        )
        lattice = self.structure.lattice
        return {
            "spacegroup_symbol": analyzer.get_space_group_symbol(),
            "spacegroup_number": int(analyzer.get_space_group_number()),
            "crystal_system": str(analyzer.get_crystal_system()),
            "lattice_abc": [round(float(v), 6) for v in lattice.abc],
            "lattice_angles": [round(float(v), 4) for v in lattice.angles],
            # 不等价位点数：pymatgen 各版本的属性名不同（equivalents / equivalent_indices），
            # 指纹只关心**个数**，所以两种都试，取不到就退回位点数（对同版本仍稳定）。
            "equivalent_sites": _equivalent_site_count(analyzer),
        }

    def _canonical_structure_payload(self) -> dict[str, Any]:
        decimals = self.tolerance.site_decimals
        sites: list[dict[str, Any]] = []
        for site in self.structure:
            frac = [round(float(c) % 1.0, decimals) for c in site.frac_coords]
            frac = [0.0 if abs(c - 1.0) < 10 ** (-decimals) else c for c in frac]
            site_payload: dict[str, Any] = {
                "species": str(site.specie),
                "frac": frac,
                # occupancy 在不同 pymatgen 版本上的暴露方式不同：
                # 旧版是 site.occupancy，新版走 site.species 的组分权重。
                # 指纹必须跨版本稳定，所以两者都试、取不到就按 1.0。
                "occupancy": round(_occupancy_of(site), 6),
            }
            # 渲染期会写进 POSCAR/CONTCAR 的位点属性（选择性弛豫标志、初始磁矩、
            # 速度）必须进指纹：不同约束 = 不同输入，不能命中同一个 CAS 条目后
            # 静默复用另一套约束的结果（审查报告 B-3）。没有这类属性的位点不写
            # 这个键，让绝大多数输入保持最小载荷。
            site_properties = _render_site_properties(site)
            if site_properties:
                site_payload["properties"] = site_properties
            sites.append(site_payload)
        # 属性也参与排序键：同元素、同坐标、只有约束不同的两个位点必须稳定排序，
        # 否则输入顺序会影响指纹（同构不同序 ⇒ 本应相同却不同）。
        sites.sort(
            key=lambda s: (
                s["species"],
                s["frac"],
                json.dumps(s.get("properties", {}), sort_keys=True, ensure_ascii=False),
            )
        )
        return {"sites": sites, "lattice": self.structure.lattice.as_dict()}

    def fingerprint(self, *, include_symmetry: bool = True) -> str:
        """结构指纹（设计文档 §4 / §3.6 cache_key 的第一项）。

        ``include_symmetry=False`` 只做几何规范化（不调 ``SpacegroupAnalyzer``），
        用于对称性检测不可靠或需要更快的场合。容差参与哈希，保证可复现。
        """
        from pymatgen.core import Composition

        payload: dict[str, Any] = {
            # /2：位点渲染属性（selective_dynamics / magmom / vel）进入指纹。
            # 版本号必须随口径变化——旧口径的指纹不能与新口径混在同一个 CAS 里。
            "schema": "assayer.material.fingerprint/2",
            "reduced_formula": str(Composition(self.structure.composition).reduced_formula),
            "num_sites": len(self.structure),
            "site_decimals": self.tolerance.site_decimals,
            "structure": self._canonical_structure_payload(),
            "charge_state": self.charge_state,
        }
        if include_symmetry:
            payload["symmetry"] = {
                "symprec": self.tolerance.symprec,
                "angle_tolerance": self.tolerance.angle_tolerance,
                **self.symmetry_signature(),
            }
        return _sha256_json(payload)

    def content_fingerprint(self) -> str:
        """只含科学输入的指纹，不含来源路径等元数据。

        口径（``assayer.material.content/2``）：结构指纹（默认含对称性设置）+
        磁性（``magnetic_order`` + 位点磁矩）+ 金属性 + 带隙 +
        ``vdw_dominated`` + ``charge_state``。这些都是"一改就会改变物理结果"的
        输入；路径/标签/来源等元数据不进（换了来源不该换缓存键）。
        """
        payload = {
            "schema": "assayer.material.content/2",
            "fingerprint": self.fingerprint(),
            "magnetic_order": self.magnetic_order.value,
            "magnetic_moments": {
                k: round(float(v), 6) for k, v in sorted(self.magnetic_moments.items())
            },
            "metallicity": self.metallicity.value if self.metallicity else None,
            "band_gap_ev": None if self.band_gap_ev is None else round(self.band_gap_ev, 6),
            "vdw_dominated": self.vdw_dominated,
            "charge_state": self.charge_state,
        }
        return _sha256_json(payload)

    # ------------------------------------------------------------ 构造入口

    @classmethod
    def from_structure(cls, structure: Any, **kwargs: Any) -> MaterialSpec:
        return cls(structure=structure, **kwargs)

    @classmethod
    def from_poscar(
        cls,
        path: str,
        *,
        source: Source = Source.POSCAR,
        **kwargs: Any,
    ) -> MaterialSpec:
        """从 POSCAR/CONTCAR 读入（pymatgen ``Poscar``，保留 Selective dynamics）。"""
        from pymatgen.io.vasp import Poscar

        poscar = Poscar.from_file(path)
        structure = poscar.structure
        # Poscar 支持 selective dynamics：显式记录，避免渲染器丢掉约束
        if poscar.selective_dynamics is not None:
            for site, flags in zip(structure, poscar.selective_dynamics, strict=False):
                site.properties["selective_dynamics"] = [bool(f) for f in flags]
        return cls(structure=structure, source=source, source_path=str(path), **kwargs)

    @classmethod
    def from_cif(cls, path: str, **kwargs: Any) -> MaterialSpec:
        from pymatgen.core import Structure

        return cls(
            structure=Structure.from_file(path), source=Source.CIF, source_path=str(path), **kwargs
        )

    def guess_dimensionality(self, vacuum_threshold: float = 8.0) -> Dimensionality:
        """按晶格常数比值猜维度（启发式提示，不覆盖用户声明）。

        把三个边长排序后：**最长 > 2×次长 且 > 阈值** → ``LAYER_2D``；否则
        **次长 > 2×最短 且 > 阈值** → ``CHAIN_1D``；否则 ``BULK_3D``。
        判的是排序后的边长比值，不是"真空层厚度"——真空层若没把某一轴拉到
        次长轴的 2 倍以上，这里仍判 3D。
        """
        lengths = sorted(float(v) for v in self.structure.lattice.abc)
        if lengths[0] <= 0:
            return Dimensionality.BULK_3D
        if lengths[2] > 2.0 * lengths[1] and lengths[2] > vacuum_threshold:
            return Dimensionality.LAYER_2D
        if lengths[1] > 2.0 * lengths[0] and lengths[1] > vacuum_threshold:
            return Dimensionality.CHAIN_1D
        return Dimensionality.BULK_3D


def _equivalent_site_count(analyzer: Any) -> int:
    """不等价位点个数（跨 pymatgen 版本）。"""
    symmetrized = analyzer.get_symmetrized_structure()
    for attribute in ("equivalents", "equivalent_indices"):
        groups = getattr(symmetrized, attribute, None)
        if groups is not None:
            return len(groups)
    return len(symmetrized)


def _occupancy_of(site: Any) -> float:
    """跨 pymatgen 版本取"该位点的占据数"。

    旧版（``PeriodicSite.occupancy``）与新版（``site.species`` 组分权重）
    的暴露方式不同；指纹要求跨版本稳定，所以两个来源都试，取不到就按 1.0
    （即"完全占据"，这也是绝大多数 DFT 输入的情形）。
    """
    explicit = getattr(site, "occupancy", None)
    if isinstance(explicit, (int, float)):
        return float(explicit)
    species = getattr(site, "species", None)
    if species is not None and hasattr(species, "values"):
        values = [float(v) for v in species.values()]
        if values:
            return max(values)
    return 1.0


#: 参与渲染、因而必须进指纹的位点属性（白名单，见 :func:`_render_site_properties`）
_RENDER_SITE_PROPERTY_NAMES: tuple[str, ...] = ("selective_dynamics", "magmom", "vel")


def _render_site_properties(site: Any) -> dict[str, Any]:
    """位点上会影响渲染结果的属性（已规范化，可直接进 JSON 哈希）。

    只收**白名单**：``selective_dynamics``（POSCAR 的 Selective dynamics 标志）、
    ``magmom``（初始磁矩）、``vel``（初速度）。白名单而不是"全部 properties"：
    pymatgen 会在 properties 里放任意对象，全收会让指纹依赖不可哈希/版本相关的
    内部状态。新增"会写进输入文件"的位点属性时，记得同时加到这里（B-3 的教训：
    渲染用了、指纹没包含 ⇒ 不同输入命中同一 CAS）。
    """
    properties = getattr(site, "properties", None) or {}
    payload: dict[str, Any] = {}
    for name in _RENDER_SITE_PROPERTY_NAMES:
        value = properties.get(name)
        if value is None:
            continue
        payload[name] = _canonical_site_property(value)
    return payload


def _canonical_site_property(value: Any) -> Any:
    """把 numpy 数组/元组/浮点规范成稳定 JSON 形态（跨 pymatgen 版本一致）。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (list, tuple)):
        return [_canonical_site_property(item) for item in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):  # numpy.ndarray / np.bool_ / np.float64
        return _canonical_site_property(tolist())
    if isinstance(value, (int, float)):
        return round(float(value), 6)
    return str(value)


def _sha256_json(payload: Any) -> str:
    """稳定 JSON 哈希：键排序、禁止 NaN（NaN 会让哈希不可复现）。"""
    text = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def elements_of(species: Iterable[Any]) -> tuple[str, ...]:
    """辅助：把任意 species 序列规范化成有序元素元组。"""
    return tuple(sorted({str(s) for s in species}))


def is_finite_number(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))
