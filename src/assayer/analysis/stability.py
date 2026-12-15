"""稳定性评估（任务 P3-02）：形成能 / 表面能 / 缺陷形成能 / 跃迁能级 / 相图凸包。

本模块只做**数学与判据**：输入是若干个已收敛计算的总能、成分、几何，输出是可审查的
结论。能量从哪里来（哪个 run、哪个步骤）、POTCAR/ENCUT 是否一致，是 ``cli/`` 的事。

## 为什么公式要写在这个文件里，而不是散在命令里

形成能、表面能、缺陷形成能都是**两个（或多个）大数相减**，任何一项口径错了都会给出
"看起来合理但错 0.5 eV"的结果，而 VASP 不会报错。把公式与它的**检查**放在一个纯函数
模块里，才能用单元测试把"符号/归一化/化学计量"钉住：

* 形成能：``E_f = E_相 − Σ n_i·μ_i``，同时报每原子与每化学式单位两个口径；
* 表面能：``γ = [E_slab − Σ n_i·μ_i] / (N_surf·A)``，其中 ``N_surf`` 是**表面个数**
  （对称板层 2、单面 1）——把 2 当成默认值是最常见的 2 倍误差来源；
* 缺陷形成能：``E_f(q) = E_def − E_bulk − Σ Δn_i·μ_i + q(E_F + ΔV) − |E_corr|``，
  其中 ``ΔV`` 是带电超胞与参考超胞的**远场势能对齐**（:mod:`assayer.engines.vasp.locpot`
  给出），``E_F`` 以**体相 VBM 为 0**；镜像修正 ``E_corr = −q²e²α/(2εL)`` 是**负**的，
  本模块约定 ``correction_ev`` 传它的**大小** ``|E_corr|``，在公式里减去（2026-12 审查 B-6）；
* 跃迁能级：两个电荷态形成能相等处的 ``E_F``：``ε = [E_f(q1) − E_f(q2)] / (q2 − q1)``。

## 三个容易搞错的口径（都在这里显式化）

1. **μ 的口径**：本模块收 ``eV/原子``。一切 ``E_相`` 都是**整胞总能**（VASP 的口径），
   除以原子数才变成 μ。把"整胞总能"当 μ 传进来是静默错几个 eV 的经典事故。
2. **电荷项**：``q·E_F`` 里的 ``E_F`` 是相对**体相 VBM** 的值（0 = VBM）。这样
   ``q·E_VBM`` 不必再出现——它已经被"势能对齐 ΔV"吸收；两项同时加会重复计入。
3. **凸包**：用的是 pymatgen 的 ``PhaseDiagram``（凸包顶点、能量高于凸包、
   分解产物、化学势顶点）。它要求**每种元素都有基态参考相**，缺一个就必须报错而不是
   悄悄把该元素当成"只出现在一个相里"。
"""

from __future__ import annotations

from math import gcd

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: 1 eV/Å² → J/m²。表面能文献常用 J/m²，VASP 给的是 eV/Å²：
#: 1 eV = 1.602176634e-19 J，1 Å² = 1e-20 m² ⇒ 16.02176634。
EV_PER_ANG2_TO_J_PER_M2 = 16.02176634

#: 第一性原理的 e²/(4πε₀) = 14.399645 eV·Å（Makov-Payne 一阶修正用）
E2_EV_ANGSTROM = 14.399645

#: 立方超胞里点电荷+中和背景的马德隆常数（Makov-Payne 一阶项，α = 2.837297）
MADELUNG_CUBIC = 2.837297


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _clean_composition(composition: dict[str, float], *, where: str) -> dict[str, float]:
    """规范化成分：丢掉 0、拒绝负数与非有限值。"""
    cleaned: dict[str, float] = {}
    for element, count in composition.items():
        value = float(count)
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{where} 的成分 {element} 不是有限数：{count!r}")
        if value < 0:
            raise ValueError(f"{where} 的成分 {element} 不能为负：{count!r}")
        if value > 0:
            cleaned[str(element)] = value
    if not cleaned:
        raise ValueError(f"{where} 的成分为空：无法计算（是不是把体相/缺陷超胞搞混了？）")
    return cleaned


def _as_energy(value: float, *, where: str) -> float:
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{where} 的总能不是有限数：{value!r}（作业可能没真正结束）")
    return number


def formula_units(composition: dict[str, float]) -> int:
    """一个晶胞里有几个化学式单位（成分计数的最大公约数）。

    成分计数是整数（``NiAl`` 原胞 = 1:1 ⇒ 1 个 f.u.；``Ni2Al2`` ⇒ 2 个）。
    出现非整数计数（掺杂、部分占据、超胞里的小数）时返回 1：此时"每化学式单位"
    没有干净的定义，只能报每原子。
    """
    counts = [float(v) for v in composition.values()]
    if not counts:
        return 1
    rounded = [round(c) for c in counts]
    if any(abs(c - r) > 1e-6 for c, r in zip(counts, rounded, strict=True)):
        return 1
    divisor = 0
    for value in rounded:
        divisor = gcd(divisor, abs(int(value)))
    return max(divisor, 1)


# ---------------------------------------------------------------------------
# 形成能
# ---------------------------------------------------------------------------


class FormationEnergyResult(BaseModel):
    """一个相的（相对元素基态的）形成能。"""

    model_config = ConfigDict(extra="forbid")

    label: str = ""
    composition: dict[str, float]
    energy_ev: float = Field(description="整胞总能（eV）")
    n_atoms: float
    formula_units: int = 1
    references_ev_per_atom: dict[str, float] = Field(description="元素 → μ（eV/原子）")
    reference_total_ev: float = Field(description="Σ n_i·μ_i（eV）")
    formation_energy_ev: float = Field(description="整胞形成能（eV）")
    formation_energy_per_atom_ev: float
    formation_energy_per_formula_unit_ev: float | None = None
    #: 相对"分解为元素基态"是否稳定（E_f < 0）
    stable_vs_elements: bool = False
    diagnostics: list[str] = Field(default_factory=list)


def formation_energy(
    *,
    energy_ev: float,
    composition: dict[str, float],
    references: dict[str, float],
    label: str = "",
) -> FormationEnergyResult:
    """``E_f = E_相 − Σ n_i·μ_i``（``references`` 是 eV/原子）。

    只做"相 vs 元素基态"这一步：如果把一个已经在凸包上的中间相拿来当参考，
    那算出来的是"相对该相的稳定性"，不是形成能——需要凸包请用 :func:`phase_hull`。
    """
    counts = _clean_composition(composition, where="形成能")
    energy = _as_energy(energy_ev, where="形成能")
    mu = {str(el): float(value) for el, value in references.items()}
    missing = sorted(set(counts) - set(mu))
    if missing:
        raise ValueError(
            f"形成能缺少元素 {missing} 的参考化学势：每个元素都要有同一泛函/同一 ENCUT 的"
            "基态总能（eV/原子）。把整胞总能当 μ 传进来是最常见的错法"
        )
    for element, value in mu.items():
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"元素 {element} 的参考化学势不是有限数：{value!r}")

    total_reference = sum(counts[element] * mu[element] for element in counts)
    total = float(energy - total_reference)
    n_atoms = sum(counts.values())
    units = formula_units(counts)
    per_atom = total / n_atoms
    diagnostics: list[str] = []
    if abs(mu_total := total_reference) > 1e4:  # pragma: no cover - 防御
        diagnostics.append(f"参考项 Σ n·μ = {mu_total:.1f} eV 异常巨大：核对 μ 是不是整胞值")
    return FormationEnergyResult(
        label=label,
        composition=counts,
        energy_ev=energy,
        n_atoms=n_atoms,
        formula_units=units,
        references_ev_per_atom=mu,
        reference_total_ev=total_reference,
        formation_energy_ev=total,
        formation_energy_per_atom_ev=per_atom,
        formation_energy_per_formula_unit_ev=total / units if units > 1 else None,
        stable_vs_elements=per_atom < 0.0,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# 表面能
# ---------------------------------------------------------------------------


class SurfaceEnergyResult(BaseModel):
    """板层表面能 ``γ = [E_slab − Σ n_i·μ_i] / (N_surf·A)``。"""

    model_config = ConfigDict(extra="forbid")

    label: str = ""
    slab_energy_ev: float
    slab_composition: dict[str, float]
    slab_n_atoms: float
    reference_energy_ev: float
    reference_composition: dict[str, float]
    reference_n_atoms: float
    reference_energy_per_atom_ev: float
    mu_ev_per_atom: dict[str, float] = Field(description="实际使用的 μ（ev/atom）")
    excess_energy_ev: float = Field(description="E_slab − Σ n_i·μ_i")
    area_ang2: float
    n_surfaces: int
    gamma_ev_per_ang2: float
    gamma_j_per_m2: float
    stoichiometric: bool = True
    diagnostics: list[str] = Field(default_factory=list)


def surface_energy(
    *,
    slab_energy_ev: float,
    slab_composition: dict[str, float],
    reference_energy_ev: float,
    reference_composition: dict[str, float],
    area_ang2: float,
    n_surfaces: int = 2,
    mu: dict[str, float] | None = None,
    label: str = "",
) -> SurfaceEnergyResult:
    """板层表面能（eV/Å² 与 J/m² 双口径）。

    ``n_surfaces`` 必须由调用方说明：**对称板层是两个等价表面（2）**，
    只算一个表面或板层一侧被固定成"体相"时是 1。把它猜成 2 会让 γ 小一半。

    ``mu`` 不给时按"体相每原子能量"折算（化学计量板层的标准做法）；板层与体相
    成分不成比例时给出诊断——此时真实值取决于生长条件（各元素 μ 的范围），
    单靠体相每原子能量是有偏的。
    """
    slab_counts = _clean_composition(slab_composition, where="表面能（板层）")
    reference_counts = _clean_composition(reference_composition, where="表面能（体相）")
    slab_energy = _as_energy(slab_energy_ev, where="表面能（板层）")
    reference_energy = _as_energy(reference_energy_ev, where="表面能（体相）")
    if area_ang2 <= 0:
        raise ValueError(f"表面积必须为正，得到 {area_ang2!r} Å²（晶格矢量退化？）")
    if n_surfaces not in (1, 2):
        raise ValueError(f"n_surfaces 只能是 1（单面）或 2（对称板层），得到 {n_surfaces!r}")

    reference_atoms = sum(reference_counts.values())
    reference_per_atom = reference_energy / reference_atoms
    diagnostics: list[str] = []

    if mu is None:
        mu_used = dict.fromkeys(slab_counts, reference_per_atom)
    else:
        mu_used = {str(k): float(v) for k, v in mu.items()}
        missing = sorted(set(slab_counts) - set(mu_used))
        if missing:
            raise ValueError(f"表面能缺少元素 {missing} 的化学势（eV/原子）")

    # 化学计量性：板层成分是否与体相一致（比例相同）。不一致时"按体相每原子折算"
    # 相当于假设多出来的原子处在体相化学势，这只有在生长条件恰好如此时成立。
    ratios_slab = {el: slab_counts[el] / reference_counts.get(el, 0.0) for el in slab_counts}
    stoichiometric = all(
        reference_counts.get(el, 0.0) > 0 and abs(value - next(iter(ratios_slab.values()))) < 1e-6
        for el, value in ratios_slab.items()
    )
    if not stoichiometric:
        diagnostics.append(
            "板层成分与体相不成比例（非化学计量或含空位/吸附物）：按体相每原子能量折算"
            "只对应某一组化学势；要报标准表面能请用 mu 给出各元素的 μ（凸包顶点）"
        )

    excess = slab_energy - sum(slab_counts[el] * mu_used[el] for el in slab_counts)
    gamma = excess / (n_surfaces * area_ang2)
    if gamma < 0:
        diagnostics.append(
            f"γ = {gamma:.5f} eV/Å² 为负：板层比同量体相还低能，说明真空/层数/参考相"
            "或 n_surfaces 至少有一项不对（先核对板层是否真的含真空、体相是否同一泛函）"
        )
    return SurfaceEnergyResult(
        label=label,
        slab_energy_ev=slab_energy,
        slab_composition=slab_counts,
        slab_n_atoms=sum(slab_counts.values()),
        reference_energy_ev=reference_energy,
        reference_composition=reference_counts,
        reference_n_atoms=reference_atoms,
        reference_energy_per_atom_ev=reference_per_atom,
        mu_ev_per_atom=mu_used,
        excess_energy_ev=excess,
        area_ang2=float(area_ang2),
        n_surfaces=int(n_surfaces),
        gamma_ev_per_ang2=gamma,
        gamma_j_per_m2=gamma * EV_PER_ANG2_TO_J_PER_M2,
        stoichiometric=stoichiometric,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# 缺陷形成能
# ---------------------------------------------------------------------------


class DefectFormationEnergyResult(BaseModel):
    """带电/中性缺陷的形成能（以体相 VBM 为 E_F 零点）。"""

    model_config = ConfigDict(extra="forbid")

    label: str = ""
    charge: int
    defect_energy_ev: float
    bulk_energy_ev: float
    defect_composition: dict[str, float]
    bulk_composition: dict[str, float]
    delta_atoms: dict[str, int] = Field(description="缺陷超胞 − 体相（正 = 多出该元素，负 = 少了）")
    mu_ev_per_atom: dict[str, float]
    delta_mu_ev: float = Field(description="Σ Δn_i·μ_i")
    e_fermi_ev: float = Field(default=0.0, description="相对体相 VBM 的费米能（eV）")
    vbm_ev: float = Field(
        default=0.0, description="体相 VBM 在**绝对能量尺度**上的位置（eV，来自 EIGENVAL/DOSCAR）"
    )
    potential_alignment_ev: float = Field(
        default=0.0, description="ΔV = V_defect(远场) − V_ref(远场)，eV"
    )
    correction_ev: float = Field(
        default=0.0,
        description="有限尺寸/镜像修正的**大小** |E_corr|（eV，非负）；形成能中已减去它",
    )
    formation_energy_ev: float = Field(description="在给定 E_F 下的形成能（eV）")
    base_formation_energy_ev: float = Field(description="E_F = 0（VBM）时的形成能（eV）")
    diagnostics: list[str] = Field(default_factory=list)

    def formation_energy_at(self, e_fermi_ev: float) -> float:
        """把形成能外推到别的费米能：``E_f(E_F) = E_f(0) + q·E_F``。"""
        return self.base_formation_energy_ev + self.charge * float(e_fermi_ev)


def defect_formation_energy(
    *,
    defect_energy_ev: float,
    bulk_energy_ev: float,
    defect_composition: dict[str, float],
    bulk_composition: dict[str, float],
    mu: dict[str, float],
    charge: int = 0,
    e_fermi_ev: float = 0.0,
    vbm_ev: float = 0.0,
    potential_alignment_ev: float = 0.0,
    correction_ev: float = 0.0,
    label: str = "",
) -> DefectFormationEnergyResult:
    """``E_f(q) = E_def − E_bulk − Σ Δn_i·μ_i + q(E_F + E_VBM + ΔV) − |E_corr|``。

    ``Δn`` 由两个成分**自动推导**（不手工填）：替代缺陷会同时给出 +1/−1，
    空位给出 −1，间隙给出 +1；这样"少算了一个原子"这类错误不可能发生。

    ``correction_ev`` 是镜像修正的**大小** ``|E_corr|``（**非负**，见
    :func:`makov_payne_correction`）：Makov-Payne 一阶项本身是负修正、把带电缺陷
    能量往下修，所以本函数在公式里**减去**它。方向搞反（把 0.204 eV 加上去）会让
    ``E_f`` 偏高 ``2|E_corr|``，跃迁能级随之错——这是 2026-12 审查的 B-6。

    ``e_fermi_ev`` 以**体相 VBM 为 0**；``vbm_ev`` 是体相 VBM 在**绝对能量尺度**
    上的位置（VASP 的本征值尺度，从 EIGENVAL/DOSCAR 读）。**两项都要**：
    总能量差里含"少了一个电子"的绝对能量（几个 eV 量级），而 ``E_F`` 只描述
    "费米能相对 VBM 的位置"；只给 ``E_F`` 会把 ``q·E_VBM`` 整项漏掉，带电缺陷
    形成能会错几个 eV（真实算例上撞到过：V_Si^+ 算出 −2.8 eV，物理上不可能为负）。
    ``potential_alignment_ev`` 取 ``V_defect(远场) − V_ref(远场)``：两者各自以胞内
    平均势为零点，带电梯度不同 ⇒ 必须对齐；中性缺陷的 q=0 项自动消失，不需要对齐。
    """
    defect_counts = _clean_composition(defect_composition, where="缺陷形成能（缺陷）")
    bulk_counts = _clean_composition(bulk_composition, where="缺陷形成能（体相）")
    defect_energy = _as_energy(defect_energy_ev, where="缺陷形成能（缺陷）")
    bulk_energy = _as_energy(bulk_energy_ev, where="缺陷形成能（体相）")
    diagnostic: list[str] = []

    delta: dict[str, int] = {}
    for element in sorted(set(defect_counts) | set(bulk_counts)):
        difference = defect_counts.get(element, 0.0) - bulk_counts.get(element, 0.0)
        rounded = round(difference)
        if abs(difference - rounded) > 1e-6:
            raise ValueError(
                f"元素 {element} 的原子数差 {difference:.6f} 不是整数："
                "缺陷超胞与体相的成分必须是可比的整数计数"
            )
        if rounded:
            delta[element] = int(rounded)
    if not delta:
        raise ValueError("缺陷超胞与体相成分完全相同：这不是缺陷计算（或者体相选成了缺陷本身）")

    mu_used: dict[str, float] = {}
    missing = sorted(set(delta) - {str(k) for k in mu})
    if missing:
        raise ValueError(
            f"缺陷形成能缺少元素 {missing} 的化学势：Δn 非零的每个元素都要给 μ（eV/原子）。"
            "μ 的取值受体相稳定性约束，请用 `assayer stability hull` 给出的化学势顶点"
        )
    for element in delta:
        mu_used[element] = float(mu[element])

    if not isinstance(charge, int) or isinstance(charge, bool):
        raise ValueError(f"电荷态必须是整数，得到 {charge!r}")
    if charge != 0 and abs(potential_alignment_ev) < 1e-12:
        diagnostic.append(
            "带电缺陷但势能对齐 ΔV=0：除非两者远场势恰好相同（罕见），"
            "否则形成能会随超胞尺寸漂移；请用 LOCPOT 的平面平均做对齐"
        )
    if float(correction_ev) < 0.0:
        raise ValueError(
            f"correction_ev 约定为镜像修正的**大小** |E_corr|（非负），得到 {correction_ev!r}："
            "形成能里由本函数负责减去，调用方不要自己再翻符号"
        )
    if charge == 0 and abs(potential_alignment_ev) > 1e-12:
        diagnostic.append(
            f"中性缺陷不需要势能对齐，已忽略 ΔV={potential_alignment_ev:.4f} eV"
            "（它只通过 q·ΔV 进入公式，q=0 时为零）"
        )

    delta_mu = sum(delta[element] * mu_used[element] for element in delta)
    base = defect_energy - bulk_energy - delta_mu
    alignment_term = charge * float(potential_alignment_ev)
    vbm_term = charge * float(vbm_ev)
    # 镜像修正是**负**修正：correction_ev 是正值大小 |E_corr|，所以这里减。
    # 把它放进基项（含 q·ΔV、q·E_VBM 且不含 q·E_F 的那一项），而不是只从 total 里减：
    # transition_levels 用 base_formation_energy_ev 算能级，两者必须同一口径。
    base_plus_alignment = base + alignment_term + vbm_term - float(correction_ev)
    total = base_plus_alignment + charge * float(e_fermi_ev)
    if correction_ev == 0.0 and charge != 0:
        diagnostic.append(
            "未加有限尺寸（镜像电荷）修正（correction_ev=0）：带电缺陷形成能的绝对值"
            "随超胞大小变化，报论文数值时请给 |E_corr|（Makov-Payne/Freysoldt 项，"
            "本函数会把它从形成能里减去）"
        )
    return DefectFormationEnergyResult(
        label=label,
        charge=charge,
        defect_energy_ev=defect_energy,
        bulk_energy_ev=bulk_energy,
        defect_composition=defect_counts,
        bulk_composition=bulk_counts,
        delta_atoms=delta,
        mu_ev_per_atom=mu_used,
        delta_mu_ev=delta_mu,
        e_fermi_ev=float(e_fermi_ev),
        vbm_ev=float(vbm_ev),
        potential_alignment_ev=float(potential_alignment_ev),
        correction_ev=float(correction_ev),
        formation_energy_ev=total,
        base_formation_energy_ev=base_plus_alignment,
        diagnostics=diagnostic,
    )


def makov_payne_correction(
    charge: int, *, epsilon: float, cell_length_ang: float, madelung: float = MADELUNG_CUBIC
) -> float:
    """Makov-Payne **一阶**镜像电荷修正的**大小** ``|E_corr|``（eV，立方超胞近似）。

    物理修正项是 ``E_corr = −q²·e²·α/(2·ε·L)``，**负**的：它把带电缺陷能量往下修。
    本函数只返回它的**大小** ``q²·e²·α/(2·ε·L)``（正值）；形成能里必须**减去**，
    即 ``defect_formation_energy(..., correction_ev=makov_payne_correction(...))``
    会替你减。把返回的正值加上去（而不是减去）会让 ``E_f`` 偏高 ``2|E_corr|``——
    2026-12 审查的 B-6，调用方不要再自己翻符号。

    量级 0.1–0.3 eV（q=1、ε≈10、L≈10 Å），所以"带电缺陷形成能不修正就横向比较
    超胞"是错的。Freysoldt/Neugebauer 方案需要介电张量与模型电荷密度，本仓库不实现；
    一阶项足以说明量级，也足以在不同超胞之间做趋势判断。
    """
    if epsilon <= 0:
        raise ValueError(f"介电常数必须为正，得到 {epsilon!r}")
    if cell_length_ang <= 0:
        raise ValueError(f"超胞边长必须为正，得到 {cell_length_ang!r}")
    return float(
        (charge**2) * E2_EV_ANGSTROM * madelung / (2.0 * float(epsilon) * float(cell_length_ang))
    )


# ---------------------------------------------------------------------------
# 跃迁能级
# ---------------------------------------------------------------------------


class TransitionLevel(BaseModel):
    """一对电荷态之间的跃迁能级 ``ε(q1/q2)``。"""

    model_config = ConfigDict(extra="forbid")

    charges: tuple[int, int]
    energy_ev: float = Field(description="相对体相 VBM 的费米能（eV）")
    in_gap: bool | None = Field(
        default=None, description="是否落在 [0, 带隙] 内；未给带隙时为 None"
    )
    diagnostics: list[str] = Field(default_factory=list)

    @property
    def label(self) -> str:
        q1, q2 = self.charges
        return f"({q1}/{q2})"


def transition_levels(
    results: list[DefectFormationEnergyResult],
    *,
    band_gap_ev: float | None = None,
) -> list[TransitionLevel]:
    """枚举所有电荷态组合的跃迁能级，并按能量排序。

    ``ε(q1/q2) = [E_f(q1, 0) − E_f(q2, 0)] / (q2 − q1)``：在这一点两个电荷态
    形成能相等，低于它 q1 更稳定、高于它 q2 更稳定。用 ``E_f(0)``（含 q·ΔV 与
    **已减去的** ``|E_corr|``、但不含 q·E_F）计算，所以不必先猜 E_F。
    """
    by_charge: dict[int, DefectFormationEnergyResult] = {}
    for item in results:
        if item.charge in by_charge:
            raise ValueError(f"同一电荷态 q={item.charge} 给了两份结果：无法排序/定能级")
        by_charge[item.charge] = item
    charges = sorted(by_charge)
    levels: list[TransitionLevel] = []
    for index, q1 in enumerate(charges):
        for q2 in charges[index + 1 :]:
            first = by_charge[q1]
            second = by_charge[q2]
            energy = (first.base_formation_energy_ev - second.base_formation_energy_ev) / (q2 - q1)
            diagnostics: list[str] = []
            in_gap: bool | None = None
            if band_gap_ev is not None:
                gap = float(band_gap_ev)
                in_gap = -1e-9 <= energy <= gap + 1e-9
                if not in_gap:
                    diagnostics.append(
                        f"ε=({q1}/{q2}) = {energy:.3f} eV 在 [0, {gap:.3f}] 之外："
                        "该电荷态在此带隙里不会出现（或带隙/对齐口径不一致）"
                    )
            if (
                abs(by_charge[q1].potential_alignment_ev - by_charge[q2].potential_alignment_ev)
                > 1e-6
            ):
                diagnostics.append(
                    "两个电荷态的势能对齐 ΔV 不同：跃迁能级要求它们相对**同一个**体相参考"
                    "（通常 ΔV(q) 随 q 线性变化，差得离谱说明对齐窗口取错了）"
                )
            levels.append(
                TransitionLevel(
                    charges=(q1, q2), energy_ev=energy, in_gap=in_gap, diagnostics=diagnostics
                )
            )
    levels.sort(key=lambda item: item.energy_ev)
    return levels


# ---------------------------------------------------------------------------
# 相图凸包与化学势
# ---------------------------------------------------------------------------


class PhaseEntry(BaseModel):
    """凸包上的一个相（一个已收敛计算的总能 + 成分）。"""

    model_config = ConfigDict(extra="forbid")

    label: str
    composition: dict[str, float]
    energy_ev: float = Field(description="整胞总能（eV）")
    #: 来源（run_id 等），只做追溯，不参与计算
    source: str | None = None

    @model_validator(mode="after")
    def _check(self) -> PhaseEntry:
        if not self.label.strip():
            raise ValueError("相图条目必须有 label（用于报告与分解结果）")
        object.__setattr__(
            self,
            "composition",
            _clean_composition(self.composition, where=f"相图条目 {self.label}"),
        )
        _as_energy(self.energy_ev, where=f"相图条目 {self.label}")
        return self

    @property
    def n_atoms(self) -> float:
        return sum(self.composition.values())

    @property
    def energy_per_atom_ev(self) -> float:
        return self.energy_ev / self.n_atoms


class HullEntry(BaseModel):
    """凸包上一个条目的判定结果。"""

    model_config = ConfigDict(extra="forbid")

    label: str
    composition: dict[str, float]
    energy_per_atom_ev: float
    formation_energy_per_atom_ev: float | None = None
    energy_above_hull_ev_per_atom: float | None = None
    is_stable: bool | None = None
    decomposition: dict[str, float] = Field(
        default_factory=dict, description="分解成稳定相的系数（label → 系数）"
    )
    error: str | None = None


class HullResult(BaseModel):
    """相图凸包 + 化学势窗口。"""

    model_config = ConfigDict(extra="forbid")

    entries: list[HullEntry] = Field(default_factory=list)
    stable_labels: list[str] = Field(default_factory=list)
    target: str | None = None
    target_energy_above_hull_ev_per_atom: float | None = None
    target_decomposition: dict[str, float] = Field(default_factory=dict)
    mu_bounds_ev_per_atom: dict[str, tuple[float, float]] = Field(
        default_factory=dict,
        description="目标相稳定存在时各元素化学势的**取值范围**（顶点包围盒）",
    )
    mu_vertices_ev_per_atom: list[dict[str, float]] = Field(
        default_factory=list, description="化学势多面体的顶点（每个顶点 = 一种共存条件）"
    )
    diagnostics: list[str] = Field(default_factory=list)


def phase_hull(
    entries: list[PhaseEntry],
    *,
    target: str | None = None,
) -> HullResult:
    """构造相图凸包，给出每个相的能量高于凸包与分解产物。

    ``target`` 给 label 时额外给出：目标相的能量高于凸包、它的分解产物（竞争相），
    以及"目标相稳定存在时各元素化学势的范围"——这正是缺陷/表面能需要的
    ``μ_i``（取值受"不析出竞争相"约束）。

    实现用 pymatgen 的 ``PhaseDiagram``：凸包/分解/化学势顶点都是它的成熟实现，
    自己写单纯形只会引入"顶点找错但看起来合理"的风险。
    """
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition, Element

    if len(entries) < 2:
        raise ValueError("相图至少需要两个条目（元素基态参考相也不能少）")
    labels = [entry.label for entry in entries]
    duplicated = sorted({label for label in labels if labels.count(label) > 1})
    if duplicated:
        raise ValueError(f"相图条目的 label 重复：{duplicated}（label 是报告的主键）")

    pd_entries: list[PDEntry] = []
    for entry in entries:
        composition = Composition(dict(entry.composition))
        pd_entries.append(PDEntry(composition, entry.energy_ev, name=entry.label))

    try:
        diagram = PhaseDiagram(pd_entries)
    except Exception as exc:  # pymatgen 的异常类型很杂，统一转成可读消息
        raise ValueError(
            f"构造相图失败：{type(exc).__name__}: {exc}；"
            "最常见的原因是缺少某个元素的基态参考相（每一个元素都必须有）"
        ) from exc

    by_label = {entry.label: entry for entry in entries}
    pd_by_label = {entry.name: entry for entry in pd_entries}
    hull_entries: list[HullEntry] = []
    for entry in entries:
        pd_entry = pd_by_label[entry.label]
        try:
            raw_above = diagram.get_e_above_hull(pd_entry)
        except Exception as exc:
            hull_entries.append(
                HullEntry(
                    label=entry.label,
                    composition=entry.composition,
                    energy_per_atom_ev=entry.energy_per_atom_ev,
                    error=f"能量高于凸包计算失败：{type(exc).__name__}: {exc}",
                )
            )
            continue
        if raw_above is None:  # pymatgen 在分解失败时返回 None
            hull_entries.append(
                HullEntry(
                    label=entry.label,
                    composition=entry.composition,
                    energy_per_atom_ev=entry.energy_per_atom_ev,
                    error="pymatgen 没有给出能量高于凸包（分解失败）",
                )
            )
            continue
        e_above = float(raw_above)
        try:
            formation = float(diagram.get_form_energy_per_atom(pd_entry))
        except Exception:  # pragma: no cover - 元素基态相没有形成能
            formation = None
        decomposition: dict[str, float] = {}
        if e_above > 1e-9:
            try:
                decomposition = {
                    str(getattr(item, "name", "?")): float(amount)
                    for item, amount in diagram.get_decomposition(pd_entry.composition).items()
                }
            except Exception as exc:  # pragma: no cover - pymatgen 内部失败
                decomposition = {"<分解失败>": 0.0}
                hull_entries.append(
                    HullEntry(
                        label=entry.label,
                        composition=entry.composition,
                        energy_per_atom_ev=entry.energy_per_atom_ev,
                        error=f"分解失败：{type(exc).__name__}: {exc}",
                    )
                )
                continue
        hull_entries.append(
            HullEntry(
                label=entry.label,
                composition=entry.composition,
                energy_per_atom_ev=entry.energy_per_atom_ev,
                formation_energy_per_atom_ev=formation,
                energy_above_hull_ev_per_atom=e_above,
                is_stable=e_above <= 1e-9,
                decomposition=decomposition,
            )
        )

    diagnostics: list[str] = []
    stable_labels = [item.label for item in hull_entries if item.is_stable is True]
    result = HullResult(
        entries=hull_entries,
        stable_labels=stable_labels,
        diagnostics=diagnostics,
    )

    if target is None:
        return result
    if target not in by_label:
        raise ValueError(f"target={target!r} 不在相图条目里（现有：{sorted(by_label)}）")
    target_entry = by_label[target]
    target_hull = next(item for item in hull_entries if item.label == target)
    result.target = target
    result.target_energy_above_hull_ev_per_atom = target_hull.energy_above_hull_ev_per_atom
    result.target_decomposition = dict(target_hull.decomposition)

    # 化学势：目标相稳定时才谈得上"窗口"。用每个元素轮流做相依元素（dep_elt），
    # 收集所有顶点；若目标相是亚稳的，这条路径没有意义，直接说明。
    if target_hull.is_stable is not True:
        result.diagnostics.append(
            f"目标相 {target} 高于凸包 {target_hull.energy_above_hull_ev_per_atom or 0.0:.4f} eV/atom："
            "它不会以稳定相存在，化学势窗口无定义（先核对参考相/泛函是否一致）"
        )
        return result

    composition = Composition(dict(target_entry.composition))
    vertices: list[dict[str, float]] = []
    for element in composition.elements:
        symbol = str(element)
        try:
            found = diagram.getmu_vertices_stability_phase(composition, Element(symbol))
        except Exception as exc:
            result.diagnostics.append(
                f"元素 {symbol} 的化学势顶点计算失败：{type(exc).__name__}: {exc}"
            )
            continue
        for vertex in found or []:
            mapped = {str(el): float(value) for el, value in vertex.items()}
            if not any(_same_potentials(mapped, existing) for existing in vertices):
                vertices.append(mapped)

    result.mu_vertices_ev_per_atom = vertices
    for element in composition.elements:
        symbol = str(element)
        values = [vertex[symbol] for vertex in vertices if symbol in vertex]
        if values:
            result.mu_bounds_ev_per_atom[symbol] = (min(values), max(values))
    if not vertices:
        result.diagnostics.append("没有算出任何化学势顶点：凸包数据不足（是否缺元素基态参考相？）")
    return result


def _same_potentials(left: dict[str, float], right: dict[str, float], *, tol: float = 1e-6) -> bool:
    keys = set(left) | set(right)
    return all(abs(left.get(key, 0.0) - right.get(key, 0.0)) <= tol for key in keys)


# ---------------------------------------------------------------------------
# 参考相一致性（形成能的"同口径"判据）
# ---------------------------------------------------------------------------


class CalculationSignature(BaseModel):
    """一次计算的"口径指纹"（从 OUTCAR 回显/结果库提取）。

    ``formation_energy`` 的误差几乎全来自"相与参考相口径不一致"，
    所以这些字段要逐项比对，而不是相信"都是 PBE"。

    ``elements`` 只用于 **POTCAR 哈希的可比性**：不同元素集合本来就有不同的
    PHASH（Ni 的 POTCAR 与 Al 的必然不同），拿它们互比只会产生假警报。
    """

    model_config = ConfigDict(extra="forbid")

    label: str
    encut_ev: float | None = None
    gga: str | None = None
    ismear: int | None = None
    sigma: float | None = None
    ispin: int | None = None
    nelect: float | None = None
    potcar_hash: str | None = None
    lda_u: bool | None = None
    elements: tuple[str, ...] = ()


def check_consistency(
    signatures: list[CalculationSignature],
    *,
    encut_tolerance_ev: float = 1.0,
    require_potcar_match: bool = True,
) -> list[str]:
    """逐项比对口径；返回**人话**诊断（空列表 = 一致）。

    检查项与理由：

    * ``ENCUT`` 必须完全相同：截断能不同 ⇒ 基组不同 ⇒ 总能差里有几十 meV/atom；
      容差 1 eV 是因为 OUTCAR 的回显只保留到 eV 量级，不是物理容差；
    * ``GGA`` 必须相同：混用 PBE/PBEsol/LDA 是形成能系统偏移的头号来源；
    * ``LDAU`` 必须同为开或同为关：只给氧化物加 U 是最常见的"半套口径"；
    * ``POTCAR`` 哈希必须相同（可选）：换赝势等于换了参考零点；
    * ``ISMEAR/SIGMA`` 可以不同（金属与绝缘体本就该用不同展宽），但会记一条提示——
      四面体法与高斯展宽的总能差在 meV 量级，不影响 0.05 eV 的结论。
    """
    diagnostics: list[str] = []
    if not signatures:
        return ["没有任何计算的口径指纹：无法核对参考相是否同口径（结论可信度降低）"]

    encuts = {(item.encut_ev) for item in signatures if item.encut_ev is not None}
    if len(encuts) > 1:
        spread = max(encuts) - min(encuts)
        if spread > encut_tolerance_ev:
            details = ", ".join(
                f"{item.label}={item.encut_ev:g}"
                for item in signatures
                if item.encut_ev is not None
            )
            diagnostics.append(f"ENCUT 不一致（{details}）：基组不同，总能差不可直接相减")
    ggas = {item.gga for item in signatures if item.gga}
    if len(ggas) > 1:
        diagnostics.append(f"泛函不一致：{sorted(ggas)}（形成能必须同一泛函）")
    ldau = {bool(item.lda_u) for item in signatures if item.lda_u is not None}
    if len(ldau) > 1:
        diagnostics.append("+U 开关不一致：部分相加了 U 而参考相没有，差值里是纯人为偏移")
    if require_potcar_match:
        # POTCAR 哈希只在**同一元素集合**之间可比：Ni 与 Al 的 POTCAR 本来就不一样，
        # 把它们互比会产生"每次都报错"的假警报（真实算例上撞到过）。
        grouped: dict[frozenset[str], set[str]] = {}
        for item in signatures:
            if item.potcar_hash:
                grouped.setdefault(frozenset(item.elements), set()).add(item.potcar_hash)
        mismatched = {elements: hashes for elements, hashes in grouped.items() if len(hashes) > 1}
        if mismatched:
            detail = "；".join(
                f"{sorted(elements) or '（未标注元素）'}：{len(hashes)} 种哈希"
                for elements, hashes in sorted(mismatched.items(), key=lambda kv: sorted(kv[0]))
            )
            diagnostics.append(
                f"同一元素集合的 POTCAR 哈希不一致（{detail}）：同一相在不同作业里换了赝势，"
                "等于换了能量零点"
            )
    # ISMEAR=-5（四面体法）下 SIGMA 无意义：VASP 会忽略它，拿它比"展宽是否一致"
    # 只会产生假警报（真实算例上撞到过：三个作业都是 -5，却因为 SIGMA 的默认值不同报警）
    smearings = {(item.ismear, None if item.ismear == -5 else item.sigma) for item in signatures}
    if len(smearings) > 1:
        diagnostics.append(
            "展宽设置不同（ISMEAR/SIGMA）：金属与绝缘体本就该不同，但相减前请确认"
            "同一相在不同作业里用的是同一套"
        )
    return diagnostics


__all__ = [
    "E2_EV_ANGSTROM",
    "EV_PER_ANG2_TO_J_PER_M2",
    "MADELUNG_CUBIC",
    "CalculationSignature",
    "DefectFormationEnergyResult",
    "FormationEnergyResult",
    "HullEntry",
    "HullResult",
    "PhaseEntry",
    "SurfaceEnergyResult",
    "TransitionLevel",
    "check_consistency",
    "defect_formation_energy",
    "formation_energy",
    "formula_units",
    "makov_payne_correction",
    "phase_hull",
    "surface_energy",
    "transition_levels",
]
