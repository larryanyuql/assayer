"""弹性张量分析与判据（任务 P3-03）：Voigt 多晶平均、方向杨氏模量、Born 稳定性。

本模块只做**数学与判据**：输入是 VASP 打印的 6×6 弹性矩阵（单位 GPa），输出可审查的
标量、判据与诊断。矩阵来自哪个 OUTCAR、属于哪个 run、要不要和实验对比，是 ``cli/`` 的事。

## 为什么先对称化，并把不对称度报出来

VASP 逐列算弹性常数（应力-应变拟合 / 有限差分），数值上**不保证** ``C_ij == C_ji``；
真实数据里 0.1–2 GPa 的不对称很常见。直接 ``inv(C)`` 得到的柔度取决于你信哪一半，
所以第一步是 ``(C + Cᵀ)/2``。但"悄悄改数据"会让"为什么我的 C44 和 OUTCAR 对不上"
变成无法追查的问题，因此不对称度 ``max|C_ij − C_ji|`` 必须作为字段
（:attr:`IsotropicModuli.maximum_asymmetry_gpa`）和诊断（``notes``）返回。

## 两个容易搞错的口径

1. **Voigt 顺序**：VASP 的 OUTCAR 按 ``XX YY ZZ XY YZ ZX`` 打印（行标签与列头都是这个
   顺序）。但教科书的 Voigt **编号**是 1=xx 2=yy 3=zz **4=yz 5=zx 6=xy**，即 ``C44`` 指
   ``C_yzyz``、``C66`` 指 ``C_xyxy``。本模块**保留输入顺序**（不重排，否则 ``cij_gpa``
   与 OUTCAR 对不上），所有命名判据都按**标签**取元素：``C44`` 永远是 (YZ,YZ)
   —— 在本顺序里是索引 4；``C66`` 是 (XY,XY) —— 索引 3。
   按"第 4 个对角元"去数会把 xy 切变当成 C44，对六方/四方/正交晶系会直接判错模式。
2. **工程切变**：应变的切变分量是 ``γ = 2ε``（VASP/标准 Voigt 口径），应力用 ``τ``。
   这一不对称正是"柔度矩阵相对刚度矩阵多带 c_m·c_n 缩放（c=1 正应变、c=2 切变）"的原因。
   方向杨氏模量必须用 ``f = (n1², n2², n3², n1n2, n2n3, n3n1)``（切变位置是方向余弦的
   **乘积本身**，没有 2 的因子），且顺序必须与输入矩阵的切变位置对齐。``f`` 由标签生成
   （:func:`_direction_factors`）而不是手写常量，顺序改了也不会错位。

## 三类结论的权威性

* **柔度矩阵** ``S = C⁻¹`` 只在 C **正定**时才有物理意义。非正定 ⇒ 直接
  ``ValueError`` 并提示先看稳定性判据，绝不返回 inf：``inv`` 对可逆但非正定的矩阵也能
  算出数来，那个数只是噪声。
* **稳定性**的权威判据是对称化后 C 的 6 个特征值全正（``eigvalsh``）：均匀形变下
  对任何晶系都既是必要也是充分。命名判据（C11−C12、C33(C11+C12)−2C13² 之类）只用来
  **解释失效模式**；两者结论不一致本身就说明数据可疑，用
  :attr:`MechanicalStability.agrees_with_eigenvalues` 显式化。
* **晶系**优先取结构的对称性（``SpacegroupAnalyzer``）：应变后的胞常常已经畸变，
  张量的稀疏模式在那上面会误判；只有拿不到结构时才退回张量模式。

## 与 pymatgen 交叉验证时的两个版本事实（2026.9.24 实测）

* ``pymatgen.analysis.elasticity`` 现在是 ``pymatgen.core.elasticity`` 的兼容壳；
  :class:`~pymatgen.analysis.elasticity.ElasticTensor` 仍然可导入。
* 该版本 **没有** ``youngs_modulus`` / ``poisson_ratio`` 属性（旧文档/旧代码里的名字）：
  只有 ``y_mod``（注意单位是 **Pa**，不是 GPa）、``homogeneous_poisson``、
  ``k_vrh``/``g_vrh``、``universal_anisotropy``。本模块的 ``E``/``ν`` 与
  ``y_mod/1e9``/``homogeneous_poisson`` 一致（见 ``tests/test_elastic.py``）。
* ``ElasticTensor.directional_elastic_mod`` 是 ``C_ijkl·n⁴``（**刚度**），不是
  ``1/E``；各向同性下它给 ``K+4G/3`` 而不是 ``E``。方向杨氏模量必须走柔度，
  不能拿它当参照。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

#: 公开函数的输入：来自 CLI/JSON 的嵌套序列，或调用方已构造好的 ndarray。
MatrixInput = Sequence[Sequence[float]] | NDArray[np.float64]

#: 输入矩阵的顺序：VASP OUTCAR 的行/列标签就是它。
VOIGT_LABELS: tuple[str, ...] = ("XX", "YY", "ZZ", "XY", "YZ", "ZX")

#: 教科书 Voigt 编号（1=xx 2=yy 3=zz 4=yz 5=zx 6=xy）→ 本模块的标签。
#: 命名判据一律走这张表，绝不按"第几个对角元"数（见模块 docstring 的口径 1）。
_CANONICAL: dict[int, str] = {1: "XX", 2: "YY", 3: "ZZ", 4: "YZ", 5: "ZX", 6: "XY"}

_CARTESIAN: dict[str, int] = {"X": 0, "Y": 1, "Z": 2}
_INDEX: dict[str, int] = {label: i for i, label in enumerate(VOIGT_LABELS)}

#: 特征值判定"与 0 不可区分"的量级。VASP 的弹性常数数值噪声约 0.1 GPa，
#: 所以 1e-6 GPa 以下的特征值只能算"恰好为零"，稳定判定对它非常敏感。
_EIGENVALUE_WARN_GPA = 1e-6

#: 晶系判定可接受的字符串（结构/调用方给的值都在这里）。
_VALID_SYSTEMS: frozenset[str] = frozenset(
    {
        "cubic",
        "hexagonal",
        "tetragonal",
        "orthorhombic",
        "trigonal",
        "monoclinic",
        "triclinic",
        "unknown",
    }
)

# ---------------------------------------------------------------------------
# 稀疏模式（用教科书 Voigt 编号写，读起来与教科书一致）
# ---------------------------------------------------------------------------

#: 立方 / 正交共有的 12 个必须为零的耦合项：法向↔切变、切变↔切变。
_ORTHORHOMBIC_ZEROS: tuple[tuple[int, int], ...] = (
    (1, 4),
    (1, 5),
    (1, 6),
    (2, 4),
    (2, 5),
    (2, 6),
    (3, 4),
    (3, 5),
    (3, 6),
    (4, 5),
    (4, 6),
    (5, 6),
)

_CUBIC_GROUPS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((1, 1), (2, 2), (3, 3)),
    ((1, 2), (1, 3), (2, 3)),
    ((4, 4), (5, 5), (6, 6)),
)

#: 六方（6mm）与四方（4/mmm）的弹性张量稀疏模式**完全相同**：
#: C11=C22、C13=C23、C44=C55，C33/C12/C66 独立。张量本身无法区分这两者，
#: 只能再加六方特有的关系 C66=(C11−C12)/2（三度轴导致）作为判据。
_AXIAL_GROUPS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((1, 1), (2, 2)),
    ((1, 3), (2, 3)),
    ((4, 4), (5, 5)),
)

#: 三方 -3m / 32（刚玉、方解石、Bi2Te3 这一族）的两种标准设置。
#:
#: **约束是逐项投影点群操作推出来的**（教科书 Voigt 编号 1=xx 2=yy 3=zz 4=yz 5=zx 6=xy）：
#:
#: * 3 重轴 ∥ c（z）要求 C11=C22、C13=C23、C44=C55、C66=(C11−C12)/2；
#: * 垂直于 c 的 2 重轴/镜面只会留下**一个**独立的交叉常数。
#:
#: 把 x 轴选在 2 重轴上（标准设置 A：这些是 VASP 六方胞常见的轴取向），该常数是 C14，
#: 并且必然有 C24=−C14、C56=+C14；其余交叉项 C15/C25/C46 必须为 0。
#: 绕 c 轴转 30° 得到同样合法的标准设置 B（x 垂直于 2 重轴），同一个常数改写成 C15，
#: 此时有 C25=−C15、C46=−C15，而 C14/C24/C56 必须为 0。
#:
#: 因此旧的"C46 与 C56 同时为 0"模板是错的：唯一交叉常数**必然**落在 C46/C56 之一，
#: 真实刚玉张量永远进不了那个模板（A-1）。这里只认上面两个标准设置；绕 c 轴转过
#: 其它角度（轴不贴对称方向）的张量两项族都会非零，会落到 monoclinic/triclinic
#: ——那是张量模式判据本身的局限，有结构时应以结构为准。
_TRIGONAL_ZEROS_COMMON: tuple[tuple[int, int], ...] = (
    (1, 6),
    (2, 6),
    (3, 4),
    (3, 5),
    (3, 6),
    (4, 5),
)
#: 设置 A（x ∥ 2 重轴）：C15/C25/C46 为 0，交叉常数走 C14 族。
_TRIGONAL_ZEROS_SETTING_A: tuple[tuple[int, int], ...] = (
    *_TRIGONAL_ZEROS_COMMON,
    (1, 5),
    (2, 5),
    (4, 6),
)
#: 设置 B（绕 c 轴转 30°）：C14/C24/C56 为 0，交叉常数走 C15 族。
_TRIGONAL_ZEROS_SETTING_B: tuple[tuple[int, int], ...] = (
    *_TRIGONAL_ZEROS_COMMON,
    (1, 4),
    (2, 4),
    (5, 6),
)
_TRIGONAL_GROUPS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((1, 1), (2, 2)),
    ((1, 3), (2, 3)),
    ((4, 4), (5, 5)),
)

#: 单斜的三个标准设置（唯一轴 = b / c / a）：13 个独立常数 ⇒ 8 个耦合项为零。
_MONOCLINIC_B_ZEROS: tuple[tuple[int, int], ...] = (
    (1, 4),
    (1, 6),
    (2, 4),
    (2, 6),
    (3, 4),
    (3, 6),
    (4, 5),
    (5, 6),
)
_MONOCLINIC_C_ZEROS: tuple[tuple[int, int], ...] = (
    (1, 4),
    (1, 5),
    (2, 4),
    (2, 5),
    (3, 4),
    (3, 5),
    (4, 6),
    (5, 6),
)
#: 唯一轴 a 的 8 个零项（A-2）。2 重轴 ∥ x 的操作 (x,y,z)→(x,−y,−z) 让
#: 含奇数个 x 分量的耦合项为 0：(1,5)(1,6)(2,5)(2,6)(3,5)(3,6)(4,5)(4,6)；
#: 允许非零的交叉项是 C14、C24、C34、C56（与 b/c 两套的坐标轮换一致：
#: 唯一轴 b 用 (1,4)(1,6)(2,4)(2,6)(3,4)(3,6)(4,5)(5,6)，
#: 唯一轴 c 用 (1,4)(1,5)(2,4)(2,5)(3,4)(3,5)(4,6)(5,6)）。
_MONOCLINIC_A_ZEROS: tuple[tuple[int, int], ...] = (
    (1, 5),
    (1, 6),
    (2, 5),
    (2, 6),
    (3, 5),
    (3, 6),
    (4, 5),
    (4, 6),
)

#: 默认的球面扫描网格：91×181 ≈ 1.6 万个方向，对立方/六方的极值足够。
_DEFAULT_N_THETA = 91
_DEFAULT_N_PHI = 181


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------


class StabilityCriterion(BaseModel):
    """一条 Born 判据（命名判据），带它对应的物理失效模式。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(description="判据表达式，如 'C11 - C12 > 0'")
    value: float = Field(description="表达式左边的数值（单位随判据：GPa、GPa² 或 GPa³）")
    threshold: float = Field(description="右边（本模块里都是 0）")
    passed: bool = Field(description="value > threshold")
    description: str = Field(description="不满足时对应的物理失效模式（给报告用）")


class MechanicalStability(BaseModel):
    """力学稳定性（Born 判据）的结论。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stable: bool = Field(description="特征值判据：对称化后 C 的 6 个特征值是否全正")
    crystal_system: str
    criteria: tuple[StabilityCriterion, ...] = Field(
        default=(), description="命名判据；晶系未实现时为空的 tuple"
    )
    eigenvalues: tuple[float, ...] = Field(description="6 个特征值，升序（GPa）")
    eigenvalue_stable: bool = Field(description="特征值判据的结论")
    agrees_with_eigenvalues: bool = Field(
        description="命名判据（全部通过）与特征值判据（全正）是否同结论；无命名判据时为 True"
    )
    notes: tuple[str, ...] = ()


class IsotropicModuli(BaseModel):
    """Voigt-Reuss-Hill 多晶平均（对任意对称性都成立）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bulk_voigt: float
    bulk_reuss: float
    bulk_hill: float
    shear_voigt: float
    shear_reuss: float
    shear_hill: float
    youngs_modulus_hill: float
    poisson_ratio_hill: float
    pugh_ratio: float = Field(description="G_hill / B_hill（Pugh 判据用；约 0.57 是韧脆经验分界）")
    universal_anisotropy: float = Field(
        description="A^U = 5·G_V/G_R + B_V/B_R − 6；0 = 完全各向同性"
    )
    maximum_asymmetry_gpa: float = Field(
        description="输入矩阵的 max|C_ij − C_ji|（GPa）：对称化之前的不对称度，必须报出来"
    )


class ElasticAnalysis(BaseModel):
    """一次弹性分析的全部可审查结论。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cij_gpa: tuple[tuple[float, ...], ...] = Field(description="对称化后的 6×6（GPa，VASP 顺序）")
    compliance_gpa_inv: tuple[tuple[float, ...], ...] = Field(
        description="柔度矩阵 S = C⁻¹（1/GPa）"
    )
    isotropic: IsotropicModuli
    stability: MechanicalStability
    youngs_modulus_min: float = Field(description="球面网格扫描到的最小方向杨氏模量（GPa）")
    youngs_modulus_max: float = Field(description="球面网格扫描到的最大方向杨氏模量（GPa）")
    youngs_modulus_anisotropy_ratio: float = Field(description="E_max / E_min")
    notes: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# 输入校验与小工具
# ---------------------------------------------------------------------------


def _as_matrix(cij: MatrixInput) -> NDArray[np.float64]:
    """把输入变成 6×6 的 float 数组；形状/非有限值一律给可读的 ``ValueError``。"""
    try:
        matrix = np.asarray(cij, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"弹性矩阵必须是 6×6 的数值矩阵（单位 GPa）：{exc}") from exc
    if matrix.shape != (6, 6):
        raise ValueError(
            f"弹性矩阵必须是 6×6（Voigt 顺序 {' '.join(VOIGT_LABELS)}），"
            f"得到形状 {matrix.shape}。VASP 的 OUTCAR 里是 "
            "'TOTAL ELASTIC MODULI (kBar)' 下面 6 行×6 列，单位 kBar，需先换算成 GPa"
        )
    if not np.all(np.isfinite(matrix)):
        row, column = (int(v) for v in np.argwhere(~np.isfinite(matrix))[0])
        raise ValueError(
            f"弹性矩阵含 NaN/inf（首处为第 {row + 1} 行第 {column + 1} 列）："
            "作业可能没结束或解析错位，先别做任何求逆/判据"
        )
    return matrix


def _symmetrized(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """``(C + Cᵀ)/2``。VASP 不做对称化，而柔度、特征值都要求对称矩阵。"""
    return 0.5 * (matrix + matrix.T)


def _component(matrix: NDArray[np.float64], a: int, b: int) -> float:
    """按**教科书 Voigt 编号**取矩阵元：``_component(c, 1, 2)`` 就是 C12。

    这是防"按位置数 C44"的关键：编号到标签的映射只在这一个地方发生。
    """
    return float(matrix[_INDEX[_CANONICAL[a]], _INDEX[_CANONICAL[b]]])


def _direction_factors(unit: NDArray[np.float64]) -> NDArray[np.float64]:
    """``f_m = n_i·n_j``（m 的标签是 (ij)），用于 ``1/E(n) = fᵀ S f``。

    切变位置是方向余弦的乘积**本身**，没有 2：工程切变 ``γ=2ε`` 的 2 已经被柔度矩阵
    相对刚度矩阵多出的 ``c_m·c_n`` 缩放吸收（c=1 正应变、c=2 切变）。
    按标签生成而不是写死顺序，是为了让 ``VOIGT_LABELS`` 成为唯一的顺序真源。
    """
    factors = np.empty(6, dtype=float)
    for m, label in enumerate(VOIGT_LABELS):
        factors[m] = unit[_CARTESIAN[label[0]]] * unit[_CARTESIAN[label[1]]]
    return factors


def _unit_direction(direction: Sequence[float]) -> NDArray[np.float64]:
    """归一化晶向；零向量/非有限值/长度不对一律 ``ValueError``。"""
    vector = np.asarray(direction, dtype=float)
    if vector.shape != (3,):
        raise ValueError(f"方向必须是 3 个分量，得到形状 {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"方向分量必须是有限数，得到 {tuple(direction)!r}")
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise ValueError("方向不能是零向量：零向量没有定义晶向，E(n) 无意义")
    return vector / norm


def _compliance(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """``S = C⁻¹``；C 非正定 ⇒ ``ValueError``（先看稳定性判据，不求逆）。

    非正定但可逆的矩阵是存在的（例如 C44<0），``inv`` 会给出"看起来正常"的数字；
    那种数字没有物理意义，而且会让后面的 E/ν 全是错的，所以这里显式拦住。
    """
    eigenvalues = np.linalg.eigvalsh(matrix)
    smallest = float(eigenvalues[0])
    if smallest <= 0.0:
        raise ValueError(
            f"弹性矩阵不是正定的（最小特征值 {smallest:.6g} GPa），柔度矩阵 C⁻¹ 不存在："
            "先看稳定性判据（mechanical_stability）确认是哪个形变模式失稳，"
            "不要对非正定矩阵求逆——逆矩阵的数值没有物理意义"
        )
    try:
        return np.asarray(np.linalg.inv(matrix), dtype=np.float64)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - 正定矩阵不该走到这里
        raise ValueError(
            f"柔度矩阵求逆失败：{type(exc).__name__}: {exc}；先检查稳定性判据与矩阵数值"
        ) from exc


# ---------------------------------------------------------------------------
# 晶系判定
# ---------------------------------------------------------------------------


def crystal_system_of(structure: Any) -> str | None:
    """用结构的空间群判定晶系；失败/未知返回 ``None``。

    为什么不从张量模式判：应变后的胞（尤其是弹性常数拟合用的那几个畸变胞）常常
    已经丢了对称性，``SpacegroupAnalyzer`` 在那上面也可能给出更低对称的结果；
    但**结构**仍然是比 6×6 稀疏模式更可靠的证据，所以优先用它。
    """
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        system = SpacegroupAnalyzer(structure).get_crystal_system()
    except Exception:
        # pymatgen 的异常类型很杂（None、假结构、对称性搜索失败……），统一转成 None
        return None
    if not isinstance(system, str) or not system.strip():
        return None
    name = system.strip().lower()
    return name if name in _VALID_SYSTEMS else None


def _pattern_matches(
    matrix: NDArray[np.float64],
    zeros: tuple[tuple[int, int], ...],
    groups: tuple[tuple[tuple[int, int], ...], ...],
    tolerance: float,
) -> bool:
    """稀疏模式匹配：``zeros`` 里的项都接近 0，``groups`` 内各组都相等（都在容差内）。"""
    if any(abs(_component(matrix, a, b)) > tolerance for a, b in zeros):
        return False
    for group in groups:
        values = [_component(matrix, a, b) for a, b in group]
        if max(values) - min(values) > tolerance:
            return False
    return True


def _matches_trigonal(matrix: NDArray[np.float64], tolerance: float) -> bool:
    """-3m/32 的稀疏模式（A-1）：唯一交叉常数落在设置 A 的 C14 族或设置 B 的 C15 族。

    两个设置是同一族晶体绕 c 轴转 30° 的两种标准取向（推导见
    ``_TRIGONAL_ZEROS_COMMON`` 的注释）。设置 A 的符号关系 C24=−C14、C56=C14 与
    设置 B 的 C25=−C15、C46=−C15 都是点群不变量——C14 的符号约定（Wachtman 的
    −23.5 与某些文献的 +22.5）不影响判定。
    """
    c11 = _component(matrix, 1, 1)
    c12 = _component(matrix, 1, 2)
    c66 = _component(matrix, 6, 6)
    if abs(c66 - 0.5 * (c11 - c12)) > tolerance:
        return False
    if _pattern_matches(matrix, _TRIGONAL_ZEROS_SETTING_A, _TRIGONAL_GROUPS, tolerance):
        c14 = _component(matrix, 1, 4)
        c24 = _component(matrix, 2, 4)
        c56 = _component(matrix, 5, 6)
        if max(abs(c24 + c14), abs(c56 - c14)) <= tolerance:
            return True
    if _pattern_matches(matrix, _TRIGONAL_ZEROS_SETTING_B, _TRIGONAL_GROUPS, tolerance):
        c15 = _component(matrix, 1, 5)
        c25 = _component(matrix, 2, 5)
        c46 = _component(matrix, 4, 6)
        if max(abs(c25 + c15), abs(c46 + c15)) <= tolerance:
            return True
    return False


def crystal_system_from_tensor(cij: MatrixInput, *, tolerance_gpa: float = 1.0) -> str | None:
    """由 6×6 的**稀疏模式**推断晶系；完全退化（近零矩阵）时返回 ``None``。

    规则（顺序即优先级，先高对称后低对称；容差 ``tolerance_gpa`` 是**绝对** GPa，
    为零项与相等项共用）：

    ================  ==================================================================
    判据              规则
    ================  ==================================================================
    cubic             C11=C22=C33、C12=C13=C23、C44=C55=C66，其余 12 个耦合项为 0
    hexagonal         轴向模式（C11=C22、C13=C23、C44=C55，其余 12 项为 0）**且**
                      C66=(C11−C12)/2（三度轴的必然结果）
    tetragonal        轴向模式但 C66 关系不成立（4/mmm 的 C66 独立）
    orthorhombic      只有 C11 C22 C33 C12 C13 C23 C44 C55 C66 非零
    trigonal          -3m/32 标准设置之一（见下面的口径说明）：C11=C22、C13=C23、
                      C44=C55、C66=(C11−C12)/2，唯一交叉常数在 C14 族
                      （C24=−C14、C56=C14）或 C15 族（C25=−C15、C46=−C15）
    monoclinic        唯一轴 b/c/a 三个标准设置之一（各 8 项为 0）
    triclinic         兜底：没有可识别的零/相等模式
    ================  ==================================================================

    已知局限（宁可说清楚也不假装能判）：

    * 六方与四方的张量稀疏模式**完全相同**，只能靠 C66 关系区分；真实六方数据的
      C66 若因数值噪声超出容差，会被判成 tetragonal —— 此时请传 ``structure``
      或用 ``crystal_system=`` 显式指定。
    * 三方模板只认两个标准设置：x 沿 2 重轴（C14 族）或绕 c 轴转 30°（C15 族）。
      真实张量若因输入胞的取向落在两者之间（两个族同时非零），会退到
      monoclinic/triclinic——这是 6×6 稀疏模式的固有局限，判据本身仍走特征值，
      不影响稳定性结论；有结构时优先用结构。
    * 应变后的胞上张量模式会失真，**优先用结构**。
    """
    tolerance = float(tolerance_gpa)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(f"tolerance_gpa 必须是有限的非负数，得到 {tolerance_gpa!r}")
    matrix = _symmetrized(_as_matrix(cij))
    if float(np.max(np.abs(matrix))) <= tolerance:
        # 全零矩阵没有"模式"可言：返回 None 让调用方按 unknown 处理，而不是瞎猜 triclinic
        return None

    if _pattern_matches(matrix, _ORTHORHOMBIC_ZEROS, _CUBIC_GROUPS, tolerance):
        return "cubic"
    if _pattern_matches(matrix, _ORTHORHOMBIC_ZEROS, _AXIAL_GROUPS, tolerance):
        c11 = _component(matrix, 1, 1)
        c12 = _component(matrix, 1, 2)
        c66 = _component(matrix, 6, 6)
        return "hexagonal" if abs(c66 - 0.5 * (c11 - c12)) <= tolerance else "tetragonal"
    if _pattern_matches(matrix, _ORTHORHOMBIC_ZEROS, (), tolerance):
        return "orthorhombic"
    if _matches_trigonal(matrix, tolerance):
        return "trigonal"
    if _pattern_matches(matrix, _MONOCLINIC_B_ZEROS, (), tolerance):
        return "monoclinic"
    if _pattern_matches(matrix, _MONOCLINIC_C_ZEROS, (), tolerance):
        return "monoclinic"
    if _pattern_matches(matrix, _MONOCLINIC_A_ZEROS, (), tolerance):
        return "monoclinic"
    return "triclinic"


def _resolve_system(
    crystal_system: str | None,
    structure: Any | None,
    matrix: NDArray[np.float64],
) -> tuple[str, list[str]]:
    """决定用哪个晶系（调用方 > 结构 > 张量模式），并给出来源说明与可疑之处。"""
    inferred = crystal_system_from_tensor(matrix)
    notes: list[str] = []

    if crystal_system is not None:
        name = crystal_system.strip().lower()
        if name not in _VALID_SYSTEMS:
            raise ValueError(f"未知晶系 {crystal_system!r}：可选 {sorted(_VALID_SYSTEMS)}")
        notes.append(f"晶系由调用方指定为 {name}（优先于结构与张量模式）")
        if inferred is not None and name != "unknown" and inferred != name:
            notes.append(
                f"张量稀疏模式看起来像 {inferred}，但按调用方指定的 {name} 处理："
                "应变后的胞上张量模式会失真，以调用方为准"
            )
        return name, notes

    if structure is not None:
        detected = crystal_system_of(structure)
        if detected is not None:
            notes.append(f"晶系由结构对称性判定为 {detected}（优先于张量稀疏模式）")
            if inferred is not None and detected != "unknown" and inferred != detected:
                notes.append(
                    f"张量稀疏模式看起来像 {inferred}，与结构的 {detected} 不同："
                    "以结构为准（应变后的胞会丢对称性）"
                )
            return detected, notes
        notes.append(
            "结构对称性判定失败（SpacegroupAnalyzer 抛异常或返回未知晶系），退回张量稀疏模式"
        )

    if inferred is None:
        notes.append("晶系未知：张量近零、也没有结构可依据，只能用特征值判据（对任何晶系都成立）")
        return "unknown", notes
    notes.append(
        f"晶系由张量稀疏模式推断为 {inferred}（默认容差 1.0 GPa）："
        "建议传入 structure，避免应变后胞的误判"
    )
    if inferred == "triclinic":
        notes.append(
            "张量稀疏模式没有匹配任何高对称模板，按 triclinic 兜底："
            "只有特征值判据（均匀形变下必要且充分），没有紧凑的命名判据"
        )
    return inferred, notes


# ---------------------------------------------------------------------------
# 稳定性（Born 判据）
# ---------------------------------------------------------------------------


def _criterion(name: str, value: float, description: str) -> StabilityCriterion:
    return StabilityCriterion(
        name=name,
        value=float(value),
        threshold=0.0,
        passed=bool(value > 0.0),
        description=description,
    )


def _named_criteria(
    matrix: NDArray[np.float64], crystal_system: str
) -> tuple[StabilityCriterion, ...]:
    """该晶系的紧凑 Born 判据；未实现的晶系返回空 tuple（只走特征值判据）。

    这些判据都写在同一组弹性常数上，所以不满足它们时能直接说出**哪个形变模式**
    失稳（体积坍缩、基面剪切、c 轴耦合……），这是纯特征值判据给不了的信息。
    """
    if crystal_system == "cubic":
        c11 = _component(matrix, 1, 1)
        c12 = _component(matrix, 1, 2)
        c44 = _component(matrix, 4, 4)
        return (
            _criterion(
                "C11 - C12 > 0",
                c11 - c12,
                "立方晶系 {110}⟨1-10⟩ 切变软化：C11 ≤ C12 时该切变模量降到 0 或变负，"
                "晶体沿 ⟨110⟩ 自发切变",
            ),
            _criterion(
                "C11 + 2 C12 > 0",
                c11 + 2.0 * c12,
                "体积模量为负：均匀压缩下能量下降，晶格坍缩（B = (C11+2C12)/3）",
            ),
            _criterion(
                "C44 > 0",
                c44,
                "{100}⟨010⟩ 切变软化：对 (001)[100] 切变没有（或负）阻力",
            ),
        )
    if crystal_system in ("hexagonal", "tetragonal"):
        c11 = _component(matrix, 1, 1)
        c12 = _component(matrix, 1, 2)
        c13 = _component(matrix, 1, 3)
        c33 = _component(matrix, 3, 3)
        c44 = _component(matrix, 4, 4)
        c66 = _component(matrix, 6, 6)
        criteria = [
            _criterion(
                "C11 - |C12| > 0",
                c11 - abs(c12),
                "基面内剪切失稳：C11 ≤ |C12| 时 C66=(C11−C12)/2 变负，基面自发切变",
            ),
            _criterion(
                "C33 (C11 + C12) - 2 C13² > 0",
                c33 * (c11 + c12) - 2.0 * c13 * c13,
                "c 轴与基面的耦合失稳：沿 c 的压缩与基面应变组合后能量下降"
                "（等价于 (C11+C12)C33 > 2C13²）",
            ),
            _criterion("C44 > 0", c44, "柱面 {10-10}⟨11-20⟩ 切变软化（沿 c 的横向切变）"),
            _criterion("C66 > 0", c66, "基面内 {0001}⟨11-20⟩ 切变软化"),
        ]
        if crystal_system == "tetragonal":
            criteria.append(
                _criterion(
                    "C11 - C12 > 0",
                    c11 - c12,
                    "四方晶系基面内切变失稳（4/mmm 下 C66 独立，这条与 C11>|C12| 不是同一件事）",
                )
            )
        return tuple(criteria)
    if crystal_system == "orthorhombic":
        c11 = _component(matrix, 1, 1)
        c22 = _component(matrix, 2, 2)
        c33 = _component(matrix, 3, 3)
        c12 = _component(matrix, 1, 2)
        c13 = _component(matrix, 1, 3)
        c23 = _component(matrix, 2, 3)
        c44 = _component(matrix, 4, 4)
        c55 = _component(matrix, 5, 5)
        c66 = _component(matrix, 6, 6)
        return (
            _criterion("C11 > 0", c11, "a 轴单轴压缩失稳：沿 a 的刚度变负"),
            _criterion("C22 > 0", c22, "b 轴单轴压缩失稳：沿 b 的刚度变负"),
            _criterion("C33 > 0", c33, "c 轴单轴压缩失稳：沿 c 的刚度变负"),
            _criterion("C44 > 0", c44, "(010)[001] 切变软化（yz 切变）"),
            _criterion("C55 > 0", c55, "(001)[010] 切变软化（zx 切变）"),
            _criterion("C66 > 0", c66, "(100)[010] 切变软化（xy 切变）"),
            _criterion(
                "C11·C22 - C12² > 0",
                c11 * c22 - c12 * c12,
                "基面内双轴压缩/剪切的耦合失稳：ab 面内 2×2 主子式 ≤ 0（泊松耦合过强）",
            ),
            _criterion(
                "C11·C33 - C13² > 0",
                c11 * c33 - c13 * c13,
                "ac 面内的双轴耦合失稳：C13 过大时沿 a 压缩会伴随 c 向膨胀而失稳",
            ),
            _criterion(
                "C22·C33 - C23² > 0",
                c22 * c33 - c23 * c23,
                "bc 面内的双轴耦合失稳：C23 过大时沿 b/c 的组合形变自发",
            ),
            _criterion(
                "C11·C22·C33 + 2·C12·C13·C23 - C11·C23² - C22·C13² - C33·C12² > 0",
                c11 * c22 * c33
                + 2.0 * c12 * c13 * c23
                - c11 * c23 * c23
                - c22 * c13 * c13
                - c33 * c12 * c12,
                "三轴同时形变的体积项为负：三个正应变方向一起压缩时能量下降（det ≤ 0）",
            ),
        )
    return ()


def mechanical_stability(
    cij: MatrixInput,
    *,
    crystal_system: str | None = None,
    structure: Any | None = None,
) -> MechanicalStability:
    """Born 判据：特征值（权威）+ 该晶系的命名判据（解释失效模式）。

    ``stable`` **只**由特征值判据决定（均匀形变下必要且充分）；命名判据只用来
    说清"哪个模式坏了"。两者不一致（``agrees_with_eigenvalues=False``）时记 note：
    那通常意味着容差边界、数值噪声，或者张量被别的口径改过，是值得追的信号。
    """
    raw = _as_matrix(cij)
    matrix = _symmetrized(raw)
    asymmetry = float(np.max(np.abs(raw - raw.T)))
    system, system_notes = _resolve_system(crystal_system, structure, matrix)

    eigenvalues = np.linalg.eigvalsh(matrix)
    eigenvalue_stable = bool(np.all(eigenvalues > 0.0))
    criteria = _named_criteria(matrix, system)

    notes: list[str] = [
        f"输入矩阵最大不对称度 max|C_ij − C_ji| = {asymmetry:.3f} GPa："
        "已用 (C+Cᵀ)/2 做判据（VASP 不做对称化，这不是错误数据）",
        *system_notes,
    ]

    if criteria:
        named_stable = all(item.passed for item in criteria)
        agrees = named_stable == eigenvalue_stable
        if not agrees:
            failed = [item.name for item in criteria if not item.passed]
            notes.append(
                f"命名判据结论（{'全部通过' if named_stable else '有失败'}）与特征值判据"
                f"（{'全正' if eigenvalue_stable else '非全正'}）不一致"
                f"（失败项：{failed or '无'}）：可能是容差边界/数值噪声，"
                "也可能矩阵被别的口径改过；结论以特征值为准，但这条值得追"
            )
    else:
        agrees = True
        if system == "unknown":
            notes.append("晶系未知：只用特征值判据（对任何晶系都必要且充分）")
        else:
            notes.append(f"未实现 {system} 的紧凑判据：只用特征值判据（均匀形变下必要且充分）")

    smallest = float(eigenvalues[0])
    if abs(smallest) < _EIGENVALUE_WARN_GPA:
        notes.append(
            f"最小特征值 {smallest:.3e} GPa 与 0 不可区分：稳定判定对数值噪声非常敏感，"
            f"VASP 弹性常数的误差约 0.1 GPa，请当作'临界'处理"
        )

    return MechanicalStability(
        stable=eigenvalue_stable,
        crystal_system=system,
        criteria=criteria,
        eigenvalues=tuple(float(value) for value in eigenvalues),
        eigenvalue_stable=eigenvalue_stable,
        agrees_with_eigenvalues=agrees,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# 多晶平均（Voigt / Reuss / Hill）
# ---------------------------------------------------------------------------


def _isotropic_from(
    matrix: NDArray[np.float64], compliance: NDArray[np.float64], asymmetry: float
) -> IsotropicModuli:
    """由对称化 C 与 S 算 Voigt/Reuss/Hill 平均（公式见模块文档）。"""
    c = matrix
    s = compliance
    # 前三个对角元在任何 Voigt 顺序下都是 XX/YY/ZZ，切变块的对角元都在后三个位置，
    # 所以这几个平均对切变分量的排列不敏感。
    bulk_voigt = (c[0, 0] + c[1, 1] + c[2, 2] + 2.0 * (c[0, 1] + c[0, 2] + c[1, 2])) / 9.0
    shear_voigt = (
        c[0, 0]
        + c[1, 1]
        + c[2, 2]
        - (c[0, 1] + c[0, 2] + c[1, 2])
        + 3.0 * (c[3, 3] + c[4, 4] + c[5, 5])
    ) / 15.0

    normal_sum = s[0, 0] + s[1, 1] + s[2, 2]
    coupling_sum = s[0, 1] + s[0, 2] + s[1, 2]
    shear_sum = s[3, 3] + s[4, 4] + s[5, 5]

    bulk_denominator = normal_sum + 2.0 * coupling_sum
    if bulk_denominator <= 0.0:
        raise ValueError(
            f"Reuss 体积模量的分母 S11+S22+S33+2(S12+S13+S23) = {bulk_denominator:.6g} ≤ 0："
            "柔度矩阵不正定（C 虽可逆但非正定），先看稳定性判据"
        )
    bulk_reuss = 1.0 / bulk_denominator

    shear_denominator = 4.0 * normal_sum - 4.0 * coupling_sum + 3.0 * shear_sum
    if shear_denominator <= 0.0:
        raise ValueError(
            f"Reuss 剪切模量的分母 {shear_denominator:.6g} ≤ 0：柔度矩阵不正定，先看稳定性判据"
        )
    shear_reuss = 15.0 / shear_denominator

    bulk_hill = 0.5 * (bulk_voigt + bulk_reuss)
    shear_hill = 0.5 * (shear_voigt + shear_reuss)
    if bulk_hill <= 0.0 or shear_hill <= 0.0:
        raise ValueError(
            f"Hill 平均给出 B={bulk_hill:.6g} GPa、G={shear_hill:.6g} GPa："
            "非正的弹性模量没有物理意义，先看稳定性判据"
        )
    if bulk_reuss <= 0.0 or shear_reuss <= 0.0:  # pragma: no cover - 防御性
        raise ValueError("Reuss 平均给出非正模量：柔度矩阵不正定，先看稳定性判据")

    youngs = 9.0 * bulk_hill * shear_hill / (3.0 * bulk_hill + shear_hill)
    poisson = (3.0 * bulk_hill - 2.0 * shear_hill) / (2.0 * (3.0 * bulk_hill + shear_hill))
    anisotropy = 5.0 * shear_voigt / shear_reuss + bulk_voigt / bulk_reuss - 6.0

    return IsotropicModuli(
        bulk_voigt=float(bulk_voigt),
        bulk_reuss=float(bulk_reuss),
        bulk_hill=float(bulk_hill),
        shear_voigt=float(shear_voigt),
        shear_reuss=float(shear_reuss),
        shear_hill=float(shear_hill),
        youngs_modulus_hill=float(youngs),
        poisson_ratio_hill=float(poisson),
        pugh_ratio=float(shear_hill / bulk_hill),
        universal_anisotropy=float(anisotropy),
        maximum_asymmetry_gpa=float(asymmetry),
    )


def isotropic_moduli(cij: MatrixInput) -> IsotropicModuli:
    """Voigt-Reuss-Hill 多晶平均（GPa）；C 非正定 ⇒ ``ValueError``。"""
    raw = _as_matrix(cij)
    matrix = _symmetrized(raw)
    asymmetry = float(np.max(np.abs(raw - raw.T)))
    return _isotropic_from(matrix, _compliance(matrix), asymmetry)


def compliance_matrix(cij: MatrixInput) -> NDArray[np.float64]:
    """对称化后的柔度矩阵 ``S = C⁻¹``（1/GPa）；C 非正定 ⇒ ``ValueError``。"""
    return _compliance(_symmetrized(_as_matrix(cij)))


def symmetrized_matrix(cij: MatrixInput) -> tuple[tuple[float, ...], ...]:
    """``(C + Cᵀ)/2``（GPa，VASP 顺序）——**给不需要求逆的场合**用。

    为什么单独暴露它：力学不稳定的相不能求柔度（``elastic_analysis`` 会抛），
    但报告仍然要打出那张对称化后的 C 表；让调用方自己写 ``(C+Cᵀ)/2``
    就等于把"什么算对称化"这件事复制到 CLI 里。
    """
    matrix = _symmetrized(_as_matrix(cij))
    return tuple(tuple(float(value) for value in row) for row in matrix)


# ---------------------------------------------------------------------------
# 方向杨氏模量
# ---------------------------------------------------------------------------


def _youngs_from_compliance(compliance: NDArray[np.float64], unit: NDArray[np.float64]) -> float:
    """``1/E(n) = f(n)ᵀ S f(n)``。"""
    factors = _direction_factors(unit)
    inverse = float(factors @ compliance @ factors)
    if inverse <= 0.0:
        raise ValueError(
            f"该方向的 1/E = {inverse:.6g} 1/GPa 非正：柔度矩阵不正定（C 非正定），"
            "方向杨氏模量无定义；先看稳定性判据"
        )
    return 1.0 / inverse


def youngs_modulus_direction(cij: MatrixInput, direction: tuple[float, float, float]) -> float:
    """沿 ``direction`` 的杨氏模量（GPa）；方向内部归一化，零向量报错。

    用的是**柔度**：``1/E(n) = S_ijkl·n_i n_j n_k n_l = fᵀ S f``，
    ``f = (n1², n2², n3², n1n2, n2n3, n3n1)``（顺序与 :data:`VOIGT_LABELS` 对齐，
    切变位置没有 2 的因子）。各向同性极限下它在任何方向都给出同一个 E，
    ``tests/test_elastic.py`` 用这一点当自检。
    """
    compliance = _compliance(_symmetrized(_as_matrix(cij)))
    return _youngs_from_compliance(compliance, _unit_direction(direction))


def _extrema_from_compliance(
    compliance: NDArray[np.float64], n_theta: int, n_phi: int
) -> tuple[float, float, tuple[float, float, float], tuple[float, float, float]]:
    """球面网格扫描 (θ, φ)，返回 (E_min, E_max, 方向_min, 方向_max)。

    为什么用扫描而不是解析极值：解析解要解 3×3 特征值问题并逐分支讨论，容易在
    简并（立方/六方的高对称方向）上出错；网格扫描的误差是**已知的**（角度步长），
    并且对任何对称性都跑得通。默认 91×181 ≈ 1.6 万个方向。
    """
    if n_theta < 2:
        raise ValueError(f"n_theta 至少为 2（否则扫不到两极），得到 {n_theta!r}")
    if n_phi < 3:
        raise ValueError(f"n_phi 至少为 3（否则绕不全一圈），得到 {n_phi!r}")

    theta = np.linspace(0.0, np.pi, n_theta)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    sin_theta = np.sin(theta)[:, None]
    x = sin_theta * np.cos(phi)[None, :]
    y = sin_theta * np.sin(phi)[None, :]
    z = np.broadcast_to(np.cos(theta)[:, None], x.shape)

    components = {
        "XX": x * x,
        "YY": y * y,
        "ZZ": z * z,
        "XY": x * y,
        "YZ": y * z,
        "ZX": z * x,
    }
    factors = np.stack([components[label] for label in VOIGT_LABELS], axis=-1)
    inverse = np.einsum("...m,mn,...n->...", factors, compliance, factors)
    if np.any(inverse <= 0.0):
        raise ValueError("扫描中出现 1/E ≤ 0：柔度矩阵不正定（C 非正定），先看稳定性判据")

    modulus = 1.0 / inverse
    min_row, min_column = (
        int(value) for value in np.unravel_index(int(np.argmin(modulus)), modulus.shape)
    )
    max_row, max_column = (
        int(value) for value in np.unravel_index(int(np.argmax(modulus)), modulus.shape)
    )

    def direction_at(index: tuple[int, int]) -> tuple[float, float, float]:
        vector = np.array([x[index], y[index], z[index]])
        unit = vector / np.linalg.norm(vector)
        return (float(unit[0]), float(unit[1]), float(unit[2]))

    return (
        float(modulus[min_row, min_column]),
        float(modulus[max_row, max_column]),
        direction_at((min_row, min_column)),
        direction_at((max_row, max_column)),
    )


def directional_youngs_extrema(
    cij: MatrixInput,
    *,
    n_theta: int = _DEFAULT_N_THETA,
    n_phi: int = _DEFAULT_N_PHI,
) -> tuple[float, float, tuple[float, float, float], tuple[float, float, float]]:
    """球面网格扫描方向杨氏模量的极值：``(E_min, E_max, 方向_min, 方向_max)``。

    方向是归一化的笛卡尔单位向量；分辨率由 ``n_theta``/``n_phi`` 决定，报告里
    最好连网格一起写，否则"极值"复现不出来。
    """
    compliance = _compliance(_symmetrized(_as_matrix(cij)))
    return _extrema_from_compliance(compliance, int(n_theta), int(n_phi))


# ---------------------------------------------------------------------------
# 顶层入口
# ---------------------------------------------------------------------------


def elastic_analysis(
    cij: MatrixInput,
    *,
    crystal_system: str | None = None,
    structure: Any | None = None,
) -> ElasticAnalysis:
    """一次算完：对称化、稳定性、Voigt-Reuss-Hill 平均、方向杨氏模量极值。

    ``crystal_system`` 优先于 ``structure``（便于测试与"我知道它是什么"的场景）；
    ``structure`` 优先于张量稀疏模式。

    **C 非正定 ⇒ ``ValueError``**（柔度不存在，E/ν 全都无定义）。想报告"不稳定 +
    哪个模式坏了"的情形，先调 :func:`mechanical_stability`——它不求逆，能给出
    特征值与逐条判据；这也是 CLI 应该走的顺序。
    """
    raw = _as_matrix(cij)
    matrix = _symmetrized(raw)
    asymmetry = float(np.max(np.abs(raw - raw.T)))
    stability = mechanical_stability(raw, crystal_system=crystal_system, structure=structure)
    compliance = _compliance(matrix)  # 非正定在这里抛 ValueError（消息提示先看稳定性）
    isotropic = _isotropic_from(matrix, compliance, asymmetry)

    e_min, e_max, direction_min, direction_max = _extrema_from_compliance(
        compliance, _DEFAULT_N_THETA, _DEFAULT_N_PHI
    )

    notes: list[str] = [
        f"输入矩阵最大不对称度 max|C_ij − C_ji| = {asymmetry:.3f} GPa；"
        "cij_gpa / compliance_gpa_inv 都是对称化后的结果",
        f"方向杨氏模量极值来自 {_DEFAULT_N_THETA}×{_DEFAULT_N_PHI} 球面网格扫描"
        f"（E_min 沿 {np.round(direction_min, 3).tolist()}，"
        f"E_max 沿 {np.round(direction_max, 3).tolist()}）；角度步长决定极值精度",
    ]
    if e_min <= 0.0:  # pragma: no cover - 正定 C 不该触发
        ratio = float("inf")
        notes.append("E_min ≤ 0：柔度矩阵不正定，各向异性比无定义（记为 inf）")
    else:
        ratio = e_max / e_min
    notes.extend(stability.notes)

    return ElasticAnalysis(
        cij_gpa=tuple(tuple(float(value) for value in row) for row in matrix),
        compliance_gpa_inv=tuple(tuple(float(value) for value in row) for row in compliance),
        isotropic=isotropic,
        stability=stability,
        youngs_modulus_min=float(e_min),
        youngs_modulus_max=float(e_max),
        youngs_modulus_anisotropy_ratio=float(ratio),
        notes=tuple(notes),
    )


__all__ = [
    "VOIGT_LABELS",
    "ElasticAnalysis",
    "IsotropicModuli",
    "MechanicalStability",
    "StabilityCriterion",
    "compliance_matrix",
    "crystal_system_from_tensor",
    "crystal_system_of",
    "directional_youngs_extrema",
    "elastic_analysis",
    "isotropic_moduli",
    "mechanical_stability",
    "youngs_modulus_direction",
]
