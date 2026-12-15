"""声子（有限位移）：力常数、动力学矩阵、色散（任务 P3-04）。

## 这个模块解决什么问题

VASP 的 ``IBRION=5`` 会在**一个作业**里依次把每个原子沿每个笛卡尔方向挪 ±``POTIM``，
每个构型做一次完整 SCF，并把**位移后的坐标**与**受力**逐构型写进 OUTCAR。于是：

    坐标差 → 位移向量 d（3N 维）        力 → F（3N 维）
    F = −H d                            （谐振近似，H 是力常数矩阵/Hessian）
    解 H 的最小二乘 → 动力学矩阵 D(q) → 对角化 → 频率

本模块负责产品链的**后半段**：位移向量与力的组装、H 的最小二乘与对称性、动力学矩阵、
高对称路径与色散。**前半段**（OUTCAR 文本 → 构型列表）在
:mod:`assayer.engines.vasp.phonon`；热学量/DOS/虚频判定在
:mod:`assayer.analysis.phonon_thermal`。

## 三个容易搞错的口径

1. **力必须相对参考构型**。VASP 第一个构型是未位移的参考胞，它的力**不是零**
   （结构没弛豫干净就会有残余力）。所以 ``F`` 用 ``F_i − F_0``、``d`` 用 ``x_i − x_0``；
   直接把绝对力当响应会得到一个"假装有额外外场"的 H。
2. **质量的单位链**。H 的单位是 eV/Å²，质量用 amu，于是 D 的特征值 λ 的单位是
   eV/(Å²·amu)，转频率的因子是 :data:`THZ_PER_SQRT_EV_PER_A2_AMU`（≈15.6333），
   **不是** 1/√(amu·Å²/eV) 那种手算容易差 2π 的口径。
3. **虚频用负号表示**。λ<0 时频率是虚的；本模块返回 ``−√|λ|·因子``（THz），
   调用方据此判"结构不稳定"。不用复数表示频率——下游要画图、要判据，负号最省事。

## 为什么必须做声学求和规则（ASR）修正

有限位移的 H 由差分得到，数值上**不**满足平移不变性：``Σ_b H_ab ≠ 0``。
后果是 Γ 点的三支声学模不落在 0 上（常有 0.1–1 THz 的虚假值，甚至符号翻成虚频）。
所以 H 必须做 ASR 修正，并且**把修正前后的违规量都报出来**
（:attr:`ForceConstants.asr_violation_before` / ``after``）：
它是"这组力有多干净"的现成指标，比"看起来没有虚频"可靠得多。

## 有限位移集不完整时怎么办

若 VASP 只用对称性约化后的位移集（构型数 < 3N 个独立方向），最小二乘是**欠定**的，
直接解出来的 H 只在一部分子空间上有意义。本模块的处理是：

* 先解一次，用位移矩阵的**秩**判断是否欠定（:attr:`ForceConstants.rank`）；
* 欠定时用**超胞的空间群**把每个 (d, F) 变换成等价的 (R d, R F) 一起解——这是
  phonopy 的标准做法（力的响应必须与位移一起变换），能把缺的方向补回来；
* 补完仍欠定就**如实报告**（``rank < 3N``），绝不假装解出来了——那会得到一条
  "看起来平滑、其实只有对称性允许的那几个方向是真的"的声子谱。
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

#: λ [eV/(Å²·amu)] → ν [THz] 的换算因子：``ν = 15.633302 · √λ``。
#: 推导：1 eV/Å²/amu = 9.6485e27 s⁻²，开方得 9.8227e13 rad/s，除 2π 得 1.5633e13 Hz。
THZ_PER_SQRT_EV_PER_A2_AMU = 15.633302

#: 位移小于这个值（Å）的构型视为"参考构型"，不参与拟合（除零会让 H 爆掉）。
MIN_DISPLACEMENT_A = 1e-6

#: 判定"两个构型是同一个位移"的容差（Å）。
SAME_DISPLACEMENT_A = 1e-5

#: 最短向量（smallest vector）判定的长度容差（Å）：在这个范围内等长的向量都算"并列"。
SHORTEST_VECTOR_TOLERANCE_A = 1e-3


# --------------------------------------------------------------------------------------
# 位移集
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DisplacementSet:
    """一组"位移 → 力"的响应数据（已经减去参考构型）。

    ``displacements`` 与 ``forces`` 都是扁平化后的 ``(m, 3N)``：第 ``i`` 行是
    ``[x0, y0, z0, x1, y1, z1, ...]``（原子主序，与 POSCAR 的原子顺序一致）。
    """

    lattice: NDArray[np.float64]
    symbols: tuple[str, ...]
    positions: NDArray[np.float64]
    displacements: NDArray[np.float64]
    forces: NDArray[np.float64]
    energies: NDArray[np.float64] | None
    reference_force_norm: float
    n_configurations: int
    notes: tuple[str, ...] = ()

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    @property
    def max_displacement(self) -> float:
        if self.displacements.size == 0:
            return 0.0
        return float(
            np.max(np.linalg.norm(self.displacements.reshape(-1, self.n_atoms, 3), axis=2))
        )

    @property
    def max_force(self) -> float:
        if self.forces.size == 0:
            return 0.0
        return float(np.max(np.linalg.norm(self.forces.reshape(-1, self.n_atoms, 3), axis=2)))


def displacement_set(
    structure: Any,
    configurations: Sequence[Any],
    *,
    position_tolerance: float = 1e-3,
) -> DisplacementSet:
    """把"逐构型的坐标+力"变成"位移向量+响应力"。

    ``configurations`` 是 :class:`assayer.engines.vasp.phonon.ForceConfiguration` 的序列
    （只要求有 ``positions`` / ``forces`` / ``energy_ev`` 三个属性）。**第一个构型**被当作
    参考构型（VASP 的 ``IBRION=5`` 总是先算未位移的胞），其残余力被减掉。

    三种情况会抛 ``ValueError``（都是"再往下算就是编数"的情形）：

    * 构型少于 2 个（没有位移就没有响应）；
    * 构型里的原子数与 ``structure`` 不一致（拿错了 POSCAR/OUTCAR）；
    * 所有构型都与参考构型相同（位移为零，拟合矩阵是零矩阵）。
    """
    items = list(configurations)
    if len(items) < 2:
        raise ValueError(
            f"只有 {len(items)} 个构型：有限位移至少需要参考构型 + 1 个位移构型"
            "（这个 OUTCAR 可能不是 IBRION=5 的有限位移作业）"
        )

    n_atoms = len(structure)
    # 坐标与力都按 (n_atoms, 3) 归一化：引擎解析器给的是二维数组，但测试/手工构造的
    # 数据可能是扁平化的，这里统一收口，避免"形状不同但数值没错"的假报错。
    reference_positions = np.asarray(items[0].positions, dtype=float).reshape(-1, 3)
    reference_forces = np.asarray(items[0].forces, dtype=float).reshape(-1, 3)
    if reference_positions.shape != (n_atoms, 3):
        raise ValueError(
            f"OUTCAR 构型有 {reference_positions.shape[0]} 个原子，而 POSCAR 有 {n_atoms} 个："
            "两者不是同一次计算（或 POSCAR 不是这个作业的初始结构）"
        )
    for index in range(1, len(items)):
        shape = np.asarray(items[index].positions).shape
        if int(np.prod(shape)) != 3 * n_atoms:
            raise ValueError(
                f"第 {index} 个构型的坐标形状是 {shape}，与参考构型的 {(n_atoms, 3)} 不符"
            )

    notes: list[str] = []
    if (
        float(np.max(np.abs(reference_positions - np.asarray(structure.cart_coords))))
        > position_tolerance
    ):
        notes.append(
            "OUTCAR 第一个构型的坐标与 POSCAR 不一致（>1e-3 Å）：参考构型是 OUTCAR 里的那个，"
            "位移与力都相对它计算；这通常意味着 POSCAR 不是这个作业的输入结构"
        )

    displacements: list[NDArray[np.float64]] = []
    forces: list[NDArray[np.float64]] = []
    energies: list[float] = []
    seen: list[NDArray[np.float64]] = []
    # 位移必须在**分数坐标**下取最近像：POSCAR/OUTCAR 的坐标会绕回 [0,1)，
    # 一个原子从 x=0 挪到 x=−0.015 Å 会被写成 10.845 Å（超胞边长减 0.015），
    # 直接相减会把 0.015 Å 的位移变成 10.8 Å（实测：64 原子 Si 数据集上就是这样，
    # 力常数全被这个"巨大位移"污染，频谱变成一条 0.5 THz 的噪声带）。
    lattice = np.asarray(structure.lattice.matrix, dtype=float)
    inverse = np.linalg.inv(lattice)
    for item in items[1:]:
        shift_frac = (
            np.asarray(item.positions, dtype=float).reshape(-1, 3) - reference_positions
        ) @ inverse
        shift_frac -= np.rint(shift_frac)
        shift = (shift_frac @ lattice).reshape(-1)
        magnitude = float(np.linalg.norm(shift.reshape(-1, 3), axis=1).max())
        if magnitude < MIN_DISPLACEMENT_A:
            continue
        if any(float(np.linalg.norm(shift - known)) < SAME_DISPLACEMENT_A for known in seen):
            notes.append(f"跳过重复位移（|d| = {magnitude:.4f} Å）：同一构型被写了两次")
            continue
        seen.append(shift)
        displacements.append(shift)
        forces.append(
            (np.asarray(item.forces, dtype=float).reshape(-1, 3) - reference_forces).reshape(-1)
        )
        energy = getattr(item, "energy_ev", None)
        energies.append(float(energy) if energy is not None else float("nan"))

    if not displacements:
        raise ValueError("所有构型都与参考构型坐标相同（没有非零位移）：这个作业没有真的做有限位移")

    energy_array: NDArray[np.float64] | None = np.asarray(energies, dtype=float)
    if np.all(np.isnan(np.asarray(energy_array))):
        energy_array = None

    return DisplacementSet(
        lattice=np.asarray(structure.lattice.matrix, dtype=float),
        symbols=tuple(str(site.specie.symbol) for site in structure),
        positions=reference_positions,
        displacements=np.asarray(displacements, dtype=float),
        forces=np.asarray(forces, dtype=float),
        energies=energy_array,
        reference_force_norm=float(np.max(np.linalg.norm(reference_forces, axis=1))),
        n_configurations=len(items),
        notes=tuple(notes),
    )


# --------------------------------------------------------------------------------------
# 力常数
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ForceConstants:
    """力常数矩阵 ``H``（eV/Å²），满足 ``F = −H d``。

    ``rank`` 是**位移矩阵**的秩：``rank < 3N`` 说明这些位移没有张满 3N 维位移空间，
    解出来的 H 只在部分子空间上可信（本模块会先用空间群补，补不上就如实报告）。
    """

    matrix: NDArray[np.float64]
    n_atoms: int
    rank: int
    n_equations: int
    residual_ev_per_a: float
    asr_violation_before: float
    asr_violation_after: float
    expanded_by_symmetry: bool
    n_symmetry_operations: int
    notes: tuple[str, ...] = ()

    @property
    def n_dof(self) -> int:
        return 3 * self.n_atoms

    @property
    def complete(self) -> bool:
        """位移集合是否张满了 3N 维（否则 H 有未定方向）。"""
        return self.rank >= self.n_dof


def _asr_violation(matrix: NDArray[np.float64]) -> float:
    """声学求和规则的违规量：``max_a |Σ_b H_ab|``（eV/Å²）。"""
    return float(np.max(np.abs(matrix.sum(axis=1)))) if matrix.size else 0.0


def _apply_asr(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """对角补偿法修正 ASR：只改对角元，``H_aa ← H_aa − Σ_{b≠a} H_ab``。

    为什么只动对角元：行均值法（每行减 ``Σ_b H_ab / N``）会破坏对称性，再对称化又把
    ASR 破坏回去，需要反复迭代；对角补偿一步同时满足"对称"与"行和为零"，代价是把
    全部修正都压在自作用项上。两种做法在文献里都有，这里选后者并**把修正量报出来**
    （见 :attr:`asr_violation_before`），不让人以为 H 天生满足 ASR。
    """
    corrected = np.array(matrix, dtype=float, copy=True)
    off_diagonal_sum = corrected.sum(axis=1) - np.diag(corrected)
    for index in range(corrected.shape[0]):
        # 行和为零 ⇒ 对角元必须是"非对角元之和的相反数"。写成 ``−=`` 会让修正量翻倍
        # （实测：4 原子弹簧链的 −2K 变成 −4K，整条色散符号翻成正的虚频）。
        corrected[index, index] = -off_diagonal_sum[index]
    return corrected


def _symmetry_expanded(
    displacements: NDArray[np.float64],
    forces: NDArray[np.float64],
    structure: Any,
    *,
    symprec: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, list[str]]:
    """用超胞的空间群把每个 (d, F) 变换成等价的 (R d, R F)，补足欠定的位移方向。

    力的响应必须与位移一起变换（同一个对称操作作用在两者上），这是把
    "VASP 只位移了不等价原子"的少量构型变成完整 Hessian 的标准手段。
    """
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    notes: list[str] = []
    analyzer = SpacegroupAnalyzer(structure, symprec=symprec)
    operations = analyzer.get_symmetry_operations(cartesian=True)
    n_atoms = len(structure)
    if not operations:
        return displacements, forces, 0, ["没有可用的对称操作：无法补足欠定位移集"]

    # 每个操作对应的原子置换：把变换后的笛卡尔坐标匹配回原胞里的原子。
    frac = np.asarray(structure.frac_coords, dtype=float)
    lattice = np.asarray(structure.lattice.matrix, dtype=float)
    inverse = np.linalg.inv(lattice)
    cart = frac @ lattice
    permutations: list[NDArray[np.int64]] = []
    rotations: list[NDArray[np.float64]] = []
    for operation in operations:
        # apply_rotation_only 只吃单个向量；这里要对整个 (N,3) 坐标数组做旋转
        moved = cart @ np.asarray(operation.rotation_matrix, dtype=float).T + np.asarray(
            operation.translation_vector, dtype=float
        )
        # 分数坐标下比对（模 1），比笛卡尔距离更稳（跨过周期边界时也对）
        moved_frac = moved @ inverse
        delta = moved_frac[:, None, :] - frac[None, :, :]
        delta -= np.rint(delta)
        distance = np.linalg.norm(delta @ lattice, axis=2)
        nearest = np.argmin(distance, axis=1)
        if float(np.max(np.min(distance, axis=1))) > 1e-3:
            continue
        rotations.append(np.asarray(operation.rotation_matrix, dtype=float))
        permutations.append(nearest.astype(np.int64))

    if not rotations:
        return displacements, forces, 0, ["对称操作的原子映射失败：无法补足欠定位移集"]

    extra_d: list[NDArray[np.float64]] = []
    extra_f: list[NDArray[np.float64]] = []
    for rotation, permutation in zip(rotations, permutations, strict=True):
        # 3N×3N 变换：原子 i 的位移被搬到它的像 g(i) 上，三分量按 rotation 旋转。
        # 注意方向：``permutation[i]`` 是 g(i)（**像**），所以写进 operator 的
        # (target=g(i), source=i) 位置。写反（用 i 当 target）等于作用 g⁻¹，
        # 力的响应与位移就对不上，扩出来的方程互相矛盾（实测残差 1.5e-2 eV/Å）。
        operator = np.zeros((3 * n_atoms, 3 * n_atoms), dtype=float)
        for source, target in enumerate(permutation):
            operator[3 * target : 3 * target + 3, 3 * source : 3 * source + 3] = rotation
        extra_d.append(displacements @ operator.T)
        extra_f.append(forces @ operator.T)

    expanded_d = np.vstack([displacements, *extra_d])
    expanded_f = np.vstack([forces, *extra_f])
    notes.append(
        f"位移集只有 {displacements.shape[0]} 个独立方向（3N = {3 * n_atoms}）："
        f"用超胞空间群的 {len(rotations)} 个操作扩展到 {expanded_d.shape[0]} 个方程"
    )
    return expanded_d, expanded_f, len(rotations), notes


def force_constants(
    dataset: DisplacementSet,
    structure: Any,
    *,
    symprec: float = 1e-5,
    expand_symmetry: bool = True,
) -> ForceConstants:
    """由位移集解出力常数矩阵（最小二乘 + 对称化 + ASR）。

    **为什么用最小二乘而不是逐列差分**：±POTIM 的成对构型给的是中心差分（二阶精度），
    但 VASP 的构型顺序/对称性约化不可控；最小二乘把所有方程一起用，等价于对
    中心差分做加权平均，并且天然能处理重复方向与不完整的位移集。
    """
    displacements = dataset.displacements
    forces = dataset.forces
    n_dof = 3 * len(dataset.symbols)

    rank = int(np.linalg.matrix_rank(displacements))
    notes: list[str] = []
    expanded = False
    n_operations = 0
    if rank < n_dof and expand_symmetry:
        displacements, forces, n_operations, expansion_notes = _symmetry_expanded(
            displacements, forces, structure, symprec=symprec
        )
        notes.extend(expansion_notes)
        expanded = n_operations > 0
        rank = int(np.linalg.matrix_rank(displacements))

    if rank < n_dof:
        notes.append(
            f"位移集秩 {rank} < 3N = {n_dof}：H 有未定方向，声子谱只能当参考"
            "（需要补算更多位移构型，或把 POSCAR 换成本征对称性更低的结构）"
        )

    # 解 A·X = B，其中 A = d（m×3N）、B = −F（m×3N） ⇒ H = Xᵀ（3N×3N）。
    solution, _, _, _ = np.linalg.lstsq(displacements, -forces, rcond=None)
    hessian = np.asarray(solution.T, dtype=float)
    residual = (
        float(np.max(np.abs(hessian @ displacements.T - (-forces).T))) if hessian.size else 0.0
    )

    violation_before = _asr_violation(hessian)
    hessian = 0.5 * (hessian + hessian.T)
    violation_symmetrized = _asr_violation(hessian)
    hessian = _apply_asr(hessian)
    violation_after = _asr_violation(hessian)
    if violation_after > violation_symmetrized:
        notes.append(
            f"ASR 修正后违规量反而变大（{violation_symmetrized:.3e} → {violation_after:.3e} eV/Å²）："
            "位移集的残差可能已经主导了 H"
        )

    notes.append(
        f"力常数由 {displacements.shape[0]} 个方程拟合 {n_dof} 个未知量；"
        f"拟合残差 max|Hd+F| = {residual:.3e} eV/Å"
    )
    if dataset.reference_force_norm > 5e-3:
        notes.append(
            f"参考构型残余力 {dataset.reference_force_norm:.4f} eV/Å 偏大（>5 meV/Å）："
            "结构没在力平衡点，整条声子谱会整体偏移（虚频的常见假信号）"
        )

    return ForceConstants(
        matrix=hessian,
        n_atoms=len(dataset.symbols),
        rank=rank,
        n_equations=int(displacements.shape[0]),
        residual_ev_per_a=residual,
        asr_violation_before=violation_before,
        asr_violation_after=violation_after,
        expanded_by_symmetry=expanded,
        n_symmetry_operations=n_operations,
        notes=tuple(notes),
    )


# --------------------------------------------------------------------------------------
# 动力学矩阵
# --------------------------------------------------------------------------------------


def _shortest_vectors(
    lattice: NDArray[np.float64],
    fractional: NDArray[np.float64],
    reference: int,
    atom: int,
    shifts: NDArray[np.float64],
    *,
    tolerance: float = SHORTEST_VECTOR_TOLERANCE_A,
) -> NDArray[np.float64]:
    """从 ``reference`` 到 ``atom`` 的**最短**晶格平移像（分数坐标，可能不止一个）。

    为什么必须取最短像：H 是**超胞**量，同一对原子在超胞里有无穷多个像；任意选一个，
    q 不在超胞倒格点上时相位就依赖于"选了哪个像"，色散会在 q 之间跳变。取最短像
    （并列等长时全取、相位取平均）是标准做法（phonopy 的 ``smallest_vectors``），
    它让色散在 q 空间连续、并且对超胞的周期性没有偏袒。

    ``shifts`` 是**超胞基矢在分数坐标下的分量**（一行一个超胞基矢）：只搜这三条矢量的
    ±1 组合就够——超胞的周期性保证更远的像不会更短。用"±1 个原胞"当搜索范围在
    2×2×2 以上的超胞里会漏掉最短像（4×1×1 的超胞里，第 3 个原子的最近像是 −1，
    超出 ±1 的范围），所以必须按超胞尺寸搜。
    """
    delta = fractional[atom] - fractional[reference]
    candidates = delta + shifts
    lengths = np.linalg.norm(candidates @ lattice, axis=1)
    minimum = float(lengths.min())
    return np.asarray(candidates[lengths <= minimum + tolerance], dtype=float)


def _map_to_primitive(
    supercell: Any, primitive: Any, *, tolerance: float = 1e-4
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """超胞原子 → 原胞原子 的映射，以及每个原胞原子挑一个超胞代表（相位参考点）。

    返回 ``(s2p, reference, fractional)``：``fractional`` 是**超胞原子在原胞分数坐标**下的
    位置（可以是 0..N 之间的小数），相位用它算，避免"原胞/超胞两套分数坐标混用"这类
    最常见的错位。
    """
    lattice_primitive = np.asarray(primitive.lattice.matrix, dtype=float)
    fractional_primitive = np.asarray(primitive.frac_coords, dtype=float)
    cartesian = np.asarray(supercell.cart_coords, dtype=float)

    # 超胞坐标 → 原胞分数坐标（除以原胞基矢）
    fractional = cartesian @ np.linalg.inv(lattice_primitive)

    # 两套结构可能差一个**刚性平移**：pymatgen 的 get_primitive_standard_structure()
    # 会把原胞整体挪到 (0.5,0.5,0.5) 这类位置（晶体没变，但分数坐标不再对齐）。
    # 用超胞第 0 个原子当锚，枚举"它对应哪个原胞原子"，取残差最小的那个平移。
    best_offset: NDArray[np.float64] | None = None
    best_residual = np.inf
    for anchor in range(len(primitive)):
        offset = fractional[0] - fractional_primitive[anchor]
        delta = fractional[:, None, :] - (fractional_primitive[None, :, :] + offset)
        delta -= np.rint(delta)
        distances = np.linalg.norm(delta @ lattice_primitive, axis=2)
        residual = float(np.max(np.min(distances, axis=1)))
        if residual < best_residual:
            best_residual = residual
            best_offset = offset
    assert best_offset is not None  # pragma: no cover - primitive 至少 1 个原子

    s2p = np.zeros(len(supercell), dtype=np.int64)
    for index, position in enumerate(fractional):
        delta = position[None, :] - (fractional_primitive + best_offset)
        delta -= np.rint(delta)
        distances = np.linalg.norm(delta @ lattice_primitive, axis=1)
        nearest = int(np.argmin(distances))
        if float(distances[nearest]) > tolerance:
            raise ValueError(
                f"超胞第 {index} 个原子映射不到原胞原子的格点上（最近距离 "
                f"{float(distances[nearest]):.2e} Å）：原胞与超胞不是同一个结构"
            )
        s2p[index] = nearest

    reference = np.zeros(len(primitive), dtype=np.int64)
    for index in range(len(primitive)):
        candidates = np.where(s2p == index)[0]
        if candidates.size == 0:  # pragma: no cover - 原胞原子必然在超胞里出现
            raise ValueError(f"原胞第 {index} 个原子在超胞里找不到对应原子")
        # 取分数坐标最接近原胞里那个原子（含平移）的像当相位参考点
        offsets = fractional[candidates] - (fractional_primitive[index] + best_offset)
        offsets -= np.rint(offsets)
        reference[index] = int(candidates[int(np.argmin(np.linalg.norm(offsets, axis=1)))])
    return s2p, reference, fractional


class Dynamics:
    """超胞力常数 → 任意 q 点的动力学矩阵与频率。

    **只构造一次、反复求值**：最短向量、原子映射、质量这些与 q 无关的量都在
    ``__init__`` 里算好；``frequencies(q)`` 每次只做几十次 3×3 块乘。
    """

    __slots__ = (
        "_blocks",
        "_phase_mask",
        "_phase_vectors",
        "_phase_weights",
        "_selection",
        "fractional",
        "hessian",
        "lattice_primitive",
        "masses",
        "masses_primitive",
        "n_atoms_primitive",
        "n_atoms_supercell",
        "primitive",
        "reference",
        "s2p",
        "structure",
        "supercell_matrix",
    )

    def __init__(
        self, hessian: NDArray[np.float64], structure: Any, *, symprec: float = 1e-5
    ) -> None:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        n_atoms = len(structure)
        if hessian.shape != (3 * n_atoms, 3 * n_atoms):
            raise ValueError(
                f"力常数矩阵形状 {hessian.shape} 与结构原子数 {n_atoms}（应 {(3 * n_atoms, 3 * n_atoms)}）不符"
            )

        self.hessian = np.asarray(hessian, dtype=float)
        self.structure = structure
        self.n_atoms_supercell = n_atoms
        analyzer = SpacegroupAnalyzer(structure, symprec=symprec)
        # 必须用**标准取向**的原胞：``find_primitive()`` 会返回一个旋转过的等价格子，
        # 分数坐标 (0.5,0,0.5) 在旋转基下已经不是 X 点，pymatgen 的路径表也会警告
        # "does not match the expected standard primitive"（实测：标签全错、频率对不上文献）。
        self.primitive = analyzer.get_primitive_standard_structure()
        self.n_atoms_primitive = len(self.primitive)
        self.lattice_primitive = np.asarray(self.primitive.lattice.matrix, dtype=float)

        masses = np.array([site.specie.atomic_mass for site in structure], dtype=float)
        self.masses = masses
        self.masses_primitive = np.array(
            [site.specie.atomic_mass for site in self.primitive], dtype=float
        )

        self.s2p, self.reference, self.fractional = _map_to_primitive(structure, self.primitive)

        # 超胞基矢在原胞分数坐标下的分量（应为整数矩阵）：最短像的搜索范围就是它。
        supercell_matrix = np.rint(
            np.asarray(structure.lattice.matrix, dtype=float)
            @ np.linalg.inv(self.lattice_primitive)
        ).astype(float)
        self.supercell_matrix = supercell_matrix
        shifts = np.array(
            [
                [i, j, k] @ supercell_matrix
                for i in (-1, 0, 1)
                for j in (-1, 0, 1)
                for k in (-1, 0, 1)
            ],
            dtype=float,
        )

        # 预先算好每对 (原胞原子 i, 超胞原子 s) 的最短像；块状填充成定长数组，
        # 求值时只是一次 einsum，避免"每个 q 点循环几百次小数组"的 Python 开销。
        pairs = [(i, s) for i in range(self.n_atoms_primitive) for s in range(n_atoms)]
        vectors = [
            _shortest_vectors(self.lattice_primitive, self.fractional, self.reference[i], s, shifts)
            for i, s in pairs
        ]
        width = max(len(item) for item in vectors)
        phase_vectors = np.zeros((self.n_atoms_primitive, n_atoms, width, 3), dtype=float)
        phase_mask = np.zeros((self.n_atoms_primitive, n_atoms, width), dtype=bool)
        for (i, s), item in zip(pairs, vectors, strict=True):
            phase_vectors[i, s, : len(item)] = item
            phase_mask[i, s, : len(item)] = True
        self._phase_vectors = phase_vectors
        self._phase_mask = phase_mask
        self._phase_weights = phase_mask / np.maximum(phase_mask.sum(axis=2, keepdims=True), 1)

        blocks = self.hessian.reshape(n_atoms, 3, n_atoms, 3).transpose(0, 2, 1, 3)
        self._blocks = blocks[self.reference]  # (n_p, N, 3, 3)
        selection = np.zeros((n_atoms, self.n_atoms_primitive), dtype=float)
        selection[np.arange(n_atoms), self.s2p] = 1.0
        self._selection = selection

    def frequencies(self, q_frac: Sequence[float]) -> NDArray[np.float64]:
        """给定分数坐标 q（原胞倒格矢为单位）返回 ``3N_p`` 个频率（THz，负值=虚频）。"""
        q = np.asarray(q_frac, dtype=float).reshape(3)
        phase = np.exp(2j * np.pi * (self._phase_vectors @ q))
        phase = np.einsum("isk,isk->is", phase, self._phase_weights)
        # D[iα, jβ] = Σ_s H[i,s,α,β] · phase[i,s] · [s 属于原胞原子 j]
        dynamical = np.einsum("isab,is,sj->iajb", self._blocks, phase, self._selection)
        dynamical = dynamical.reshape(3 * self.n_atoms_primitive, 3 * self.n_atoms_primitive)
        mass = np.repeat(self.masses_primitive, 3)
        dynamical = dynamical / np.sqrt(np.outer(mass, mass))
        dynamical = 0.5 * (dynamical + dynamical.conj().T)
        eigenvalues = np.linalg.eigvalsh(dynamical)
        signed = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues))
        return np.asarray(signed * THZ_PER_SQRT_EV_PER_A2_AMU, dtype=float)

    def frequencies_many(self, qpoints_frac: NDArray[np.float64]) -> NDArray[np.float64]:
        """批量求频率：``(n_q, 3N_p)``。"""
        return np.asarray([self.frequencies(q) for q in np.asarray(qpoints_frac, dtype=float)])

    # -- 坐标换算 ----------------------------------------------------------------

    @property
    def reciprocal_lattice(self) -> NDArray[np.float64]:
        """原胞倒格矢（行向量，含 2π，单位 Å⁻¹）：``q_cart = q_frac @ reciprocal``。"""
        return 2.0 * np.pi * np.linalg.inv(self.lattice_primitive).T

    def to_cartesian(self, q_frac: Sequence[float]) -> NDArray[np.float64]:
        return np.asarray(q_frac, dtype=float).reshape(3) @ self.reciprocal_lattice


# --------------------------------------------------------------------------------------
# 高对称路径与色散
# --------------------------------------------------------------------------------------

#: pymatgen 用 ``\Gamma`` 这种 LaTeX 写法标记 Γ 点；出图和报表里换成 Unicode。
_LABEL_REPLACEMENTS: dict[str, str] = {
    r"\Gamma": "Γ",
    r"\Sigma": "Σ",
    r"\Delta": "Δ",
    r"\Lambda": "Λ",
}


@dataclass(frozen=True)
class HighSymmetryPath:
    """一条沿高对称线采样的 q 路径（分数坐标，原胞倒格矢为单位）。"""

    qpoints: NDArray[np.float64]
    distances: NDArray[np.float64]
    markers: tuple[tuple[str, float], ...]
    segments: tuple[tuple[str, str], ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(label for label, _ in self.markers)

    def marker_frequencies(
        self, frequencies: NDArray[np.float64]
    ) -> dict[str, NDArray[np.float64]]:
        """把路径上的频率按标记点切出来（同一标记出现多次时取第一处）。"""
        result: dict[str, NDArray[np.float64]] = {}
        for label, distance in self.markers:
            index = int(np.argmin(np.abs(self.distances - distance)))
            result.setdefault(label, frequencies[index])
        return result


def _clean_label(label: str) -> str:
    return _LABEL_REPLACEMENTS.get(label, label)


def band_path(
    dynamics: Dynamics,
    *,
    points_per_segment: int = 40,
    symprec: float = 1e-5,
) -> HighSymmetryPath:
    """用 pymatgen 的高对称路径给原胞采样。

    为什么不自己写路径表：不同晶系的路径不一样（立方/六方/四方……），手写一张表很快
    就会漏晶系；pymatgen 的 ``HighSymmKpath`` 覆盖全部布拉伐格子，并且标签与文献一致。
    """
    from pymatgen.symmetry.bandstructure import HighSymmKpath

    notes: list[str] = []
    primitive = dynamics.primitive
    try:
        # 默认的 setyawan_curtarolo 表给的是教科书标签（fcc: Γ-X-W-K-Γ-L-U-W-L-K，
        # 简单立方: Γ-X-M-Γ-R-X）。latimer_munro 表会对同一个格子给 d/g/a 这类
        # 表内编号，人看不懂、也没法直接和文献的频率对照（实测过）。
        kpath = HighSymmKpath(primitive, symprec=symprec)
    except Exception as exc:  # pragma: no cover - pymatgen 对奇怪胞会抛
        raise ValueError(f"这个结构拿不到高对称路径：{exc}") from exc

    kpoints: dict[str, Sequence[float]] = dict(kpath.kpath["kpoints"])
    branches: list[list[str]] = [list(item) for item in kpath.kpath["path"]]

    qpoints: list[NDArray[np.float64]] = []
    distances: list[float] = []
    markers: list[tuple[str, float]] = []
    segments: list[tuple[str, str]] = []
    cursor = 0.0
    reciprocal = dynamics.reciprocal_lattice
    for chain in branches:
        for start_label, end_label in itertools.pairwise(chain):
            start = np.asarray(kpoints[start_label], dtype=float)
            end = np.asarray(kpoints[end_label], dtype=float)
            if not qpoints or float(np.linalg.norm(qpoints[-1] - start)) > 1e-8:
                if qpoints:
                    cursor += float(np.linalg.norm((start - qpoints[-1]) @ reciprocal))
                qpoints.append(start)
                distances.append(cursor)
                markers.append((_clean_label(start_label), cursor))
            for step in range(1, points_per_segment + 1):
                fraction = step / points_per_segment
                point = start + (end - start) * fraction
                cursor += float(np.linalg.norm((point - qpoints[-1]) @ reciprocal))
                qpoints.append(point)
                distances.append(cursor)
            markers.append((_clean_label(end_label), cursor))
            segments.append((_clean_label(start_label), _clean_label(end_label)))

    if len(markers) > 2:
        notes.append(
            "路径由 pymatgen 的 setyawan_curtarolo 表给出；端点距离按真实倒格矢长度累计（Å⁻¹）"
        )
    return HighSymmetryPath(
        qpoints=np.asarray(qpoints, dtype=float),
        distances=np.asarray(distances, dtype=float),
        markers=tuple(markers),
        segments=tuple(segments),
        notes=tuple(notes),
    )


def dispersion(dynamics: Dynamics, path: HighSymmetryPath) -> NDArray[np.float64]:
    """沿路径的频率，``(n_qpoints, 3N_p)``，单位 THz。"""
    return dynamics.frequencies_many(path.qpoints)


def mesh_qpoints(mesh: Sequence[int], *, shift: bool = False) -> NDArray[np.float64]:
    """Γ 中心（或半格平移）的均匀 q 网格，``(n_q, 3)``，分数坐标。"""
    counts = [int(item) for item in mesh]
    if len(counts) == 1:
        counts = counts * 3
    if len(counts) != 3 or any(item < 1 for item in counts):
        raise ValueError(f"q 网格必须是 1 个或 3 个正整数，收到 {list(mesh)}")
    axes = []
    for count in counts:
        values = (np.arange(count) + (0.5 if shift else 0.0)) / count
        axes.append(values)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    return grid.reshape(-1, 3)


# --------------------------------------------------------------------------------------
# 位移集生成（对称性约化）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DisplacedAtom:
    """一个待算的位移：把第 ``atom`` 个原子沿 ``direction``（笛卡尔单位向量）挪 ``delta`` Å。"""

    atom: int
    direction: tuple[float, float, float]
    delta: float


@dataclass(frozen=True)
class DisplacementPlan:
    """对称性约化后的位移清单（供 ``phonon-setup`` 落盘、供上层逐个提交）。"""

    supercell: Any
    displacements: tuple[DisplacedAtom, ...]
    n_atoms: int
    n_operations: int
    symmetry_reduced: bool
    notes: tuple[str, ...] = ()

    @property
    def n_displacements(self) -> int:
        return len(self.displacements)

    @property
    def full_count(self) -> int:
        """不做对称性约化时需要的构型数（每个原子 3 个方向 × 2 个符号）。"""
        return 6 * self.n_atoms

    def to_dict(self) -> dict[str, Any]:
        """写进 ``phonon.json`` 的可序列化形式（不含结构本身）。"""
        return {
            "n_atoms": self.n_atoms,
            "n_operations": self.n_operations,
            "symmetry_reduced": self.symmetry_reduced,
            "displacements": [
                {"atom": item.atom, "direction": list(item.direction), "delta": item.delta}
                for item in self.displacements
            ],
            "notes": list(self.notes),
        }


def make_displacements(
    structure: Any,
    *,
    delta: float = 0.015,
    supercell: Sequence[int] | None = None,
    symprec: float = 1e-5,
) -> DisplacementPlan:
    """生成"每个不等价原子的不等价方向 ±δ"的位移清单。

    **为什么必须做对称性约化**：不做约化时构型数是 ``6N``（每个原子 3 个方向 × ±）。
    16 原子超胞就要 96 次 SCF；64 原子超胞要 384 次——一次声子计算就变成了几十小时。
    而晶体对称性意味着"位移 A 的力响应"可以由"位移 B 的力响应"旋转得到，所以只要算
    **轨道代表**（金刚石结构只要 1 个方向，2 个构型）。省下来的算力应该花在把超胞做
    大上——超胞太小才是声子虚频的真正来源（见模块 docstring 与 review 记录）。

    ``supercell=(2,2,2)`` 时先把输入胞扩成超胞再约化；返回的 ``supercell`` 就是真正
    要算的结构。
    """
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    cell = structure
    if supercell is not None:
        repeats = [int(item) for item in supercell]
        if len(repeats) != 3 or any(item < 1 for item in repeats):
            raise ValueError(f"supercell 必须是 3 个正整数，收到 {list(supercell)}")
        cell = structure.copy()
        cell.make_supercell(repeats)

    analyzer = SpacegroupAnalyzer(cell, symprec=symprec)
    operations = analyzer.get_symmetry_operations(cartesian=True)
    lattice = np.asarray(cell.lattice.matrix, dtype=float)
    inverse = np.linalg.inv(lattice)
    fractional = np.asarray(cell.frac_coords, dtype=float)
    cartesian = np.asarray(cell.cart_coords, dtype=float)
    n_atoms = len(cell)

    # 对称操作 → 原子置换（把"像"记成 perm[i]）
    permutations: list[NDArray[np.int64]] = []
    rotations: list[NDArray[np.float64]] = []
    for operation in operations:
        moved = cartesian @ np.asarray(operation.rotation_matrix, dtype=float).T + np.asarray(
            operation.translation_vector, dtype=float
        )
        moved_frac = moved @ inverse
        delta_frac = moved_frac[:, None, :] - fractional[None, :, :]
        delta_frac -= np.rint(delta_frac)
        distances = np.linalg.norm(delta_frac @ lattice, axis=2)
        if float(np.max(np.min(distances, axis=1))) > 1e-3:
            continue
        permutations.append(np.argmin(distances, axis=1).astype(np.int64))
        rotations.append(np.asarray(operation.rotation_matrix, dtype=float))

    covered: set[tuple[int, int]] = set()
    chosen: list[DisplacedAtom] = []
    for atom in range(n_atoms):
        for axis in range(3):
            if (atom, axis) in covered:
                continue
            direction = np.zeros(3)
            direction[axis] = 1.0
            chosen.append(
                DisplacedAtom(
                    atom=atom,
                    direction=(float(direction[0]), float(direction[1]), float(direction[2])),
                    delta=delta,
                )
            )
            # 把这个位移在群作用下的整条轨道标成"已覆盖"
            for rotation, permutation in zip(rotations, permutations, strict=True):
                moved_direction = rotation @ direction
                target_axis = int(np.argmax(np.abs(moved_direction)))
                if abs(abs(moved_direction[target_axis]) - 1.0) > 1e-6:
                    continue  # 方向没落在坐标轴上：不在我们的候选集里，跳过
                covered.add((int(permutation[atom]), target_axis))

    notes = [
        f"对称性约化：{len(operations)} 个操作（{len(rotations)} 个可用于位移映射）；"
        f"不等价位移 {len(chosen)} 个（不约化需要 {6 * n_atoms} 个构型）"
    ]
    if not rotations:
        notes.append("没有可用的对称操作：位移集没有约化（force_constants 也补不了欠定方向）")
    return DisplacementPlan(
        supercell=cell,
        displacements=tuple(chosen),
        n_atoms=n_atoms,
        n_operations=len(rotations),
        symmetry_reduced=len(chosen) < 6 * n_atoms,
        notes=tuple(notes),
    )


def commensurate_mesh(
    supercell_matrix: Sequence[Sequence[int]] | NDArray[np.int64],
) -> NDArray[np.float64]:
    """与超胞对易的 q 网格（超胞 = 原胞 × S 时，网格就是 S 的对角线/整数不变因子）。

    只对**对角**超胞矩阵给出精确网格；非对角（如 ``[[1,1,0],...]``）会退化成
    行列式大小的均匀网格并在 notes 里提示——精确的不可约 q 点需要 Smith 标准形，
    这里刻意不猜。
    """
    matrix = np.asarray(supercell_matrix, dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError(f"超胞矩阵必须是 3×3，收到 {matrix.shape}")
    if np.allclose(matrix, np.diag(np.diag(matrix))) and np.all(np.diag(matrix) > 0):
        counts = np.rint(np.diag(matrix)).astype(int)
    else:  # pragma: no cover - 当前配方都是对角超胞
        counts = np.array([max(1, int(round(abs(np.linalg.det(matrix))) ** (1 / 3)))] * 3)
    return mesh_qpoints(counts)


__all__ = [
    "SHORTEST_VECTOR_TOLERANCE_A",
    "THZ_PER_SQRT_EV_PER_A2_AMU",
    "DisplacementSet",
    "Dynamics",
    "ForceConstants",
    "HighSymmetryPath",
    "band_path",
    "commensurate_mesh",
    "dispersion",
    "displacement_set",
    "force_constants",
    "mesh_qpoints",
]
