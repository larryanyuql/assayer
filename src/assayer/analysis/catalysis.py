"""催化/反应分析：IDPP 插值与 NEB 路径判据（P3-08）。

两件事，都不需要引擎：

1. **初始路径**：从弛豫好的初末态插值出 ``n_images`` 个中间镜像。
   线性插值在"原子互换/分子转动"这类反应里会**穿过原子**（两个原子重叠、力发散，
   VASP 第一步就崩），所以默认用 IDPP（image dependent pair potential，Smidstrup
   等，J. Chem. Phys. 140, 214106 (2014)）：

       f_IDPP(x) = Σ_{i<j} ω(r_ij) · (r_ij − d_ij^IDPP)²,
       ω(r) = 1/r⁴,
       d_ij^IDPP = (1−s)·d_ij^初态 + s·d_ij^末态,  s = 第几个镜像 /(n+1)

   它只匹配**原子间距**、不关心具体哪个原子去哪（所以天然允许原子"换位"），
   权重 ``1/r⁴`` 让短接触的惩罚很重（这正是线性插值会撞上的地方）。
   注意 IDPP 优化的不是能量，也不能取代 NEB——它只负责给出一条**不撞原子**的起点。

2. **路径判据**：活化能、鞍点位置、路径长度、最大力、镜像数收敛。
   能量从 OUTCAR 读、几何从 POSCAR/CONTCAR 读（``engines/vasp/neb.py``），这里只做几何与判据。

## 为什么最小镜像约定（MIC）到处都在用

板层/分子都带周期边界。两个原子的位移必须先折回最近像，否则跨胞的一对原子会被算成
"相距半个晶胞"——IDPP 会把镜像原子往错误的近邻上拉，力的差分也是错的。
本模块所有距离都走 MIC；对板层这是安全的（板层厚 7 Å、真空 16 Å，任何真实原子间距离
都远小于 c/2）。
"""

from __future__ import annotations

import itertools

import numpy as np

from assayer.models.catalysis import (
    BARRIER_SPREAD_LIMIT,
    CatalysisFormatError,
    NebAssessment,
    NebImage,
    NebPath,
)

#: IDPP 的权重指数：``ω = 1/r**power``。4 是原论文的值。
IDPP_WEIGHT_POWER = 4

#: IDPP 权重在这么短的距离处截断（Å）。``1/r⁴`` 在原子几乎重合时发散，而**几乎重合
#: 正是线性插值在原子互换反应里给出的起点**——不截断的话第一步就是 NaN/Inf。
IDPP_MIN_WEIGHT_DISTANCE = 0.5

#: IDPP 的最小化默认值：梯度（每原子）低于它就停。
IDPP_TOLERANCE = 1.0e-4

#: IDPP 的最大迭代步数（实测 200 步内收敛；给足余量但拒绝无限循环）。
IDPP_MAX_STEPS = 600


# --------------------------------------------------------------------------- 几何


def _wrap(displacement: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """把笛卡尔位移折回最近像（MIC）。"""
    fractional = np.asarray(displacement, dtype=float) @ np.linalg.inv(lattice)
    return np.asarray((fractional - np.rint(fractional)) @ lattice, dtype=float)


def pair_distances(positions: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """原子间距离矩阵（Å，含 MIC）。对角线为 0。"""
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise CatalysisFormatError(f"坐标必须是 (n,3)，得到 {positions.shape}")
    delta = positions[:, None, :] - positions[None, :, :]
    fractional = delta @ np.linalg.inv(np.asarray(lattice, dtype=float))
    wrapped = (fractional - np.rint(fractional)) @ np.asarray(lattice, dtype=float)
    return np.asarray(np.linalg.norm(wrapped, axis=-1), dtype=float)


def path_positions(images: list[np.ndarray], lattice: np.ndarray) -> list[float]:
    """沿路径的累积距离（Å）：相邻镜像的**逐原子位移模**（MIC）。

    用来画"能量 vs 反应坐标"，也用来判断镜像是否均匀分布（VASP 只印相邻镜像距离，
    累积量它不给）。
    """
    if not images:
        return []
    cumulative = [0.0]
    for previous, current in itertools.pairwise(images):
        delta = np.asarray(current, dtype=float) - np.asarray(previous, dtype=float)
        steps = np.array([_wrap(item, np.asarray(lattice, dtype=float)) for item in delta])
        cumulative.append(cumulative[-1] + float(np.linalg.norm(steps)))
    return cumulative


# --------------------------------------------------------------------------- 插值


def linear_images(
    start: np.ndarray, end: np.ndarray, n_images: int, lattice: np.ndarray
) -> list[np.ndarray]:
    """线性插值（对照用）：``x(s) = (1−s)·初 + s·末``，s 均匀分布。

    只在"两端只差均匀拉伸"（如键长变化）时安全；原子互换/转动会穿过重叠。
    """
    return _images_from_fraction(start, end, n_images, lattice, s_override=None)


def _images_from_fraction(
    start: np.ndarray,
    end: np.ndarray,
    n_images: int,
    lattice: np.ndarray,
    s_override: list[float] | None = None,
) -> list[np.ndarray]:
    if n_images < 1:
        raise CatalysisFormatError(f"镜像数必须 ≥1，得到 {n_images}")
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    if start.shape != end.shape:
        raise CatalysisFormatError(f"初末态原子数必须一致：{start.shape} vs {end.shape}")
    fractions = (
        list(s_override)
        if s_override is not None
        else [(index + 1) / (n_images + 1) for index in range(n_images)]
    )
    lattice = np.asarray(lattice, dtype=float)
    images = []
    for fraction in fractions:
        delta = _wrap(end - start, lattice)
        images.append(start + fraction * delta)
    return images


def _idpp_targets(
    start: np.ndarray, end: np.ndarray, lattice: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    d_start = pair_distances(start, lattice)
    d_end = pair_distances(end, lattice)
    return d_start, d_end


def _idpp_objective(
    positions: np.ndarray,
    targets: np.ndarray,
    lattice: np.ndarray,
    power: int,
    *,
    min_distance: float = IDPP_MIN_WEIGHT_DISTANCE,
) -> tuple[float, np.ndarray]:
    """IDPP 目标函数值与**解析梯度**。

    ``f = Σ_{i<j} ω(r) (r − d)²``，``ω = r^{−power}``；对 ``r`` 求导：

        ∂f/∂r = −power·r^{−power−1}(r−d)² + 2·r^{−power}(r−d)

    再乘单位方向 ``û_ij = (x_i − x_j)/r`` 分给两端原子（i 取 +、j 取 −）。

    **权重在 ``min_distance`` 处截断**（``ω = min(r, r_min)^{−power}``，且该区间里
    ``dω/dr = 0``）：``1/r⁴`` 在原子几乎重合时会发散，而"几乎重合"正是线性插值在
    原子互换反应里给出的起点——不截断的话第一步就是 NaN。
    """
    positions = np.asarray(positions, dtype=float)
    lattice = np.asarray(lattice, dtype=float)
    delta = positions[:, None, :] - positions[None, :, :]
    fractional = delta @ np.linalg.inv(lattice)
    wrapped = (fractional - np.rint(fractional)) @ lattice
    distance = np.linalg.norm(wrapped, axis=-1)

    upper = np.triu_indices(len(positions), k=1)
    r = distance[upper]
    d = np.broadcast_to(targets[upper], r.shape)
    # 截断后的等效距离：拿它算权重，也拿它做方向归一（避免 0 除）
    effective = np.maximum(r, min_distance)
    weight = effective ** (-power)
    residual = r - d
    dweight = np.where(r > min_distance, -power * effective ** (-power - 1), 0.0)
    derivative = dweight * residual**2 + 2.0 * weight * residual
    value = float(np.sum(weight * residual**2))

    unit = wrapped[upper] / effective[:, None]
    contribution = derivative[:, None] * unit
    gradient = np.zeros_like(positions)
    np.add.at(gradient, upper[0], contribution)
    np.add.at(gradient, upper[1], -contribution)
    return value, gradient


def _bb_descent(
    objective,
    x0: np.ndarray,
    *,
    tolerance: float,
    max_steps: int,
) -> tuple[np.ndarray, float, int]:
    """Barzilai–Borwein 步长 + Armijo 回退的最小化。

    为什么不引 scipy：``analysis`` 层只该依赖 numpy 与 ``models``，而 IDPP 是一个
    光滑的、只有几十到几百个自由度的距离匹配问题——两参数步长足够，且过程可复核
    （每步都有目标函数值可打印，测试里能验证"确实在下降"）。
    """
    x = np.array(x0, dtype=float)
    value, gradient = objective(x)
    step = 1.0 / max(float(np.linalg.norm(gradient)), 1e-12)
    for iteration in range(1, max_steps + 1):
        if float(np.max(np.abs(gradient))) < tolerance:
            return x, value, iteration
        slope = float(np.sum(gradient * gradient))
        # Armijo 回退：目标函数必须下降得"够多"
        for _ in range(40):
            trial = x - step * gradient
            trial_value, trial_gradient = objective(trial)
            if trial_value <= value - 1e-4 * step * slope:
                break
            step *= 0.5
        else:  # pragma: no cover - 只在数值极端情形下发生
            return x, value, iteration
        delta_x = trial - x
        delta_g = trial_gradient - gradient
        denominator = float(np.sum(delta_x * delta_g))
        x, value, gradient = trial, trial_value, trial_gradient
        # BB1 步长；分母非正（非凸）时退回梯度范数的倒数
        step = (
            float(np.sum(delta_x**2)) / denominator
            if denominator > 1e-12
            else 1.0 / max(float(np.linalg.norm(gradient)), 1e-12)
        )
    return x, value, max_steps


def idpp_images(
    start: np.ndarray,
    end: np.ndarray,
    n_images: int,
    lattice: np.ndarray,
    *,
    power: int = IDPP_WEIGHT_POWER,
    tolerance: float = IDPP_TOLERANCE,
    max_steps: int = IDPP_MAX_STEPS,
) -> tuple[list[np.ndarray], list[float]]:
    """IDPP 插值：返回 ``(镜像坐标, 每个镜像的 IDPP 残差)``。

    残差 = 收敛时目标函数值的平方根（``≈`` 原子间距的平均偏差，Å 量级）——
    它能告诉你"这条起点路径有多贴近理想 IDPP 路径"，也能与线性插值直接对照
    （线性插值通常大一个数量级）。
    """
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    lattice = np.asarray(lattice, dtype=float)
    if start.shape != end.shape:
        raise CatalysisFormatError(f"初末态原子数必须一致：{start.shape} vs {end.shape}")
    d_start, d_end = _idpp_targets(start, end, lattice)
    linear = _images_from_fraction(start, end, n_images, lattice)
    images: list[np.ndarray] = []
    residuals: list[float] = []
    rng = np.random.default_rng(0)
    for index, guess in enumerate(linear):
        fraction = (index + 1) / (n_images + 1)
        target = (1.0 - fraction) * d_start + fraction * d_end
        # 原子互换反应里线性插值会给"两个原子重合"的初值：此时方向信息是 0/0，
        # 1/r⁴ 的梯度恒为 0，优化器一步都不会动。给一个 1e-3 Å 的确定性扰动打破简并
        # （方向随机、幅度远小于任何化学键，不影响 IDPP 的目标距离）。
        if minimum_pair_distance(guess, lattice) < 1e-3:
            guess = guess + rng.normal(scale=1e-3, size=guess.shape)
        value, _ = _idpp_objective(guess, target, lattice, power)

        def objective(x, target=target):
            return _idpp_objective(x, target, lattice, power)

        optimised, final_value, _ = _bb_descent(
            objective, guess, tolerance=tolerance, max_steps=max_steps
        )
        if final_value > value + 1e-12:  # pragma: no cover - 优化器不该变差
            raise CatalysisFormatError(
                f"IDPP 优化没有降低目标函数（{value:.6g} → {final_value:.6g}）：初末态可能重合"
            )
        images.append(optimised)
        residuals.append(float(np.sqrt(max(final_value, 0.0))))
    return images, residuals


def linear_residuals(
    start: np.ndarray, end: np.ndarray, images: list[np.ndarray], lattice: np.ndarray
) -> list[float]:
    """给定镜像按 IDPP 目标函数算残差（用来与 :func:`idpp_images` 对照）。"""
    d_start, d_end = _idpp_targets(start, end, lattice)
    values = []
    for index, image in enumerate(images):
        fraction = (index + 1) / (len(images) + 1)
        target = (1.0 - fraction) * d_start + fraction * d_end
        value, _ = _idpp_objective(
            image, target, np.asarray(lattice, dtype=float), IDPP_WEIGHT_POWER
        )
        values.append(float(np.sqrt(max(value, 0.0))))
    return values


def minimum_pair_distance(positions: np.ndarray, lattice: np.ndarray) -> float:
    """最近原子间距（Å）——线性插值"撞原子"的量化指标。"""
    distance = pair_distances(positions, lattice)
    np.fill_diagonal(distance, np.inf)
    return float(distance.min()) if distance.size else float("inf")


# --------------------------------------------------------------------------- 判据


def path_refusals(path: NebPath) -> list[str]:
    """一条路径该不该被判"未收敛"。返回拒绝理由（空 = 可以报数）。"""
    reasons: list[str] = []
    saddle = path.saddle
    if saddle.index in {0, len(path.images) - 1}:
        reasons.append(
            f"能量最高的镜像在端点上（第 {saddle.index} 个）：初/末态没有弛豫到极小，"
            "这条路径不能给活化能"
        )
    force = path.max_force
    if force is None:
        reasons.append("没有任何镜像的力信息：无法判收敛")
    elif force > path.force_limit:
        reasons.append(
            f"最大原子力 {force:.3f} eV/Å 超过门限 {path.force_limit:.2f}：路径未收敛，"
            "活化能会随 NSW 继续变化"
        )
    positions = [image.path_position for image in path.images]
    if any(later <= earlier for earlier, later in itertools.pairwise(positions)):
        reasons.append(f"路径坐标不单调（{positions}）：镜像顺序或几何有问题")
    return reasons


def assemble_path(
    energies: list[float],
    *,
    indices: list[int] | None = None,
    forces: list[float | None] | None = None,
    tangent_forces: list[float | None] | None = None,
    position: list[float] | None = None,
    directories: list[str | None] | None = None,
    converged: list[bool | None] | None = None,
    left: list[float | None] | None = None,
    right: list[float | None] | None = None,
    spring: float = -5.0,
    force_limit: float = 0.05,
) -> NebPath:
    """把"每个镜像的一条条数据"装成 :class:`NebPath` 并跑判据。"""
    count = len(energies)
    indices = indices if indices is not None else list(range(count))

    def pick(sequence, index, default=None):
        if sequence is None or index >= len(sequence):
            return default
        return sequence[index]

    images = [
        NebImage(
            index=indices[position_index],
            energy=float(energies[position_index]),
            max_force=pick(forces, position_index),
            tangent_force=pick(tangent_forces, position_index),
            left_distance=pick(left, position_index),
            right_distance=pick(right, position_index),
            path_position=float(pick(position, position_index, 0.0)),
            directory=pick(directories, position_index),
            converged=pick(converged, position_index),
        )
        for position_index in range(count)
    ]
    path = NebPath(images=images, spring=spring, force_limit=force_limit)
    path.refusals = path_refusals(path)
    return path


def compare(
    paths: dict[int, NebPath], *, spread_limit: float = BARRIER_SPREAD_LIMIT
) -> NebAssessment:
    """多套镜像数的对照。``primary`` 取镜像数最多的那套（不是"最好看"的那套）。"""
    if not paths:
        raise CatalysisFormatError("没有可对照的路径")
    primary = max(paths)
    assessment = NebAssessment(paths=paths, primary=primary, spread_limit=spread_limit)
    if len(paths) < 2:
        assessment.paths[primary].notes.append(
            "只有一套镜像数，未做镜像数收敛检验（判据要求两套以上）"
        )
    return assessment
