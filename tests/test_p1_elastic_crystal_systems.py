"""P1-A1/A2 回归：弹性张量的晶系判定（三方 -3m、单斜唯一轴 a）。

**期望值不引用实现常量**——所有判据要么来自真实材料实验值，要么由点群操作独立推导：

* 三方 -3m：α-Al₂O₃ 的实验弹性常数（Wachtman/Tefft/Lam/Stinchfield,
  *J. Res. NBS* **64A** (1960) 213：C11=496.8、C12=163.6、C13=110.9、
  C14=−23.5、C33=498.1、C44=147.4 GPa，C66=(C11−C12)/2），
  以及"把随机对称张量按 -3m 的 12 个点群操作投影"得到的两个标准设置。
* 单斜 2/m：唯一轴 a/b/c 的 8 个零项全部由 2 重轴操作 (x,y,z)→(x,−y,−z) 等逐项手推，
  再对随机张量投影验证（13 个独立常数）。
* 反例：既有单测里那个"C14=10、C25=−10、C15=7、C24=−7、C56=0"的矩阵违反 -3m 的
  C15=C25=0 与 C56=C14，不是任何物理 -3m 张量；模板修好后它必须落到 triclinic。
"""

from __future__ import annotations

import numpy as np
import pytest

from assayer.analysis.elastic import crystal_system_from_tensor

# 教科书 Voigt 编号（1=xx 2=yy 3=zz 4=yz 5=zx 6=xy）→ 本项目（VASP）矩阵下标
_NUM2IDX = {1: 0, 2: 1, 3: 2, 4: 4, 5: 5, 6: 3}
# 本项目矩阵下标 → (i, j)
_PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]
_PAIR_TO_INDEX = {pair: index for index, pair in enumerate(_PAIRS)}
_PAIR_TO_INDEX.update({(j, i): index for index, (i, j) in enumerate(_PAIRS)})


def _matrix_from_canonical(values: dict[tuple[int, int], float]) -> np.ndarray:
    """按教科书 Voigt 编号给分量（(1,4)=C14），返回本项目顺序的对称 6×6。"""
    matrix = np.zeros((6, 6))
    for (a, b), value in values.items():
        i, j = _NUM2IDX[a], _NUM2IDX[b]
        matrix[i, j] = value
        matrix[j, i] = value
    return matrix


def _to_tensor(matrix: np.ndarray) -> np.ndarray:
    """6×6 Voigt（工程应变口径）→ 3×3×3×3 弹性张量 C_ijkl（无额外缩放）。"""
    tensor = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for m in range(3):
                    tensor[i, j, k, m] = matrix[_PAIR_TO_INDEX[(i, j)], _PAIR_TO_INDEX[(k, m)]]
    return tensor


def _from_tensor(tensor: np.ndarray) -> np.ndarray:
    matrix = np.zeros((6, 6))
    for index, (i, j) in enumerate(_PAIRS):
        for column, (k, m) in enumerate(_PAIRS):
            matrix[index, column] = tensor[i, j, k, m]
    return matrix


def _rotate_tensor(tensor: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """C'_{ijkl} = R_ip R_jq R_kr R_ls C_pqrs（点群操作的张量表示，独立于实现）。"""
    return np.einsum("ip,jq,kr,ls,pqrs->ijkl", rotation, rotation, rotation, rotation, tensor)


def _rotation_z(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    return np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )


def _project(tensor: np.ndarray, operations: list[np.ndarray]) -> np.ndarray:
    """把张量投影到点群不变子空间：对群元素取平均（这就是"满足点群约束"的张量）。"""
    projected = np.zeros_like(tensor)
    for rotation in operations:
        projected += _rotate_tensor(tensor, rotation)
    return projected / len(operations)


def _random_symmetric(seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    matrix = generator.normal(size=(6, 6)) * 30.0
    return matrix + matrix.T + 150.0 * np.eye(6)


#: α-Al₂O₃ 实验常数（Wachtman et al. 1960；GPa）。标准设置里 C24=−C14、C56=C14、
#: C66=(C11−C12)/2；其余交叉项由 -3m 点群约束为 0。
_ALUMINA = {
    "C11": 496.8,
    "C12": 163.6,
    "C13": 110.9,
    "C14": -23.5,
    "C33": 498.1,
    "C44": 147.4,
}


def _alumina_matrix(c14: float | None = None) -> np.ndarray:
    """α-Al₂O₃ 的 -3m 张量（设置 A：2 重轴 ∥ x）。"""
    c11, c12, c13, c33, c44 = (
        _ALUMINA["C11"],
        _ALUMINA["C12"],
        _ALUMINA["C13"],
        _ALUMINA["C33"],
        _ALUMINA["C44"],
    )
    cross = _ALUMINA["C14"] if c14 is None else c14
    return _matrix_from_canonical(
        {
            (1, 1): c11,
            (2, 2): c11,
            (3, 3): c33,
            (1, 2): c12,
            (1, 3): c13,
            (2, 3): c13,
            (1, 4): cross,
            (2, 4): -cross,
            (5, 6): cross,
            (4, 4): c44,
            (5, 5): c44,
            (6, 6): 0.5 * (c11 - c12),
        }
    )


def _component(matrix: np.ndarray, a: int, b: int) -> float:
    return float(matrix[_NUM2IDX[a], _NUM2IDX[b]])


# ---------------------------------------------------------------------------
# A-1：三方 -3m 模板
# ---------------------------------------------------------------------------


def test_alpha_alumina_experimental_constants_are_trigonal() -> None:
    """A-1：真实 α-Al₂O₃（Wachtman 1960）必须判 trigonal。

    期望的零项/等值关系是 -3m 点群约束的手推结果（见模块 docstring），
    先逐项核对夹具本身满足这些约束，再断言晶系判定。
    """
    matrix = _alumina_matrix()

    # -3m 设置 A 的约束（手推）：C11=C22、C13=C23、C44=C55、C66=(C11−C12)/2，
    # 唯一交叉常数在 C14 族且 C24=−C14、C56=C14；除 C14/C24/C56 外交叉项全为 0。
    assert _component(matrix, 1, 1) == pytest.approx(_component(matrix, 2, 2))
    assert _component(matrix, 1, 3) == pytest.approx(_component(matrix, 2, 3))
    assert _component(matrix, 4, 4) == pytest.approx(_component(matrix, 5, 5))
    assert _component(matrix, 6, 6) == pytest.approx(
        0.5 * (_component(matrix, 1, 1) - _component(matrix, 1, 2))
    )
    assert _component(matrix, 2, 4) == pytest.approx(-_component(matrix, 1, 4))
    assert _component(matrix, 5, 6) == pytest.approx(_component(matrix, 1, 4))
    for a, b in (
        (1, 5),
        (2, 5),
        (4, 6),
        (1, 6),
        (2, 6),
        (3, 4),
        (3, 5),
        (3, 6),
        (4, 5),
    ):
        assert _component(matrix, a, b) == pytest.approx(0.0, abs=1e-15), (a, b)

    assert crystal_system_from_tensor(matrix) == "trigonal"


def test_trigonal_sign_convention_does_not_change_the_verdict() -> None:
    """C14 的符号随 x 轴取向约定变化（文献里 −23.5 / +22.5 都有），判据必须两者都认。"""
    flipped = _alumina_matrix(c14=+23.5)
    assert _component(flipped, 2, 4) == pytest.approx(-_component(flipped, 1, 4))
    assert crystal_system_from_tensor(flipped) == "trigonal"


def test_trigonal_rotated_30_degrees_is_the_equivalent_standard_setting() -> None:
    """把 α-Al₂O₃ 张量绕 c 轴转 30°：同一物理张量的设置 B（唯一交叉常数写成 C15）。

    投影/旋转是独立推导：旋转后 C14/C24/C56≈0，C15 族满足 C25=−C15、C46=−C15。
    """
    rotated = _from_tensor(_rotate_tensor(_to_tensor(_alumina_matrix()), _rotation_z(30.0)))
    for a, b in ((1, 4), (2, 4), (5, 6)):
        assert abs(_component(rotated, a, b)) < 1e-9, (a, b)
    c15 = _component(rotated, 1, 5)
    assert abs(c15) > 10.0  # 常数确实转移到了 C15 族，不是退化成 0
    assert _component(rotated, 2, 5) == pytest.approx(-c15, abs=1e-9)
    assert _component(rotated, 4, 6) == pytest.approx(-c15, abs=1e-9)
    assert crystal_system_from_tensor(rotated) == "trigonal"


@pytest.mark.parametrize(
    ("extra", "case"),
    [
        ({(1, 5): 15.0, (2, 5): -15.0}, "在设置 A 里出现 C15 族（C15 必须为 0）"),
        ({(4, 6): 15.0}, "C46 在设置 A 里必须为 0"),
        ({(1, 6): 15.0}, "C16 在两种标准设置里都必须为 0"),
        ({(4, 5): 15.0}, "C45 在两种标准设置里都必须为 0"),
    ],
)
def test_broken_trigonal_symmetry_falls_to_triclinic(
    extra: dict[tuple[int, int], float], case: str
) -> None:
    """人为破坏 -3m 约束后必须落到 triclinic（这些扰动同时破坏两套标准设置与单斜模板）。"""
    matrix = _alumina_matrix()
    for (a, b), delta in extra.items():
        i, j = _NUM2IDX[a], _NUM2IDX[b]
        matrix[i, j] += delta
        matrix[j, i] += delta
    assert crystal_system_from_tensor(matrix) == "triclinic", case


def test_old_nonphysical_trigonal_fixture_is_not_endorsed() -> None:
    """旧单测的非物理 -3m 矩阵（C14=10、C25=−10、C15=7、C24=−7、C56=0）不再被判 trigonal。

    它同时违反 C15=C25=0（-3m 要求）与 C56=C14，不是任何点群允许的张量。
    """
    nonphysical = _matrix_from_canonical(
        {
            (1, 1): 200.0,
            (2, 2): 200.0,
            (3, 3): 210.0,
            (1, 2): 60.0,
            (1, 3): 50.0,
            (2, 3): 50.0,
            (1, 4): 10.0,
            (2, 5): -10.0,
            (1, 5): 7.0,
            (2, 4): -7.0,
            (4, 4): 70.0,
            (5, 5): 70.0,
            (6, 6): 70.0,
        }
    )
    assert crystal_system_from_tensor(nonphysical) == "triclinic"


def test_alpha_alumina_without_cross_constant_is_hexagonal_pattern() -> None:
    """C14=0 的 α-Al₂O₃ 张量与六方模板不可区分——这是 6×6 稀疏模式的固有歧义。

    文档里承诺的是"优先用结构"；张量模式此时只能给出更高对称的 hexagonal。
    """
    no_cross = _alumina_matrix(c14=0.0)
    assert crystal_system_from_tensor(no_cross) == "hexagonal"


# ---------------------------------------------------------------------------
# A-2：单斜唯一轴 a/b/c
# ---------------------------------------------------------------------------

#: 手推的零项：2 重轴沿某一坐标轴时，含奇数个该轴分量的耦合项必须为 0。
_MONOCLINIC_ZEROS = {
    "a": ((1, 5), (1, 6), (2, 5), (2, 6), (3, 5), (3, 6), (4, 5), (4, 6)),
    "b": ((1, 4), (1, 6), (2, 4), (2, 6), (3, 4), (3, 6), (4, 5), (5, 6)),
    "c": ((1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (3, 5), (4, 6), (5, 6)),
}
#: 2 重轴沿 a/b/c 的操作 (x,y,z)→ 翻转另两个坐标。
_TWO_FOLD = {
    "a": np.diag([1.0, -1.0, -1.0]),
    "b": np.diag([-1.0, 1.0, -1.0]),
    "c": np.diag([-1.0, -1.0, 1.0]),
}
#: 非零项集 = 偶宇称对之间的乘积 ∪ 奇宇称对之间的乘积；这里列出手推的"允许非零交叉项"。
_MONOCLINIC_ALLOWED_CROSS = {
    "a": ((1, 4), (2, 4), (3, 4), (5, 6)),
    "b": ((1, 5), (2, 5), (3, 5), (4, 6)),
    "c": ((1, 6), (2, 6), (3, 6), (4, 5)),
}


@pytest.mark.parametrize("axis", ["a", "b", "c"])
def test_monoclinic_tensor_projected_from_point_group_is_monoclinic(axis: str) -> None:
    """由 2/m（唯一轴 = a/b/c）点群约束投影出的随机张量必须判 monoclinic。

    零项集是手推的点群约束（不引用实现常量）；同时要求交叉常数确实非零，
    避免投影退化成一个正交张量而把测试变成空断言。
    """
    matrix = _from_tensor(
        _project(_to_tensor(_random_symmetric(seed=11)), [np.eye(3), _TWO_FOLD[axis]])
    )
    for a, b in _MONOCLINIC_ZEROS[axis]:
        assert abs(_component(matrix, a, b)) < 1e-9, (axis, a, b)
    cross = [abs(_component(matrix, a, b)) for a, b in _MONOCLINIC_ALLOWED_CROSS[axis]]
    assert max(cross) > 1.0  # 至少有一个"该非零"的项确实非零
    assert crystal_system_from_tensor(matrix) == "monoclinic"


def test_monoclinic_a_allows_the_hand_derived_cross_terms() -> None:
    """唯一轴 a 允许 C14/C24/C34/C56 非零（旧实现把它们当成零项，A-2 的根因）。"""
    matrix = _from_tensor(
        _project(_to_tensor(_random_symmetric(seed=11)), [np.eye(3), _TWO_FOLD["a"]])
    )
    for a, b in _MONOCLINIC_ALLOWED_CROSS["a"]:
        assert abs(_component(matrix, a, b)) > 1e-6, (a, b)


def test_random_triclinic_tensor_still_falls_back_to_triclinic() -> None:
    """没有任何零/相等模式的随机正定张量仍判 triclinic（反例不回退）。"""
    generator = np.random.default_rng(seed=5)
    matrix = generator.normal(size=(6, 6)) * 4.0
    assert crystal_system_from_tensor(matrix @ matrix.T + 120.0 * np.eye(6)) == "triclinic"
