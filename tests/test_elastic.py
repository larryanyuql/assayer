"""P3-03 弹性张量分析与判据（Born 判据 / Voigt-Reuss-Hill / 方向杨氏模量）。

测试的原则与 ``test_stability.py`` 一致：**数字先手算或从独立实现（pymatgen、
3×3×3×3 张量直接收缩）来**，而不是"跑一遍没报错就算过"。弹性常数的口径错一位
（Voigt 顺序、工程切变、C44 是哪个分量）都会给出"看起来合理"的错数，只有拿独立
路径对上才能钉住。

三条独立验证路径：

1. **各向同性极限**：任意 K/G 造出来的 C，任何方向的 E 都必须相同——这条能抓住
   方向公式里切变项系数（2 或 1）与柔度缩放的全部错误；
2. **pymatgen 交叉验证**：多晶平均与 ``ElasticTensor.k_vrh/g_vrh/y_mod/
   homogeneous_poisson`` 逐项对比（注意其 2026.9.24 版本没有
   ``youngs_modulus``/``poisson_ratio`` 属性，``y_mod`` 单位是 Pa）；
3. **3×3×3×3 张量直接收缩**：``1/E = S_ijkl n_i n_j n_k n_l``，完全绕开 Voigt
   排列，用来钉住 ``f`` 里切变分量放在哪个位置。
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.analysis.elasticity import ElasticTensor
from pymatgen.core import Lattice, Structure

from assayer.analysis.elastic import (
    VOIGT_LABELS,
    compliance_matrix,
    crystal_system_from_tensor,
    crystal_system_of,
    directional_youngs_extrema,
    elastic_analysis,
    isotropic_moduli,
    mechanical_stability,
    youngs_modulus_direction,
)

# ---------------------------------------------------------------------------
# 构造工具
# ---------------------------------------------------------------------------

#: pymatgen 的 Voigt 顺序是 [XX YY ZZ YZ ZX XY]（教科书编号 1..6），
#: 我们的输入顺序是 VASP 的 [XX YY ZZ XY YZ ZX]。交叉验证前必须换序。
_PMG_PERMUTATION = [0, 1, 2, 4, 5, 3]

#: 张量收缩用的 (i,j) → Voigt 位置映射（本模块顺序）
_PAIR = {
    (0, 0): 0,
    (1, 1): 1,
    (2, 2): 2,
    (0, 1): 3,
    (1, 0): 3,
    (1, 2): 4,
    (2, 1): 4,
    (2, 0): 5,
    (0, 2): 5,
}
#: 柔度矩阵相对柔度张量的缩放：c=1（正应变）、c=2（工程切变 γ=2ε）
_SHEAR_SCALE = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


def _cubic_matrix(c11: float, c12: float, c44: float) -> np.ndarray:
    """立方：C11=C22=C33、C12=C13=C23、C44=C55=C66（三个切变在立方下相等）。"""
    matrix = np.zeros((6, 6))
    matrix[0, 0] = matrix[1, 1] = matrix[2, 2] = c11
    matrix[0, 1] = matrix[1, 0] = c12
    matrix[0, 2] = matrix[2, 0] = c12
    matrix[1, 2] = matrix[2, 1] = c12
    matrix[3, 3] = matrix[4, 4] = matrix[5, 5] = c44
    return matrix


def _hexagonal_matrix(
    c11: float, c12: float, c13: float, c33: float, c44: float, c66: float
) -> np.ndarray:
    """六方（6mm）：C66 在 XY（本模块索引 3），C44=C55 在 YZ/ZX（索引 4/5）。"""
    matrix = np.zeros((6, 6))
    matrix[0, 0] = matrix[1, 1] = c11
    matrix[0, 1] = matrix[1, 0] = c12
    matrix[2, 2] = c33
    matrix[0, 2] = matrix[2, 0] = c13
    matrix[1, 2] = matrix[2, 1] = c13
    matrix[3, 3] = c66  # XY
    matrix[4, 4] = c44  # YZ
    matrix[5, 5] = c44  # ZX
    return matrix


def _orthorhombic_matrix(
    c11: float,
    c22: float,
    c33: float,
    c12: float,
    c13: float,
    c23: float,
    c44: float,
    c55: float,
    c66: float,
) -> np.ndarray:
    """正交：C44=YZ(索引4)、C55=ZX(索引5)、C66=XY(索引3)——按标签而不是按位置。"""
    matrix = np.zeros((6, 6))
    matrix[0, 0], matrix[1, 1], matrix[2, 2] = c11, c22, c33
    matrix[0, 1] = matrix[1, 0] = c12
    matrix[0, 2] = matrix[2, 0] = c13
    matrix[1, 2] = matrix[2, 1] = c23
    matrix[4, 4] = c44  # YZ
    matrix[5, 5] = c55  # ZX
    matrix[3, 3] = c66  # XY
    return matrix


#: 教科书 Voigt 编号 → 本模块标签（只在构造测试矩阵时用）
_NUMBER_LABEL = {1: "XX", 2: "YY", 3: "ZZ", 4: "YZ", 5: "ZX", 6: "XY"}


def _matrix_from_canonical(values: dict[tuple[int, int], float]) -> np.ndarray:
    """按教科书 Voigt 编号给分量（(1,1)=C11、(4,6)=C46），矩阵自动对称。"""
    index = {label: position for position, label in enumerate(VOIGT_LABELS)}
    matrix = np.zeros((6, 6))
    for (a, b), value in values.items():
        i = index[_NUMBER_LABEL[a]]
        j = index[_NUMBER_LABEL[b]]
        matrix[i, j] = value
        matrix[j, i] = value
    return matrix


def _compliance_tensor(cij: np.ndarray) -> np.ndarray:
    """把 Voigt 柔度矩阵展开成 3×3×3×3：``S_ijkl = S_mn/(c_m·c_n)``。

    ``c_m`` 把工程切变 γ=2ε 的 2 吸收掉（应力用 τ、应变用 γ，两者不对称），
    这是唯一能让 ``1/E = S_ijkl n_i n_j n_k n_l`` 与 Voigt 形式对上的做法。
    """
    s = np.linalg.inv(np.asarray(cij, dtype=float))
    tensor = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for m in range(3):
                    row = _PAIR[i, j]
                    column = _PAIR[k, m]
                    tensor[i, j, k, m] = s[row, column] / (_SHEAR_SCALE[row] * _SHEAR_SCALE[column])
    return tensor


def _youngs_from_tensor(cij: np.ndarray, direction: tuple[float, float, float]) -> float:
    """独立路径：``1/E = S_ijkl·n_i n_j n_k n_l``（完全不看 Voigt 排列）。"""
    vector = np.asarray(direction, dtype=float)
    vector = vector / np.linalg.norm(vector)
    tensor = _compliance_tensor(cij)
    inverse = np.einsum("ijkl,i,j,k,l->", tensor, vector, vector, vector, vector)
    return 1.0 / inverse


def _criterion(stability, name: str):
    matching = [item for item in stability.criteria if item.name == name]
    assert len(matching) == 1, f"判据 {name!r} 不在 {[c.name for c in stability.criteria]}"
    return matching[0]


def _isotropic_matrix(bulk: float, shear: float) -> np.ndarray:
    """各向同性：C11=K+4G/3、C12=K−2G/3、C44=G（标准的 Lamé 换算）。"""
    matrix = np.zeros((6, 6))
    matrix[:3, :3] = bulk - 2.0 * shear / 3.0
    matrix[0, 0] = matrix[1, 1] = matrix[2, 2] = bulk + 4.0 * shear / 3.0
    matrix[3, 3] = matrix[4, 4] = matrix[5, 5] = shear
    return matrix


SI_CUBIC = _cubic_matrix(165.7, 63.9, 79.6)


# ---------------------------------------------------------------------------
# 1. 各向同性极限
# ---------------------------------------------------------------------------


def test_isotropic_voigt_reuss_hill_and_directional_youngs():
    """各向同性：三个平均都等于 K/G，E、ν、A^U 回到解析值，方向 E 处处相同。"""
    bulk, shear = 120.0, 45.0
    matrix = _isotropic_matrix(bulk, shear)
    moduli = isotropic_moduli(matrix)

    assert moduli.bulk_voigt == pytest.approx(bulk, rel=1e-12)
    assert moduli.bulk_reuss == pytest.approx(bulk, rel=1e-12)
    assert moduli.bulk_hill == pytest.approx(bulk, rel=1e-12)
    assert moduli.shear_voigt == pytest.approx(shear, rel=1e-12)
    assert moduli.shear_reuss == pytest.approx(shear, rel=1e-12)
    assert moduli.shear_hill == pytest.approx(shear, rel=1e-12)

    expected_youngs = 9.0 * bulk * shear / (3.0 * bulk + shear)
    expected_poisson = (3.0 * bulk - 2.0 * shear) / (2.0 * (3.0 * bulk + shear))
    assert moduli.youngs_modulus_hill == pytest.approx(expected_youngs, rel=1e-12)
    assert moduli.poisson_ratio_hill == pytest.approx(expected_poisson, rel=1e-12)
    assert moduli.pugh_ratio == pytest.approx(shear / bulk, rel=1e-12)
    assert moduli.universal_anisotropy == pytest.approx(0.0, abs=1e-12)
    assert moduli.maximum_asymmetry_gpa == pytest.approx(0.0, abs=1e-12)


def test_isotropic_directional_youngs_same_in_every_direction():
    """方向公式的自检：各向同性下任意方向的 E 都必须等于 Hill 平均的 E（相对 1e-10）。"""
    bulk, shear = 160.0, 70.0
    matrix = _isotropic_matrix(bulk, shear)
    expected = 9.0 * bulk * shear / (3.0 * bulk + shear)
    directions = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (1.0, 1.0, 0.0),
        (1.0, -1.0, 2.0),
        (0.3, -0.5, 0.81),
        (0.12, 0.99, -0.03),
    ]
    for direction in directions:
        value = youngs_modulus_direction(matrix, direction)
        assert value == pytest.approx(expected, rel=1e-10), direction

    # 极值扫描也必须给出同一个数（各向同性时 E_min = E_max = E）
    e_min, e_max, _, _ = directional_youngs_extrema(matrix)
    assert e_min == pytest.approx(expected, rel=1e-10)
    assert e_max == pytest.approx(expected, rel=1e-10)


def test_isotropic_stability_passes():
    stability = mechanical_stability(_isotropic_matrix(120.0, 45.0), crystal_system="cubic")
    assert stability.stable is True
    assert stability.eigenvalue_stable is True
    assert all(item.passed for item in stability.criteria)
    assert stability.eigenvalues == tuple(sorted(stability.eigenvalues))
    assert len(stability.eigenvalues) == 6


def test_compliance_is_actual_inverse_and_reported():
    analysis = elastic_analysis(SI_CUBIC, crystal_system="cubic")
    c = np.asarray(analysis.cij_gpa, dtype=float)
    s = np.asarray(analysis.compliance_gpa_inv, dtype=float)
    np.testing.assert_allclose(c @ s, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(c, SI_CUBIC, atol=1e-12)  # 本来对称，对称化不改它
    assert analysis.isotropic.maximum_asymmetry_gpa == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. pymatgen 交叉验证
# ---------------------------------------------------------------------------


def _pymatgen_tensor(cij: np.ndarray) -> ElasticTensor:
    """按 pymatgen 的 Voigt 顺序重排后构造；不重排会静默换掉切变标签。"""
    matrix = np.asarray(cij, dtype=float)[np.ix_(_PMG_PERMUTATION, _PMG_PERMUTATION)]
    return ElasticTensor.from_voigt(matrix)


def test_vrh_matches_pymatgen_on_random_positive_definite_tensors():
    """30 个固定种子的随机 SPD 矩阵：K/G/E/ν/A^U 与 pymatgen 相对 1e-8 一致。

    版本事实（2026.9.24）：``ElasticTensor`` 没有 ``youngs_modulus``/``poisson_ratio``
    属性；``y_mod`` 返回 **Pa**（内部乘了 9e9），所以这里除以 1e9 换成 GPa；
    ``homogeneous_poisson`` 与 (3B−2G)/(2(3B+G)) 代数恒等。
    """
    rng = np.random.default_rng(20261123)
    for case in range(30):
        generator = rng.normal(size=(6, 6)) * 3.0
        matrix = generator @ generator.T + 100.0 * np.eye(6)
        moduli = isotropic_moduli(matrix)
        reference = _pymatgen_tensor(matrix)

        assert moduli.bulk_hill == pytest.approx(reference.k_vrh, rel=1e-8), case
        assert moduli.shear_hill == pytest.approx(reference.g_vrh, rel=1e-8), case
        assert moduli.youngs_modulus_hill == pytest.approx(reference.y_mod / 1e9, rel=1e-8), case
        assert moduli.poisson_ratio_hill == pytest.approx(
            reference.homogeneous_poisson, rel=1e-8, abs=1e-12
        ), case
        assert moduli.universal_anisotropy == pytest.approx(
            reference.universal_anisotropy, rel=1e-8
        ), case

        # Voigt/Reuss 两个单侧平均也要对上（Hill 只是它们的算术平均）
        assert moduli.bulk_voigt == pytest.approx(reference.k_voigt, rel=1e-8), case
        assert moduli.shear_voigt == pytest.approx(reference.g_voigt, rel=1e-8), case
        assert moduli.bulk_reuss == pytest.approx(reference.k_reuss, rel=1e-8), case
        assert moduli.shear_reuss == pytest.approx(reference.g_reuss, rel=1e-8), case


# ---------------------------------------------------------------------------
# 3. 立方方向杨氏模量（Si 文献值）
# ---------------------------------------------------------------------------


def test_silicon_cubic_directional_youngs_matches_textbook():
    """Si（C11=165.7、C12=63.9、C44=79.6 GPa）：[100]/[110]/[111] 三个教科书公式。"""
    s = np.linalg.inv(SI_CUBIC)
    s11, s12, s44 = s[0, 0], s[0, 1], s[3, 3]
    assert s44 == pytest.approx(1.0 / 79.6, rel=1e-12)

    expected_100 = 1.0 / s11
    expected_111 = 1.0 / (s11 - 2.0 * (s11 - s12 - s44 / 2.0) / 3.0)
    expected_110 = 1.0 / (s11 - (s11 - s12 - s44 / 2.0) / 2.0)

    assert youngs_modulus_direction(SI_CUBIC, (1.0, 0.0, 0.0)) == pytest.approx(
        expected_100, rel=1e-12
    )
    assert youngs_modulus_direction(SI_CUBIC, (1.0, 1.0, 1.0)) == pytest.approx(
        expected_111, rel=1e-12
    )
    assert youngs_modulus_direction(SI_CUBIC, (1.0, 1.0, 0.0)) == pytest.approx(
        expected_110, rel=1e-12
    )
    # Si 的软方向是 ⟨100⟩、硬方向是 ⟨111⟩（E111 > E110 > E100）
    assert expected_111 > expected_110 > expected_100


# ---------------------------------------------------------------------------
# 3'. 用 3×3×3×3 张量收缩钉住 f 的切变位置（Voigt 顺序的独立回归）
# ---------------------------------------------------------------------------


def test_directional_youngs_matches_full_tensor_contraction():
    """``1/E = S_ijkl n⁴``（不看 Voigt 排列）必须与 fᵀSf 一致。

    这是"切变分量放在 f 的哪个位置"的唯一硬判据：换错位置（例如把 n1n2 放在
    ZX 位置）在各向同性/立方下完全看不出来，但正交/三斜会差百分之十几。
    """
    orthorhombic = _orthorhombic_matrix(
        c11=200.0, c22=190.0, c33=180.0, c12=80.0, c13=60.0, c23=40.0,
        c44=50.0, c55=70.0, c66=90.0,
    )  # fmt: skip
    triclinic = np.array(
        [
            [210.0, 70.0, 55.0, 12.0, -8.0, 6.0],
            [70.0, 195.0, 48.0, -5.0, 11.0, -4.0],
            [55.0, 48.0, 230.0, 7.0, -3.0, 9.0],
            [12.0, -5.0, 7.0, 65.0, 4.0, -2.0],
            [-8.0, 11.0, -3.0, 4.0, 72.0, 3.0],
            [6.0, -4.0, 9.0, -2.0, 3.0, 80.0],
        ]
    )
    directions = [
        (1.0, 1.0, 0.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.3, -0.5, 0.81),
        (-0.7, 0.2, 0.68),
    ]
    for matrix in (orthorhombic, triclinic):
        for direction in directions:
            assert youngs_modulus_direction(matrix, direction) == pytest.approx(
                _youngs_from_tensor(matrix, direction), rel=1e-12
            ), (matrix.tolist(), direction)


# ---------------------------------------------------------------------------
# 4. Born 判据逐条（每种晶系：失败例 + 通过例）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("matrix", "system", "failed_name"),
    [
        (_cubic_matrix(165.7, 63.9, -10.0), "cubic", "C44 > 0"),
        (_cubic_matrix(50.0, 60.0, 80.0), "cubic", "C11 - C12 > 0"),
        (_cubic_matrix(50.0, -60.0, 80.0), "cubic", "C11 + 2 C12 > 0"),
    ],
)
def test_cubic_named_criteria_fail_individually(matrix, system, failed_name):
    """立方三条各自单独失败：对应判据必须失败，其它两条通过，整体不稳定。"""
    stability = mechanical_stability(matrix, crystal_system=system)
    target = _criterion(stability, failed_name)
    assert target.passed is False
    assert target.value <= 0.0
    assert [item.passed for item in stability.criteria if item.name != failed_name] == [
        True,
        True,
    ]
    assert stability.stable is False
    assert stability.eigenvalue_stable is False


def test_cubic_silicon_criteria_all_pass():
    stability = mechanical_stability(SI_CUBIC, crystal_system="cubic")
    assert [item.name for item in stability.criteria] == [
        "C11 - C12 > 0",
        "C11 + 2 C12 > 0",
        "C44 > 0",
    ]
    assert all(item.passed for item in stability.criteria)
    assert stability.stable is True


@pytest.mark.parametrize(
    ("matrix", "failed_name"),
    [
        (_hexagonal_matrix(100.0, 120.0, 30.0, 200.0, 50.0, -10.0), "C11 - |C12| > 0"),
        (_hexagonal_matrix(200.0, 100.0, 180.0, 200.0, 50.0, 50.0), "C33 (C11 + C12) - 2 C13² > 0"),
        (_hexagonal_matrix(160.0, 50.0, 40.0, 180.0, -5.0, 55.0), "C44 > 0"),
        (_hexagonal_matrix(100.0, 40.0, 30.0, 200.0, 50.0, -5.0), "C66 > 0"),
    ],
)
def test_hexagonal_named_criteria_fail_individually(matrix, failed_name):
    stability = mechanical_stability(matrix, crystal_system="hexagonal")
    target = _criterion(stability, failed_name)
    assert target.passed is False
    assert target.value <= 0.0
    assert stability.stable is False


def test_hexagonal_criteria_pass():
    # C66=(C11−C12)/2 = (160−50)/2 = 55：六方的必然关系，通过例必须满足它
    matrix = _hexagonal_matrix(160.0, 50.0, 40.0, 180.0, 45.0, 55.0)
    stability = mechanical_stability(matrix, crystal_system="hexagonal")
    assert [item.name for item in stability.criteria] == [
        "C11 - |C12| > 0",
        "C33 (C11 + C12) - 2 C13² > 0",
        "C44 > 0",
        "C66 > 0",
    ]
    assert all(item.passed for item in stability.criteria)
    assert stability.stable is True


@pytest.mark.parametrize(
    ("matrix", "failed_name"),
    [
        (_hexagonal_matrix(200.0, 80.0, 60.0, 250.0, -10.0, 90.0), "C44 > 0"),
        (_hexagonal_matrix(100.0, 120.0, 30.0, 200.0, 50.0, 20.0), "C11 - C12 > 0"),
    ],
)
def test_tetragonal_named_criteria_fail_individually(matrix, failed_name):
    # 四方与六方的稀疏模式相同，但 C66 独立：上面两个矩阵的 C66 都不满足六方关系
    stability = mechanical_stability(matrix, crystal_system="tetragonal")
    target = _criterion(stability, failed_name)
    assert target.passed is False
    assert target.value <= 0.0
    assert stability.stable is False


def test_tetragonal_criteria_pass():
    matrix = _hexagonal_matrix(200.0, 80.0, 60.0, 250.0, 70.0, 90.0)
    stability = mechanical_stability(matrix, crystal_system="tetragonal")
    assert [item.name for item in stability.criteria] == [
        "C11 - |C12| > 0",
        "C33 (C11 + C12) - 2 C13² > 0",
        "C44 > 0",
        "C66 > 0",
        "C11 - C12 > 0",
    ]
    assert all(item.passed for item in stability.criteria)
    assert stability.stable is True


@pytest.mark.parametrize(
    ("matrix", "failed_name"),
    [
        (
            _orthorhombic_matrix(100.0, 110.0, 200.0, 105.0, 30.0, 30.0, 50.0, 50.0, 50.0),
            "C11·C22 - C12² > 0",
        ),
        (
            _orthorhombic_matrix(100.0, 100.0, 100.0, 90.0, 90.0, 0.0, 50.0, 50.0, 50.0),
            "C11·C22·C33 + 2·C12·C13·C23 - C11·C23² - C22·C13² - C33·C12² > 0",
        ),
        # 别用"恰好奇异"的矩阵（c13² = c11·c33，det 也恰好为 0）：特征值只剩 ±1e-14 的
        # 舍入噪声，`eigvalsh` 的符号随 LAPACK 平台变，`stable` 会随机判反
        # （0.2.0 公开树 GitHub CI 首跑就是这样红的）。c13=210 留 4100 GPa² 余量，
        # eigmin ≈ −10 GPa，判据与特征值两个断言都稳定。
        (
            _orthorhombic_matrix(200.0, 200.0, 200.0, 60.0, 210.0, 60.0, 60.0, 60.0, 60.0),
            "C11·C33 - C13² > 0",
        ),
    ],
)
def test_orthorhombic_named_criteria_fail_individually(matrix, failed_name):
    stability = mechanical_stability(matrix, crystal_system="orthorhombic")
    target = _criterion(stability, failed_name)
    assert target.passed is False
    assert target.value <= 0.0
    assert stability.stable is False


def test_orthorhombic_criteria_pass():
    matrix = _orthorhombic_matrix(
        c11=180.0, c22=200.0, c33=220.0, c12=60.0, c13=50.0, c23=40.0,
        c44=70.0, c55=75.0, c66=80.0,
    )  # fmt: skip
    stability = mechanical_stability(matrix, crystal_system="orthorhombic")
    assert len(stability.criteria) == 10
    assert all(item.passed for item in stability.criteria)
    assert stability.stable is True


def test_unimplemented_crystal_systems_use_eigenvalues_only():
    """三方/单斜/三斜：没有紧凑判据，只给特征值，notes 里必须说明。"""
    matrix = _matrix_from_canonical(
        {
            (1, 1): 200.0,
            (2, 2): 190.0,
            (3, 3): 210.0,
            (1, 2): 60.0,
            (1, 3): 50.0,
            (2, 3): 40.0,
            (1, 5): 10.0,
            (2, 5): -5.0,
            (3, 5): 8.0,
            (4, 4): 70.0,
            (4, 6): 6.0,
            (5, 5): 65.0,
            (6, 6): 80.0,
        }
    )
    for system in ("trigonal", "monoclinic", "triclinic"):
        stability = mechanical_stability(matrix, crystal_system=system)
        assert stability.criteria == ()
        assert stability.agrees_with_eigenvalues is True
        assert any("特征值判据" in note for note in stability.notes)


# ---------------------------------------------------------------------------
# 5. 命名判据与特征值结论一致
# ---------------------------------------------------------------------------


def test_named_criteria_agree_with_eigenvalues_everywhere():
    """所有构造出来的矩阵：命名判据结论必须与特征值结论一致（不一致本身就是信号）。"""
    cases = [
        (SI_CUBIC, "cubic"),
        (_cubic_matrix(50.0, 60.0, 80.0), "cubic"),
        (_cubic_matrix(50.0, -60.0, 80.0), "cubic"),
        (_cubic_matrix(165.7, 63.9, -10.0), "cubic"),
        (_hexagonal_matrix(160.0, 50.0, 40.0, 180.0, 45.0, 55.0), "hexagonal"),
        (_hexagonal_matrix(100.0, 120.0, 30.0, 200.0, 50.0, -10.0), "hexagonal"),
        (_hexagonal_matrix(200.0, 80.0, 60.0, 250.0, 70.0, 90.0), "tetragonal"),
        (_hexagonal_matrix(200.0, 80.0, 60.0, 250.0, -10.0, 90.0), "tetragonal"),
        (
            _orthorhombic_matrix(180.0, 200.0, 220.0, 60.0, 50.0, 40.0, 70.0, 75.0, 80.0),
            "orthorhombic",
        ),
        (
            _orthorhombic_matrix(100.0, 110.0, 200.0, 105.0, 30.0, 30.0, 50.0, 50.0, 50.0),
            "orthorhombic",
        ),
    ]
    for matrix, system in cases:
        stability = mechanical_stability(matrix, crystal_system=system)
        assert stability.agrees_with_eigenvalues is True, (system, stability.notes)
        assert stability.stable == stability.eigenvalue_stable
        named = all(item.passed for item in stability.criteria)
        assert named == stability.eigenvalue_stable, (system, stability.notes)

    # 随机三斜（无命名判据）：agrees 恒为 True，且 PD 矩阵必须判稳定
    rng = np.random.default_rng(7)
    for _ in range(5):
        generator = rng.normal(size=(6, 6)) * 4.0
        random_matrix = generator @ generator.T + 120.0 * np.eye(6)
        stability = mechanical_stability(random_matrix)
        assert stability.agrees_with_eigenvalues is True
        assert stability.stable is True
        assert stability.criteria == ()


# ---------------------------------------------------------------------------
# 6. 异常输入
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_matrix",
    [
        np.zeros((5, 5)),
        np.zeros((6, 7)),
        np.zeros(6),
        np.zeros((6, 6, 6)),
    ],
)
def test_non_six_by_six_matrix_raises(bad_matrix):
    with pytest.raises(ValueError, match="6×6"):
        elastic_analysis(bad_matrix)


def test_nan_and_inf_matrix_raises():
    nan_matrix = np.array(SI_CUBIC, dtype=float)
    nan_matrix[2, 3] = np.nan
    with pytest.raises(ValueError, match="NaN/inf"):
        elastic_analysis(nan_matrix)

    inf_matrix = np.array(SI_CUBIC, dtype=float)
    inf_matrix[4, 4] = np.inf
    with pytest.raises(ValueError, match="NaN/inf"):
        elastic_analysis(inf_matrix)


@pytest.mark.parametrize(
    ("direction", "message"),
    [
        ((0.0, 0.0, 0.0), "零向量"),
        ((1.0, 0.0), "3 个分量"),
        ((np.nan, 0.0, 1.0), "有限数"),
    ],
)
def test_bad_direction_raises(direction, message):
    with pytest.raises(ValueError, match=message):
        youngs_modulus_direction(SI_CUBIC, direction)


def test_bad_grid_resolution_raises():
    with pytest.raises(ValueError, match="n_theta"):
        directional_youngs_extrema(SI_CUBIC, n_theta=1)
    with pytest.raises(ValueError, match="n_phi"):
        directional_youngs_extrema(SI_CUBIC, n_phi=2)


def test_unknown_crystal_system_string_raises():
    with pytest.raises(ValueError, match="未知晶系"):
        elastic_analysis(SI_CUBIC, crystal_system="quasicrystal")


# ---------------------------------------------------------------------------
# 7. 非正定 C ⇒ ValueError（并要求先看稳定性）
# ---------------------------------------------------------------------------


def test_non_positive_definite_matrix_is_invertible_but_rejected():
    """C44<0 的立方矩阵 numpy 仍然能求逆——这正是必须显式检查正定性的原因。"""
    matrix = _cubic_matrix(165.7, 63.9, -10.0)
    assert np.linalg.inv(matrix) is not None  # 可逆，但没有物理意义

    with pytest.raises(ValueError, match="稳定性"):
        elastic_analysis(matrix, crystal_system="cubic")
    with pytest.raises(ValueError, match="稳定性"):
        isotropic_moduli(matrix)
    with pytest.raises(ValueError, match="稳定性"):
        compliance_matrix(matrix)


def test_non_positive_definite_message_points_to_stability_and_reports_eigenvalue():
    matrix = _cubic_matrix(165.7, 63.9, -10.0)
    with pytest.raises(ValueError, match="最小特征值") as excinfo:
        elastic_analysis(matrix, crystal_system="cubic")
    assert "-10" in str(excinfo.value)
    # 同一矩阵不走求逆时，稳定性函数必须能正常给出结论（CLI 应该先调它）
    stability = mechanical_stability(matrix, crystal_system="cubic")
    assert stability.stable is False
    assert stability.eigenvalues[0] == pytest.approx(-10.0)


# ---------------------------------------------------------------------------
# 晶系判定：张量模式 vs 结构
# ---------------------------------------------------------------------------


def test_crystal_system_from_tensor_patterns():
    assert crystal_system_from_tensor(SI_CUBIC) == "cubic"
    # 六方：C66=(C11−C12)/2 必须成立
    assert crystal_system_from_tensor(_hexagonal_matrix(160.0, 50.0, 40.0, 180.0, 45.0, 55.0)) == (
        "hexagonal"
    )
    # 四方：同样的稀疏模式，但 C66 独立 ⇒ 判 tetragonal
    assert crystal_system_from_tensor(_hexagonal_matrix(200.0, 80.0, 60.0, 250.0, 70.0, 90.0)) == (
        "tetragonal"
    )
    assert (
        crystal_system_from_tensor(
            _orthorhombic_matrix(180.0, 200.0, 220.0, 60.0, 50.0, 40.0, 70.0, 75.0, 80.0)
        )
        == "orthorhombic"
    )
    # -3m：唯一交叉常数在 C14 族（C24=−C14、C56=C14），C66=(C11−C12)/2。
    # 旧夹具（C14=10、C25=−10、C15=7、C24=−7、C56=0）违反 -3m 的 C15=C25=0 与
    # C56=C14，不是任何物理 -3m 张量；这里换成 α-Al₂O₃ 的实验常数
    # （Wachtman/Tefft/Lam/Stinchfield, J. Res. NBS 64A (1960) 213：
    # C11=496.8、C12=163.6、C13=110.9、C14=−23.5、C33=498.1、C44=147.4 GPa）。
    trigonal = _matrix_from_canonical(
        {
            (1, 1): 496.8,
            (2, 2): 496.8,
            (3, 3): 498.1,
            (1, 2): 163.6,
            (1, 3): 110.9,
            (2, 3): 110.9,
            (1, 4): -23.5,
            (2, 4): 23.5,
            (4, 4): 147.4,
            (5, 5): 147.4,
            (5, 6): -23.5,
            (6, 6): 0.5 * (496.8 - 163.6),
        }
    )
    assert crystal_system_from_tensor(trigonal) == "trigonal"
    # 旧的非物理夹具必须不再被判 trigonal（它连一个物理 -3m 零项模式都匹配不上）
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
    # 单斜（唯一轴 b）
    monoclinic = _matrix_from_canonical(
        {
            (1, 1): 180.0,
            (2, 2): 190.0,
            (3, 3): 200.0,
            (1, 2): 60.0,
            (1, 3): 50.0,
            (2, 3): 40.0,
            (1, 5): 10.0,
            (2, 5): -5.0,
            (3, 5): 8.0,
            (4, 4): 70.0,
            (4, 6): 6.0,
            (5, 5): 65.0,
            (6, 6): 80.0,
        }
    )
    assert crystal_system_from_tensor(monoclinic) == "monoclinic"
    # 三斜：没有任何零/相等模式
    rng = np.random.default_rng(11)
    generator = rng.normal(size=(6, 6)) * 4.0
    assert crystal_system_from_tensor(generator @ generator.T + 120.0 * np.eye(6)) == "triclinic"
    # 全零矩阵：没有模式可言，返回 None（调用方按 unknown 处理）
    assert crystal_system_from_tensor(np.zeros((6, 6))) is None


def test_crystal_system_from_tensor_tolerance_is_absolute_gpa():
    matrix = _hexagonal_matrix(160.0, 50.0, 40.0, 180.0, 45.0, 55.0)
    matrix[0, 4] += 0.5  # 让 C14 离开 0 0.5 GPa（模式被破坏 0.25 GPa）
    matrix[4, 0] += 0.5
    assert crystal_system_from_tensor(matrix, tolerance_gpa=1.0) == "hexagonal"
    # 0.1 GPa 容差下 0.5 GPa 的 C14 已破坏六方模式。旧断言期望 triclinic，是因为
    # A-2 把单斜-a 的零项写错（误把 C14 当零项）；修正后该张量恰好满足 2/m 唯一轴 a
    # 的 8 个零项（C14 是允许非零的交叉项）⇒ 单斜-a 模式，判 monoclinic。
    assert crystal_system_from_tensor(matrix, tolerance_gpa=0.1) == "monoclinic"
    with pytest.raises(ValueError, match="tolerance_gpa"):
        crystal_system_from_tensor(matrix, tolerance_gpa=-1.0)


def test_crystal_system_of_structure_prefers_real_symmetry():
    a = 5.43
    lattice = Lattice([[0.0, a / 2, a / 2], [a / 2, 0.0, a / 2], [a / 2, a / 2, 0.0]])
    diamond = Structure(lattice, ["Si", "Si"], [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    assert crystal_system_of(diamond) == "cubic"
    assert crystal_system_of(None) is None
    assert crystal_system_of("不是结构") is None


def test_crystal_system_argument_beats_structure_and_tensor():
    """crystal_system 参数优先于结构与张量模式（便于测试与"我知道它是什么"）。"""
    a = 5.43
    lattice = Lattice([[0.0, a / 2, a / 2], [a / 2, 0.0, a / 2], [a / 2, a / 2, 0.0]])
    diamond = Structure(lattice, ["Si", "Si"], [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])

    stability = mechanical_stability(SI_CUBIC, crystal_system="tetragonal", structure=diamond)
    assert stability.crystal_system == "tetragonal"
    assert any("调用方指定" in note for note in stability.notes)

    # 不指定时：结构优先（即使张量模式也是 cubic，来源说明必须写结构）
    from_structure = mechanical_stability(SI_CUBIC, structure=diamond)
    assert from_structure.crystal_system == "cubic"
    assert any("结构对称性" in note for note in from_structure.notes)


# ---------------------------------------------------------------------------
# 不对称矩阵：报告不对称度、用对称化结果
# ---------------------------------------------------------------------------


def test_asymmetric_input_is_symmetrized_and_asymmetry_reported():
    matrix = np.array(SI_CUBIC, dtype=float)
    matrix[0, 1] += 0.6  # 只改上三角：max|C−Cᵀ| = 0.6 GPa
    analysis = elastic_analysis(matrix, crystal_system="cubic")
    symmetrized = np.asarray(analysis.cij_gpa, dtype=float)
    np.testing.assert_allclose(symmetrized, symmetrized.T, atol=0.0)
    # 对称化取平均：改的那一项变成 +0.3，另一个方向也是 +0.3
    assert symmetrized[0, 1] == pytest.approx(SI_CUBIC[0, 1] + 0.3)
    assert analysis.isotropic.maximum_asymmetry_gpa == pytest.approx(0.6)
    assert any("不对称度" in note for note in analysis.notes)

    # 稳定性判据也必须基于对称化后的矩阵（否则 C12 取哪一半都说不清）
    stability = mechanical_stability(matrix, crystal_system="cubic")
    assert stability.stable is True
    assert any("0.600 GPa" in note for note in stability.notes)


# ---------------------------------------------------------------------------
# 方向极值扫描
# ---------------------------------------------------------------------------


def test_directional_extrema_for_silicon():
    """Si 的软方向是 ⟨100⟩（网格恰好命中）、硬方向是 ⟨111⟩。"""
    e_min, e_max, direction_min, direction_max = directional_youngs_extrema(SI_CUBIC)
    e100 = youngs_modulus_direction(SI_CUBIC, (1.0, 0.0, 0.0))
    e111 = youngs_modulus_direction(SI_CUBIC, (1.0, 1.0, 1.0))
    assert e_min == pytest.approx(e100, rel=1e-9)
    assert e_max == pytest.approx(e111, rel=1e-3)  # 网格步长决定精度
    assert abs(max(abs(v) for v in direction_min)) == pytest.approx(1.0)
    # 硬方向是某个 ⟨111⟩（(111) 与 (-11-1) 等在立方对称下等价，比的应该是 |分量|）。
    # 容差 0.02 来自 91×181 网格的 2° 角度步长：θ111=54.74° 落在 54°/56° 之间。
    hard = np.array(direction_max, dtype=float)
    hard = hard / np.linalg.norm(hard)
    np.testing.assert_allclose(np.sort(np.abs(hard)), np.full(3, 1.0 / np.sqrt(3.0)), atol=2e-2)
    # 各向异性比与 E_max/E_min 是同一个数
    analysis = elastic_analysis(SI_CUBIC, crystal_system="cubic")
    assert analysis.youngs_modulus_anisotropy_ratio == pytest.approx(e_max / e_min)


def test_elastic_analysis_fields_are_consistent():
    analysis = elastic_analysis(SI_CUBIC, crystal_system="cubic")
    assert analysis.youngs_modulus_min <= analysis.youngs_modulus_max
    assert len(analysis.cij_gpa) == 6
    assert all(len(row) == 6 for row in analysis.cij_gpa)
    assert len(analysis.compliance_gpa_inv) == 6
    assert analysis.stability.crystal_system == "cubic"
    assert analysis.isotropic.bulk_hill == pytest.approx(97.8333, rel=1e-4)


def test_directional_youngs_does_not_mutate_input():
    matrix = np.array(SI_CUBIC, dtype=float)
    before = matrix.copy()
    youngs_modulus_direction(matrix, (1.0, 2.0, 3.0))
    isotropic_moduli(matrix)
    np.testing.assert_array_equal(matrix, before)
