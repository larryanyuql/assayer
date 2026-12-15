"""P0-B6 回归：带电缺陷 Makov-Payne 一阶镜像修正的**符号**。

Makov & Payne (1985) 的一阶镜像电荷项对立方超胞、电荷 q 的缺陷是

    E_corr = − q²·e²·α / (2·ε·L)        α = 2.837297（立方 Madelung 常数）

即**负**修正：它把带电缺陷的能量**往下**修，所以形成能里要**减去**它的绝对值。
2026-12-13 的审查（B-6）发现实现在 ``--epsilon`` 下把这个正量**加上去**，导致
E_f 偏高 2|E_corr|、跃迁能级随之系统偏移。

本文件的所有期望值都由常数**手算**给出（不调用被测函数算期望）：

    e² = 14.399645 eV·Å，q = 1，ε = 10，L = 10 Å
    |E_corr| = 1² × 14.399645 × 2.837297 / (2 × 10 × 10)
             = 40.85606956 / 200 = 0.2042803478 eV ≈ 0.2043 eV
"""

from __future__ import annotations

import pytest

from assayer.analysis.stability import (
    defect_formation_energy,
    makov_payne_correction,
    transition_levels,
)

#: 第一性原理的 e²/(4πε₀)（eV·Å）与立方超胞 Madelung 常数（与实现独立的手算常数）
E2_EV_ANGSTROM = 14.399645
MADELUNG_CUBIC = 2.837297

#: q=1、ε=10、L=10 Å 时的 |E_corr| 手算值（≈ 0.2042803478 eV）
HAND_CORR = E2_EV_ANGSTROM * MADELUNG_CUBIC / (2.0 * 10.0 * 10.0)


def _defect(**kwargs):
    """构造一个最小合法缺陷体系：体相 Si64 → 缺陷 Si63，E 差 5 eV、μ_Si = −5.5。"""
    payload = {
        "defect_energy_ev": -300.0,
        "bulk_energy_ev": -305.0,
        "defect_composition": {"Si": 63},
        "bulk_composition": {"Si": 64},
        "mu": {"Si": -5.5},
    }
    payload.update(kwargs)
    return defect_formation_energy(**payload)


def test_makov_payne_returns_positive_magnitude():
    """函数返回的是**大小** |E_corr|（正值），不是带符号的物理修正项。"""
    correction = makov_payne_correction(1, epsilon=10.0, cell_length_ang=10.0)
    # 手算：14.399645 × 2.837297 / (2 × 10 × 10) = 0.2042803478 eV
    assert correction == pytest.approx(HAND_CORR, rel=0.0, abs=1e-12)
    assert correction == pytest.approx(0.2043, abs=1e-4)
    # 方向：物理修正项 E_corr = −|E_corr|，函数只给大小，所以必须是正数
    assert correction > 0.0
    # q² 标度：q=2 是 4 倍
    assert makov_payne_correction(2, epsilon=10.0, cell_length_ang=10.0) == pytest.approx(
        4.0 * HAND_CORR, rel=0.0, abs=1e-12
    )
    # 中性缺陷没有镜像修正
    assert makov_payne_correction(0, epsilon=10.0, cell_length_ang=10.0) == 0.0


@pytest.mark.parametrize("charge", [1, -1])
def test_charged_formation_energy_is_lowered_by_correction(charge: int):
    """带电缺陷：把 |E_corr| 传进去后 E_f 必须**低** |E_corr|（不是高 2|E_corr|）。"""
    correction = makov_payne_correction(charge, epsilon=10.0, cell_length_ang=10.0)
    assert correction == pytest.approx(HAND_CORR, rel=0.0, abs=1e-12)

    uncorrected = _defect(charge=charge, potential_alignment_ev=0.2)
    corrected = _defect(charge=charge, potential_alignment_ev=0.2, correction_ev=correction)

    # 未修正 base = −0.5（缺陷能差） + q·ΔV(0.2) = −0.3（q=+1）或 −0.7（q=−1）
    hand_base = -0.5 + charge * 0.2
    assert uncorrected.base_formation_energy_ev == pytest.approx(hand_base)
    # 修正后 base 恰好低 |E_corr|
    assert corrected.base_formation_energy_ev == pytest.approx(hand_base - HAND_CORR)
    # 关键断言：方向必须是"更低"，差值恰好是 |E_corr|
    assert corrected.formation_energy_ev == pytest.approx(
        uncorrected.formation_energy_ev - HAND_CORR
    )
    # 存储字段也按约定存正值大小
    assert corrected.correction_ev == pytest.approx(HAND_CORR)
    # q·E_F 项只与电荷有关，不受修正影响
    assert corrected.formation_energy_at(0.5) == pytest.approx(
        uncorrected.formation_energy_at(0.5) - HAND_CORR
    )


def test_neutral_defect_unaffected_by_zero_correction():
    """q=0 时 makov_payne_correction 返回 0，形成能不变。"""
    correction = makov_payne_correction(0, epsilon=10.0, cell_length_ang=10.0)
    plain = _defect(charge=0)
    with_zero = _defect(charge=0, correction_ev=correction)
    assert plain.base_formation_energy_ev == pytest.approx(-0.5)
    assert with_zero.base_formation_energy_ev == pytest.approx(plain.base_formation_energy_ev)
    assert with_zero.formation_energy_ev == pytest.approx(plain.formation_energy_ev)


def test_transition_level_uses_corrected_bases():
    """ε(0/+1) 用已减修正的 E_f(0) 算：解析值 = −5.9 + 0.2042803478 = −5.6957196522 eV。"""
    # q=0 与 q=+1 的缺陷总能都取 −300（都能差 base = −0.5），只差电荷项。
    neutral = _defect(charge=0, potential_alignment_ev=0.3, vbm_ev=5.6)
    charged = _defect(
        charge=1,
        potential_alignment_ev=0.3,
        vbm_ev=5.6,
        correction_ev=makov_payne_correction(1, epsilon=10.0, cell_length_ang=10.0),
    )
    # E_f(q=+1, 0)：base −0.5 + q·ΔV(0.3) + q·E_VBM(5.6) − |E_corr|
    assert charged.base_formation_energy_ev == pytest.approx(5.4 - HAND_CORR, rel=0.0, abs=1e-12)
    levels = transition_levels([neutral, charged], band_gap_ev=1.1)
    assert len(levels) == 1
    level = levels[0]
    assert level.charges == (0, 1)
    # 手算：ε(0/+1) = [E_f(0,0) − E_f(+1,0)] / (1 − 0) = −0.5 − (5.4 − |E_corr|)
    #                = −5.9 + 0.2042803478 = −5.6957196522 eV
    assert level.energy_ev == pytest.approx(-5.9 + HAND_CORR, rel=0.0, abs=1e-9)
    # 与"没减修正"的错口径相比，能级恰好向上移 |E_corr|（旧实现得到的是 −5.9）
    uncorrected_charged = _defect(charge=1, potential_alignment_ev=0.3, vbm_ev=5.6)
    uncorrected_level = transition_levels([neutral, uncorrected_charged], band_gap_ev=1.1)[0]
    assert uncorrected_level.energy_ev == pytest.approx(-5.9, rel=0.0, abs=1e-9)
    assert level.energy_ev == pytest.approx(uncorrected_level.energy_ev + HAND_CORR, abs=1e-9)


def test_negative_correction_magnitude_is_rejected():
    """correction_ev 约定为大小 |E_corr|：传负数（把物理负修正直接塞进来）要报错。"""
    with pytest.raises(ValueError, match="非负"):
        _defect(charge=1, potential_alignment_ev=0.2, correction_ev=-HAND_CORR)


@pytest.mark.parametrize(
    ("epsilon", "cell_length_ang", "match"),
    [
        (0.0, 10.0, "介电常数"),
        (-2.0, 10.0, "介电常数"),
        (10.0, 0.0, "超胞边长"),
        (10.0, -5.0, "超胞边长"),
    ],
)
def test_invalid_inputs_still_raise(epsilon: float, cell_length_ang: float, match: str):
    """非法介电常数/超胞边长仍抛 ValueError（原有校验不能被改坏）。"""
    with pytest.raises(ValueError, match=match):
        makov_payne_correction(1, epsilon=epsilon, cell_length_ang=cell_length_ang)
