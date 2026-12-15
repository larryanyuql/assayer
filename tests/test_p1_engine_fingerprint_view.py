"""P1 回归（P-2 契约）：``EngineAdapter.fingerprint_view`` 把已解析参数投影成 cache_key 视图。

设计文档 §3.6 / §3.2.1：``cache_key`` 只由配方 ``fingerprint_keys`` 声明的科学输入
决定。投影必须满足四件事：

1. 只含**声明的键**（``cores_total``/``NCORE``/``SYSTEM`` 等运维参数不出现）；
2. 别名/复合键要展开成真实参数（VASP 的 ``KPOINTS_density``/``LDAU``/``POTCAR_hash``，
   QE 的 ``KPOINTS_density``/``pseudo_hash``）；
3. 缺键写 ``None``（不省略）——"配方声明了就一定进 cache_key"；
4. 值是确定性、可 JSON 序列化的纯结构；换核数布局投影不变。
"""

from __future__ import annotations

import json

import pytest

from assayer.engines.base import EngineAdapter
from assayer.engines.plugins.qe.adapter import QEAdapter
from assayer.engines.vasp.adapter import VaspAdapter

VASP_KEYS = [
    "functional",
    "ENCUT",
    "KPOINTS_density",
    "LDAU",
    "POTCAR_hash",
    "ISIF",
    "EDIFFG",
    "ISPIN",
    "IVDW",
]

QE_KEYS = [
    "functional",
    "ecutwfc",
    "ecutrho",
    "KPOINTS_density",
    "pseudo_hash",
    "calculation",
    "nspin",
    "occupations",
    "lda_u",
    "dispersion",
]

#: k 点采样参数的规范键（独立手写；与实现里的常量无关，只按契约列全）
KPOINT_CANONICAL = (
    "kpoints_grid",
    "kpoints_scheme",
    "kpoints_density",
    "kpoints_line_density",
    "kpoints_path",
    "kpoints_shift",
    "kpoints_gamma_centered",
    "kpoints_center_point",
    "kpoints_radius",
    "kpoints_spacing",
)


def _expected_kpoints(**values) -> dict:
    expected = dict.fromkeys(KPOINT_CANONICAL)
    expected.update(values)
    return expected


@pytest.fixture
def vasp() -> VaspAdapter:
    return VaspAdapter()


@pytest.fixture
def qe() -> QEAdapter:
    return QEAdapter()


def _vasp_parameters(**overrides) -> dict:
    parameters = {
        "functional": "PBE",
        "ENCUT": 520,
        "ISIF": 3,
        "EDIFFG": -0.02,
        "ISPIN": 2,
        "IVDW": 11,
        "kpoints_grid": [6, 6, 4],
        "kpoints_scheme": "auto_density",
        "ldaul": {"Ce": 3, "O": -1},
        "ldauu": {"Ce": 4.5, "O": 0.0},
        "ldauj": [0.0, 0.0],
        "ldautype": 2,
        "lda_u": True,
        "pseudopotential_hash": "abc123",
        "potcar_variants": {"Ce": "PAW_PBE/Ce/POTCAR", "O": "PAW_PBE/O/POTCAR"},
        # 运维参数：绝不能进指纹
        "cores_total": 128,
        "NCORE": 8,
        "SYSTEM": "CeO2/scf",
        "pseudopotential_index_hash": "index-hash",
        "kpoints_effective_density": 42.0,
    }
    parameters.update(overrides)
    return parameters


# ---------------------------------------------------------------------------
# VASP：别名展开 + 只含声明键 + 缺键 None
# ---------------------------------------------------------------------------


def test_vasp_fingerprint_view_contains_only_declared_keys_in_order(vasp):
    view = vasp.fingerprint_view(_vasp_parameters(), VASP_KEYS)
    assert list(view) == VASP_KEYS
    assert set(view) == set(VASP_KEYS)
    for operational in ("cores_total", "NCORE", "SYSTEM", "pseudopotential_index_hash"):
        assert operational not in view
    # 未声明键即使存在于参数里也不出现在投影里
    subset = vasp.fingerprint_view(_vasp_parameters(), ["functional", "ENCUT"])
    assert subset == {"functional": "PBE", "ENCUT": 520}


def test_vasp_fingerprint_view_expands_aliases(vasp):
    view = vasp.fingerprint_view(_vasp_parameters(), VASP_KEYS)
    assert view["KPOINTS_density"] == _expected_kpoints(
        kpoints_grid=[6, 6, 4], kpoints_scheme="auto_density"
    )
    assert view["LDAU"] == {
        "ldaul": {"Ce": 3, "O": -1},
        "ldauu": {"Ce": 4.5, "O": 0.0},
        "ldauj": [0.0, 0.0],
        "ldautype": 2,
        "lda_u": True,
    }
    assert view["POTCAR_hash"] == {
        "pseudopotential_hash": "abc123",
        "potcar_variants": {"Ce": "PAW_PBE/Ce/POTCAR", "O": "PAW_PBE/O/POTCAR"},
    }
    assert view["EDIFFG"] == -0.02
    assert view["ISPIN"] == 2
    assert view["IVDW"] == 11


def test_vasp_fingerprint_view_accepts_uppercase_incar_aliases(vasp):
    """显式 INCAR 标签（LDAUL/LDAUU/LDAUTYPE/LDAUJ）与语义键是同一份事实。"""
    parameters = _vasp_parameters(
        ldaul=None,
        ldauu=None,
        ldauj=None,
        ldautype=None,
        lda_u=None,
        LDAUL=[3, -1],
        LDAUU=[4.5, 0.0],
        LDAUJ=[0.5, 0.0],
        LDAUTYPE=1,
        LDAU=True,
    )
    for key in ("ldaul", "ldauu", "ldauj", "ldautype", "lda_u"):
        parameters.pop(key, None)
    view = vasp.fingerprint_view(parameters, ["LDAU"])
    assert view["LDAU"] == {
        "ldaul": [3, -1],
        "ldauu": [4.5, 0.0],
        "ldauj": [0.5, 0.0],
        "ldautype": 1,
        "lda_u": True,
    }


def test_vasp_fingerprint_view_writes_none_for_missing_keys(vasp):
    view = vasp.fingerprint_view({"functional": "PBE"}, VASP_KEYS)
    assert set(view) == set(VASP_KEYS)
    assert view["functional"] == "PBE"
    assert view["ENCUT"] is None
    assert view["ISIF"] is None
    assert view["KPOINTS_density"] == _expected_kpoints()
    assert view["LDAU"] == {
        "ldaul": None,
        "ldauu": None,
        "ldauj": None,
        "ldautype": None,
        "lda_u": None,
    }
    assert view["POTCAR_hash"] == {
        "pseudopotential_hash": None,
        "potcar_variants": None,
    }


def test_vasp_fingerprint_view_is_json_serializable_and_deterministic(vasp):
    first = vasp.fingerprint_view(_vasp_parameters(), VASP_KEYS)
    reordered = dict(reversed(list(_vasp_parameters().items())))
    second = vasp.fingerprint_view(reordered, VASP_KEYS)
    assert first == second
    text = json.dumps(first, sort_keys=True, ensure_ascii=False)
    assert json.loads(text) == json.loads(json.dumps(second, sort_keys=True))


def test_vasp_fingerprint_view_ignores_cores_layout(vasp):
    """P-2 的核心不变量：核数布局（运维参数）不得改变投影。"""
    base = _vasp_parameters()
    small = dict(base, cores_total=8, NCORE=2)
    large = dict(base, cores_total=256, NCORE=8)
    assert vasp.fingerprint_view(base, VASP_KEYS) == vasp.fingerprint_view(small, VASP_KEYS)
    assert vasp.fingerprint_view(base, VASP_KEYS) == vasp.fingerprint_view(large, VASP_KEYS)


#: 四种非 auto_density 采样方案：改任一采样参数都必须改变投影（P-2 修复项）。
_SAMPLING_CASES = [
    (
        {
            "kpoints_scheme": "line",
            "kpoints_line_density": 60,
            "kpoints_path": "auto_high_symmetry",
        },
        {"kpoints_line_density": 120},
    ),
    (
        {
            "kpoints_scheme": "patch",
            "kpoints_center_point": [0.5, 0.5, 0.5],
            "kpoints_radius": 0.1,
            "kpoints_spacing": 0.02,
        },
        {"kpoints_radius": 0.2},
    ),
    (
        {"kpoints_scheme": "explicit", "kpoints_grid": [8, 8, 6], "kpoints_shift": [0, 0, 0]},
        {"kpoints_shift": [0.5, 0.5, 0.5]},
    ),
    (
        {"kpoints_scheme": "gamma", "kpoints_gamma_centered": True},
        {"kpoints_gamma_centered": False},
    ),
]


@pytest.mark.parametrize("base, change", _SAMPLING_CASES)
def test_vasp_kpoints_sampling_changes_enter_fingerprint(vasp, base, change):
    first = vasp.fingerprint_view(dict(base), ["KPOINTS_density"])["KPOINTS_density"]
    changed = {**base, **change}
    second = vasp.fingerprint_view(changed, ["KPOINTS_density"])["KPOINTS_density"]
    assert first != second, f"{base} 改 {change} 后投影不变：换采样会命中旧缓存"
    for name, value in changed.items():
        assert second[name] == value


@pytest.mark.parametrize("base, change", _SAMPLING_CASES)
def test_qe_kpoints_sampling_changes_enter_fingerprint(qe, base, change):
    first = qe.fingerprint_view(dict(base), ["KPOINTS_density"])["KPOINTS_density"]
    changed = {**base, **change}
    second = qe.fingerprint_view(changed, ["KPOINTS_density"])["KPOINTS_density"]
    assert first != second, f"{base} 改 {change} 后 QE 投影不变"


# ---------------------------------------------------------------------------
# QE：同一契约，按 QE 解析参数名展开
# ---------------------------------------------------------------------------


def test_qe_fingerprint_view_expands_kpoints_and_pseudo_hash(qe):
    parameters = {
        "functional": "PBE",
        "ecutwfc": 60.0,
        "ecutrho": 480.0,
        "kpoints_grid": [4, 4, 4],
        "kpoints_shift": [0.5, 0.5, 0.5],
        "pseudopotential_hash": "qe-hash",
        "calculation": "relax",
        "nspin": 2,
        "occupations": "smearing",
        "lda_u": True,
        "dispersion": "D3BJ",
        "cores_total": 64,
    }
    view = qe.fingerprint_view(parameters, QE_KEYS)
    assert list(view) == QE_KEYS
    assert "cores_total" not in view
    assert view["KPOINTS_density"] == _expected_kpoints(
        kpoints_grid=[4, 4, 4], kpoints_shift=[0.5, 0.5, 0.5]
    )
    assert view["pseudo_hash"] == {"pseudopotential_hash": "qe-hash"}
    assert view["ecutwfc"] == 60.0
    assert view["nspin"] == 2


def test_qe_fingerprint_view_writes_none_for_missing_keys(qe):
    view = qe.fingerprint_view({"calculation": "scf"}, QE_KEYS)
    assert view["calculation"] == "scf"
    assert view["KPOINTS_density"] == _expected_kpoints()
    assert view["pseudo_hash"] == {"pseudopotential_hash": None}
    assert view["functional"] is None
    json.dumps(view, sort_keys=True)


# ---------------------------------------------------------------------------
# 默认实现：大小写不敏感精确匹配（无别名引擎可直接用）
# ---------------------------------------------------------------------------


def test_default_fingerprint_view_is_case_insensitive_exact_match():
    class _PlainEngine:
        pass

    view = EngineAdapter.fingerprint_view(
        _PlainEngine(),
        {"ENCUT": 520, "ediffg": -0.01, "cores_total": 128},
        ["ENCUT", "EDIFFG", "MISSING"],
    )
    assert view == {"ENCUT": 520, "EDIFFG": -0.01, "MISSING": None}
    json.dumps(view, sort_keys=True)
