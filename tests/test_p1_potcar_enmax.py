"""P1 回归（审查报告 E-1/E-2/E-3，测试缺口 T13）：POTCAR 目录名解析、ENMAX 索引与 ENCUT 回退。

断言来源是**VASP 官方 POTCAR 命名约定与 VASP wiki 口径**（元素符号 + 变体后缀
``_s/_pv/_sv/_d``、``.75`` 版本后缀、``<家族>/<变体>/POTCAR`` 目录布局），以及
"ENCUT ≥ 1.3 × max(ENMAX)"这条独立可手算的规则；不 import 实现里的元素表/常量
当期望值（只在需要定位目录时用 ``_element_from_variant`` 这个被测函数本身）。
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pymatgen.core import Lattice, Structure

from assayer.cli.commands import doctor as doctor_module
from assayer.engines.base import ValidationContext
from assayer.engines.vasp.adapter import VaspAdapter
from assayer.engines.vasp.potcar import (
    _element_from_variant,
    load_enmax_index,
    write_enmax_index,
)
from assayer.models.calc import CalcSpec, Request
from assayer.models.material import MaterialSpec
from assayer.models.plan import PlanStep, Severity
from assayer.planner.plan import Planner


def _potcar_text(family: str, variant: str, *, enmax: float, zval: float) -> str:
    """按 VASP 官方 POTCAR 抬头格式手写夹具（只含索引需要的元数据行）。"""
    return (
        f"  {family} {variant} 05Jan2001\n"
        "   8.00000000000000\n"
        " parameters from PSCTR are:\n"
        "   VRHFIN =X: s2p4\n"
        f"   POMASS =  15.999; ZVAL   =   {zval:6.3f}    mass and valenz\n"
        f"   ENMAX  =  {enmax:8.3f}; ENMIN  =  250.000 eV\n"
    )


def _make_library(tmp_path: Path, layout: list[tuple[str, str, float]]) -> Path:
    root = tmp_path / "potcar_library"
    for family, variant, enmax in layout:
        directory = root / family / variant
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "POTCAR").write_text(
            _potcar_text(family, variant, enmax=enmax, zval=6.0), encoding="utf-8"
        )
    return root


def _material(*species: str) -> MaterialSpec:
    coordinates = [[0.1 * index, 0.1 * index, 0.1 * index] for index in range(len(species))]
    return MaterialSpec(structure=Structure(Lattice.cubic(5.0), list(species), coordinates))


def _index_file(tmp_path: Path, name: str, elements: dict[str, dict[str, object]]) -> Path:
    target = tmp_path / name
    target.write_text(yaml.safe_dump({"elements": elements}), encoding="utf-8")
    return target


def _step(parameters: dict[str, object]) -> PlanStep:
    return PlanStep(
        id="p1-potcar/s",
        recipe_id="structure_optimization",
        recipe_version="1.0.0",
        step_name="relax_ions",
        engine="vasp",
        resolved_parameters=dict(parameters),
    )


def _codes(diagnostics) -> set[str]:
    return {diagnostic.code for diagnostic in diagnostics}


# ---------------------------------------------------------------------------
# E-1：POTCAR 目录名 → 元素（单字母元素不能丢、变体后缀不能当元素）
# ---------------------------------------------------------------------------


def test_single_letter_elements_are_recognised_from_real_directory_names():
    """VASP 官方目录名：O / O_s / H / H.75 的元素都是单字母符号。"""
    cases = {
        "O": "O",
        "O_s": "O",  # 不是锇 Os
        "H": "H",
        "H.75": "H",  # 版本后缀 .75
        "C_h": "C",  # 不是铯 Cs / 钙 Ca
        "N_s": "N",
        "P_h": "P",
        "S_h": "S",
        "F_h": "F",
    }
    for variant, expected in cases.items():
        assert _element_from_variant(variant) == expected, f"{variant} 应对应 {expected}"


def test_two_letter_elements_keep_element_and_drop_variant_suffix():
    cases = {
        "Fe": "Fe",
        "Fe_pv": "Fe",
        "Li_sv": "Li",
        "Ga_d": "Ga",
        "Si": "Si",
        "Fe/POTCAR": "Fe",
        "PAW_PBE/Fe_pv/POTCAR": "Fe",
    }
    for variant, expected in cases.items():
        assert _element_from_variant(variant) == expected, f"{variant} 应对应 {expected}"


def test_element_parsing_is_case_insensitive_but_rejects_family_and_garbage():
    assert _element_from_variant("o") == "O"
    assert _element_from_variant("FE_PV") == "Fe"
    # 家族目录（PAW_PBE 等）不是元素；变体后缀也不能拼成"元素"
    assert _element_from_variant("PAW_PBE") is None
    assert _element_from_variant("standard") is None
    assert _element_from_variant("") is None
    # O_s 不能按"字母拼接"误判成 Os（锇）
    assert _element_from_variant("O_s") != "Os"


def test_written_index_reads_back_single_letter_elements(tmp_path):
    """doctor 生成的索引必须包含 H/O 等单字母元素，且只写索引与哈希。"""
    root = _make_library(
        tmp_path,
        [
            ("PAW_PBE", "H", 250.0),
            ("PAW_PBE", "O", 400.0),
            ("PAW_PBE", "Fe_pv", 293.0),
            ("PAW_PBE", "Si", 245.345),
        ],
    )
    target = write_enmax_index(root, tmp_path / "index.yaml")
    index = load_enmax_index(target)
    assert {"H", "O", "Fe", "Si"} <= set(index)
    assert index["O"]["enmax"] == pytest.approx(400.0)
    assert index["H"]["enmax"] == pytest.approx(250.0)
    assert index["Fe"]["variant"] == "Fe_pv"
    assert index["O"]["source"] == "PAW_PBE/O/POTCAR"
    # 只写索引与哈希：不得包含赝势正文（全局判据 5）
    text = target.read_text(encoding="utf-8")
    assert "VRHFIN" not in text
    assert "POMASS" not in text


# ---------------------------------------------------------------------------
# E-3：索引按泛函家族选择，跨家族不取最大
# ---------------------------------------------------------------------------


def test_write_index_prefers_paw_pbe_and_respects_family_hint(tmp_path):
    root = _make_library(
        tmp_path,
        [
            ("PAW_PBE", "Si", 245.345),
            ("PAW_LDA", "Si", 260.0),
            ("PAW_PW91", "Si", 280.0),
        ],
    )
    target = tmp_path / "index.yaml"

    write_enmax_index(root, target)
    default_entry = load_enmax_index(target)["Si"]
    # 默认优先 PAW_PBE（PBE 是平台默认泛函），不是"ENMAX 最大的 PAW_PW91"
    assert default_entry["source"] == "PAW_PBE/Si/POTCAR"
    assert default_entry["enmax"] == pytest.approx(245.345)
    assert set(default_entry["families"]) == {"PAW_PBE", "PAW_LDA", "PAW_PW91"}

    write_enmax_index(root, target, family_hint="PAW_LDA")
    lda_entry = load_enmax_index(target)["Si"]
    assert lda_entry["source"] == "PAW_LDA/Si/POTCAR"
    assert lda_entry["enmax"] == pytest.approx(260.0)

    write_enmax_index(root, target, family_hint="PAW_PW91")
    pw91_entry = load_enmax_index(target)["Si"]
    assert pw91_entry["source"] == "PAW_PW91/Si/POTCAR"
    assert pw91_entry["enmax"] == pytest.approx(280.0)


def test_write_index_records_candidates_when_requested_family_is_missing(tmp_path):
    """请求家族缺某个元素时不得静默取最大值：候选进 families、选择原因进 diagnostics。"""
    root = _make_library(
        tmp_path,
        [
            ("PAW_PBE", "Si", 245.345),
            ("PAW_PBE", "O", 400.0),
            ("PAW_LDA", "O", 450.0),
        ],
    )
    target = write_enmax_index(root, tmp_path / "index.yaml", family_hint="PAW_PBE_54_GW")
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    codes = {item["code"] for item in payload["diagnostics"]}
    assert "enmax_family_hint_unmatched" in codes
    # 请求家族不存在时按默认偏好（PAW_PBE）选择，并记录该元素的全部候选
    assert payload["elements"]["Si"]["source"] == "PAW_PBE/Si/POTCAR"
    assert set(payload["elements"]["O"]["families"]) == {"PAW_PBE", "PAW_LDA"}
    assert payload["elements"]["O"]["enmax"] == pytest.approx(400.0)

    # 请求家族只缺部分元素：缺的元素记录 fallback，其余按请求家族
    target = write_enmax_index(root, tmp_path / "index2.yaml", family_hint="PAW_LDA")
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    fallback = [
        item for item in payload["diagnostics"] if item["code"] == "enmax_family_hint_fallback"
    ]
    assert [item["element"] for item in fallback] == ["Si"]
    assert payload["elements"]["O"]["source"] == "PAW_LDA/O/POTCAR"


def test_write_index_flags_gw_only_library_without_hint(tmp_path):
    """库里只有 GW 版赝势且未指定家族时：写诊断，不把它当普通 GGA 赝势静默使用。"""
    root = _make_library(tmp_path, [("PAW_PBE_54_GW", "Si", 300.0)])
    target = write_enmax_index(root, tmp_path / "index.yaml")
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    codes = {item["code"] for item in payload["diagnostics"]}
    assert "enmax_family_gw_without_hint" in codes
    assert payload["elements"]["Si"]["source"] == "PAW_PBE_54_GW/Si/POTCAR"
    assert "PAW_PBE_54_GW" in payload["elements"]["Si"]["families"]


# ---------------------------------------------------------------------------
# E-2：enmax_for 不再吞错 —— ENCUT 回退可见且区分原因
# ---------------------------------------------------------------------------


def test_complete_index_gives_encut_from_enmax_without_fallback(tmp_path):
    index_path = _index_file(
        tmp_path,
        "complete.yaml",
        {
            "Si": {"enmax": 245.345, "variant": "Si"},
            "O": {"enmax": 400.0, "variant": "O"},
        },
    )
    engine = VaspAdapter(enmax_index_path=index_path)
    resolved = engine.resolve_parameters({"ENCUT": "auto"}, _material("Si", "O"))
    # 独立手算：ENCUT = ceil(1.3 × max(ENMAX)) = ceil(520.0)
    assert resolved["ENCUT"] == pytest.approx(math.ceil(1.3 * 400.0))
    assert resolved["enmax"] == {"Si": pytest.approx(245.345), "O": pytest.approx(400.0)}
    assert "enmax_fallback" not in resolved
    diagnostics = engine.validate_steps(
        [(_step(resolved), resolved)], material=_material("Si", "O"), must=False
    )
    assert not {code for code in _codes(diagnostics) if code.startswith("encut_enmax_")}


def test_missing_index_element_falls_back_visibly_to_encut_floor(tmp_path):
    """索引缺 O：ENCUT 回退 400 不是无声的——有 fallback 证据与 plan 诊断。"""
    index_path = _index_file(tmp_path, "partial.yaml", {"Si": {"enmax": 245.345, "variant": "Si"}})
    engine = VaspAdapter(enmax_index_path=index_path)
    material = _material("Si", "O")
    resolved = engine.resolve_parameters({"ENCUT": "auto"}, material)
    assert resolved["enmax"] == {}
    assert resolved["ENCUT"] == pytest.approx(400.0)  # encut_min 默认值
    fallback = resolved["enmax_fallback"]
    assert fallback["reason"] == "index_missing_elements"
    assert fallback["missing"] == ["O"]
    assert fallback["encut_fallback"] is True

    diagnostics = engine.validate_steps(
        [(_step(resolved), resolved)], material=material, must=False
    )
    selected = [d for d in diagnostics if d.code == "encut_enmax_index_missing_elements"]
    assert selected, f"缺少 ENMAX 回退诊断：{sorted(_codes(diagnostics))}"
    assert selected[0].severity is Severity.WARNING
    assert "O" in selected[0].message
    assert "400" in selected[0].message
    assert selected[0].context["reason"] == "index_missing_elements"


def test_missing_and_corrupt_index_files_are_distinct_and_do_not_break_planning(tmp_path):
    material = _material("Si", "O")
    missing_path = tmp_path / "does_not_exist.yaml"
    corrupt_path = tmp_path / "corrupt.yaml"
    corrupt_path.write_text("elements: [oops\n", encoding="utf-8")

    for path, expected_detail in ((missing_path, "不存在"), (corrupt_path, "不可用")):
        engine = VaspAdapter(enmax_index_path=path)  # 不因索引缺失而崩（离线规划）
        resolved = engine.resolve_parameters({"ENCUT": "auto"}, material)
        assert resolved["ENCUT"] == pytest.approx(400.0)
        fallback = resolved["enmax_fallback"]
        assert fallback["reason"] == "index_unavailable"
        assert expected_detail in fallback["detail"]
        diagnostics = engine.validate_steps(
            [(_step(resolved), resolved)], material=material, must=False
        )
        assert "encut_enmax_index_unavailable" in _codes(diagnostics)


def test_potcar_file_missing_is_distinguished_from_stale_index(tmp_path):
    """三种原因里"索引无记录"与"POTCAR 文件也缺失"的文案必须能区分。"""
    index_path = _index_file(tmp_path, "partial.yaml", {"Si": {"enmax": 245.345, "variant": "Si"}})
    # 本地库只有 Si，没有 O：索引没记录 + POTCAR 也没有
    library_without_oxygen = _make_library(tmp_path / "a", [("PAW_PBE", "Si", 245.345)])
    engine = VaspAdapter(enmax_index_path=index_path, potcar_root=str(library_without_oxygen))
    resolved = engine.resolve_parameters({"ENCUT": "auto"}, _material("Si", "O"))
    fallback = resolved["enmax_fallback"]
    assert fallback["potcar_root_readable"] is True
    assert fallback["potcar_files_missing"] == ["O"]
    message = next(
        d
        for d in engine.validate_steps(
            [(_step(resolved), resolved)], material=_material("Si", "O"), must=False
        )
        if d.code == "encut_enmax_index_missing_elements"
    ).message
    assert "POTCAR" in message

    # 本地库有 O：只是索引过期，文案提示"刷新索引"
    library_with_oxygen = _make_library(
        tmp_path / "b", [("PAW_PBE", "Si", 245.345), ("PAW_PBE", "O", 400.0)]
    )
    engine = VaspAdapter(enmax_index_path=index_path, potcar_root=str(library_with_oxygen))
    resolved = engine.resolve_parameters({"ENCUT": "auto"}, _material("Si", "O"))
    fallback = resolved["enmax_fallback"]
    assert fallback["potcar_files_missing"] == []
    message = next(
        d
        for d in engine.validate_steps(
            [(_step(resolved), resolved)], material=_material("Si", "O"), must=False
        )
        if d.code == "encut_enmax_index_missing_elements"
    ).message
    assert "刷新索引" in message


def test_offline_planning_still_works_without_local_potcar(tmp_path):
    """本机无 POTCAR 是常态：require_local_potcar 不应让规划失败。"""
    index_path = _index_file(
        tmp_path,
        "complete.yaml",
        {
            "Si": {"enmax": 245.345, "variant": "Si"},
            "O": {"enmax": 400.0, "variant": "O"},
        },
    )
    engine = VaspAdapter(
        enmax_index_path=index_path,
        potcar_root=str(tmp_path / "no_such_potcar_root"),
        require_local_potcar=True,
    )
    resolved = engine.resolve_parameters({"ENCUT": "auto"}, _material("Si", "O"))
    assert resolved["ENCUT"] == pytest.approx(math.ceil(1.3 * 400.0))
    assert "enmax_fallback" not in resolved


def test_validate_steps_with_explicit_encut_reports_index_problem_but_not_guess(tmp_path):
    index_path = tmp_path / "missing.yaml"
    engine = VaspAdapter(enmax_index_path=index_path)
    resolved = engine.resolve_parameters({"ENCUT": 500}, _material("Si", "O"))
    fallback = resolved["enmax_fallback"]
    assert fallback["encut_fallback"] is False
    diagnostics = engine.validate_steps(
        [(_step(resolved), resolved)], material=_material("Si", "O"), must=False
    )
    selected = [d for d in diagnostics if d.code == "encut_enmax_index_unavailable"]
    assert selected and "显式值" in selected[0].message


def test_render_does_not_leak_fallback_marker_into_incar(tmp_path):
    """``enmax_fallback`` 是引擎辅助量，渲染时必须被 NON_INCAR_KEYS 拦下。"""
    engine = VaspAdapter(enmax_index_path=tmp_path / "missing.yaml")
    material = _material("Si", "O")
    resolved = engine.resolve_parameters({"ENCUT": "auto"}, material)
    document = engine.build_render_document(
        recipe_id="structure_optimization",
        recipe_version="1.0.0",
        step_name="relax_ions",
        parameters=resolved,
        material=material,
    )
    step = _step(resolved).model_copy(update={"extra": {"render_doc": dict(document)}})
    rendered = engine.render(
        step, ValidationContext(material=material, step=step, parameters=resolved)
    )
    incar = rendered.files["INCAR"]
    assert isinstance(incar, str)
    assert "enmax_fallback" not in incar


# ---------------------------------------------------------------------------
# E-1/E-3 收尾：doctor 远端脚本与本地同口径 + 平台泛函 → 家族 hint
# ---------------------------------------------------------------------------


def _run_remote_script(root: Path, family_hint: str | None) -> dict:
    """在**本机**执行 doctor 的远端脚本（占位符换成真实路径），取它输出的 JSON。"""
    script = doctor_module._REMOTE_ENMAX_SCRIPT.replace("__ROOT__", repr(str(root))).replace(
        "__FAMILY_HINT__", repr(family_hint or "")
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _mixed_family_library(tmp_path: Path) -> Path:
    return _make_library(
        tmp_path,
        [
            ("PAW_PBE", "O", 400.0),
            ("PAW_LDA", "O", 450.0),
            ("PAW_PBE", "H", 250.0),
            ("PAW_PBE", "H.75", 300.0),
            ("PAW_PBE", "Fe_pv", 293.0),
            ("PAW_PBE", "Si", 245.345),
            ("PAW_LDA", "Si", 260.0),
        ],
    )


@pytest.mark.parametrize("family_hint", ["PAW_PBE", "PAW_LDA", None])
def test_remote_enmax_script_matches_local_write_enmax_index(tmp_path, family_hint):
    """远端脚本必须与本地 ``write_enmax_index`` 产出**同一份**索引（E-1/E-3）。"""
    root = _mixed_family_library(tmp_path)
    local_target = tmp_path / f"local-{family_hint or 'none'}.yaml"
    write_enmax_index(root, local_target, family_hint=family_hint)
    local_payload = yaml.safe_load(local_target.read_text(encoding="utf-8"))
    remote_payload = _run_remote_script(root, family_hint)

    assert remote_payload["elements"] == local_payload["elements"]
    assert remote_payload["families"] == local_payload["families"]
    assert remote_payload["family_hint"] == local_payload["family_hint"]
    assert sorted(item["code"] for item in remote_payload["diagnostics"]) == sorted(
        item["code"] for item in local_payload["diagnostics"]
    )
    # 单字母元素不能丢（E-1）；变体后缀不能当元素
    assert {"H", "O", "Fe", "Si"} <= set(remote_payload["elements"])
    assert remote_payload["elements"]["Fe"]["variant"] == "Fe_pv"
    # 不跨家族取最大（E-3）：默认/PAW_PBE 请求下 O 用 PAW_PBE 的 400 而不是 LDA 的 450
    expected_family = "PAW_LDA" if family_hint == "PAW_LDA" else "PAW_PBE"
    assert remote_payload["elements"]["O"]["source"] == f"{expected_family}/O/POTCAR"
    if family_hint != "PAW_LDA":
        assert remote_payload["elements"]["O"]["enmax"] == pytest.approx(400.0)


def test_remote_script_uses_the_same_element_and_family_logic():
    """脚本正文层面确认旧缺陷写法已消失、新逻辑（含 family_hint 注入）在位。"""
    script = doctor_module._REMOTE_ENMAX_SCRIPT
    assert "ELEMENT_SYMBOLS" in script
    assert "element_from_variant" in script
    assert "len(letters) == 1" in script  # 单字母元素分支
    assert "family_class" in script  # 官方 potpaw_PBE.54 等归类
    assert "family_matches" in script
    assert "PAW_PBE" in script  # 默认偏好
    assert "families" in script and "diagnostics" in script
    assert "__FAMILY_HINT__" in script  # 平台 default_functional 注入点
    # 旧缺陷的特征写法不得再出现
    assert "len(letters) < 2" not in script
    assert "letters[:2].capitalize()" not in script
    assert 'previous["enmax"] <= enmax' not in script


def _local_spec(context, functional: str):
    spec = context.platform("local").model_copy(deep=True)
    spec.preferences.default_functional = functional
    return spec


def test_doctor_passes_platform_default_functional_as_family_hint(tmp_path, context, monkeypatch):
    """doctor 生成索引时，family_hint 来自平台 ``preferences.default_functional``。"""
    captured: dict[str, object] = {}

    def fake_write(root, target, *, family_hint=None):
        captured["root"] = Path(root)
        captured["family_hint"] = family_hint
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            yaml.safe_dump(
                {"schema": "assayer.enmax_index/1", "family_hint": family_hint, "elements": {}}
            ),
            encoding="utf-8",
        )
        return target

    monkeypatch.setattr(doctor_module, "write_enmax_index", fake_write)
    for functional, expected in (("PBE", "PAW_PBE"), ("LDA", "PAW_LDA"), ("PW91", "PAW_PW91")):
        spec = _local_spec(context, functional)
        target = tmp_path / f"{expected}.yaml"
        written, count, _source, note = doctor_module._write_enmax_index(
            None, spec, potcar_root=str(tmp_path / "pot"), destination=str(target)
        )
        assert captured["family_hint"] == expected
        assert expected in note and functional in note
        # doctor 输出必须写清**实际落盘家族**与是否 fallback（不只打印 hint）
        assert "实际落盘家族" in note and "fallback=" in note
        assert written == target and count == 0

    # 没有对应家族的泛函：回退 PAW_PBE，但说明里必须写清"用了哪个家族、为什么"
    spec = _local_spec(context, "B3LYP")
    _written, _count, _source, note = doctor_module._write_enmax_index(
        None, spec, potcar_root=str(tmp_path / "pot"), destination=str(tmp_path / "fallback.yaml")
    )
    assert captured["family_hint"] == "PAW_PBE"
    assert "默认 PAW_PBE" in note
    assert "fallback=否" in note  # 空索引：无条目、无 fallback 诊断


def test_doctor_remote_branch_injects_family_hint_into_script(tmp_path, context, monkeypatch):
    """远端分支把同一 family_hint 注入远端脚本，而不是让脚本自己猜家族。"""
    captured: dict[str, str] = {}

    class _FakeTransport:
        def __init__(self, _connection):
            pass

        def run(self, command: str, timeout: float = 300.0):
            captured["command"] = command
            payload = {
                "schema": "assayer.enmax_index/1",
                "family_hint": "PAW_LDA",
                "families": ["PAW_LDA"],
                "diagnostics": [],
                "elements": {"O": {"enmax": 450.0, "family": "PAW_LDA", "family_class": "PAW_LDA"}},
            }
            return SimpleNamespace(
                ok=True, stdout=json.dumps(payload, ensure_ascii=False) + "\n", stderr=""
            )

    monkeypatch.setattr("assayer.platforms.ssh.transport.SSHTransport", _FakeTransport)
    spec = _local_spec(context, "LDA")
    spec.scheduler = "slurm"
    spec.connection.host = "cluster.example.org"
    target = tmp_path / "remote-index.yaml"
    written, count, source, note = doctor_module._write_enmax_index(
        None, spec, potcar_root="/cluster/POTCAR_ROOT", destination=str(target)
    )
    assert "family_hint = 'PAW_LDA'" in captured["command"]
    assert "/cluster/POTCAR_ROOT" in captured["command"]
    assert "PAW_LDA" in note
    assert "实际落盘家族=PAW_LDA" in note and "fallback=否" in note
    assert written == target and count == 1
    assert source == "cluster.example.org:/cluster/POTCAR_ROOT"
    assert target.exists()


def test_doctor_local_write_enmax_index_branch_not_regressed(tmp_path, context):
    """--write-enmax-index 的本地分支仍走真实 write_enmax_index（含家庭 hint）。"""
    root = _make_library(tmp_path, [("PAW_PBE", "O", 400.0), ("PAW_PBE", "H", 250.0)])
    target = tmp_path / "doctor-index.yaml"
    spec = _local_spec(context, "PBE")
    written, count, source, note = doctor_module._write_enmax_index(
        None, spec, potcar_root=str(root), destination=str(target)
    )
    assert written == target
    assert count == 2
    assert "PAW_PBE" in note
    assert "实际落盘家族=PAW_PBE" in note and "fallback=否" in note
    assert source == str(root)
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert {"O", "H"} <= set(payload["elements"])
    assert payload["family_hint"] == "PAW_PBE"


# ---------------------------------------------------------------------------
# 复核修复项 3/4/5/7：坏索引只告警、官方 potpaw 家族归类、POTCAR 变体探测、裸变体诊断
# ---------------------------------------------------------------------------


def test_official_potpaw_family_dirs_are_classified(tmp_path):
    """官方 ``potpaw_PBE.54``/``potpaw_LDA.54`` 必须归到 PAW_PBE/PAW_LDA，不能按字典序选 LDA。"""
    root = tmp_path / "official_library"
    for family, enmax in (("potpaw_PBE.54", 400.0), ("potpaw_LDA.54", 450.0)):
        directory = root / family / "O"
        directory.mkdir(parents=True)
        (directory / "POTCAR").write_text(
            _potcar_text(family, "O", enmax=enmax, zval=6.0), encoding="utf-8"
        )
    target = write_enmax_index(root, tmp_path / "official.yaml")
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    entry = payload["elements"]["O"]
    assert entry["source"] == "potpaw_PBE.54/O/POTCAR"  # 默认明确优先 PAW_PBE 类
    assert entry["family_class"] == "PAW_PBE"
    assert entry["enmax"] == pytest.approx(400.0)  # 不是 LDA 的 450（不跨家族取最大）
    # 远端脚本同口径
    assert _run_remote_script(root, None)["elements"] == payload["elements"]
    # 请求 PAW_LDA（规范类别）能命中 potpaw_LDA.54
    write_enmax_index(root, target, family_hint="PAW_LDA")
    lda_payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert lda_payload["elements"]["O"]["source"] == "potpaw_LDA.54/O/POTCAR"
    assert lda_payload["elements"]["O"]["family_class"] == "PAW_LDA"


@pytest.mark.parametrize(
    ("content", "reason", "code"),
    [
        ("- 1\n- 2\n", "index_unavailable", "encut_enmax_index_unavailable"),
        ("elements:\n  Si: 245.0\n", "index_unavailable", "encut_enmax_index_unavailable"),
        (
            "elements:\n  Si:\n    enmax: abc\n    variant: Si\n",
            "index_incomplete",
            "encut_enmax_index_incomplete",
        ),
    ],
)
def test_malformed_index_degrades_to_warning_not_crash(tmp_path, content, reason, code):
    """顶层 list / elements 值非映射 / enmax 非数值：只降级成诊断，绝不抛栈。"""
    index_path = tmp_path / "bad-index.yaml"
    index_path.write_text(content, encoding="utf-8")
    engine = VaspAdapter(enmax_index_path=index_path)  # 构造不崩
    material = _material("Si")
    resolved = engine.resolve_parameters({"ENCUT": "auto"}, material)  # 解析不崩
    assert resolved["ENCUT"] == pytest.approx(400.0)
    assert resolved["enmax_fallback"]["reason"] == reason
    diagnostics = engine.validate_steps(
        [(_step(resolved), resolved)], material=material, must=False
    )
    selected = [diagnostic for diagnostic in diagnostics if diagnostic.code == code]
    assert selected, f"缺少 {code}：{sorted(_codes(diagnostics))}"
    assert all(diagnostic.severity is Severity.WARNING for diagnostic in selected)


def test_corrupt_index_plan_does_not_crash(context, tmp_path):
    """真实 plan 路径：坏索引只出 WARNING，绝不抛 AttributeError/ValueError 栈。"""
    index_path = tmp_path / "bad-plan-index.yaml"
    index_path.write_text("- 1\n- 2\n", encoding="utf-8")
    engine = VaspAdapter(enmax_index_path=index_path)
    planner = Planner(
        context.registry,
        context.platform("local"),
        engine,
        scoring=context.scoring,
    )
    plan = planner.plan(
        Request(
            material=_material("Si"),
            calculations=[CalcSpec(calculation_type="structure_optimization")],
            platform="local",
        )
    )
    assert plan.steps
    fallback = [d for d in plan.diagnostics if d.code.startswith("encut_enmax_index")]
    assert fallback and all(d.severity is Severity.WARNING for d in fallback)
    assert plan.steps[0].resolved_parameters["ENCUT"] == pytest.approx(400.0)


def test_local_potcar_probe_accepts_variant_directories(tmp_path):
    """本地只有 ``PAW_PBE/Fe_pv/POTCAR`` 时，不能误报"没有 Fe 的 POTCAR"。"""
    index_path = _index_file(
        tmp_path, "partial-fe.yaml", {"Si": {"enmax": 245.345, "variant": "Si"}}
    )
    library_with_fe = _make_library(
        tmp_path / "with_fe", [("PAW_PBE", "Fe_pv", 293.0), ("PAW_PBE", "O", 400.0)]
    )
    engine = VaspAdapter(enmax_index_path=index_path, potcar_root=str(library_with_fe))
    material = _material("Fe", "O")
    resolved = engine.resolve_parameters({"ENCUT": "auto"}, material)
    fallback = resolved["enmax_fallback"]
    assert fallback["missing"] == ["Fe", "O"]
    assert fallback["potcar_files_missing"] == []  # Fe_pv 被认成 Fe
    message = next(
        diagnostic
        for diagnostic in engine.validate_steps(
            [(_step(resolved), resolved)], material=material, must=False
        )
        if diagnostic.code == "encut_enmax_index_missing_elements"
    ).message
    assert "刷新索引" in message

    # 本地只有 Fe_pv、没有 O：仍应只报 O（Fe 不能误报）
    library_without_o = _make_library(tmp_path / "without_o", [("PAW_PBE", "Fe_pv", 293.0)])
    engine = VaspAdapter(enmax_index_path=index_path, potcar_root=str(library_without_o))
    resolved = engine.resolve_parameters({"ENCUT": "auto"}, material)
    assert resolved["enmax_fallback"]["potcar_files_missing"] == ["O"]


def test_functional_validator_warns_when_variants_are_bare_names():
    """真实 plan 的裸变体名（``Si``）没有家族前缀：必须发 WARNING，不能零诊断。"""
    from assayer.engines.vasp.validators.functional import (
        validate_functional_pseudopotential_match,
    )

    material = _material("Si")
    diagnostics = validate_functional_pseudopotential_match(
        ValidationContext(
            material=material,
            parameters={"functional": "GW"},
            pseudopotentials={"Si": "Si"},
        )
    )
    codes = {diagnostic.code for diagnostic in diagnostics}
    assert "functional_potcar_unknown" in codes
    assert not [d for d in diagnostics if d.severity is Severity.ERROR]

    # 能识别家族时不发 unknown（避免正常计划被噪声淹没）
    recognized = validate_functional_pseudopotential_match(
        ValidationContext(
            material=material,
            parameters={"functional": "PBE"},
            pseudopotentials={"Si": "PAW_PBE/Si/POTCAR"},
        )
    )
    assert "functional_potcar_unknown" not in {diagnostic.code for diagnostic in recognized}
