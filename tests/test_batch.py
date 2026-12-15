"""``assayer batch``（P4-01 批量入口）的验收。

任务清单 P4-01 的判据是**一句话**："批量材料展开为请求列表"。围绕这句话的四件
事各有断言：

1. **展开**：glob / 目录 / 列表三种材料来源都能变成请求，且模板与批量属性正确叠加；
2. **可复现**：顺序固定、结构指纹相同的材料默认去重（``--keep-duplicates`` 可关）；
3. **失败不静默**：读不出的结构、glob 没匹配、MP 条目缺字段都逐条记录，单条坏材料
   不拖垮整批，退出码能区分"部分成功"；
4. **进得去下一步**：``batch plan`` 逐条走真实 ``Planner``、写运行目录与批次清单，
   清单里能查到"哪条材料 → 哪个 run"，且 ``policy`` 明确标注"只登记未执行"（P4-02）。

MP 样本见 ``tests/fixtures/materials_project/``（**合成**的字段形态样本，ID 为
``mp-test-*``，不是真实 MP 数据）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from assayer.cli.main import app
from assayer.models.calc import Request
from assayer.models.material import Metallicity
from assayer.planner.plan import Planner

runner = CliRunner()

FIXTURES = Path(__file__).resolve().parent / "fixtures"
STRUCTURES = FIXTURES / "structures"
MP_SUMMARY = FIXTURES / "materials_project" / "summary.json"


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _write_yaml(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _cif(source: str, target: Path) -> Path:
    """把仓库里的结构夹具转成 CIF（批量入口支持 .cif 与 POSCAR/CONTCAR）。"""
    from pymatgen.core import Structure

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(Structure.from_file(str(STRUCTURES / source)).to(fmt="cif"), encoding="utf-8")
    return target


def _copy_structure(source: str, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text((STRUCTURES / source).read_text(encoding="utf-8"), encoding="utf-8")
    return target


def _payload(output: str) -> dict:
    return json.loads(output[output.index("{") :])


def _relax_template(path: Path, *, metallicity: str | None = None) -> Path:
    document: dict = {
        "project": "batch_test",
        "calculations": [
            {
                "type": "structure_optimization",
                "options": {"relax_ions": True, "relax_cell": True},
            }
        ],
        "platform": "local",
    }
    if metallicity is not None:
        document["material"] = {"properties": {"metallicity": metallicity}}
    return _write_yaml(path, document)


# ---------------------------------------------------------------------------
# expand：结构来源
# ---------------------------------------------------------------------------


def test_expand_globs_structures_and_applies_template(tmp_path: Path) -> None:
    structures = tmp_path / "structures"
    _cif("Al1.POSCAR", structures / "al.cif")
    _cif("Si2.POSCAR", structures / "si.cif")
    template = _relax_template(tmp_path / "template.yaml")
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {
            "batch": {
                "materials": "structures/*.cif",
                "template": str(template.name),
                "platform": "local",
                "material_properties": {"metallicity": "semiconductor"},
            }
        },
    )

    result = runner.invoke(app, ["batch", "expand", str(batch), "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)  # --json 的 stdout 就是纯 JSON
    assert payload["schema"] == "assayer.batch.expand/1"
    assert payload["platform"] == "local"
    assert [entry["entry_id"] for entry in payload["entries"]] == ["al", "si"]
    assert all(entry["calculations"] == ["structure_optimization"] for entry in payload["entries"])
    assert payload["entries"][0]["properties"]["metallicity"] == "semiconductor"
    assert payload["counts"]["entries"] == 2
    assert payload["counts"]["skipped"] == 0
    assert payload["counts"]["failed"] == 0
    assert payload["counts"]["materials"]["expanded"] == 2

    # 请求本身可以原样重读（P4-02 的批次执行器就是消费者）
    request = Request.model_validate(payload["requests"][1])
    assert request.material.reduced_formula == "Si"
    assert request.platform == "local"
    assert request.material.metallicity is Metallicity.SEMICONDUCTOR


def test_expand_directory_uses_known_structure_names_only(tmp_path: Path) -> None:
    structures = tmp_path / "structures"
    _copy_structure("Si2.POSCAR", structures / "POSCAR")
    _cif("Al1.POSCAR", structures / "al.cif")
    (structures / "notes.txt").write_text("这不是结构文件\n", encoding="utf-8")
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {
            "batch": {
                "materials": "structures",
                "calculations": [{"type": "structure_optimization"}],
                "platform": "local",
            }
        },
    )

    result = runner.invoke(app, ["batch", "expand", str(batch), "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert [entry["source"] for entry in payload["entries"]] == ["cif", "poscar"]
    assert [entry["formula"] for entry in payload["entries"]] == ["Al", "Si"]


def test_expand_dedups_identical_structures_by_fingerprint(tmp_path: Path) -> None:
    structures = tmp_path / "structures"
    _copy_structure("Si2.POSCAR", structures / "one.POSCAR")
    _copy_structure("Si2.POSCAR", structures / "two.POSCAR")
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {
            "batch": {
                "materials": "structures/*.POSCAR",
                "calculations": [{"type": "structure_optimization"}],
                "platform": "local",
            }
        },
    )

    deduped = runner.invoke(app, ["batch", "expand", str(batch), "--json"])
    assert deduped.exit_code == 0, deduped.output
    payload = json.loads(deduped.stdout)
    assert len(payload["entries"]) == 1
    assert payload["skipped"][0]["reason"] == "duplicate"
    assert "one" in payload["skipped"][0]["detail"]

    kept = runner.invoke(app, ["batch", "expand", str(batch), "--keep-duplicates", "--json"])
    assert kept.exit_code == 0, kept.output
    assert len(json.loads(kept.stdout)["entries"]) == 2


def test_expand_records_unreadable_structure_and_continues(tmp_path: Path) -> None:
    structures = tmp_path / "structures"
    structures.mkdir(parents=True)
    (structures / "bad.cif").write_text("这不是 CIF 文件\n", encoding="utf-8")
    _copy_structure("Si2.POSCAR", structures / "good.POSCAR")
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {
            "batch": {
                "materials": "structures/*",
                "calculations": [{"type": "structure_optimization"}],
                "platform": "local",
            }
        },
    )

    result = runner.invoke(app, ["batch", "expand", str(batch)])

    # 退出码 1 = 部分成功：一条坏了，另一条照样展开
    assert result.exit_code == 1, result.output
    assert "展开失败" in result.output
    assert "bad.cif" in result.output
    assert "good" in result.output


def test_expand_without_matching_files_is_usage_error(tmp_path: Path) -> None:
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {
            "batch": {
                "materials": "nowhere/*.cif",
                "calculations": [{"type": "structure_optimization"}],
                "platform": "local",
            }
        },
    )

    result = runner.invoke(app, ["batch", "expand", str(batch)])

    assert result.exit_code == 2, result.output
    assert "没有匹配" in result.output


def test_expand_requires_template_or_calculations(tmp_path: Path) -> None:
    _copy_structure("Si2.POSCAR", tmp_path / "Si2.POSCAR")
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {"batch": {"materials": "Si2.POSCAR", "platform": "local"}},
    )

    result = runner.invoke(app, ["batch", "expand", str(batch)])

    assert result.exit_code == 2, result.output
    assert "template" in result.output


def test_expand_rejects_unknown_batch_key(tmp_path: Path) -> None:
    _copy_structure("Si2.POSCAR", tmp_path / "Si2.POSCAR")
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {
            "batch": {
                "materials": "Si2.POSCAR",
                "calculations": [{"type": "structure_optimization"}],
                "platform": "local",
                "max_parallel": 4,  # 拼错：必须报错而不是静默忽略
            }
        },
    )

    result = runner.invoke(app, ["batch", "expand", str(batch)])

    assert result.exit_code == 2, result.output
    assert "max_parallel" in result.output


def test_expand_template_material_block_is_ignored_with_warning(tmp_path: Path) -> None:
    _copy_structure("Si2.POSCAR", tmp_path / "Si2.POSCAR")
    _write_yaml(
        tmp_path / "template.yaml",
        {
            "calculations": [{"type": "structure_optimization"}],
            "platform": "local",
            # 模板里的 material 一旦生效就会把所有材料换成同一份——必须被忽略
            "material": {"source": "poscar", "path": "does-not-exist.POSCAR"},
        },
    )
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {"batch": {"materials": "Si2.POSCAR", "template": "template.yaml"}},
    )

    result = runner.invoke(app, ["batch", "expand", str(batch)])

    assert result.exit_code == 0, result.output
    assert "被忽略" in result.output
    assert "does-not-exist" not in result.output


def test_expand_resolves_relative_paths_against_batch_file(tmp_path: Path, monkeypatch) -> None:
    package = tmp_path / "package"
    _copy_structure("Si2.POSCAR", package / "Si2.POSCAR")
    batch = _write_yaml(
        package / "batch.yaml",
        {
            "batch": {
                "materials": "Si2.POSCAR",
                "calculations": [{"type": "structure_optimization"}],
                "platform": "local",
            }
        },
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # 关键：CWD 不在批量文件旁边也要能跑

    result = runner.invoke(app, ["batch", "expand", str(batch), "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["entries"][0]["formula"] == "Si"


# ---------------------------------------------------------------------------
# expand：materials_project 查询
# ---------------------------------------------------------------------------


def _mp_batch(tmp_path: Path, query: dict) -> Path:
    return _write_yaml(
        tmp_path / "batch.yaml",
        {
            "batch": {
                "materials_project": {"summary": str(MP_SUMMARY), "query": query},
                "calculations": [{"type": "structure_optimization"}],
                "platform": "local",
            }
        },
    )


def test_materials_project_query_filters_and_maps_properties(tmp_path: Path) -> None:
    batch = _mp_batch(tmp_path, {"elements_any": ["Si", "Fe"], "max_sites": 2, "limit": 5})

    result = runner.invoke(app, ["batch", "expand", str(batch), "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert [entry["entry_id"] for entry in payload["entries"]] == ["mp-test-0001", "mp-test-0005"]
    si, fe = payload["entries"]
    assert si["formula"] == "Si" and si["properties"]["metallicity"] == "semiconductor"
    assert si["properties"]["band_gap_ev"] == pytest.approx(0.61)
    assert fe["formula"] == "Fe" and fe["properties"]["metallicity"] == "metal"
    # 不带 structure 的条目被跳过（不是静默丢弃）
    assert [skip["reason"] for skip in payload["skipped"]] == ["no_structure"]
    counts = payload["counts"]["materials_project"]
    assert counts["considered"] == 5
    assert counts["matched"] == 2
    assert counts["filtered_out"] == 2
    assert counts["skipped_no_structure"] == 1


def test_materials_project_limit_truncates_after_filters(tmp_path: Path) -> None:
    batch = _mp_batch(tmp_path, {"is_metal": True, "limit": 1})

    result = runner.invoke(app, ["batch", "expand", str(batch), "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert [entry["entry_id"] for entry in payload["entries"]] == ["mp-test-0002"]
    counts = payload["counts"]["materials_project"]
    assert counts["truncated"] == 2  # Al / NiAl / Fe 三条命中，只取第一条


def test_materials_project_element_symbols_are_case_normalised(tmp_path: Path) -> None:
    # 用户写小写 "si" 也要命中 Si（只做大小写归一，不做元素周期表校验）
    batch = _mp_batch(tmp_path, {"elements_any": ["si"]})

    result = runner.invoke(app, ["batch", "expand", str(batch), "--json"])

    assert result.exit_code == 0, result.output
    assert [entry["entry_id"] for entry in json.loads(result.stdout)["entries"]] == ["mp-test-0001"]


def test_materials_project_unknown_query_key_is_rejected(tmp_path: Path) -> None:
    batch = _mp_batch(tmp_path, {"band_gap_max": 1.0, "is_metalllic": True})

    result = runner.invoke(app, ["batch", "expand", str(batch)])

    assert result.exit_code == 2, result.output
    assert "is_metalllic" in result.output


def test_materials_project_summary_is_required(tmp_path: Path) -> None:
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {
            "batch": {
                "materials_project": {"query": {"limit": 3}},
                "calculations": [{"type": "structure_optimization"}],
                "platform": "local",
            }
        },
    )

    result = runner.invoke(app, ["batch", "expand", str(batch)])

    assert result.exit_code == 2, result.output
    assert "summary" in result.output


# ---------------------------------------------------------------------------
# expand：落盘
# ---------------------------------------------------------------------------


def test_expand_out_file_is_reloadable(tmp_path: Path) -> None:
    _copy_structure("Si2.POSCAR", tmp_path / "Si2.POSCAR")
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {
            "batch": {
                "materials": "Si2.POSCAR",
                "calculations": [{"type": "structure_optimization"}],
                "platform": "local",
            }
        },
    )
    out = tmp_path / "requests.json"

    result = runner.invoke(app, ["batch", "expand", str(batch), "--out", str(out)])

    assert result.exit_code == 0, result.output
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == "assayer.batch.expand/1"
    request = Request.model_validate(payload["requests"][0])
    assert request.material.reduced_formula == "Si"
    assert request.calculations[0].calculation_type == "structure_optimization"


# ---------------------------------------------------------------------------
# plan：逐条规划 + 批次清单
# ---------------------------------------------------------------------------


def _two_materials_batch(tmp_path: Path, *, policy: dict | None = None) -> Path:
    structures = tmp_path / "structures"
    _copy_structure("Si2.POSCAR", structures / "Si2.POSCAR")
    _copy_structure("Al1.POSCAR", structures / "Al1.POSCAR")
    block: dict = {
        "materials": [
            {
                "path": "structures/Si2.POSCAR",
                "id": "silicon",
                "properties": {"metallicity": "semiconductor"},
            },
            {
                "path": "structures/Al1.POSCAR",
                "id": "aluminium",
                "properties": {"metallicity": "metal"},
            },
        ],
        "calculations": [
            {
                "type": "structure_optimization",
                "options": {"relax_ions": True, "relax_cell": True},
            }
        ],
        "platform": "local",
    }
    if policy is not None:
        block["policy"] = policy
    return _write_yaml(tmp_path / "batch.yaml", {"batch": block})


def test_batch_plan_writes_runs_and_manifest(tmp_path: Path) -> None:
    batch = _two_materials_batch(tmp_path)
    manifest_path = tmp_path / "batch-manifest.json"

    result = runner.invoke(app, ["batch", "plan", str(batch), "--manifest", str(manifest_path)])

    assert result.exit_code == 0, result.output
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == "assayer.batch.manifest/1"
    assert manifest["command"] == "batch plan"
    assert manifest["counts"]["entries"] == 2
    assert manifest["counts"]["planned"] == 2
    assert manifest["counts"]["failed"] == 0
    assert manifest["counts"]["steps"] == 4
    assert [entry["entry_id"] for entry in manifest["entries"]] == ["silicon", "aluminium"]

    for entry in manifest["entries"]:
        assert entry["status"] == "planned"
        assert entry["run_id"]
        plan_path = Path(entry["plan_path"])
        assert plan_path.is_file()
        assert plan_path.parent.name == entry["run_id"]
        assert entry["num_steps"] == 2
        assert entry["total_core_hours"] > 0

    # 合计机时 = 各条计划之和（不是"按模板估一次"）
    total = sum(entry["total_core_hours"] for entry in manifest["entries"])
    assert manifest["counts"]["total_core_hours"] == pytest.approx(total)
    assert "批次清单已写入" in result.output


def test_batch_plan_records_failure_and_keeps_going(tmp_path: Path, monkeypatch) -> None:
    batch = _two_materials_batch(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    original = Planner.plan

    def flaky(self, request, **kwargs):
        if request.material.reduced_formula == "Al":
            raise RuntimeError("模拟：该材料没有可用配方")
        return original(self, request, **kwargs)

    monkeypatch.setattr(Planner, "plan", flaky)

    result = runner.invoke(app, ["batch", "plan", str(batch), "--manifest", str(manifest_path)])

    # 退出码 1 = 有失败条目；另一条照样规划完成（P4-02 的 on_error 策略尚未接管）
    assert result.exit_code == 1, result.output
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["counts"]["planned"] == 1
    assert manifest["counts"]["failed"] == 1
    statuses = {entry["entry_id"]: entry["status"] for entry in manifest["entries"]}
    assert statuses == {"silicon": "planned", "aluminium": "failed"}
    assert any(failure["reason"] == "plan_failed" for failure in manifest["failures"])
    assert "模拟：该材料没有可用配方" in result.output


def test_batch_plan_records_blocking_diagnostics(tmp_path: Path) -> None:
    """阻断性诊断要进清单（带 code/message），不能只报一个数字。"""
    structures = tmp_path / "structures"
    _copy_structure("Fe2.POSCAR", structures / "Fe2.POSCAR")
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {
            "batch": {
                "materials": [
                    {
                        "path": "structures/Fe2.POSCAR",
                        "id": "iron",
                        "properties": {"metallicity": "metal"},
                    }
                ],
                "calculations": [{"type": "structure_optimization"}],
                "platform": "local",
            }
        },
    )
    manifest_path = tmp_path / "manifest.json"

    result = runner.invoke(app, ["batch", "plan", str(batch), "--manifest", str(manifest_path)])

    # 物理校验器拒绝（Fe 没声明磁序 ⇒ 自旋极化从零磁矩起步）：exit 1，但计划本身仍落盘
    assert result.exit_code == 1, result.output
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest["entries"][0]
    assert entry["status"] == "planned"
    assert entry["blocking"] > 0
    codes = {diagnostic["code"] for diagnostic in entry["blocking_diagnostics"]}
    assert "magnetic_init_all_zero" in codes
    assert "阻断" in result.output


def test_batch_plan_registers_policy_without_enforcing_it(tmp_path: Path) -> None:
    batch = _two_materials_batch(tmp_path, policy={"max_parallel_jobs": 8, "on_error": "stop"})
    manifest_path = tmp_path / "manifest.json"

    result = runner.invoke(app, ["batch", "plan", str(batch), "--manifest", str(manifest_path)])

    assert result.exit_code == 0, result.output
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    policy = manifest["policy"]
    assert policy["max_parallel_jobs"] == 8
    assert policy["on_error"] == "stop"
    # P4-01 不执行并行/错误策略——清单必须如实标注，避免"配了却没生效"被误读
    assert policy["enforced"] is False
    assert "P4-02" in policy["note"]


@pytest.mark.parametrize(
    "policy",
    [{"on_error": "retry"}, {"max_parallel_jobs": 0}, {"max_parallel_jobs": "many"}],
)
def test_batch_policy_invalid_values_are_rejected(tmp_path: Path, policy: dict) -> None:
    batch = _two_materials_batch(tmp_path, policy=policy)

    result = runner.invoke(app, ["batch", "expand", str(batch)])

    assert result.exit_code == 2, result.output


# ---------------------------------------------------------------------------
# P4-06 收口：去重用内容指纹、长 id 的 run_id 不撞号、展开失败进退出码
# ---------------------------------------------------------------------------


def test_expand_keeps_same_structure_with_different_scientific_content(tmp_path: Path) -> None:
    """同一份结构、不同 ``properties`` 是**两条科学问题**，默认去重不许吞掉一条。

    P4 阶段审查 D1：去重键曾是结构指纹（只有几何），于是"同一个 POSCAR 的 metal 与
    semiconductor / FM 与 AFM"被当成重复、那条计算永远不会发生，命令还返回 0。
    现在用内容指纹（结构 + 磁序/磁矩/金属性/带隙/vdW/电荷态）。
    """
    structures = tmp_path / "structures"
    _copy_structure("Si2.POSCAR", structures / "si_semi.POSCAR")
    _copy_structure("Si2.POSCAR", structures / "si_metal.POSCAR")
    template = _relax_template(tmp_path / "template.yaml")
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {
            "batch": {
                "materials": [
                    {
                        "path": "structures/si_semi.POSCAR",
                        "id": "si-semi",
                        "properties": {"metallicity": "semiconductor"},
                    },
                    {
                        "path": "structures/si_metal.POSCAR",
                        "id": "si-metal",
                        "properties": {"metallicity": "metal"},
                    },
                ],
                "template": str(template.name),
                "platform": "local",
            }
        },
    )

    result = runner.invoke(app, ["batch", "expand", str(batch), "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert [entry["entry_id"] for entry in payload["entries"]] == ["si-semi", "si-metal"]
    assert payload["skipped"] == []  # 一条都没被当成重复
    # 几何相同、请求指纹不同：这就是"同结构不同科学声明"的可判定形态
    assert payload["entries"][0]["fingerprint"] == payload["entries"][1]["fingerprint"]
    assert (
        payload["entries"][0]["request_fingerprint"] != payload["entries"][1]["request_fingerprint"]
    )


def test_plan_keep_duplicates_gives_long_ids_distinct_run_ids(tmp_path: Path) -> None:
    """``--keep-duplicates`` + 前 16 字符相同的长 entry_id：两条材料必须各有一个 run_id。

    P4 阶段审查 D4：``run_id`` 曾把 entry_id 截到 16 字符，两条材料共用一个运行，
    第二条被记成 ``resumed`` 而永不提交（命令仍 exit 0）。
    """
    structures = tmp_path / "structures"
    _copy_structure("Si2.POSCAR", structures / "dup_a.POSCAR")
    _copy_structure("Si2.POSCAR", structures / "dup_b.POSCAR")
    template = _relax_template(tmp_path / "template.yaml")
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {
            "batch": {
                "materials": [
                    {"path": "structures/dup_a.POSCAR", "id": "abcdefghijklmnop"},
                    {"path": "structures/dup_b.POSCAR", "id": "abcdefghijklmnopq"},
                ],
                "template": str(template.name),
                "platform": "local",
                "keep_duplicates": True,
            }
        },
    )
    manifest_path = tmp_path / "plan.json"

    result = runner.invoke(
        app,
        ["batch", "plan", str(batch), "--manifest", str(manifest_path), "--json"],
    )

    assert result.exit_code == 0, result.output
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))["entries"]
    assert len(entries) == 2
    run_ids = [entry["run_id"] for entry in entries]
    assert len(set(run_ids)) == 2, run_ids


def test_plan_exit_code_counts_unreadable_structures(tmp_path: Path) -> None:
    """一条坏结构 + 一条好结构：``batch plan`` 必须 exit 1（P4-06/D6）。

    以前展开失败只在 ``failures`` 里，退出码仍是 0——脚本把"少了一条材料"当成功。
    """
    structures = tmp_path / "structures"
    _copy_structure("Si2.POSCAR", structures / "good.POSCAR")
    (structures / "bad.POSCAR").write_text("this is not a POSCAR\n", encoding="utf-8")
    template = _relax_template(tmp_path / "template.yaml")
    batch = _write_yaml(
        tmp_path / "batch.yaml",
        {
            "batch": {
                "materials": "structures/*.POSCAR",
                "template": str(template.name),
                "platform": "local",
            }
        },
    )
    manifest_path = tmp_path / "plan.json"

    result = runner.invoke(
        app,
        ["batch", "plan", str(batch), "--manifest", str(manifest_path), "--json"],
    )

    assert result.exit_code == 1, result.output
    counts = json.loads(manifest_path.read_text(encoding="utf-8"))["counts"]
    assert counts["expansion_failures"] == 1
    assert counts["entries"] == 1
