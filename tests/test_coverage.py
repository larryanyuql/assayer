"""P3-11 覆盖度验收：矩阵本身必须**可校验**，不是一张会漂移的文档。

三类断言：

* 配方无遗漏：``recipes/builtin/`` 每个配方在 ``coverage.yaml`` 里恰好一次，类型一致；
* 证据存在：引用的测试节点与样本文件真的在仓库里（防止"引用了已删掉的测试"）；
* 十类都有算例：P3 的十一类（含 structure_optimization）每类至少一个 covered。

另外钉住"部分/阻塞必须有理由"和"数字关键值必须带容差"——这两条一放松，
矩阵就会退化成形容词。
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from assayer.acceptance import (
    P3_TYPES,
    CoverageManifest,
    build_report,
    coverage_path,
    load_coverage,
)
from assayer.acceptance.coverage import KeyValue
from assayer.cli.main import app

runner = CliRunner()


@pytest.fixture(scope="module")
def manifest() -> CoverageManifest:
    return load_coverage()


@pytest.fixture()
def recipes(context):
    return context.registry.all()


def test_coverage_matrix_passes_validation(manifest, recipes):
    report = build_report(manifest, recipes)
    assert report.problems == []
    assert report.ok is True


def test_every_builtin_recipe_is_listed_exactly_once(manifest, recipes):
    listed = [entry.recipe for entry in manifest.recipes]
    builtin = sorted(recipe.id for recipe in recipes)
    assert sorted(listed) == builtin
    assert len(listed) == len(set(listed))


def test_every_p3_type_has_a_covered_recipe(manifest):
    covered_types = {entry.type for entry in manifest.recipes if entry.status == "covered"}
    missing = sorted(set(P3_TYPES) - covered_types)
    assert missing == []


def test_partial_and_blocked_entries_explain_themselves(manifest):
    for entry in manifest.recipes:
        if entry.status != "covered":
            assert entry.reason.strip(), f"{entry.recipe} 没写原因"
    # 本机唯一跑不了的是 COHP（缺 LOBSTER）；出现第二个阻塞要重新评估
    blocked = [entry.recipe for entry in manifest.recipes if entry.status == "blocked"]
    assert blocked == ["cohp"]


def test_numeric_key_values_carry_a_tolerance(manifest):
    for entry in manifest.recipes:
        for item in entry.real_case.key_values:
            if isinstance(item.value, float):
                assert item.tolerance is not None, f"{entry.recipe}/{item.name} 缺容差"


def test_key_value_accepts_scientific_notation_from_yaml():
    """YAML 1.1 把 ``1e-6`` 读成字符串；矩阵里必须仍按数字做容差校验。"""
    item = KeyValue(name="残差", value="1e-6", tolerance=1e-9)
    assert item.value == pytest.approx(1e-6)
    assert isinstance(item.value, float)


def test_key_value_rejects_number_without_tolerance():
    with pytest.raises(ValueError, match="必须给 tolerance"):
        KeyValue(name="带隙", value=0.61)


def test_missing_entry_is_reported(manifest, recipes):
    trimmed = CoverageManifest(
        schema_version=manifest.schema_version,
        updated=manifest.updated,
        types=manifest.types,
        recipes=[entry for entry in manifest.recipes if entry.recipe != "vdw_structure"],
    )
    problems = build_report(trimmed, recipes).problems
    assert any("vdw_structure" in problem for problem in problems)


def test_unknown_test_reference_is_reported(manifest, recipes):
    entries = [entry.model_copy(deep=True) for entry in manifest.recipes]
    for entry in entries:
        if entry.recipe == "band_structure":
            entry.regression.tests = ["tests/test_electronic_structure.py::test_deleted_forever"]
    tampered = manifest.model_copy(update={"recipes": entries})
    problems = build_report(tampered, recipes).problems
    assert any("test_deleted_forever" in problem for problem in problems)


def test_asserted_entry_without_source_is_reported(manifest, recipes):
    """``evidence=asserted`` 必须至少有一个关键值指到断言它的测试节点（P3-12）。

    以前一个 ``covered`` 同时表示"配方能跑"和"数值已验收"，于是矩阵能把 review
    自己判为"不能当验收证据"的弹性常数登记成 covered。拆开之后这条要能拦。
    """
    entries = [entry.model_copy(deep=True) for entry in manifest.recipes]
    for entry in entries:
        if entry.recipe == "band_structure":
            for item in entry.real_case.key_values:
                item.source = ""
    tampered = manifest.model_copy(update={"recipes": entries})
    problems = build_report(tampered, recipes).problems
    assert any("没有任何关键值给出 source" in problem for problem in problems)


def test_asserted_entry_needs_a_git_fixture(manifest, recipes):
    entries = [entry.model_copy(deep=True) for entry in manifest.recipes]
    for entry in entries:
        if entry.recipe == "band_structure":
            entry.regression.fixtures = []
    tampered = manifest.model_copy(update={"recipes": entries})
    problems = build_report(tampered, recipes).problems
    assert any("没有 git 内的真实夹具" in problem for problem in problems)


def test_command_example_path_must_exist(manifest, recipes):
    """命令里引用的 ``examples/*.yaml`` 必须真的在仓库里（P3-12 之前 7 条是死链）。"""
    entries = [entry.model_copy(deep=True) for entry in manifest.recipes]
    for entry in entries:
        if entry.recipe == "elastic_tensor":
            entry.real_case.command = "assayer submit examples/Al_elastic.yaml --platform test-host"
    tampered = manifest.model_copy(update={"recipes": entries})
    problems = build_report(tampered, recipes).problems
    assert any("Al_elastic.yaml" in problem for problem in problems)


def test_strict_evidence_flags_record_only_covers(manifest, recipes):
    report = build_report(manifest, recipes, strict_evidence=True)
    assert any("evidence=recorded" in problem for problem in report.problems)
    assert "elastic_tensor" in report.recorded_only
    assert "band_structure" not in report.recorded_only


def test_wrong_type_is_reported(manifest, recipes):
    entries = [entry.model_copy(deep=True) for entry in manifest.recipes]
    for entry in entries:
        if entry.recipe == "band_structure":
            entry.type = "mechanical"
    tampered = manifest.model_copy(update={"recipes": entries})
    problems = build_report(tampered, recipes).problems
    assert any("band_structure" in problem and "类型" in problem for problem in problems)


def test_cli_coverage_passes():
    result = runner.invoke(app, ["coverage"])
    assert result.exit_code == 0, result.output
    assert "覆盖度校验通过" in result.output
    assert "数值证据" in result.output


def test_cli_strict_evidence_fails_while_record_only_covers_exist():
    result = runner.invoke(app, ["coverage", "--strict-evidence"])
    assert result.exit_code == 1, result.output
    assert "evidence=recorded" in result.output


def test_cli_coverage_json_has_counts():
    import json

    result = runner.invoke(app, ["coverage", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output[result.output.index("{") :])
    assert payload["counts"]["covered"] >= 15
    assert payload["problems"] == []
    assert payload["evidence"]["asserted"] >= 8
    assert "elastic_tensor" in payload["recorded_only"]
    assert coverage_path().name == "coverage.yaml"
