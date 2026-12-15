"""``assayer coverage`` —— P3-11 覆盖度验收矩阵的查看与校验。

它回答两个问题，且都能被 CI/人工复核：

1. **每个配方有没有真实算例**（host/date/key_values）与**回归用例**（test 节点）；
2. **十大计算类型是不是每类都至少有一个 covered 配方**。

数据在 ``assayer/coverage.yaml``；任何"配方改名/新增但矩阵没跟上""引用了不存在的
测试或样本"都会在这里变成非零退出码——覆盖度不是一个形容词，是一条断言。
"""

from __future__ import annotations

import json

from rich.console import Console
from rich.table import Table

from assayer.acceptance import build_report, load_coverage
from assayer.cli.context import AppContext

_STATUS_MARK = {"covered": "覆盖", "partial": "部分", "blocked": "阻塞"}


def run_coverage(
    context: AppContext,
    *,
    console: Console,
    json_output: bool = False,
    allow_gaps: bool = False,
    strict_evidence: bool = False,
) -> int:
    manifest = load_coverage()
    report = build_report(manifest, context.registry.all(), strict_evidence=strict_evidence)

    if json_output:
        payload = {
            "schema": "assayer.coverage_report/1",
            "updated": manifest.updated,
            "counts": report.counts,
            "evidence": {
                "asserted": sum(1 for entry in report.entries if entry.evidence == "asserted"),
                "recorded": sum(1 for entry in report.entries if entry.evidence == "recorded"),
            },
            "recorded_only": report.recorded_only,
            "by_type": [summary.model_dump(mode="json") for summary in report.by_type],
            "recipes": [entry.model_dump(mode="json") for entry in report.entries],
            "problems": report.problems,
        }
        console.print_json(json.dumps(payload, ensure_ascii=False))
        return 0 if (report.ok or allow_gaps) else 1

    types_table = Table(title=f"P3-11 覆盖度（矩阵更新：{manifest.updated}）")
    for column in ("类型", "配方", "覆盖", "部分", "阻塞"):
        types_table.add_column(column, justify="left" if column == "类型" else "right")
    for summary in report.by_type:
        types_table.add_row(
            f"{summary.label}（{summary.type}）",
            str(summary.recipes),
            str(summary.covered),
            str(summary.partial),
            str(summary.blocked),
        )
    console.print(types_table)

    cases_table = Table(title="每个配方的真实算例与回归")
    for column in ("配方", "状态", "真实算例", "关键值", "回归用例"):
        cases_table.add_column(column, overflow="fold")
    for entry in report.entries:
        case = entry.real_case
        case_text = f"{case.host} / {case.date}\n{case.system}"
        case_text += f"\n证据：{'断言' if entry.evidence == 'asserted' else '记录'}"
        if entry.status == "partial":
            case_text += f"\n（未达验收：{entry.reason}）"
        elif entry.status == "blocked":
            case_text += f"\n（阻塞：{entry.reason}）"
        key_text = "\n".join(
            f"{item.name} = {item.value}{item.unit}"
            + (f" ± {item.tolerance}" if item.tolerance is not None else "")
            for item in case.key_values
        )
        tests = "\n".join(f":{node.split('::')[-1]}" for node in entry.regression.tests)
        cases_table.add_row(
            entry.recipe,
            _STATUS_MARK.get(entry.status, entry.status),
            case_text,
            key_text or "-",
            tests or "-",
        )
    console.print(cases_table)

    counts = report.counts
    recorded = report.recorded_only
    asserted = sum(1 for entry in report.entries if entry.evidence == "asserted")
    console.print(
        f"共 {len(report.entries)} 个配方：覆盖 {counts['covered']}、"
        f"部分 {counts['partial']}、阻塞 {counts['blocked']}；"
        f"数值证据 {asserted} 断言 / {len(report.entries) - asserted} 记录"
    )
    if recorded:
        console.print(
            "[dim]只记录、CI 不重算："
            + "、".join(recorded)
            + "（加 --strict-evidence 可判失败）[/dim]"
        )
    if report.problems:
        for problem in report.problems:
            console.print(f"[red]✗[/red] {problem}")
        if not allow_gaps:
            return 1
        console.print("[yellow]--allow-gaps：有缺口但按 0 退出（只用于报告场景）[/yellow]")
    else:
        console.print("[green]✓[/green] 覆盖度校验通过：配方无遗漏、证据存在、十类都有算例")
    return 0
