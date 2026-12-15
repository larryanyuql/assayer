"""解释报告：把选择过程变成人能审查的东西（设计文档 §3.2.2 Step 5，任务 P1-06）。

三件事：

1. **候选对比表**：每个候选的得分、机时估计、选中理由、风险——包括被淘汰的及其原因。
2. **置信度与决策**：最高分低于阈值，或前两名分差过小 → **拒绝静默选择**，
   报 :class:`SelectionDecision` 为 ``ambiguous`` / ``low_confidence``，
   要求用户 ``--select recipe=<id>``（或 ``--select functional=<name>``）。
3. **参数轨迹**：把每条 modifier 的 ``when``/``set``/``reason`` 与生效情况打出来
   （这是"为什么我的 +U 值没生效"的答案）。

**不自动撒谎**：本模块只陈述事实（谁分高、差多少、为什么），不替用户下"这个一定对"的
结论。``conclusion`` 是一句话摘要，措辞随决策档位变化。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.platform import PlatformSpec
from assayer.selector.closure import ClosureResult
from assayer.selector.filter import FilterResult
from assayer.selector.score import ScoreBreakdown, ScoringConfig

DecisionStatus = Literal["selected", "ambiguous", "low_confidence", "no_candidate", "forced"]

#: 拒绝静默选择时的提示（设计文档 §3.2.2 的例子）
SELECT_HINT = "请显式指定：--select recipe=<配方id>（或 --select functional=<泛函>）"


class CandidateView(BaseModel):
    """解释报告里的一个候选。"""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(default=0, ge=0)
    recipe_id: str
    version: str = ""
    method: str | None = None
    functional: str | None = None
    total: float = 0.0
    confidence_contribution: float = 0.0
    estimated_core_hours: float | None = None
    reasons: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    rejected: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)
    factors: dict[str, float] = Field(default_factory=dict)
    penalties: dict[str, float] = Field(default_factory=dict)

    @property
    def label(self) -> str:
        bits = [self.recipe_id]
        if self.method:
            bits.append(self.method)
        return " ".join(bits)


class SelectionDecision(BaseModel):
    """选择决策（可序列化，进 ``ExecutionPlan.selection_report`` 与 ``--json``）。"""

    model_config = ConfigDict(extra="forbid")

    status: DecisionStatus
    chosen_recipe_id: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    top_gap: float | None = None
    requires_explicit_selection: bool = False
    conclusion: str = ""
    hint: str | None = None

    @property
    def blocked(self) -> bool:
        return self.status in {"ambiguous", "low_confidence", "no_candidate"}


class Explanation(BaseModel):
    """一份完整的解释报告（候选 + 闭包 + 决策 + 参数轨迹）。"""

    model_config = ConfigDict(extra="forbid")

    decision: SelectionDecision
    candidates: list[CandidateView] = Field(default_factory=list)
    rejected: list[CandidateView] = Field(default_factory=list)
    closure: ClosureResult | None = None
    notes: list[str] = Field(default_factory=list)
    modifier_traces: list[dict[str, object]] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)

    @property
    def ranked(self) -> list[CandidateView]:
        return [c for c in self.candidates if not c.rejected]

    def table_rows(self) -> list[tuple[str, ...]]:
        """对比表的纯文本行（CLI 与测试共用同一份排布）。"""
        rows: list[tuple[str, ...]] = []
        for candidate in sorted(self.candidates, key=lambda c: c.total, reverse=True):
            hours = (
                f"{candidate.estimated_core_hours:.1f}"
                if candidate.estimated_core_hours is not None
                else "-"
            )
            rows.append(
                (
                    f"#{candidate.rank}" if candidate.rank else "-",
                    candidate.recipe_id,
                    candidate.method or "-",
                    f"{candidate.total:.1f}",
                    hours,
                    "；".join(candidate.reasons[:2]) or "-",
                    "；".join(candidate.risks[:2]) or "-",
                )
            )
        return rows

    def render(self, *, width: int = 100) -> str:
        """纯文本解释报告（不依赖 rich，便于写进日志与测试断言）。"""
        lines: list[str] = []
        decision = self.decision
        marker = {
            "selected": "✔",
            "forced": "✔",
            "ambiguous": "⚠",
            "low_confidence": "⚠",
            "no_candidate": "✘",
        }.get(decision.status, "·")
        lines.append(f"{marker} {decision.conclusion}")
        if decision.requires_explicit_selection and decision.hint:
            lines.append(f"  {decision.hint}")

        if self.candidates:
            lines.append("")
            lines.append(
                f"  {'#':<3} {'配方':<24} {'方法':<10} {'得分':>7} {'core·h':>8}  理由 / 风险"
            )
            for row in self.table_rows():
                rank, recipe_id, method, total, hours, reasons, risks = row
                lines.append(
                    f"  {rank:<3} {recipe_id:<24} {method:<10} {total:>7} {hours:>8}  {reasons}"
                )
                if risks and risks != "-":
                    lines.append(f"  {'':<3} {'':<24} {'':<10} {'':>7} {'':>8}  风险: {risks}")
        if self.rejected:
            lines.append("")
            lines.append("  被淘汰的候选：")
            for candidate in self.rejected:
                lines.append(
                    f"    ✘ {candidate.recipe_id}："
                    f"{'；'.join(candidate.rejection_reasons) or '（未记录原因）'}"
                )
        if self.closure is not None and self.closure.nodes:
            lines.append("")
            lines.append("  依赖闭包（拓扑序）：")
            for node in self.closure.nodes:
                tag = "前置自动补齐" if node.added else "用户点名"
                lines.append(
                    f"    - {node.recipe_id} [{tag}] 由 {', '.join(node.required_by) or '-'}"
                )
        if self.modifier_traces:
            lines.append("")
            lines.append("  参数轨迹（modifier）：")
            for trace in self.modifier_traces:
                lines.append(f"    {trace}")
        for note in self.notes:
            lines.append(f"  [dim]{note}[/dim]")
        for message in self.diagnostics:
            lines.append(f"  ! {message}")
        return "\n".join(lines)


def build_candidate_views(
    scores: list[ScoreBreakdown],
    *,
    config: ScoringConfig,
    method_of: dict[str, str | None] | None = None,
    functional_of: dict[str, str | None] | None = None,
    version_of: dict[str, str] | None = None,
    max_score: float | None = None,
) -> list[CandidateView]:
    """把打分明细排成带名次的候选视图。"""
    denominator = max_score or config.maximum_score or 1e-9
    ordered = sorted(scores, key=lambda s: s.total, reverse=True)
    views: list[CandidateView] = []
    for index, score in enumerate(ordered, start=1):
        views.append(
            CandidateView(
                rank=index,
                recipe_id=score.recipe_id,
                version=(version_of or {}).get(score.recipe_id, ""),
                method=(method_of or {}).get(score.recipe_id),
                functional=(functional_of or {}).get(score.recipe_id),
                total=score.total,
                confidence_contribution=round(max(score.total, 0.0) / denominator, 6),
                estimated_core_hours=score.estimated_core_hours,
                reasons=score.reasons,
                risks=score.risks,
                factors=score.factors,
                penalties=score.penalties,
            )
        )
    return views


def decide(
    views: list[CandidateView],
    *,
    config: ScoringConfig,
    forced_recipe_id: str | None = None,
) -> SelectionDecision:
    """按阈值给决策。**永远不静默选**：分差/置信度不足就要求显式指定。"""
    if forced_recipe_id:
        return SelectionDecision(
            status="forced",
            chosen_recipe_id=forced_recipe_id,
            confidence=1.0,
            requires_explicit_selection=False,
            conclusion=f"用户显式指定配方 {forced_recipe_id}（跳过打分决策）",
        )
    if not views:
        return SelectionDecision(
            status="no_candidate",
            confidence=0.0,
            requires_explicit_selection=True,
            conclusion="没有任何候选配方通过硬约束过滤",
            hint="放宽适用条件、补一份配方，或用 --select recipe=<id> 显式指定",
            top_gap=None,
        )

    ranked = sorted(views, key=lambda c: c.total, reverse=True)
    best = ranked[0]
    second = ranked[1] if len(ranked) > 1 else None
    denominator = config.maximum_score or 1e-9
    confidence = max(best.total, 0.0) / denominator
    top_gap = best.total - second.total if second is not None else None

    if confidence < config.decision.confidence_threshold:
        return SelectionDecision(
            status="low_confidence",
            chosen_recipe_id=None,
            confidence=round(confidence, 6),
            top_gap=None if top_gap is None else round(top_gap, 4),
            requires_explicit_selection=True,
            conclusion=(
                f"最高分 {best.total:.1f}（{best.recipe_id}）归一化置信度仅 {confidence:.2f}，"
                f"低于阈值 {config.decision.confidence_threshold:.2f}：拒绝静默选择"
            ),
            hint=SELECT_HINT,
        )
    if top_gap is not None and top_gap < config.decision.top_gap_threshold:
        return SelectionDecision(
            status="ambiguous",
            chosen_recipe_id=None,
            confidence=round(confidence, 6),
            top_gap=round(top_gap, 4),
            requires_explicit_selection=True,
            conclusion=(
                f"选择存在分歧（置信度 {confidence:.2f}，前两名分差 {top_gap:.1f} < "
                f"{config.decision.top_gap_threshold:.1f}）：{best.recipe_id} 与 "
                f"{second.recipe_id if second else '-'}"
            ),
            hint=SELECT_HINT,
        )
    return SelectionDecision(
        status="selected",
        chosen_recipe_id=best.recipe_id,
        confidence=round(confidence, 6),
        top_gap=None if top_gap is None else round(top_gap, 4),
        requires_explicit_selection=False,
        conclusion=(
            f"选中 {best.recipe_id}（得分 {best.total:.1f}，置信度 {confidence:.2f}"
            + (f"，领先次选 {top_gap:.1f} 分" if top_gap is not None else "")
            + "）"
        ),
    )


def explain_selection(
    *,
    filter_result: FilterResult,
    scores: list[ScoreBreakdown],
    config: ScoringConfig,
    closure: ClosureResult | None = None,
    method_of: dict[str, str | None] | None = None,
    functional_of: dict[str, str | None] | None = None,
    version_of: dict[str, str] | None = None,
    forced_recipe_id: str | None = None,
    modifier_traces: list[dict[str, object]] | None = None,
    notes: list[str] | None = None,
) -> Explanation:
    """组装完整解释报告（打分明细 → 候选视图 → 决策 → 报告）。"""
    outcome_by_id = {o.recipe_id: o for o in filter_result.outcomes}
    kept = [
        s
        for s in scores
        if not outcome_by_id.get(s.recipe_id) or not outcome_by_id[s.recipe_id].rejected
    ]
    views = build_candidate_views(
        kept,
        config=config,
        method_of=method_of,
        functional_of=functional_of,
        version_of=version_of,
    )
    rejected_views: list[CandidateView] = []
    for outcome in filter_result.rejected:
        rejected_views.append(
            CandidateView(
                recipe_id=outcome.recipe_id,
                rejected=True,
                rejection_reasons=outcome.reasons,
                estimated_core_hours=outcome.estimated_core_hours,
                method=(method_of or {}).get(outcome.recipe_id),
            )
        )
    decision = decide(views, config=config, forced_recipe_id=forced_recipe_id)
    return Explanation(
        decision=decision,
        candidates=views,
        rejected=rejected_views,
        closure=closure,
        notes=list(notes or []),
        modifier_traces=list(modifier_traces or []),
        diagnostics=[
            str(item.get("message"))
            for item in (closure.diagnostics if closure is not None else [])
        ],
    )


def platform_summary(platform: PlatformSpec) -> str:
    """一行描述平台资源（报告抬头用）。"""
    pool = platform.resources
    return (
        f"平台 {platform.name}：{pool.cores_per_node} 核/节点 × ≤{pool.nodes_max} 节点，"
        f"内存 {pool.memory_gb_per_node:.0f} GB/节点，墙钟上限 {pool.walltime_max}"
    )


__all__ = [
    "SELECT_HINT",
    "CandidateView",
    "DecisionStatus",
    "Explanation",
    "SelectionDecision",
    "build_candidate_views",
    "decide",
    "explain_selection",
    "platform_summary",
]
