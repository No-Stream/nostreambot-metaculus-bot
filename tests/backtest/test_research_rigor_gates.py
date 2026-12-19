import pytest

from metaculus_bot.backtest.live.rigor.findings import bank_findings
from metaculus_bot.backtest.live.rigor.gates import coerce_planned_gaps, conclude_gate_debts
from metaculus_bot.backtest.live.rigor.types import Finding, ResearchPlan, RigorState


class TestGates:
    @pytest.fixture
    def state(self):
        gaps, issues = coerce_planned_gaps(
            [{"id": "supply", "question": "How much?"}, {"id": "demand", "question": "Orders?"}], max_gaps=4
        )
        assert len(gaps) == 2
        assert not issues
        return RigorState(research_plan=ResearchPlan(gaps=gaps, dry_run_forecast={"posterior_prob": "unknown"}))

    def test_invalid_gaps(self):
        gaps, issues = coerce_planned_gaps([{"id": "supply"}], max_gaps=4)
        assert not gaps
        assert issues

    def test_debts(self, state):
        entries = [{"gap_id": "supply", "actions_taken": "fetched records"}]
        args = {"gap_accounting": entries}
        debts = conclude_gate_debts(state, args, external_calls=1)
        assert len(debts) == 3
        assert any("demand" in debt for debt in debts)
        entries.append({"gap_id": "demand", "actions_taken": "could not fetch"})
        state.url_best_tier = {"https://supply.test": "fetched", "https://demand.test": "snippet"}
        assert len(conclude_gate_debts(state, args, external_calls=2)) == 1
        state.url_best_tier["https://demand.test"] = "fetched"
        assert not conclude_gate_debts(state, args, external_calls=2)
        del state.url_best_tier["https://demand.test"]
        entries[1]["actions_taken"] = "Search + fetch of the supply report"
        assert not conclude_gate_debts(state, args, external_calls=2)
        entries[1]["actions_taken"] = "read PDF"
        assert not conclude_gate_debts(state, args, external_calls=2)
        state.url_best_tier.clear()
        assert conclude_gate_debts(state, args, external_calls=2)

    @pytest.mark.parametrize("cited", [set(), {"supply"}, {"demand"}, {"supply", "demand"}])
    def test_fetch_debt_identifies_uncited_top_gaps(self, state, cited):
        gap_ids = {"supply", "demand"}
        entries = [
            {"gap_id": gap, "actions_taken": "fetched records" if gap in cited else "searched news"} for gap in gap_ids
        ]
        if cited != gap_ids:
            state.url_best_tier = {"https://example.test": "fetched"}
        (debt,) = conclude_gate_debts(state, {"gap_accounting": entries}, external_calls=2)
        assert {gap for gap in gap_ids if gap in debt} == gap_ids - cited

    def test_plan_skip(self):
        state = RigorState()
        assert conclude_gate_debts(state, {}, external_calls=0)
        state.plan_skipped = True
        assert not conclude_gate_debts(state, {}, external_calls=0)

    def test_bank(self, state):
        finding = Finding(claim="orders grew", source_url="https://example.test", quote="orders up")
        assert bank_findings(state, [finding, finding]) == (1, 1)
        identity = state.findings[0].finding_id
        replacement = finding.model_copy(update={"replaces_finding_id": identity, "claim": "orders rose 1%"})
        assert bank_findings(state, [replacement]) == (1, 0)
        (current,) = state.findings
        assert current.finding_id == identity
        assert current.claim == replacement.claim
