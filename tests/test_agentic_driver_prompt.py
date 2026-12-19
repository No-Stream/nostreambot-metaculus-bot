from __future__ import annotations

from datetime import UTC, datetime

import pytest
from forecasting_tools.data_models.questions import DateQuestion

from metaculus_bot.numeric.date_axis import as_epoch_question
from metaculus_bot.numeric.utils import bound_messages, pmf_bound_messages
from metaculus_bot.prompts import date_prompt, numeric_prompt, pmf_prompt
from metaculus_bot.research.agentic.driver_prompt import build_user_brief
from metaculus_bot.research.agentic.loop import _parse_dry_run_forecast, _summarize_dry_run
from metaculus_bot.structured_output_schema import (
    DateStructured,
    NumericStructured,
    PmfStructured,
    extract_json_block_candidates,
    parse_structured_block,
)
from tests.pipeline_test_helpers import (
    make_count_question,
    make_real_date_question,
    make_real_numeric_question,
    metaculus_url,
)


class TestResearchBrief:
    @pytest.mark.parametrize(
        "question",
        [
            make_count_question(12).model_copy(
                update={
                    "open_time": datetime(2026, 1, 1, tzinfo=UTC),
                    "scheduled_resolution_time": datetime(2026, 12, 31, tzinfo=UTC),
                }
            ),
            make_real_date_question(),
        ],
        ids=["discrete", "date"],
    )
    def test_private_bin_labels_match_the_final_forecast_grid(self, question) -> None:
        brief = build_user_brief(question, "research")
        view = as_epoch_question(question) if isinstance(question, DateQuestion) else question
        upper, lower = pmf_bound_messages(view)
        block = parse_structured_block(pmf_prompt(view, "research", lower, upper), "pmf")

        assert isinstance(block, PmfStructured)
        assert block.bin_probs
        assert all(key in brief for key in block.bin_probs)
        assert not extract_json_block_candidates(brief)

    @pytest.mark.parametrize(
        ("question", "prompt", "qtype"),
        [
            (make_real_numeric_question(open_lower_bound=True, open_upper_bound=True), numeric_prompt, "numeric"),
            (
                make_real_date_question(open_lower_bound=True, open_upper_bound=True).model_copy(
                    update={"page_url": metaculus_url(4001)}
                ),
                date_prompt,
                "date",
            ),
        ],
        ids=["numeric", "date"],
    )
    def test_private_tail_fields_match_the_open_bounds_of_the_final_forecast(self, question, prompt, qtype) -> None:
        brief = build_user_brief(question, "research")
        view = as_epoch_question(question) if isinstance(question, DateQuestion) else question
        upper, lower = bound_messages(view, stated_tail_fields=True)
        block = parse_structured_block(prompt(view, "research", lower, upper), qtype)

        assert isinstance(block, (NumericStructured, DateStructured))
        assert block.prob_below_lower_bound is not None
        assert block.prob_above_upper_bound is not None
        closed = question.model_copy(update={"open_lower_bound": False, "open_upper_bound": False})
        closed_brief = build_user_brief(closed, "research")
        for field in ("prob_below_lower_bound", "prob_above_upper_bound"):
            assert field in brief
            assert field not in closed_brief
        assert not extract_json_block_candidates(brief)


class TestPmfDryRunParsing:
    def test_pmf_dry_run_is_summarized_for_ghost_pre(self) -> None:
        dry_run = {"question_type": "pmf", "bin_probs": {"0": 0.25, "1": 0.75}}

        assert _parse_dry_run_forecast('```json\n{"question_type":"pmf","bin_probs":{"0":0.25,"1":0.75}}\n```') == {
            "qtype": "pmf",
            "bin_probs": {"0": 0.25, "1": 0.75},
        }
        assert _summarize_dry_run(dry_run) == {"qtype": "pmf", "bin_probs": {"0": 0.25, "1": 0.75}}
