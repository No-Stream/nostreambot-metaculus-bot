from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from metaculus_bot.numeric.utils import bound_messages
from metaculus_bot.research.agentic.driver_prompt import build_user_brief
from metaculus_bot.research.agentic.loop import _parse_dry_run_forecast, _summarize_dry_run
from metaculus_bot.structured_output_schema import (
    DateStructured,
    NumericStructured,
    PmfStructured,
    parse_structured_block,
)
from tests.pipeline_test_helpers import (
    make_count_question,
    make_real_date_question,
    make_real_numeric_question,
    metaculus_url,
    on_mantic,
)


class TestDryRunTemplateSchema:
    @pytest.mark.parametrize(
        ("question_factory", "args"),
        [(make_count_question, (12,)), (make_real_date_question, ())],
        ids=["discrete", "date"],
    )
    def test_mantic_per_bin_question_brief_contains_final_pmf_schema(self, question_factory, args) -> None:
        question = question_factory(*args)
        if question_factory is make_real_date_question:
            question = on_mantic(question)
        else:
            question = question.model_copy(
                update={
                    "open_time": datetime(2026, 1, 1, tzinfo=UTC),
                    "close_time": datetime(2026, 12, 31, tzinfo=UTC),
                    "scheduled_resolution_time": datetime(2026, 12, 31, tzinfo=UTC),
                }
            )
        brief = build_user_brief(question, "research")

        block = parse_structured_block(brief, "pmf")

        assert isinstance(block, PmfStructured)
        assert block.bin_probs

    @pytest.mark.parametrize(
        ("question", "qtype", "structured_type"),
        [
            (
                make_real_numeric_question(open_lower_bound=True, open_upper_bound=True),
                "numeric",
                NumericStructured,
            ),
            (
                make_real_date_question(
                    lower_bound=datetime(2026, 9, 8, tzinfo=UTC),
                    upper_bound=datetime(2026, 9, 20, tzinfo=UTC),
                    open_lower_bound=True,
                    open_upper_bound=True,
                ).model_copy(update={"page_url": metaculus_url(4001)}),
                "date",
                DateStructured,
            ),
        ],
        ids=["numeric", "date"],
    )
    def test_open_bound_metaculus_brief_contains_final_tail_fields(self, question, qtype, structured_type) -> None:
        with patch(
            "metaculus_bot.research.agentic.driver_prompt.bound_messages", wraps=bound_messages
        ) as bound_messages_spy:
            brief = build_user_brief(question, "research")

        block = parse_structured_block(brief, qtype)

        assert bound_messages_spy.call_args.kwargs["stated_tail_fields"] is True
        assert isinstance(block, structured_type)
        assert isinstance(block, (NumericStructured, DateStructured))
        assert block.prob_below_lower_bound is not None
        assert block.prob_above_upper_bound is not None


class TestPmfDryRunParsing:
    def test_pmf_dry_run_is_summarized_for_ghost_pre(self) -> None:
        dry_run = {"question_type": "pmf", "bin_probs": {"0": 0.25, "1": 0.75}}

        assert _parse_dry_run_forecast('```json\n{"question_type":"pmf","bin_probs":{"0":0.25,"1":0.75}}\n```') == {
            "qtype": "pmf",
            "bin_probs": {"0": 0.25, "1": 0.75},
        }
        assert _summarize_dry_run(dry_run) == {"qtype": "pmf", "bin_probs": {"0": 0.25, "1": 0.75}}
