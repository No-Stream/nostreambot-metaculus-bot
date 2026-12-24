import asyncio
import json
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from forecasting_tools import ReasonedPrediction
from forecasting_tools.data_models.questions import DiscreteQuestion

from metaculus_bot.research.agentic.types import ResearchLoopResult
from metaculus_bot.research.image_assets import ImageView
from scripts.probes.agent_forecaster_probe import build_forecaster, run_questions
from scripts.probes.peer_replay import make_snapshot, question_from_snapshot, replay_peers
from tests.pipeline_test_helpers import (
    cdf_heights,
    distribution_from_heights,
    make_real_binary_question,
    make_real_date_question,
    make_real_mc_question,
    make_real_numeric_question,
)


class TestPeerReplay:
    @pytest.mark.asyncio
    async def test_numeric_predictions_include_the_member_curve(self, tmp_path: Path):
        question = make_real_numeric_question()
        distribution = distribution_from_heights(np.linspace(0, 1, question.cdf_size), question)
        reply = ReasonedPrediction(prediction_value=distribution, reasoning="fixture")
        bot = build_forecaster(loop_only=False, peers_only=True)
        snapshot = make_snapshot(question, "public", None, ())
        with patch.object(bot, "_forecaster_with_soft_deadline", return_value=reply):
            await run_questions(
                bot, [question], output_dir=tmp_path, max_usd=None, replay=partial(replay_peers, bot, snapshot)
            )
        saved = json.loads((tmp_path / "probe.json").read_text())["questions"][0]
        for member in bot._forecaster_llms:
            np.testing.assert_allclose(saved["peer_predictions"][member.model]["cdf"], cdf_heights(distribution))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "factory",
        [make_real_binary_question, make_real_date_question, make_real_numeric_question, make_real_mc_question],
    )
    async def test_round_trip_preserves_peer_inputs(self, factory):
        question = factory()
        image = ImageView("id", "https://example.com/a", "https://example.com/a", "digest", 1, 1, 1, 1, None, b"png")
        snapshot = json.loads(json.dumps(make_snapshot(question, "public", "Y2hhcnQ=", (image,))))
        assert question_from_snapshot(snapshot) == question

        bot = build_forecaster(loop_only=False, peers_only=True)
        replies = [ReasonedPrediction(prediction_value=p, reasoning="fixture") for p in (0.3, 0.4)]
        with patch.object(bot, "_forecaster_with_soft_deadline", side_effect=replies) as forecast:
            results = await replay_peers(bot, snapshot)
        assert results == replies
        assert [call.args[2] for call in forecast.await_args_list] == bot._forecaster_llms
        for call in forecast.await_args_list:
            assert call.args[:2] == (question, "public")
            assert call.kwargs["chart_b64"] == "Y2hhcnQ="
            assert call.kwargs["peer_images"] == (image,)
        assert datetime.fromisoformat(snapshot["as_of"]).tzinfo == UTC

    @pytest.mark.asyncio
    async def test_pipeline_and_replay_send_identical_peer_requests(self):
        question = make_real_binary_question()
        bot = build_forecaster(loop_only=False, peers_only=True)
        bot._note_pads.append(await bot._initialize_notepad(question))
        image = ImageView("id", "https://example.com/a", "https://example.com/a", "digest", 1, 1, 1, 1, None, b"png")
        loop = ResearchLoopResult("driver", "done", "findings", "public transcript", None, [image], "briefing")
        snapshot = {}
        prepare = bot._prepare_peer_inputs

        def capture(q, research, result, **kwargs):
            inputs = prepare(q, research, result, **kwargs)
            snapshot.update(make_snapshot(q, inputs[0], inputs[1], inputs[2]))
            return inputs

        requests = []

        async def invoke(prompt):
            requests.append(prompt)
            return '```json\n{"question_type":"binary","posterior_prob":0.5}\n```'

        with (
            patch.object(bot, "run_research_with_loop", new=AsyncMock(return_value=("research", loop))),
            patch.object(bot, "_pull_research_chart", return_value="Y2hhcnQ="),
            patch.object(bot, "_prepare_peer_inputs", side_effect=capture),
            patch.object(bot._forecaster_llms[0], "invoke", side_effect=invoke),
            patch.object(bot._forecaster_llms[1], "invoke", side_effect=invoke),
        ):
            await bot._research_and_make_predictions(question)
            full_requests = list(requests)
            requests.clear()
            await bot._remove_notepad(question)
            with patch("metaculus_bot.prompts.datetime") as later:
                later.now.return_value = datetime.fromisoformat(snapshot["as_of"]) + timedelta(days=7)
                await replay_peers(bot, json.loads(json.dumps(snapshot)))

        assert len(full_requests) == len(requests) == 2
        assert full_requests == requests

    def test_discrete_question_keeps_its_type(self):
        question = DiscreteQuestion(
            question_text="Count?",
            page_url="https://example.com",
            lower_bound=0,
            upper_bound=10,
            open_lower_bound=False,
            open_upper_bound=False,
        )
        snapshot = json.loads(json.dumps(make_snapshot(question, "research", None, ())))
        assert question_from_snapshot(snapshot) == question
        assert type(question_from_snapshot(snapshot)) is DiscreteQuestion

    @pytest.mark.asyncio
    async def test_waits_for_all_peers_before_reporting_failure(self, tmp_path: Path):
        question = make_real_binary_question()
        bot = build_forecaster(loop_only=False, peers_only=True)
        completed = []

        async def forecast(question, research, llm, **kwargs):
            if llm == bot._forecaster_llms[0]:
                raise ValueError("failed")
            await asyncio.sleep(0)
            completed.append(True)
            return ReasonedPrediction(prediction_value=0.5, reasoning="fixture")

        replay = partial(replay_peers, bot, make_snapshot(question, "research", None, ()))
        with (
            patch.object(bot, "_forecaster_with_soft_deadline", side_effect=forecast),
            pytest.raises(ExceptionGroup),
        ):
            await run_questions(bot, [question], output_dir=tmp_path, max_usd=None, replay=replay)
        assert completed == [True]
        failed, successful = bot._forecaster_llms
        (saved,) = json.loads((tmp_path / "probe.json").read_text())["questions"]
        assert saved["peer_predictions"][successful.model]["prediction_value"] == 0.5
        private = json.loads((tmp_path / saved["private_file"]).read_text())
        assert private["peer_errors"] == {failed.model: {"type": "ValueError", "message": "failed"}}
