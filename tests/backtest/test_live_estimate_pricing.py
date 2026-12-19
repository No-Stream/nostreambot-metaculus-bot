import json
from dataclasses import replace

import pytest

from metaculus_bot.backtest.experiments.research_protocol import RESEARCH_PROTOCOL
from metaculus_bot.backtest.live.estimate import _price_call, estimate_live
from metaculus_bot.backtest.live.session import LiveOptions
from metaculus_bot.backtest.manifest import Manifest
from metaculus_bot.backtest.models import model_by_label
from metaculus_bot.backtest.run_dir import CallRow, append_row
from tests.backtest.test_live_leak_report import _entry


def test_reprices_recorded_token_categories():
    model = model_by_label("sonnet")
    assert model.cache_write_usd_per_m is not None
    usage = {"prompt": 1000, "cached": 200, "cache_write": 100, "completion": 50}
    expected = (
        700 * model.input_usd_per_m
        + 200 * model.cache_read_usd_per_m
        + 100 * model.cache_write_usd_per_m
        + 50 * model.output_usd_per_m
    ) / 1_000_000
    assert _price_call(usage, model) == pytest.approx(expected)


def test_missing_usage_fails():
    with pytest.raises(ValueError, match="missing token usage"):
        _price_call({}, model_by_label("sonnet"))


def test_estimate_calibrates_each_target_at_its_rates(tmp_path):
    usage = {"prompt": 1000, "cached": 200, "cache_write": 100, "completion": 50}
    for arm in RESEARCH_PROTOCOL.arms:
        append_row(tmp_path / "calls.jsonl", CallRow(1, "binary", arm, "haiku", 1, "scored", ""))
        path = tmp_path / "sessions" / "1" / arm / "llm_calls.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"usage": {"tokens": usage}}) + "\n")
    manifest = Manifest("", "", "", "", "", [_entry(2)])
    for label in ("haiku", "sonnet"):
        options = LiveOptions(replace(RESEARCH_PROTOCOL, model_label=label), None, "high", 0, 1)
        result = estimate_live(manifest, [], options, calibrate_from=tmp_path)
        assert result["total_usd"] == pytest.approx(2 * _price_call(usage, model_by_label(label)))
