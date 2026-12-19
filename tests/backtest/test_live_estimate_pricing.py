import json
from dataclasses import asdict, replace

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


@pytest.mark.parametrize("label", ["haiku", "sonnet"])
def test_estimate_calibrates_at_the_same_models_rates(tmp_path, label):
    model = model_by_label(label)
    (tmp_path / "run.json").write_text(json.dumps({"model": asdict(model)}))
    usage = {"prompt": 1000, "cached": 200, "cache_write": 100, "completion": 50}
    for arm in RESEARCH_PROTOCOL.arms:
        append_row(tmp_path / "calls.jsonl", CallRow(1, "binary", arm, label, 1, "scored", ""))
        path = tmp_path / "sessions" / "1" / arm / "llm_calls.jsonl"
        path.parent.mkdir(parents=True)
        call = {"usage": {"tokens": usage}, "cost_usd": _price_call(usage, model)}
        path.write_text(json.dumps(call) + "\n")
    manifest = Manifest("", "", "", "", "", [_entry(2)])
    options = LiveOptions(replace(RESEARCH_PROTOCOL, model_label=label), None, "high", 0, 1)
    result = estimate_live(manifest, [], options, calibrate_from=tmp_path)
    assert result["total_usd"] == pytest.approx(2 * _price_call(usage, model))


def test_estimate_applies_each_arms_measured_ratio_to_target_model_prices(tmp_path):
    calibration_model = model_by_label("haiku")
    target_model = model_by_label("sonnet")
    (tmp_path / "run.json").write_text(json.dumps({"model": asdict(calibration_model)}))
    usage = {"prompt": 1000, "cached": 200, "cache_write": 100, "completion": 50}
    surcharge_by_arm = {"simple": 2.0, "rigor": 5.0}
    for arm, surcharge in surcharge_by_arm.items():
        append_row(tmp_path / "calls.jsonl", CallRow(1, "binary", arm, "haiku", 1, "scored", ""))
        path = tmp_path / "sessions" / "1" / arm / "llm_calls.jsonl"
        path.parent.mkdir(parents=True)
        charged_cost = _price_call(usage, calibration_model) * surcharge
        call = {"usage": {"tokens": usage}, "cost_usd": charged_cost}
        path.write_text(json.dumps(call) + "\n")
    manifest = Manifest("", "", "", "", "", [_entry(2)])
    options = LiveOptions(replace(RESEARCH_PROTOCOL, model_label=target_model.label), None, "high", 0, 1)
    result = estimate_live(manifest, [], options, calibrate_from=tmp_path)
    expected_by_arm = {arm: _price_call(usage, target_model) * surcharge for arm, surcharge in surcharge_by_arm.items()}
    assert result["usd_by_arm"] == pytest.approx({"briefing": 0.0, **expected_by_arm})
    assert result["total_usd"] == pytest.approx(sum(expected_by_arm.values()))
    assert result["assumptions"]["charged_to_base_ratio_by_arm"] == pytest.approx(surcharge_by_arm)
    assert result["assumptions"]["same_token_profile_assumed"] is True
    assert result["assumptions"]["target_surcharge_structure_matches_calibration_assumed"] is True
