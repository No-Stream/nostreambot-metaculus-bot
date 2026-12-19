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
        call = {"usage": {"tokens": usage}, "cost_usd": 3 * _price_call(usage, model)}
        path.write_text(json.dumps(call) + "\n")
    manifest = Manifest("", "", "", "", "", [_entry(2)])
    options = LiveOptions(replace(RESEARCH_PROTOCOL, model_label=label), None, "high", 0, 1)
    result = estimate_live(manifest, [], options, calibrate_from=tmp_path)
    assert result["total_usd"] == pytest.approx(6 * _price_call(usage, model))


def test_estimate_does_not_apply_calibration_surcharge_to_a_different_target_model(tmp_path):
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
    expected_by_arm = {arm: _price_call(usage, target_model) for arm in surcharge_by_arm}
    assert result["usd_by_arm"] == pytest.approx({"briefing": 0.0, **expected_by_arm})
    assert result["total_usd"] == pytest.approx(sum(expected_by_arm.values()))
    assert result["assumptions"]["calibration_adjustment"] == "not_applied_model_differs"
    assert result["assumptions"]["charged_to_base_ratio_by_arm"] == {}


def test_reprices_only_calls_above_target_threshold(tmp_path):
    calibration = model_by_label("sonnet")
    target = model_by_label("haiku")
    (tmp_path / "run.json").write_text(json.dumps({"model": asdict(calibration)}))
    short = {"prompt": 100_000, "cached": 300, "cache_write": 200, "completion": 50}
    long = dict(short, prompt=100_001)
    for arm in RESEARCH_PROTOCOL.arms:
        append_row(tmp_path / "calls.jsonl", CallRow(1, "binary", arm, calibration.label, 1, "scored", ""))
        path = tmp_path / "sessions" / "1" / arm / "llm_calls.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(
            "".join(
                json.dumps({"usage": {"tokens": usage}, "cost_usd": _price_call(usage, calibration)}) + "\n"
                for usage in (short, long)
            )
        )
    options = LiveOptions(replace(RESEARCH_PROTOCOL, model_label=target.label), None, "high", 0, 1)
    result = estimate_live(Manifest("", "", "", "", "", [_entry(2)]), [], options, calibrate_from=tmp_path)
    assert result["total_usd"] == pytest.approx(2 * (_price_call(short, target) + 5 * _price_call(long, target)))
