from dataclasses import replace

from metaculus_bot.backtest import cli
from metaculus_bot.backtest.ability_report import prepare_report_ability_data
from tests.backtest.test_live_leak_report import _inputs


def test_ability_obeys_selected_models(tmp_path):
    inputs = _inputs(tmp_path)
    run = inputs.runs[0]
    extra = [replace(row, model="sonnet") for row in run.rows]
    inputs = replace(inputs, runs=[replace(run, rows=[*run.rows, *extra])], models=("haiku",))
    _, entities = prepare_report_ability_data(inputs)
    assert {item["model"] for item in entities.values()} == {"haiku"}


def test_live_report_uses_saved_models(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path)
    run = inputs.runs[0]
    rows = [replace(row, model="sonnet") for row in run.rows]
    seen = []
    experiment = cli.LIVE_EXPERIMENTS["research_protocol"]
    monkeypatch.setitem(cli.LIVE_EXPERIMENTS, "research_protocol", replace(experiment, write_report=seen.append))
    monkeypatch.setattr(cli, "load_manifest", lambda path: run.manifest)
    monkeypatch.setattr(cli, "load_rows", lambda path: rows)
    monkeypatch.setattr(cli, "read_run_meta", lambda path: {"label": "fixture"})
    assert cli.main(["report", "--run-dir", str(tmp_path), "--experiment", "research_protocol"]) == 0
    assert seen[0].models == ("sonnet",)
