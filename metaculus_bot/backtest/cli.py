"""Command line for offline reports and budgeted backtest runs."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, replace
from datetime import UTC, date, datetime
from pathlib import Path

from metaculus_bot.backtest import estimate
from metaculus_bot.backtest.ability_report import write_model_ability_report
from metaculus_bot.backtest.analysis.data import load_runs
from metaculus_bot.backtest.analysis.report import analyze
from metaculus_bot.backtest.experiment import LiveExperiment
from metaculus_bot.backtest.experiments import EXPERIMENTS, LIVE_EXPERIMENTS
from metaculus_bot.backtest.experiments.prompt_trim import PRODUCTION_PROMPT_ARM_NAME
from metaculus_bot.backtest.legacy import convert_benchmarker, convert_legacy_run
from metaculus_bot.backtest.live.estimate import estimate_live
from metaculus_bot.backtest.live.leak_audit import audit_run, run_llm_audit, unaudited_locations
from metaculus_bot.backtest.live.manifest import build_prospective_manifest
from metaculus_bot.backtest.live.report import leak_free_inputs
from metaculus_bot.backtest.live.resolutions import refresh_resolutions, score_stored_forecasts
from metaculus_bot.backtest.live.runner import LiveOptions, redact_live, run_live
from metaculus_bot.backtest.manifest import build_contexts, build_manifest, load_manifest, write_manifest
from metaculus_bot.backtest.model_call import CallKey
from metaculus_bot.backtest.models import model_by_label
from metaculus_bot.backtest.report import ReportInputs, RunData
from metaculus_bot.backtest.run_dir import RunLock, load_rows, read_run_meta, row_key
from metaculus_bot.backtest.runner import RunOptions, run_experiment
from metaculus_bot.constants import (
    BACKTEST_SYNC_CONCURRENCY,
    RESEARCH_PROTOCOL_BENCH_EFFORT,
)
from metaculus_bot.performance_analysis.posterior_summary import DEFAULT_CHAINS, DEFAULT_DRAWS, DEFAULT_TUNE


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {text}")
    return value


def positive_finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive finite number, got {text}")
    return value


def _add_analysis_parser(subs: argparse._SubParsersAction) -> None:
    analysis = subs.add_parser("analyze")
    analysis.add_argument("--run-dir", type=Path, required=True, action="append")
    arm = analysis.add_mutually_exclusive_group()
    arm.add_argument("--arm")
    arm.add_argument("--arms", nargs="+")
    analysis.add_argument("--include", nargs="+", default=[])
    analysis.add_argument("--exclude", nargs="+", default=[])
    analysis.add_argument("--question-type", nargs="+", choices=("binary", "numeric", "discrete", "multiple_choice"))
    analysis.add_argument("--min-size", type=positive_int, default=1)
    analysis.add_argument("--max-size", type=positive_int)
    analysis.add_argument("--max-cost", type=positive_finite_float, default=float("inf"))
    analysis.add_argument("--top", type=positive_int, default=10)
    analysis.add_argument("--json-output", type=Path)


def _validate_report_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.command == "report" and args.model_ability_arm is not None and not args.model_ability:
        parser.error("--model-ability-arm requires --model-ability")
    if args.command == "live-leak-audit":
        if args.llm_pass and (not args.i_accept_spend or args.budget_usd is None):
            parser.error("--llm-pass requires both --i-accept-spend and --budget-usd")
        if not args.llm_pass and (args.i_accept_spend or args.budget_usd is not None):
            parser.error("--budget-usd and --i-accept-spend require --llm-pass")


def _add_live_parsers(subs: argparse._SubParsersAction) -> None:
    redact = subs.add_parser("live-redact")
    redact.add_argument("--run-dir", type=Path, required=True)
    redact.add_argument("--questions", type=positive_int, nargs="+")
    for command in ("live-manifest", "live-plan", "live-run", "refresh-resolutions"):
        sub = subs.add_parser(command)
        sub.add_argument("--run-dir", type=Path, required=True)
        if command == "refresh-resolutions":
            continue
        sub.add_argument("--questions", type=positive_int, nargs="+", required=command == "live-manifest")
        if command == "live-manifest":
            sub.add_argument("--archive-dir", type=Path, default=Path("backtests/research_archive/by_qid"))
            continue
        sub.add_argument("--experiment", choices=tuple(LIVE_EXPERIMENTS), required=True)
        sub.add_argument("--effort", default=RESEARCH_PROTOCOL_BENCH_EFFORT)
        sub.add_argument("--model", choices=("haiku", "sonnet"))
        sub.add_argument("--exclude-tools", nargs="+", default=())
        sub.add_argument("--question-concurrency", type=positive_int, default=1)
        if command == "live-plan":
            sub.add_argument("--calibrate-from", type=Path)
        else:
            sub.add_argument("--budget-usd", type=positive_finite_float, required=True)
            sub.add_argument("--i-accept-spend", action="store_true", required=True)
            sub.add_argument("--max-usd-per-question", type=positive_finite_float, required=True)
    leak_audit = subs.add_parser("live-leak-audit")
    leak_audit.add_argument("--run-dir", type=Path, required=True)
    leak_audit.add_argument("--llm-pass", action="store_true")
    leak_audit.add_argument("--budget-usd", type=positive_finite_float)
    leak_audit.add_argument("--i-accept-spend", action="store_true")


def _live(args: argparse.Namespace) -> int:
    directory = args.run_dir
    path = directory / "manifest.json"
    if args.command == "live-manifest":
        with RunLock(directory):
            if path.exists():
                raise FileExistsError(path)
            manifest = build_prospective_manifest(args.questions, archive_dir=args.archive_dir, now=datetime.now(UTC))
            write_manifest(manifest, path)
        sys.stdout.write(f"{path}\n")
        return 0
    if args.command == "refresh-resolutions":
        with RunLock(directory):
            result = {"questions": refresh_resolutions(directory), "scored": score_stored_forecasts(directory)}
    elif args.command == "live-redact":
        result = redact_live(directory, args.questions)
    else:
        paid = args.command == "live-run"
        experiment = LIVE_EXPERIMENTS[args.experiment]
        experiment = replace(experiment, model_label=args.model or experiment.model_label)
        options = LiveOptions(
            experiment,
            tuple(args.questions) if args.questions else None,
            args.effort,
            args.budget_usd if paid else 0,
            args.question_concurrency,
            tuple(sorted(set(args.exclude_tools))),
            max_usd_per_question=args.max_usd_per_question if paid else None,
        )
        if paid:
            return asyncio.run(run_live(directory, options))
        result = estimate_live(
            load_manifest(path), load_rows(directory / "calls.jsonl"), options, calibrate_from=args.calibrate_from
        )
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


def _live_leak_audit(args: argparse.Namespace) -> int:
    with RunLock(args.run_dir):
        result = audit_run(args.run_dir)
        if args.llm_pass:
            result["llm_audit"] = asyncio.run(run_llm_audit(args.run_dir, args.budget_usd))
        else:
            existing_path = args.run_dir / "leak_audit.json"
            if existing_path.exists():
                saved = json.loads(existing_path.read_text(encoding="utf-8"))
                if "llm_audit" in saved:
                    result["llm_audit"] = saved["llm_audit"]
                    result["llm_audit"]["unaudited_locations"] = unaudited_locations(
                        args.run_dir, result["llm_audit"].get("audited_units", [])
                    )
        rendered = json.dumps(result, indent=2, ensure_ascii=False)
        (args.run_dir / "leak_audit.json").write_text(rendered + "\n", encoding="utf-8")
    sys.stdout.write(rendered + "\n")
    llm_findings = result.get("llm_audit", {}).get("findings", [])
    unaudited = result.get("llm_audit", {}).get("unaudited_locations", [])
    return 1 if result["deterministic_findings"] or llm_findings or unaudited else 0


def _add_manifest_parser(subs: argparse._SubParsersAction) -> None:
    manifest = subs.add_parser("manifest")
    manifest.add_argument("--perf-json", type=Path, required=True)
    manifest.add_argument("--archive-dir", type=Path, default=Path("backtests/research_archive/latest"))
    manifest.add_argument("--leak-cutoff-date", type=date.fromisoformat, required=True)
    manifest.add_argument("--newest-model-release-date", type=date.fromisoformat, required=True)
    manifest.add_argument("--event-map", type=Path)
    manifest.add_argument("--type-quota", nargs="+")
    manifest.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    manifest.add_argument("--out-root", type=Path, default=Path("scratch/backtest_runs"))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    _add_live_parsers(subs)
    _add_manifest_parser(subs)
    for command in ("plan", "run", "report"):
        sub = subs.add_parser(command)
        sub.add_argument("--run-dir", type=Path, required=True, action="append" if command == "report" else "store")
        sub.add_argument(
            "--experiment",
            required=True,
            choices=tuple(EXPERIMENTS) + (tuple(LIVE_EXPERIMENTS) if command == "report" else ()),
        )
        sub.add_argument("--models", nargs="+")
        sub.add_argument("--questions", nargs="+", type=int)
        if command != "report":
            sub.add_argument("--arms", nargs="+")
            sub.add_argument("--max-draw", type=positive_int)
            sub.add_argument("--batch-api", action="store_true")
            sub.add_argument("--output-tokens", type=positive_int, default=4000)
        if command == "run":
            sub.add_argument("--budget-usd", type=positive_finite_float, required=True)
            sub.add_argument("--i-accept-spend", action="store_true", required=True)
            sub.add_argument("--question-concurrency", type=positive_int, default=BACKTEST_SYNC_CONCURRENCY)
        if command == "report":
            sub.add_argument("--compare")
            sub.add_argument("--questions-file", type=Path)
            sub.add_argument("--type-weights", nargs="+")
            sub.add_argument("--report-dir", type=Path)
            sub.add_argument("--mcmc-draws", type=positive_int, default=DEFAULT_DRAWS)
            sub.add_argument("--mcmc-tune", type=positive_int, default=DEFAULT_TUNE)
            sub.add_argument("--mcmc-chains", type=positive_int, default=DEFAULT_CHAINS)
            sub.add_argument("--mcmc-seed", type=int)
            sub.add_argument("--smoke-checks", action="store_true")
            sub.add_argument(
                "--model-ability", action="store_true", help="Fit pooled ability on saved model/arm scores"
            )
            sub.add_argument("--model-ability-arm", help="Fit only this arm (requires --model-ability)")
    _add_analysis_parser(subs)
    convert = subs.add_parser("convert-legacy")
    source = convert.add_mutually_exclusive_group(required=True)
    source.add_argument("--cross-pollination-dir", type=Path)
    source.add_argument("--benchmarker", type=Path)
    convert.add_argument("--prompt-trim-dir", type=Path)
    convert.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "report" and args.experiment in LIVE_EXPERIMENTS and (args.compare or args.models):
        parser.error("live reports do not support --compare or --models")
    _validate_report_args(parser, args)
    if getattr(args, "models", None) and len(args.models) != len(set(args.models)):
        parser.error("--models must not contain duplicates")
    if getattr(args, "questions", None) and getattr(args, "questions_file", None):
        parser.error("--questions and --questions-file cannot be combined")
    return args


def _mapping(values: list[str] | None, convert):
    if not values:
        return None
    result = {}
    for item in values:
        key, value = item.split("=", 1)
        number = convert(value)
        if key not in {"binary", "numeric", "multiple_choice", "discrete"} or not math.isfinite(number) or number <= 0:
            raise ValueError(f"invalid type weight or quota: {item}")
        if key in result:
            raise ValueError(f"duplicate type: {key}")
        result[key] = number
    return result


def _manifest(args: argparse.Namespace) -> int:
    event_map = {int(k): v for k, v in json.loads(args.event_map.read_text()).items()} if args.event_map else None
    excluded = {q.question_id for path in args.exclude_manifest for q in load_manifest(path).questions}
    manifest = build_manifest(
        args.perf_json,
        args.archive_dir,
        leak_cutoff=args.leak_cutoff_date,
        newest_model_release=args.newest_model_release_date,
        event_map=event_map,
        type_quota=_mapping(args.type_quota, int),
        exclude_question_ids=excluded,
    )
    path = args.out_root / datetime.now(UTC).strftime("backtest_%Y%m%dT%H%M%SZ") / "manifest.json"
    write_manifest(manifest, path)
    print(path)
    return 0


def _plan_or_run(args: argparse.Namespace) -> int:
    experiment = EXPERIMENTS[args.experiment]
    labels = tuple(args.models or experiment.default_models)
    models = tuple(model_by_label(label) for label in labels)
    arms = tuple(args.arms or [arm.name for arm in experiment.arms])
    if set(arms) - {arm.name for arm in experiment.arms}:
        raise ValueError("unknown selected arm")
    if args.command == "run":
        options = RunOptions(
            experiment,
            arms,
            models,
            tuple(args.questions) if args.questions else None,
            args.batch_api,
            args.budget_usd,
            args.output_tokens,
            args.question_concurrency,
            args.max_draw,
        )
        return asyncio.run(run_experiment(args.run_dir, options))
    manifest = load_manifest(args.run_dir / "manifest.json")
    contexts = build_contexts(manifest, Path(manifest.archive_dir))
    if args.questions:
        contexts = [c for c in contexts if c.entry.question_id in args.questions]
        if {c.entry.question_id for c in contexts} != set(args.questions):
            raise ValueError("selected question absent from manifest")
    rows = {row_key(row): row for row in load_rows(args.run_dir / "calls.jsonl")}
    result = estimate.estimate_plan(
        contexts,
        experiment.arms,
        models,
        rows,
        output_tokens=args.output_tokens,
        answer_tokens=args.output_tokens,
        batch_api=args.batch_api,
        selected_names=frozenset(arms),
        max_draw=args.max_draw,
    )
    missing_reference = {}
    by_name = {arm.name: arm for arm in experiment.arms}
    for treatment, reference in experiment.default_comparisons:
        if treatment not in arms:
            continue
        missing_reference[reference] = {
            model.label: sum(
                (row := rows.get(CallKey(context.entry.question_id, reference, model.label, draw))) is None
                or row.status != "scored"
                for context in contexts
                for draw in range(1, by_name[reference].draws + 1)
            )
            for model in models
        }
    print(json.dumps({**asdict(result), "missing_reference_draws": missing_reference}, indent=2))
    return 0


def _report(args: argparse.Namespace) -> int:
    experiment = LIVE_EXPERIMENTS.get(args.experiment) or EXPERIMENTS[args.experiment]
    labels: tuple[str, ...] = (
        () if isinstance(experiment, LiveExperiment) else tuple(args.models or experiment.default_models)
    )
    comparisons = experiment.default_comparisons
    method = experiment.ensemble_method
    seed = experiment.report_seed
    runs = [
        RunData(
            read_run_meta(path)["label"],
            load_manifest(path / "manifest.json"),
            load_rows(path / "calls.jsonl"),
            read_run_meta(path),
            path,
        )
        for path in args.run_dir
    ]
    if isinstance(experiment, LiveExperiment):
        labels = tuple(sorted({row.model for run in runs for row in run.rows if row.arm in experiment.arms}))
    questions = args.questions or (json.loads(args.questions_file.read_text()) if args.questions_file else None)
    output = args.report_dir or args.run_dir[0]
    output.mkdir(parents=True, exist_ok=True)
    if args.compare:
        treatment, reference = args.compare.split(":", 1)
    elif comparisons:
        treatment, reference = comparisons[0]
    else:
        treatment, reference = None, PRODUCTION_PROMPT_ARM_NAME
    inputs = ReportInputs(
        runs=runs,
        treatment_arm=treatment,
        reference_arm=reference,
        models=labels,
        question_ids=tuple(questions) if questions else None,
        ensemble_method=method,
        type_weights=_mapping(args.type_weights, float),
        mcmc_draws=args.mcmc_draws,
        mcmc_tune=args.mcmc_tune,
        mcmc_chains=args.mcmc_chains,
        mcmc_seed=args.mcmc_seed if args.mcmc_seed is not None else seed,
        output_dir=output,
        smoke_checks=args.smoke_checks,
        model_ability=args.model_ability,
        model_ability_arm=args.model_ability_arm,
    )
    experiment.write_report(inputs)
    if isinstance(experiment, LiveExperiment) and inputs.model_ability:
        inputs = leak_free_inputs(inputs)
    write_model_ability_report(inputs)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "live-leak-audit":
        return _live_leak_audit(args)
    if args.command in ("live-manifest", "live-plan", "live-run", "live-redact", "refresh-resolutions"):
        return _live(args)
    if args.command == "analyze":
        result = analyze(
            load_runs(args.run_dir),
            arms=args.arms or ([args.arm] if args.arm else None),
            include=args.include,
            exclude=args.exclude,
            qtypes=set(args.question_type) if args.question_type else None,
            min_size=args.min_size,
            max_size=args.max_size,
            max_cost=args.max_cost,
            top=args.top,
        )
        if not any(member["scored"] for member in result["members"]):
            print("No scores are available for these forecasts.")
        rendered = json.dumps(result, indent=2, allow_nan=False)
        if args.json_output:
            args.json_output.write_text(rendered + "\n", encoding="utf-8")
        print(
            "Spot-peer scores against resolutions; questions without a published spot-peer anchor are listed "
            "under unanchored_questions and left out of the scores."
        )
        sys.stdout.write(rendered + "\n")
        return 0
    if args.command == "convert-legacy":
        if args.benchmarker:
            print(json.dumps(convert_benchmarker(args.benchmarker, args.out), indent=2))
        else:
            convert_legacy_run(args.cross_pollination_dir, args.prompt_trim_dir, args.out)
        return 0
    if args.command == "manifest":
        return _manifest(args)
    if args.command in ("plan", "run"):
        return _plan_or_run(args)
    return _report(args)
