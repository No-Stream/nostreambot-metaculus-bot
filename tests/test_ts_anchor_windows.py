from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from metaculus_bot.research import timeseries_anchor as anchor
from metaculus_bot.research.ts_estimators import SeriesClock, _empirical_max_band, horizon_steps
from metaculus_bot.research.ts_fetch import SeriesSpec
from metaculus_bot.research.ts_render import _render_single, _render_spread
from metaculus_bot.research.ts_routing import _Route, route_question
from tests.ts_anchor_fakes import _make_numeric_q


class TestMeasurementWindows:
    @pytest.mark.parametrize(
        ("title", "criteria"),
        [
            ("Highest VIX between October 1 and December 24, 2026?", ""),
            ("Highest VIX?", "Between Oct 1 and Dec 24, 2026"),
        ],
    )
    def test_window_before_resolution(self, title, criteria):
        q = _make_numeric_q(
            question_text=title,
            resolution_criteria=criteria,
            scheduled_resolution_time=datetime(2026, 12, 25, tzinfo=UTC),
        )
        assert anchor._measurement_window(q) == (date(2026, 10, 1), date(2026, 12, 24))

    def test_future_max_excludes_starting_observation(self):
        y = np.arange(100.0, 1.0, -1.0)
        assert _empirical_max_band(y, 10, use_log=False, last=20, lead=0)[0] < 20

    def test_started_max_floor(self):
        idx = pd.bdate_range("2026-01-01", "2026-12-04")
        values = pd.Series(20.0, index=idx)
        values.loc["2026-11-20"] = 40.03
        route = _Route(
            kind="single", spec=SeriesSpec(source="yfinance", series_id="^VIX", column="High"), label="VIX", is_max=True
        )
        text, band = _render_single(
            values,
            route=route,
            ceiling=date(2026, 12, 4),
            calendar_days=21,
            window_start=date(2026, 10, 1),
            window_end=date(2026, 12, 24),
        )
        assert band is not None
        assert min(band) >= 40.03
        assert "40.03" in text
        assert "HARD LOWER BOUND" in text

    def test_highest_close_and_hash_rate(self):
        close = _make_numeric_q(
            question_text="What will be the all-time highest close price of NVDA before January 1, 2027?",
            resolution_criteria="https://finance.yahoo.com/quote/NVDA/history/",
        )
        route = route_question(close)
        assert route is not None
        assert route.spec.column == "Close"
        assert (
            route_question(
                _make_numeric_q(
                    question_text="What will be Bitcoin's hash rate on December 31, 2026?", resolution_criteria=""
                )
            )
            is None
        )

    def test_spread_compounds_realized_returns(self):
        idx = pd.bdate_range("2026-01-01", "2026-12-10")
        a = pd.Series(np.linspace(100, 200, len(idx)), index=idx)
        b = pd.Series(np.linspace(100, 120, len(idx)), index=idx)
        route = _Route(
            kind="spread",
            spec=SeriesSpec(source="yfinance", series_id="A"),
            label="A",
            spec_b=SeriesSpec(source="yfinance", series_id="B"),
            label_b="B",
        )
        text, band = _render_spread(
            a,
            b,
            route=route,
            calendar_days=8,
            ceiling=date(2026, 12, 10),
            window_start=date(2026, 12, 7),
            window_end=date(2026, 12, 18),
        )
        base = pd.Timestamp("2026-12-04")
        h = 6
        av, bv = a.to_numpy(), b.to_numpy()
        realized_a, realized_b = a.iloc[-1] / a.loc[base], b.iloc[-1] / b.loc[base]
        expected = 100 * (realized_a * av[h:] / av[:-h] - realized_b * bv[h:] / bv[:-h])
        assert band == pytest.approx(np.quantile(expected, [0.1, 0.5, 0.9]))
        assert text

    def test_window_crosses_year_boundary(self):
        q = _make_numeric_q(
            question_text="Highest value (Dec 20 - Dec 31)",
            resolution_criteria="",
            scheduled_resolution_time=datetime(2027, 1, 1, tzinfo=UTC),
        )
        assert anchor._measurement_window(q) == (date(2026, 12, 20), date(2026, 12, 31))

    def test_completed_spread_has_no_future_uncertainty(self):
        idx = pd.bdate_range("2026-01-01", "2026-12-21")
        a = pd.Series(np.linspace(100, 200, len(idx)), index=idx)
        b = pd.Series(np.linspace(100, 120, len(idx)), index=idx)
        route = _Route(
            kind="spread",
            spec=SeriesSpec(source="yfinance", series_id="A"),
            label="A",
            spec_b=SeriesSpec(source="yfinance", series_id="B"),
            label_b="B",
        )
        _, band = _render_spread(
            a,
            b,
            route=route,
            calendar_days=1,
            ceiling=date(2026, 12, 21),
            window_start=date(2026, 12, 7),
            window_end=date(2026, 12, 18),
        )
        base, end = pd.Timestamp("2026-12-04"), pd.Timestamp("2026-12-18")
        realized = 100 * (a.loc[end] / a.loc[base] - b.loc[end] / b.loc[base])
        assert band == pytest.approx((realized, realized, realized))

    def test_completed_max_is_the_realized_maximum(self):
        idx = pd.bdate_range("2026-01-01", "2026-12-21")
        values = pd.Series(20.0, index=idx)
        values.loc["2026-12-10"] = 40.03
        values.loc["2026-12-21"] = 80.0
        route = _Route(
            kind="single", spec=SeriesSpec(source="yfinance", series_id="^VIX", column="High"), label="VIX", is_max=True
        )
        _, band = _render_single(
            values,
            route=route,
            ceiling=date(2026, 12, 21),
            calendar_days=1,
            window_start=date(2026, 12, 7),
            window_end=date(2026, 12, 18),
        )
        assert band == pytest.approx((40.03, 40.03, 40.03))

    def test_trading_horizon_requires_dates_and_counts_weekdays(self):
        clock = SeriesClock(freq="daily", periods_per_year=252)
        assert horizon_steps(clock, 7, start=date(2026, 12, 4)) == 5
        assert horizon_steps(clock, 3, start=date(2026, 12, 4)) == 1

    def test_cited_bitcoin_price_does_not_match_hash_rate(self):
        question = _make_numeric_q(
            question_text="What will Bitcoin's hash rate be?",
            resolution_criteria="See https://finance.yahoo.com/quote/BTC-USD/history/ for the price.",
        )
        assert route_question(question) is None

    def test_disjoint_spread_prices_are_rejected(self):
        a = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-01-01", "2026-01-02"]))
        b = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-02-01", "2026-02-02"]))
        route = _Route(
            kind="spread",
            spec=SeriesSpec(source="yfinance", series_id="A"),
            label="A",
            spec_b=SeriesSpec(source="yfinance", series_id="B"),
            label_b="B",
        )
        with pytest.raises(ValueError, match="overlapping"):
            _render_spread(a, b, route=route, calendar_days=2, ceiling=date(2026, 2, 2))


def _random_walk(start: str, end: str, seed: int = 7) -> pd.Series:
    idx = pd.bdate_range(start, end)
    steps = np.random.default_rng(seed).normal(0.0, 0.02, len(idx))
    return pd.Series(20.0 * np.exp(np.cumsum(steps)), index=idx)


_VIX_MAX_ROUTE = _Route(
    kind="single", spec=SeriesSpec(source="yfinance", series_id="^VIX", column="High"), label="VIX", is_max=True
)
_SPREAD_ROUTE = _Route(
    kind="spread",
    spec=SeriesSpec(source="yfinance", series_id="A"),
    label="A",
    spec_b=SeriesSpec(source="yfinance", series_id="B"),
    label_b="B",
)


class TestWindowTiming:
    def test_distant_max_window_carries_the_lead_in(self):
        series = _random_walk("2012-01-02", "2026-12-04")
        near = _render_single(
            series,
            route=_VIX_MAX_ROUTE,
            ceiling=date(2026, 12, 4),
            calendar_days=14,
            window_start=date(2026, 12, 7),
            window_end=date(2026, 12, 18),
        )[1]
        distant = _render_single(
            series,
            route=_VIX_MAX_ROUTE,
            ceiling=date(2026, 12, 4),
            calendar_days=120,
            window_start=date(2027, 3, 15),
            window_end=date(2027, 3, 26),
        )[1]
        assert near is not None
        assert distant is not None
        assert distant[0] < near[0]
        assert distant[2] > near[2]

    def test_window_ending_on_the_fetch_day_keeps_uncertainty(self):
        series = _random_walk("2012-01-02", "2026-12-18")
        _, band = _render_single(
            series,
            route=_VIX_MAX_ROUTE,
            ceiling=date(2026, 12, 18),
            calendar_days=1,
            window_start=date(2026, 12, 7),
            window_end=date(2026, 12, 18),
        )
        assert band is not None
        assert band[0] < band[2]

    def test_spread_ending_on_the_fetch_day_keeps_uncertainty(self):
        a = _random_walk("2021-01-04", "2026-12-18", seed=1)
        b = _random_walk("2021-01-04", "2026-12-18", seed=2)
        _, band = _render_spread(
            a,
            b,
            route=_SPREAD_ROUTE,
            calendar_days=1,
            ceiling=date(2026, 12, 18),
            window_start=date(2026, 12, 7),
            window_end=date(2026, 12, 18),
        )
        assert band[0] < band[2]


class TestCalendarScopes:
    @pytest.mark.parametrize(
        ("title", "resolves", "window"),
        [
            (
                "What will be the highest VIX in 2026?",
                datetime(2027, 1, 1, tzinfo=UTC),
                (date(2026, 1, 1), date(2026, 12, 31)),
            ),
            ("Peak VIX during Q4 2026?", datetime(2027, 1, 2, tzinfo=UTC), (date(2026, 10, 1), date(2026, 12, 31))),
            (
                "Maximum VIX in December 2026?",
                datetime(2027, 1, 1, tzinfo=UTC),
                (date(2026, 12, 1), date(2026, 12, 31)),
            ),
            (
                "Highest VIX value this year?",
                datetime(2027, 1, 1, tzinfo=UTC),
                (date(2026, 1, 1), date(2026, 12, 31)),
            ),
            (
                "Highest VIX value this year?",
                datetime(2026, 12, 31, tzinfo=UTC),
                (date(2026, 1, 1), date(2026, 12, 31)),
            ),
        ],
    )
    def test_named_period_is_the_window(self, title, resolves, window):
        q = _make_numeric_q(question_text=title, resolution_criteria="", scheduled_resolution_time=resolves)
        assert anchor._measurement_window(q) == window

    def test_dated_range_wins_over_named_quarter(self):
        q = _make_numeric_q(
            question_text="Maximum VIX over these biweekly periods in Q4 2026? (Dec 7 - Dec 18)",
            resolution_criteria="",
            scheduled_resolution_time=datetime(2026, 12, 18, 21, tzinfo=UTC),
        )
        assert anchor._measurement_window(q) == (date(2026, 12, 7), date(2026, 12, 18))

    def test_year_maximum_keeps_the_realized_floor(self, monkeypatch):
        series = pd.Series(20.0, index=pd.bdate_range("2012-01-02", "2026-12-04"))
        series.loc["2026-11-20"] = 80.0
        monkeypatch.setattr(anchor, "fetch_series", lambda *_a, **_k: series)
        q = _make_numeric_q(
            question_text="What will be the highest intraday value of the VIX in 2026?",
            resolution_criteria="https://finance.yahoo.com/quote/%5EVIX/history/",
            scheduled_resolution_time=datetime(2027, 1, 1, tzinfo=UTC),
            lower_bound=10.0,
            upper_bound=100.0,
        )
        section = anchor.build_anchor_section(q, datetime(2026, 12, 4, 15, tzinfo=UTC))
        assert "80" in section
        assert "HARD LOWER BOUND" in section

    def test_maximum_without_a_known_window_has_no_section(self, monkeypatch):
        series = pd.Series(20.0, index=pd.bdate_range("2012-01-02", "2026-12-04"))
        monkeypatch.setattr(anchor, "fetch_series", lambda *_a, **_k: series)
        q = _make_numeric_q(
            question_text="What will be the highest intraday value of the VIX before March 2027?",
            resolution_criteria="https://finance.yahoo.com/quote/%5EVIX/history/",
            scheduled_resolution_time=datetime(2027, 3, 1, tzinfo=UTC),
            lower_bound=10.0,
            upper_bound=100.0,
        )
        assert anchor.build_anchor_section(q, datetime(2026, 12, 4, 15, tzinfo=UTC)) == ""
