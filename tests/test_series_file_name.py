from datetime import date

import pandas as pd
import pytest

from metaculus_bot.research.known_api import backends


def test_yahoo_workspace_csv_is_named_by_the_observation_span(monkeypatch: pytest.MonkeyPatch) -> None:
    series = pd.Series([100.0, 102.0, 101.0], index=pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"]))
    monkeypatch.setattr(backends.ts_fetch, "fetch_series", lambda *_args, **_kwargs: series)

    open_ended = backends._yahoo_history_sync("NVDA", start=date(2025, 1, 3), end=None, column="Close")
    full = backends._yahoo_history_sync("NVDA", start=None, end=None, column="Close")

    assert open_ended.local_payload is not None
    assert full.local_payload is not None
    assert open_ended.local_payload[0] == "yahoo_NVDA_Close_2025-01-03_2025-01-06.csv"
    assert full.local_payload[0] == "yahoo_NVDA_Close_2025-01-02_2025-01-06.csv"
