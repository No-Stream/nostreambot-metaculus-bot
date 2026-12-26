from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from metaculus_bot.research.fetch_ladder import context, direct_fetch, guard, rungs
from metaculus_bot.research.fetch_ladder.policy import LADDER_CALLER_RESOLUTION_SOURCE
from metaculus_bot.research.fetch_markers import fetch_marker_line
from metaculus_bot.research.resolution_fetch_result import FetchResult


@pytest.mark.asyncio
@pytest.mark.parametrize("has_digest", [True, False])
async def test_wayback_snapshot_keeps_evidence_and_valid_marker(
    monkeypatch: pytest.MonkeyPatch, has_digest: bool
) -> None:
    url = "https://example.org/report"
    evidence = "The archived source contains the relevant evidence."
    snapshot = FetchResult(
        url=f"https://web.archive.org/web/20261225160000id_/{url}",
        status="success",
        text=evidence,
        http_status=200,
        content_type="text/html",
        passages_returned=2 if has_digest else None,
        passages_grounded=1 if has_digest else None,
        fallback_used=False if has_digest else None,
        digest_outcome="answered" if has_digest else None,
        digest_scope="full_page" if has_digest else None,
    )
    monkeypatch.setattr(direct_fetch, "_fetch_direct", AsyncMock(return_value=snapshot))
    monkeypatch.setattr(guard, "_hop_refusal", AsyncMock(return_value=None))

    result = await rungs._wayback_snapshot_result(
        None,
        url,
        FetchResult(url=url, status="blocked", text="", http_status=403, content_type="text/html"),
        host_sems={},
        ctx=context.LadderContext(now=datetime(2026, 12, 25, 17, tzinfo=UTC)),
    )

    assert result is not None
    assert result.url == url
    assert evidence in result.text
    marker = fetch_marker_line(result, qid=1086, caller=LADDER_CALLER_RESOLUTION_SOURCE)
    if has_digest:
        assert "passages_returned=2 passages_grounded=1 fallback_used=False" in marker
        assert "digest_outcome=answered digest_scope=full_page" in marker
    else:
        assert "passages_returned=" not in marker
