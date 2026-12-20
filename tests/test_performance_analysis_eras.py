"""The per-record era tags: which era a record is filed under, given its submission time.

The boundary instants themselves are configuration and are not pinned here; these tests take
each boundary as an input and check how the tag functions file records around it.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from itertools import pairwise

import pytest

from metaculus_bot.performance_analysis import eras
from metaculus_bot.performance_analysis.eras import (
    B4E9DF0_MERGED_AT,
    FT_0292_MERGED_AT,
    LINTERS_MERGED_AT,
    WIDENING_FLIP_MERGED_AT,
    era_of,
    ft_unfreeze_side_of,
    post_linters_merge_of,
    triple_subera_fine_of,
    triple_subera_of,
)

_TICK = timedelta(microseconds=1)


def _record(instant: datetime | str | None) -> dict:
    raw = instant.isoformat() if isinstance(instant, datetime) else instant
    return {"bot_comment_created_at": raw}


class TestEraTag:
    def test_records_are_filed_by_the_two_coarse_boundaries(self):
        assert era_of(_record(WIDENING_FLIP_MERGED_AT - _TICK)) == eras.PRE_FLIP
        assert era_of(_record(WIDENING_FLIP_MERGED_AT)) == eras.POST_FLIP
        assert era_of(_record(B4E9DF0_MERGED_AT - _TICK)) == eras.POST_FLIP
        assert era_of(_record(B4E9DF0_MERGED_AT)) == eras.TRIPLE_ERA

    @pytest.mark.parametrize("raw", [None, "", "not-a-date", "2026-13-45T99:00:00Z"])
    def test_absent_or_unparseable_timestamp_is_not_attributed_to_an_era(self, raw: str | None):
        assert era_of(_record(raw)) == eras.NO_TS
        assert era_of({}) == eras.NO_TS

    def test_the_three_iso_shapes_the_archive_carries_agree(self):
        """A naive read of a -07:00 instant is seven hours off and can cross a boundary."""
        instant = B4E9DF0_MERGED_AT + timedelta(minutes=30)
        pacific = instant.astimezone(timezone(timedelta(hours=-7)))
        shapes = (
            instant.strftime("%Y-%m-%dT%H:%M:%SZ"),
            pacific.isoformat(),
            instant.replace(tzinfo=None).isoformat(),
        )
        assert {era_of(_record(raw)) for raw in shapes} == {eras.TRIPLE_ERA}


class TestSuberaTags:
    @pytest.mark.parametrize(
        ("table", "tag"),
        [(eras.TRIPLE_SUBERA_TABLE, triple_subera_of), (eras.FINE_SUBERA_TABLE, triple_subera_fine_of)],
        ids=["coarse", "fine"],
    )
    def test_each_row_opens_at_its_instant_and_the_previous_row_holds_until_then(self, table, tag):
        rows = sorted(table, key=lambda row: row[1])
        for (previous_name, _), (name, opens) in pairwise(rows):
            assert tag(_record(opens)) == name
            assert tag(_record(opens - _TICK)) == previous_name
        last_name, last_opens = rows[-1]
        assert tag(_record(last_opens + timedelta(days=365))) == last_name

    @pytest.mark.parametrize("instant", [B4E9DF0_MERGED_AT - _TICK, WIDENING_FLIP_MERGED_AT, None])
    def test_a_record_outside_the_triple_era_has_no_subera(self, instant: datetime | None):
        record = _record(instant)
        assert triple_subera_of(record) is None
        assert triple_subera_fine_of(record) is None
        assert ft_unfreeze_side_of(record) is None
        assert post_linters_merge_of(record) is None


class TestProvenanceTags:
    def test_ft_unfreeze_side_splits_at_its_merge(self):
        assert ft_unfreeze_side_of(_record(FT_0292_MERGED_AT - _TICK)) == "pre_ft_0292"
        assert ft_unfreeze_side_of(_record(FT_0292_MERGED_AT)) == "ft_0292"

    def test_post_linters_merge_splits_at_its_merge_without_opening_a_subera(self):
        before, after = _record(LINTERS_MERGED_AT - _TICK), _record(LINTERS_MERGED_AT)
        assert post_linters_merge_of(before) is False
        assert post_linters_merge_of(after) is True
        assert triple_subera_fine_of(before) == triple_subera_fine_of(after)
