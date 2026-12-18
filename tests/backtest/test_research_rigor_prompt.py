import re

import pytest

from metaculus_bot.backtest.live.rigor import schemas
from metaculus_bot.backtest.live.rigor.prompt import build_rigor_system_prompt


class TestBuildRigorSystemPrompt:
    @pytest.fixture
    def prompt(self) -> str:
        return build_rigor_system_prompt("2026-12-19")

    def test_contains_the_date(self, prompt: str) -> None:
        assert "2026-12-19" in prompt

    def test_has_no_unfilled_placeholders(self, prompt: str) -> None:
        assert re.search(r"\{\w*\}", prompt) is None

    def test_names_every_internal_tool(self, prompt: str) -> None:
        missing = [name for name in schemas.INTERNAL_TOOL_NAMES if name not in prompt]
        assert missing == []
