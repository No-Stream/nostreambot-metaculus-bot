import re

import pytest

from metaculus_bot.backtest.live.rigor.passages import UNTIERED_METHODS, mark_passages, passages_for, tier_updates
from metaculus_bot.research.agentic import ladder_adapter, local_document
from metaculus_bot.research.agentic.tool_backends import _exa_sourced_texts, _format_exa_results
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.known_api.adapters import KNOWN_API_METHOD


@pytest.fixture
def url():
    return "https://example.test/page"


class TestPassages:
    @pytest.mark.parametrize(
        ("method", "status"), [("plain", "error"), ("plain", "blocked"), ("local_navigation", "ok"), ("unknown", "ok")]
    )
    def test_no_evidence(self, url, method, status):
        assert not passages_for(
            "fetch",
            {"url": url},
            ToolOutcome(content_markdown="index", method=method, status=status),
            workspace_sources={},
        )

    @pytest.mark.parametrize(
        ("tool", "method", "origin"),
        [("fetch", "plain", "source_text"), ("read_document", "document", "generated_answer")],
    )
    def test_paragraphs(self, url, tool, method, origin):
        body = "First\n\nSecond\n\nThird\n[truncated at 20 of 40 chars — call again with start_char=20]"
        outcome = ToolOutcome(content_markdown=body, method=method)
        items = passages_for(tool, {"url": url}, outcome, workspace_sources={})
        assert [(p.text, p.source_url, p.content_origin) for p in items] == [
            (text, url, origin) for text in ["First", "Second", "Third"]
        ]

    def test_search(self, url):
        results = [{"url": url, "highlights": ["first", "second"]}, {"url": url + "/other", "highlights": ["third"]}]
        outcome = ToolOutcome(
            content_markdown=_format_exa_results(results), sourced_texts=_exa_sourced_texts(results), method="search"
        )
        items = passages_for("search_web", {}, outcome, workspace_sources={})
        assert [(p.text, p.source_url) for p in items] == [("first", url), ("second", url), ("third", url + "/other")]
        assert all(p.content_origin == "provider_summary" for p in items)

    @pytest.mark.parametrize(
        ("args", "status", "output"),
        [
            ({}, "ok", "42"),
            ({"input_files": ["data", "missing"]}, "ok", "42"),
            ({"input_files": ["data"]}, "error", "42"),
            ({"input_files": ["data"]}, "ok", ""),
        ],
    )
    def test_no_computation(self, url, args, status, output):
        outcome = ToolOutcome(content_markdown=output, method="run_python", status=status)
        assert not passages_for("run_python", {"code": "print(42)", **args}, outcome, workspace_sources={"data": url})

    def test_computation(self, url):
        outcome = ToolOutcome(content_markdown="42", method="run_python")
        args = {"code": "print(open('data').read())", "input_files": ["data"]}
        items = passages_for("run_python", args, outcome, workspace_sources={"data": url})
        (item,) = items
        assert item.source_url == url
        assert item.content_origin == "structured_data"
        assert args["code"] in item.text
        assert item.text.endswith(outcome.content_markdown)
        marked, delivered = mark_passages("42", items, first_number=1, max_markup_chars=200, tool_call_id="python")
        assert delivered[0].text == item.text
        assert item.text in marked


class TestMarkPassages:
    def test_exact_fit(self, url):
        body = "first\n\nsecond"
        items = passages_for(
            "fetch", {"url": url}, ToolOutcome(content_markdown=body, method="plain"), workspace_sources={}
        )
        marked, _ = mark_passages(body, items, first_number=1, max_markup_chars=200, tool_call_id="a")
        _, delivered = mark_passages(
            body, items, first_number=1, max_markup_chars=len(marked) - len(body), tool_call_id="a"
        )
        assert [item.text for item in delivered] == ["first", "second"]

    @pytest.mark.parametrize("budget", [180, 2000])
    def test_marks(self, url, budget):
        marker = "[truncated at 200 of 400 chars — call again with start_char=200]"
        body = "\n\n".join(f"Paragraph {i}" for i in range(40)) + "\n" + marker
        items = passages_for(
            "fetch", {"url": url}, ToolOutcome(content_markdown=body, method="plain"), workspace_sources={}
        )
        marked, delivered = mark_passages(body, items, first_number=12, max_markup_chars=budget, tool_call_id="fetch1")
        assert len(marked) <= len(body) + budget
        assert marked.splitlines()[-1] == marker
        assert [p.ref for p in delivered] == [f"ev_{i + 12}" for i in range(len(delivered))]
        assert re.findall(r"\[(ev_\d+)\]", marked) == [p.ref for p in delivered]
        for p in delivered:
            assert f"[{p.ref}] {p.text}" in marked
        if budget == 180:
            assert 0 < len(delivered) < len(items)
            assert str(len(items) - len(delivered)) in marked.splitlines()[0].split()
        else:
            assert len(delivered) == len(items)


class TestTiers:
    def test_methods(self, url):
        methods = {
            *ladder_adapter._LOOP_METHOD.values(),
            ladder_adapter.LOCAL_SOURCE_METHOD,
            local_document.DIGEST_LOCAL_METHOD,
            KNOWN_API_METHOD,
            "document",
            "cache",
            "run_python",
            "search",
            "news",
        }
        for method in methods:
            outcome = ToolOutcome(content_markdown="data", method=method)
            assert method in UNTIERED_METHODS or url in tier_updates("fetch", {"url": url}, outcome)

    def test_requested_only(self, url):
        outcome = ToolOutcome(content_markdown="https://other.test", links=["https://another.test"], method="plain")
        args = {"url": url + "/?utm_source=search#part", "ask": "https://ask.test"}
        assert tier_updates("fetch", args, outcome) == {url: "fetched"}
        outcome.status = "blocked"
        assert not tier_updates("fetch", args, outcome)
