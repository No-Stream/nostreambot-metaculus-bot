import re

import pytest

from metaculus_bot.backtest.live.rigor.findings import bank_findings, validate_findings
from metaculus_bot.backtest.live.rigor.passages import (
    UNTIERED_METHODS,
    _sentence_passages,
    mark_passages,
    passages_for,
    tier_updates,
)
from metaculus_bot.backtest.live.rigor.types import DeliveredEvidence, RigorState
from metaculus_bot.backtest.live.trace import Trace
from metaculus_bot.constants import (
    RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS,
    RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS,
)
from metaculus_bot.research.agentic import ladder_adapter, local_document
from metaculus_bot.research.agentic.tool_backends import (
    _asknews_sourced_texts,
    _exa_sourced_texts,
    _format_asknews_results,
    _format_exa_results,
)
from metaculus_bot.research.agentic.types import SourcedText, ToolOutcome
from metaculus_bot.research.known_api import adapters as known_api_adapters
from metaculus_bot.research.known_api import backends as known_api_backends
from metaculus_bot.research.known_api.adapters import KNOWN_API_METHOD
from tests.backtest.test_research_rigor_protocol import SUPPLY_REPORT
from tests.test_known_api_backends_market import _match


@pytest.fixture
def url():
    return "https://example.test/page"


class TestPassages:
    def test_short_label_is_joined_to_following_value(self, url):
        body = "Note\n\n4.189\n\nCel\n\nIl\n\nA longer paragraph with context."
        items = passages_for(
            "fetch", {"url": url}, ToolOutcome(content_markdown=body, method="plain"), workspace_sources={}
        )

        assert [item.text for item in items] == [
            "Note\n\n4.189",
            "Cel\n\nIl\n\nA longer paragraph with context.",
        ]

    def test_list_debris_stays_visible_without_references(self, url):
        debris = "1.\n\n12)\n\nII.\n\n...\n\n- *\n\n(123)\n\n1. x\n\n___"
        body = f"Report\n\n{debris}\n\n42"
        outcome = ToolOutcome(content_markdown=body, method="plain")
        items = passages_for("fetch", {"url": url}, outcome, workspace_sources={})
        marked, delivered = mark_passages(body, items, first_number=1, max_markup_chars=200, tool_call_id="page")
        assert [(item.ref, item.text) for item in delivered] == [("ev_1", "Report"), ("ev_2", "42")]
        assert debris in marked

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

    def test_asknews_articles_become_passages_with_their_own_urls(self, url):
        articles = [
            {
                "eng_title": "First article",
                "pub_date": "2026-12-18",
                "source_id": "First source",
                "article_url": url,
                "summary": "First article reported 42 observations.",
            },
            {
                "eng_title": "Second article",
                "pub_date": "2026-12-17",
                "source_id": "Second source",
                "article_url": url + "/second",
                "summary": "Second article reported 57 observations.",
            },
        ]
        outcome = ToolOutcome(
            content_markdown=_format_asknews_results(articles),
            sourced_texts=_asknews_sourced_texts(articles),
            method="news",
        )

        items = passages_for("search_news", {}, outcome, workspace_sources={})

        assert [(item.source_url, item.text) for item in items] == [
            (url, articles[0]["summary"]),
            (url + "/second", articles[1]["summary"]),
        ]

    def test_long_search_highlights_are_split_and_bound_to_the_result_url(self, url):
        highlight = "\n\n".join(
            f"Paragraph {index}. " + ("Evidence supports the reported result. " * 45) for index in range(3)
        )
        results = [{"url": url, "highlights": [highlight]}]
        outcome = ToolOutcome(
            content_markdown=_format_exa_results(results),
            sourced_texts=_exa_sourced_texts(results),
            method="search",
        )

        items = passages_for("search_web", {}, outcome, workspace_sources={})

        assert outcome.sourced_texts == [SourcedText(source_url=url, text=highlight)]
        assert len(items) > 1
        assert all(item.source_url == url for item in items)
        assert all(len(item.text) <= RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS for item in items)
        assert all(item.text in outcome.content_markdown for item in items)

    def test_any_long_sourced_text_is_split(self, url):
        first_paragraph = "First paragraph. " * 140
        second_paragraph = "Second paragraph. " * 140
        text = f"{first_paragraph}\n\n{second_paragraph}"
        outcome = ToolOutcome(
            content_markdown=f"{text}",
            sourced_texts=[SourcedText(source_url=url, text=text)],
            method="known_api",
        )

        items = passages_for("known_api", {}, outcome, workspace_sources={})

        assert len(items) > 1
        assert all(item.source_url == url for item in items)
        assert all(len(item.text) <= RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS for item in items)
        assert all(item.text in outcome.content_markdown for item in items)

    def test_known_api_markets_keep_each_market_url_on_its_passages(self):
        matches = [_match("First market", 0.4), _match("Second market", 0.6)]
        result = known_api_backends._render_matches(matches, "polymarket")
        outcome = known_api_adapters.to_tool_outcome(result)

        items = passages_for("market_snapshot", {}, outcome, workspace_sources={})

        second_url = matches[1].market_url
        second_market_passages = [item for item in items if item.source_url == second_url]
        assert second_market_passages
        evidence = next(item for item in second_market_passages if "Second market" in item.text)
        assert all(source.text in outcome.content_markdown for source in outcome.sourced_texts)

        state = RigorState(
            delivered_evidence={
                "ev_1": DeliveredEvidence(**evidence.model_dump(), ref="ev_1", tool_call_id="market_snapshot")
            }
        )
        validation = validate_findings(
            [
                {
                    "claim": "The second market listed an implied probability.",
                    "source_url": second_url,
                    "evidence_refs": ["ev_1"],
                }
            ],
            state,
            label="proposal",
            delivered_image_ids=set(),
            image_sources={},
        )

        assert validation.accepted
        assert not validation.rejected
        bank_findings(state, validation.accepted)
        assert state.findings[0].source_url == second_url

    def test_unbroken_long_highlight_stays_whole(self, url):
        highlight = "x" * (RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS * 2 + 17)
        results = [{"url": url, "highlights": [highlight]}]

        items = _exa_sourced_texts(results)

        assert items == [SourcedText(source_url=url, text=highlight)]

    def test_summit_date_and_spacing_survive(self):
        prefix = "Latest Conditions "
        line = (
            "x" * (RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS - len(prefix) - 2)
            + " "
            + prefix
            + "2026-12-19 04:05:00 UTC"
        )
        chunks = _sentence_passages(line)
        assert "".join(chunks) == line
        assert chunks[-1].split()[0] == "2026-12-19"

    def test_search_offsets_survive_duplicate_title_and_cut(self, url):
        results = [{"title": "Summit Meteorology", "url": url, "highlights": ["Summit Meteorology", "hidden", "06"]}]
        body = _format_exa_results(results)
        cut = body.partition("- hidden")[0] + "[truncated at 17806 chars]"
        outcome = ToolOutcome(content_markdown=body, sourced_texts=_exa_sourced_texts(results), method="search")
        items = passages_for("search_web", {}, outcome, workspace_sources={})
        marked, delivered = mark_passages(
            cut, items, first_number=1, max_markup_chars=500, tool_call_id="search", tool_name="search_web"
        )
        assert [p.text for p in delivered] == ["Summit Meteorology"]
        assert marked.endswith(cut.replace("- Summit", "- [ev_1] Summit"))

    def test_long_markdown_heading_is_never_interrupted(self, url):
        title = "### " + "Summit " * RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS
        body = title + "\n\nObservations"
        outcome = ToolOutcome(content_markdown=body, method="plain")
        items = passages_for("fetch", {"url": url}, outcome, workspace_sources={})
        marked, delivered = mark_passages(body, items, first_number=1, max_markup_chars=500, tool_call_id="fetch")
        assert title in marked.splitlines()
        assert delivered[-1].text == "Observations"

    def test_day_heading_travels_with_its_values(self, url):
        days = ["- ### Mon 21 \n\n \n\n -47° Maximum -53° Minimum", "- ### Tue 22 \n\n \n\n -41° Maximum -43° Minimum"]
        results = [{"url": url, "highlights": [day[2:] for day in days]}]
        body = _format_exa_results(results)
        outcome = ToolOutcome(content_markdown=body, sourced_texts=_exa_sourced_texts(results), method="search")
        items = passages_for("search_web", {}, outcome, workspace_sources={})
        marked, delivered = mark_passages(
            body, items, first_number=1, max_markup_chars=500, tool_call_id="search", tool_name="search_web"
        )
        assert [p.text.removeprefix("- ") for p in delivered] == [day[2:] for day in days]
        assert all(line in marked.splitlines() for line in body.splitlines() if "###" in line)

    def test_document_headers_search_asks_and_image_lines_are_not_evidence(self, url):
        image_line = "Image lead (pixels not read; untrusted metadata follows): <https://example.test/chart.png>"
        body = (
            "Document: https://example.test/report.pdf\n\n"
            "Most relevant passages for: What was the reported total?\n\n"
            "[truncated at 20 of 40 chars — call again with start_char=20]\n\n\n"
            f"Before the image.\n{image_line}\nAfter the image.\n\n"
            "The reported total was 42."
        )

        items = passages_for(
            "read_document",
            {"url": url},
            ToolOutcome(content_markdown=body, method="digest_local"),
            workspace_sources={},
        )

        assert [item.text for item in items] == [
            "Before the image.",
            "After the image.",
            "The reported total was 42.",
        ]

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
        assert item.text == outcome.content_markdown
        marked, delivered = mark_passages("42", items, first_number=1, max_markup_chars=200, tool_call_id="python")
        assert delivered[0].text == item.text
        assert marked.index(args["code"]) < marked.index("[ev_1] 42")

    def test_output_cap_does_not_include_long_code_header(self, url):
        code = "result = 42\n" * RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS
        outcome = ToolOutcome(content_markdown="Computed answer: 42", method="run_python")
        args = {"code": code, "input_files": ["data"]}

        (item,) = passages_for("run_python", args, outcome, workspace_sources={"data": url})

        assert item.text == outcome.content_markdown
        assert not item.clipped

    def test_computed_output_is_bounded_independently_of_code(self, url):
        output = " ".join(f"{i:05}" for i in range(1000))
        code = "print(table)"
        sources = {"data": url, "other": url + "/other"}
        items = passages_for(
            "run_python",
            {"code": code, "input_files": list(sources)},
            ToolOutcome(content_markdown=output, method="run_python"),
            workspace_sources=sources,
        )
        marked, delivered = mark_passages(output, items, first_number=7, max_markup_chars=200, tool_call_id="calc")

        assert len(delivered) > 1
        assert "".join(item.text for item in delivered) == output
        assert marked.count(code) == 1
        for number, item in enumerate(delivered, 7):
            assert item.ref == f"ev_{number}"
            assert f"[{item.ref}] {item.text}" in marked
            assert len(item.text) <= RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS
            assert item.retrieval_method == "run_python"
            assert item.input_sources == sources
            assert not item.clipped

    def test_output_can_include_the_header_separator(self, url):
        body = "Table\nOutput:\n42"
        items = passages_for(
            "run_python",
            {"code": "print(table)", "input_files": ["data"]},
            ToolOutcome(content_markdown=body, method="run_python"),
            workspace_sources={"data": url},
        )
        marked, delivered = mark_passages(body, items, first_number=4, max_markup_chars=200, tool_call_id="calc")
        assert marked.endswith(body)
        assert delivered[0].text.endswith(body)

    def test_markup_reserve_covers_long_computation_code(self, url):
        code = "x = 1\n" * RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS
        outcome = ToolOutcome(content_markdown="Computed answer: 42", method="run_python")
        args = {"code": code, "input_files": ["data"]}
        items = passages_for("run_python", args, outcome, workspace_sources={"data": url})

        marked, delivered = mark_passages(
            outcome.content_markdown,
            items,
            first_number=1,
            max_markup_chars=RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS,
            tool_call_id="python",
        )

        assert delivered
        assert len(marked) <= len(outcome.content_markdown) + RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS
        assert delivered[0].clipped
        assert code[:50] in marked
        assert outcome.content_markdown in marked
        assert "[ev_1]" in marked


class TestMarkPassages:
    def test_crlf_readme(self, url):
        # NOAA README excerpt from smoke2 question 47018, rigor message 9.
        paragraphs = [
            "---------------------------------------------------------------------\n"
            "Meteorology Measurements from the NOAA/OAR/GML Baseline Observatories",
            "National Oceanic and Atmospheric Administration\nOceanic and Atmospheric Research\nGlobal Monitoring Laboratory",
            "---------------------------------------------------------------------\n1. DATA SOURCE AND CONTACTS",
        ]
        body = "\n\n".join(paragraphs).replace("\n", "\r\n")
        items = passages_for(
            "fetch", {"url": url}, ToolOutcome(content_markdown=body, method="plain"), workspace_sources={}
        )
        marked, delivered = mark_passages(body, items, first_number=107, max_markup_chars=200, tool_call_id="readme")
        assert [item.text for item in delivered] == paragraphs
        assert marked.endswith("\n\n".join(f"[ev_{i}] {text}" for i, text in enumerate(paragraphs, 107)))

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

    def test_truncated_tool_result_discloses_unavailable_evidence(self, url):
        body = "Visible paragraph\n\nSecond paragraph\n\nThird paragraph"
        passages = passages_for(
            "fetch", {"url": url}, ToolOutcome(content_markdown=body, method="plain"), workspace_sources={}
        )

        cut = f"Visible paragraph\n[truncated at {len(body)} chars]"
        marked, delivered = mark_passages(
            cut,
            passages,
            first_number=1,
            max_markup_chars=RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS,
            tool_call_id="fetch",
        )

        assert len(delivered) == 1
        notice = marked.splitlines()[0]
        assert notice.split()[0] == "2"
        assert marked.endswith(cut)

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

    def test_search_results_without_highlights_are_disclosed(self, url):
        results = [{"url": url}, {"url": f"{url}/cited", "highlights": ["A visible highlight."]}]
        body = _format_exa_results(results)
        passages = passages_for(
            "search_web",
            {},
            ToolOutcome(content_markdown=body, sourced_texts=_exa_sourced_texts(results), method="search"),
            workspace_sources={},
        )

        marked, delivered = mark_passages(
            body,
            passages,
            first_number=1,
            max_markup_chars=RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS,
            tool_call_id="search",
            tool_name="search_web",
        )

        assert len(delivered) == 1
        notice = marked.splitlines()[0]
        assert notice.startswith("1 ")
        assert "[ev_1] A visible highlight." in marked

    def test_search_result_without_url_is_disclosed(self):
        results = [{"title": "Result with no URL", "published_date": "2026-12-18", "highlights": ["Visible text."]}]
        body = _format_exa_results(results)
        outcome = ToolOutcome(
            content_markdown=body,
            sourced_texts=_exa_sourced_texts(results),
            method="search",
        )

        marked, delivered = mark_passages(
            body,
            passages_for("search_web", {}, outcome, workspace_sources={}),
            first_number=1,
            max_markup_chars=RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS,
            tool_call_id="search",
            tool_name="search_web",
        )

        assert not delivered
        notice = marked.splitlines()[0]
        assert notice.startswith("1 ")
        assert "Visible text." in marked


class TestTiers:
    def test_download_counts_once(self, url):
        trace = Trace()
        result = ToolOutcome(
            method="download",
            local_file="../inputs/data.csv",
            content_markdown="Downloaded 24175558 bytes. Preview exceeds 5242880 bytes. Inspect with run_python.",
        )
        trace.observe("fetch", {"url": url}, result)
        trace.observe("fetch", {"url": url + "#table"}, result)
        assert trace.fetched == {url}

    @pytest.mark.parametrize(
        "body",
        [
            "  \n" * 300,
            "Panama Canal Authority. Administration Building. Balboa, Ancon. Republic of Panama.\n"
            + "Web Cameras\nVisit the Panama Canal\nEl Faro Magazine\n" * 6,
            "The requested URL was rejected. Please consult with your administrator.\n"
            "Your support ID is: <896585582047032685>\n[Go Back]",
            "An official website of the United States government\nHere's how you know\nThe .gov means it's official.\n"
            "Federal government websites often end in .gov or .mil. Before sharing sensitive information, "
            "make sure you're on a federal government site.\nThe site is secure.\n"
            "The https:// ensures that you are connecting to the official website and that any information "
            "you provide is encrypted and transmitted securely.\nLoading actions...",
            "Pronóstico de Caudales en Estaciones del Río Paraguay.\nCargando…\nCargando…\n"
            "Pronóstico de Caudales en Estaciones del Río Paraná.\nCargando…\nCargando…\n"
            "Este producto presenta el pronóstico de caudales del modelo MGB-IP, generado a través del proyecto: "
            "Sistema Soporte para la Toma de Decisiones en la Cuenca del Plata SSTd.",
        ],
        ids=["blank", "menu", "firewall", "loading-actions", "loading-stations"],
    )
    @pytest.mark.parametrize("name", ["fetch", "read_document"])
    def test_uninformative_content(self, name, body, url):
        assert not tier_updates(name, {"url": url}, ToolOutcome(method="plain", content_markdown=body))

    def test_report_before_loading_widget_counts(self, url):
        result = ToolOutcome(method="rendered", content_markdown=SUPPLY_REPORT + "\nLoading...")
        assert tier_updates("fetch", {"url": url}, result) == {url: "fetched"}

    def test_page_payload_must_belong_to_requested_page(self, url):
        result = ToolOutcome(
            method="derived_api", content_markdown=f"[Data feed ({url}/_payload.json?v=2)]\n\n" + SUPPLY_REPORT
        )
        assert not tier_updates("fetch", {"url": url + "/other"}, result)
        assert tier_updates("fetch", {"url": url}, result) == {url: "fetched"}

    @pytest.mark.parametrize("name", ["market_snapshot", "fred_series", "yahoo_history"])
    def test_only_distinct_successful_retrievals_count(self, name, url):
        trace = Trace()
        api = ToolOutcome(content_markdown="prices", links=[url, url + "/other"], method="known_api")
        trace.observe(name, {}, api)
        assert not tier_updates(name, {}, api)
        assert not trace.fetched
        trace.observe("fetch", {"url": url}, ToolOutcome(content_markdown=SUPPLY_REPORT, method="plain"))
        read = ToolOutcome(content_markdown=SUPPLY_REPORT, method="document")
        trace.observe("read_document", {"url": url + "#part"}, read)
        trace.observe("read_document", {"url": url + "/other"}, read)
        read.status = "error"
        trace.observe("read_document", {"url": url + "/failed"}, read)
        assert trace.fetched == {url, url + "/other"}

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
            outcome = ToolOutcome(content_markdown=SUPPLY_REPORT, method=method)
            assert method in UNTIERED_METHODS or url in tier_updates("fetch", {"url": url}, outcome)

    def test_requested_only(self, url):
        outcome = ToolOutcome(
            content_markdown=SUPPLY_REPORT + " https://other.test", links=["https://another.test"], method="plain"
        )
        args = {"url": url + "/?utm_source=search#part", "ask": "https://ask.test"}
        assert tier_updates("fetch", args, outcome) == {url: "fetched"}
        outcome.status = "blocked"
        assert not tier_updates("fetch", args, outcome)


def test_search_blank_line_title_binds_each_passage():
    results = [
        {"title": "Earlier report", "url": "https://example.org/earlier", "highlights": ["Earlier observations."]},
        {
            "title": 'WastewaterSCAN: "📊 WWSCAN Weekly Data: \n\nRotavirus: Rotavirus is in the \u2018High\u2019 category nationally" — deer.social',
            "url": "https://deer.social/post/weekly",
            "highlights": ["Weekly rotavirus observations."],
        },
    ]
    body = _format_exa_results(results)
    outcome = ToolOutcome(content_markdown=body, sourced_texts=_exa_sourced_texts(results), method="search")
    passages = passages_for("search_web", {}, outcome, workspace_sources={})
    assert [(p.text, p.source_url) for p in passages] == [
        ("Earlier observations.", "https://example.org/earlier"),
        ("Weekly rotavirus observations.", "https://deer.social/post/weekly"),
    ]
