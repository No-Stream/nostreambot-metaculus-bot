"""Driver-facing text for the public agentic tools: descriptions + JSON parameter schemas.

This is what the gap-fill v2 driver LLM reads when it decides which tool to call, so the
wording is behavioral rather than documentation: the descriptions steer
search_news-vs-search_web routing, promise that ``fetch`` handles PDFs / JS pages / images
so the driver does not avoid a URL by format, and spell out the ``start_char`` pagination
contract. Split out of ``tools.py`` so the prose sits in one place and the module holding
the fetch ladder stays readable; ``build_gap_fill_tools`` (``tools.py``) pairs each
description + schema with its handler.
"""

from __future__ import annotations

from metaculus_bot.constants import GAP_FILL_IMAGE_MAX_PER_CALL, MANTIC_HOST, METACULUS_HOST

SEARCH_NEWS_DESCRIPTION = (
    "Search recent and historical NEWS coverage (AskNews). Use for: events,\n"
    "announcements, things that happened, ongoing-situation updates. Query with a\n"
    "short natural-language phrase, not keywords. Returns a digest of matching\n"
    "articles with dates and URLs. Use search_web instead for: reports, datasets,\n"
    "official documents, niche/technical facts, or anything where the best source\n"
    "is not a news article.\n"
    'Example: search_news(query="Nauru parliament treaty ratification vote")'
)

SEARCH_WEB_DESCRIPTION = (
    "Semantic web search (Exa). Use for: official documents, datasets, reports,\n"
    "organizational pages, technical/niche facts, finding a primary source you\n"
    "believe exists. Returns results with URLs and relevant excerpts. Follow up\n"
    "promising results with fetch(url) — excerpts are often not enough to verify\n"
    "a claim. Use search_news instead for event/news coverage.\n"
    'Example: search_web(query="IAEA safeguards report Iran enrichment June 2026 pdf")'
)

FETCH_DESCRIPTION = (
    "Open a page, document, dataset, image or archive. Use start_char for the next window of text. "
    "Use the exact member or sheet name from an inventory to preview one part. "
    "For full data, use the local file path in run_python even if the preview failed. "
    "A direct raster image delivers pixels. Use view_image to inspect images linked from a page. "
    f"The question hosts {METACULUS_HOST} and {MANTIC_HOST} are unavailable. "
    "For financial series and market prices try fred_series, yahoo_history or market_snapshot."
)

READ_DOCUMENT_DESCRIPTION = (
    "Find passages relevant to a specific question in a page, PDF or dataset. "
    "Select an archive member or sheet by its exact name. A search can miss a relevant passage. "
    "If local retrieval fails, a remote reader may answer instead. Check the retrieval status. "
    "Use run_python on a downloaded file to search it yourself or aggregate all rows."
)

VIEW_IMAGE_DESCRIPTION = (
    "View supported raster images using bytes fetched and retained by the shared\n"
    "fetch ladder. Returns bounded normalized pixels to your next turn plus an\n"
    "image_id and metadata. Optional crop is [left, top, right, bottom] in the\n"
    "displayed orientation. For a saved plot use its relative path as url, e.g. chart.png.\n"
    f"Supply up to {GAP_FILL_IMAGE_MAX_PER_CALL} images as a list of URLs and optional crops.\n"
    'Example: view_image(images=[{"url":"https://example.gov/chart.png"}])'
)

_SEARCH_NEWS_PARAMETERS = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
    "additionalProperties": False,
}

_SEARCH_WEB_PARAMETERS = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "end_published_date": {"type": ["string", "null"]},
    },
    "required": ["query"],
    "additionalProperties": False,
}

_FETCH_PARAMETERS = {
    "type": "object",
    "properties": {
        "url": {"type": "string"},
        "start_char": {"type": "integer", "minimum": 0},
        "member": {"type": ["string", "null"]},
        "sheet": {"type": ["string", "null"]},
    },
    "required": ["url"],
    "additionalProperties": False,
}

_READ_DOCUMENT_PARAMETERS = {
    "type": "object",
    "properties": {
        "url": {"type": "string"},
        "ask": {"type": "string"},
        "member": {"type": ["string", "null"]},
        "sheet": {"type": ["string", "null"]},
    },
    "required": ["url", "ask"],
    "additionalProperties": False,
}

_VIEW_IMAGE_PARAMETERS = {
    "type": "object",
    "properties": {
        "images": {
            "type": "array",
            "minItems": 1,
            "maxItems": GAP_FILL_IMAGE_MAX_PER_CALL,
            "items": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "crop": {"type": ["array", "null"], "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                },
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["images"],
    "additionalProperties": False,
}

RUN_PYTHON_DESCRIPTION = (
    "Run Python offline. Variables, imports and files persist across calls for this question. "
    "If the process is terminated, only files survive. Read original files "
    "at their supplied paths, save scripts and tables here, print results, and inspect saved plots with view_image. "
    "Includes numpy, pandas, polars, scipy, matplotlib, openpyxl, pyarrow and the standard library."
)
