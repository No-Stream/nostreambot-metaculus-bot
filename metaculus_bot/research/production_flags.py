"""Production research feature flags used by offline probes."""

import os

PRODUCTION_RESEARCH_FLAGS: dict[str, str] = {
    "GAP_FILL_V2_ENABLED": "true",
    "NATIVE_SEARCH_ENABLED": "true",
    "FINANCIAL_DATA_ENABLED": "true",
    "GEMINI_SEARCH_ENABLED": "true",
    "GEMINI_USE_DONATED_OPENROUTER_KEY": "true",
    "PREDICTION_MARKETS_ENABLED": "true",
    "RESOLUTION_SOURCE_ENABLED": "true",
    "RESOLUTION_SOURCE_URL_CONTEXT_ENABLED": "true",
    "TS_ANCHOR_ENABLED": "true",
    "DISABLE_AIOHTTP_TRANSPORT": "true",
}


def apply_production_research_flags() -> None:
    """Default unset research flags to production's values; an explicitly set variable wins."""
    for name, value in PRODUCTION_RESEARCH_FLAGS.items():
        os.environ.setdefault(name, value)
