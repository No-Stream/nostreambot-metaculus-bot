"""The documents one run has already parsed, keyed by URL: the fetch ladder's side channel.

A parsed :class:`~metaculus_bot.research.document_text.PdfText` never rides the ``FetchResult``
the research archive serialises, because its ``pages`` field is the whole document (833,450
characters on the receipt file) against a 200,000-character archive cap, so one such field would
truncate the whole question's archived payload. It travels here instead, and the gap-fill v2 loop
reads it back after the fetch for the page offsets a digest's ``[p.N]`` labels need.

Run-scoped rather than per question, so a second look at the same URL neither refetches nor
reparses it. Small on purpose: an entry is the per-page TEXT of a document up to
``DOCUMENT_TEXT_PDF_MAX_BYTES``, and the body itself is dropped as soon as extraction returns.
"""

from __future__ import annotations

from metaculus_bot.research.document_text import PdfText
from metaculus_bot.research.fetch_ladder.run_cache import cached_document as cached_document
from metaculus_bot.research.fetch_ladder.run_cache import documents

_DOCUMENT_CACHE_MAX_ENTRIES = 20


def cache_document(url: str, pdf: PdfText) -> None:
    """Hold ``pdf`` for ``url`` for the rest of the run, evicting the least recently used."""
    cache = documents()
    cache[url] = pdf
    cache.move_to_end(url)
    while len(cache) > _DOCUMENT_CACHE_MAX_ENTRIES:
        cache.popitem(last=False)


def clear_document_cache() -> None:
    """Drop every held document. Run-scoped state, so the suite resets it per test."""
    documents().clear()
