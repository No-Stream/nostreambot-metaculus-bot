import asyncio
from collections.abc import Iterator

import pytest

from metaculus_bot.research import document_cache
from metaculus_bot.research.document_text import PdfText
from metaculus_bot.research.fetch_ladder import run_cache
from metaculus_bot.research.fetch_ladder.digest import DigestPassages, LadderDigest


class TestCacheScope:
    @pytest.fixture
    def url(self) -> Iterator[str]:
        document_cache.clear_document_cache()
        yield "https://example.org/report.pdf"
        document_cache.clear_document_cache()

    async def test_concurrent_scopes_share_reads_only_with_their_children(self, url: str) -> None:
        alias = f"{url}?download"
        ready = asyncio.Barrier(2)

        async def arm(label: str) -> None:
            with run_cache.cache_scope():
                assert run_cache.source_read_for(url) is None
                assert not run_cache.aliases_for(alias)
                assert document_cache.cached_document(url) is None
                read = run_cache.PdfRead(url, 200, "application/pdf", label.encode())
                pdf = PdfText(1, 1, (label,), "", ())
                run_cache.put(alias, read, route="pdf_local")
                document_cache.cache_document(url, pdf)
                await ready.wait()

                async def child() -> None:
                    assert run_cache.source_read_for(alias) is read
                    assert run_cache.aliases_for(url) == {alias, url}
                    assert document_cache.cached_document(url) is pdf

                await asyncio.create_task(child())

        await asyncio.gather(arm("simple"), arm("rigor"))
        assert run_cache.source_read_for(url) is None
        assert not run_cache.aliases_for(alias)
        assert document_cache.cached_document(url) is None

    def test_scope_starts_empty_and_clears_only_its_own_reads(self, url: str) -> None:
        read = run_cache.PdfRead(url, 200, "application/pdf")
        pdf = PdfText(1, 1, ("briefing",), "", ())
        run_cache.put(url, read, route="pdf_local")
        document_cache.cache_document(url, pdf)
        with run_cache.cache_scope():
            assert run_cache.source_read_for(url) is None
            assert document_cache.cached_document(url) is None
            run_cache.put(url, read, route="pdf_local")
            document_cache.cache_document(url, pdf)
            run_cache.clear()
            assert run_cache.source_read_for(url) is None
            assert document_cache.cached_document(url) is pdf
            document_cache.clear_document_cache()
            assert document_cache.cached_document(url) is None
        assert run_cache.source_read_for(url) is read
        assert document_cache.cached_document(url) is pdf

    async def test_digest_shares_inflight_and_completed_work_only_within_scope(self, url: str) -> None:
        calls = 0

        async def digest(text: str, query: str, *, budget_seconds: float) -> LadderDigest:
            nonlocal calls
            calls += 1
            return LadderDigest(
                passages=[text],
                passages_returned=1,
                passages_grounded=1,
                fallback_used=False,
                method="llm_extractive",
                outcome="answered",
            )

        async def lookup() -> DigestPassages:
            return await run_cache.memoized_digest(url, "report", "query", digest, budget_seconds=10)

        async def arm() -> DigestPassages:
            with run_cache.cache_scope():
                first, second = await asyncio.gather(lookup(), lookup())
                assert first is second
                assert await lookup() is first
                return first

        simple, rigor = await asyncio.gather(arm(), arm())
        assert simple is not rigor
        assert calls == 2
