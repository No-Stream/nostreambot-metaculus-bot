"""The settlement-source provenance join: match questions to Kalshi events on who settles them.

A Metaculus question names the source that settles it (a BLS release page, an IMF PortWatch
dashboard, an EIA series). Kalshi ships the same fact structurally: every open event carries
``settlement_sources[].url``. So the two can be joined on provenance instead of on words —
which reaches the markets whose titles share almost no vocabulary with the question, the class
a fuzzy scorer cannot see. No scoring, no floor, no LLM, no HTTP request: it either fires or it
does not, and the caller re-ranks within the channel.

Ported from the bake-off's Arm A (``scratch/bakeoff_run_2026-08-03/arms/arm_join.py``), which
measured 12/17 near-identical rows and 0/36 no-bearing rows kept on the frozen cohort. Its two
dials are facts rather than tunings:

  1. ``SELF_REFERENCE_DOMAINS`` — Kalshi points 986 events' placeholder sources at
     ``https://kalshi.com/`` (the "local news outlets", "official social media accounts"
     entries), so joining on that domain unions a tenth of the exchange into every question
     that happens to link Kalshi. It names the venue, not a series.
  2. The **public suffix list**, used to compute the registrable domain
     (``research.public_suffix``, the leaf this join shares with the rendered-fetch JSON
     harvest). ``data.bls.gov`` and ``www.bls.gov`` are the same publisher and meet at
     ``bls.gov``. But naive "last two labels" collapses ``abs.gov.au`` to ``gov.au``, which
     would union every Australian government event into any question citing any Australian
     agency. The PSL is the published answer to exactly that question.

There is deliberately **no pool cap** on this channel: capping the per-host pool at 50 events
dropped near-identical from 12/17 to 2/17, because the BLS pool is 77 events and holds 10 of
the 17 rows.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from collections.abc import Sequence
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

from metaculus_bot.constants import METACULUS_HOST
from metaculus_bot.research import resolution_url_scan
from metaculus_bot.research.public_suffix import registrable_domain

logger = logging.getLogger(__name__)

# Domains that name the venue or the question site rather than a settlement series. The
# Metaculus half is ALSO enforced through `is_metaculus_self_ref` so there is one shipped
# definition of "points back at the question platform"; this set stays the declarative statement
# of both facts. Don't collapse the two — the helper is where a platform host change lands. The
# Mantic competition site (`competitions.mantic.com`) is excluded through the helper ALONE: this
# set is keyed on registrable domains, and `mantic.com` also carries the company's blog, a
# legitimate outside source, so the set cannot name the competition host without swallowing it.
SELF_REFERENCE_DOMAINS: frozenset[str] = frozenset({"kalshi.com", METACULUS_HOST})

_WWW_PREFIX_RE = re.compile(r"^www\d*\.")


def _decode_idna_label(label: str) -> str:
    """A punycode (`xn--`) label decoded to unicode; the raw label when it will not decode.

    Keeping a malformed label is the designed soft boundary for this join, not laziness: the
    channel is a pure recall gain, so an undecodable host must still get its shot at matching
    another host that is spelled the same way. Raising would take down the whole
    settlement-source join — index build included — over one bad URL in a 10k-event catalogue.

    One `UnicodeError` covers every way this fails, since it is the base of both halves: the
    `ascii` encode rejects a non-ASCII label that still opens with `xn--`, and the `idna`
    decode rejects an empty, over-long, non-round-tripping or truncated punycode payload.
    """
    if not label.startswith("xn--"):
        return label
    try:
        return label.encode("ascii").decode("idna")
    except UnicodeError:
        return label


def normalize_host(url: str) -> str | None:
    """The lower-cased, unicode hostname of a URL, `www.`-stripped. None when there isn't one.

    `.hostname` rather than `.netloc` so a port or userinfo cannot smuggle a host past the
    self-reference check — the same reason `resolution_url_scan.is_metaculus_self_ref` uses it.
    `www\\d*\\.` catches `www150.statcan.gc.ca`, which is real in the Kalshi payload.

    Punycode labels are decoded to unicode so the two spellings of one host converge on ONE
    key. Both spellings are live: a Metaculus resolution criterion carries whatever the author
    pasted while a Kalshi settlement source carries whatever the exchange stored, so without
    this `bücher.de` and `xn--bcher-kva.de` are different domains and never join. The direction
    has to be toward unicode rather than toward punycode because the vendored PSL is the
    unicode form throughout (`公司.cn`, `ᬩᬮᬶ.id` — zero `xn--` rules), so a punycode host
    also fails suffix lookup and collapses to the wrong registrable domain.
    """
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return None
    host = _WWW_PREFIX_RE.sub("", host).strip(".")
    if "xn--" in host:
        host = ".".join(_decode_idna_label(label) for label in host.split("."))
    return host or None


@lru_cache(maxsize=4096)
def _publisher_domain(url: str) -> str | None:
    """The registrable domain a URL publishes under, or None when there is nothing to join on.

    None covers all four uninteresting cases in one place: no host, a bare public suffix, and
    either self-reference. Both callers go through this so the question side and the venue side
    cannot drift on what counts as a publisher.

    Memoized because Kalshi's catalogue repeats a small set of settlement URLs across a large
    set of events: the frozen universe carries 21,721 ``settlement_sources[].url`` values over
    only 1,378 distinct strings, so `settlement_domain_index` spends 52ms re-deriving the same
    ~1,378 answers where 3ms would do. Cache safety is trivial — the PSL is vendored and frozen,
    so every input maps to one answer for the process's life. Caching HERE and not on the index
    (see `settlement_domain_index`, which deliberately isn't cached) because the entries are
    short strings rather than whole event dicts, and `maxsize` bounds them well above the
    distinct-URL count a 6h catalogue refresh can churn through.
    """
    if resolution_url_scan.is_metaculus_self_ref(url):
        return None
    host = normalize_host(url)
    if host is None:
        return None
    domain = registrable_domain(host)
    if domain is None or domain in SELF_REFERENCE_DOMAINS:
        return None
    return domain


def question_domains(text: str) -> set[str]:
    """The registrable domains a question's resolution text points at, minus self-references.

    `text` is the question's `resolution_criteria` + `fine_print`. The FULL extracted URL list
    is used — `RESOLUTION_SOURCE_MAX_URLS` is the fetcher's budget for HTTP work, and this join
    does no HTTP, so capping it here would drop domains for free.
    """
    return {
        domain
        for url in resolution_url_scan.extract_source_urls(text)
        if (domain := _publisher_domain(url)) is not None
    }


def settlement_domain_index(events: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """registrable domain -> the Kalshi events settling on it.

    `settlement_sources` lives at the EVENT level; every nested market's copy is null, so an
    index built off nested markets would be permanently empty. Events with no `event_ticker` are
    skipped (the ticker is the pool's dedup key, so a ticketless event is unusable downstream),
    and an event appears at most once per domain even when several of its sources reduce to the
    same publisher.

    Events come back in CATALOGUE order, which is not an evidential order — the caller must
    re-rank within the channel (`fuzzy_best` against the query set). The arm this is ported from
    returned alphabetical ticker order, and leaving that unranked would make the fail-open slate
    measure the alphabet.

    Not memoized: the caller owns the catalogue and its 6h cache, so caching here would pin a
    second copy of every event for the process's life. A caller that builds this per question
    should hold the result alongside the catalogue rather than rebuilding it (~10k events is
    real, if small, blocking CPU).
    """
    index: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for event in events:
        ticker = event.get("event_ticker")
        if not ticker:
            continue
        for source in event.get("settlement_sources") or []:
            if not isinstance(source, dict):
                continue
            domain = _publisher_domain(str(source.get("url") or ""))
            if domain is None:
                continue
            index[domain].setdefault(str(ticker), event)
    logger.info(f"settlement-source index: {len(index)} domains over {len(events)} open Kalshi events")
    return {domain: list(by_ticker.values()) for domain, by_ticker in index.items()}
