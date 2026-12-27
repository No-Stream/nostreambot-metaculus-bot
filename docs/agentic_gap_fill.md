# Agentic research

The researcher gets the same question, resolution rules and provider briefing as the forecasting
panel. It can investigate, calculate, correct itself or finish immediately. It writes a short
public report in ordinary prose. A tool call needs no plan, finding, quotation or citation ID.
Research quality is a judgment for the forecasters.

## Who sees what

1. The researcher puts its initial estimate in `private_forecast` on the first turn. It can request
   searches and files in that same response, before seeing any results. The brief lists the
   question-specific fields of the forecast schema without the forecasting template, which only the
   continuation shows. An optional `explanation` stays in the private conversation. Only the
   first submission on the opening turn supplies the measurement. A missing or invalid estimate
   leaves a gap even if a valid update arrives later.
   During research, the same tool accepts optional revisions, including a single changed
   percentile or a brief explanation alone. Each call stays in the conversation as submitted.
   Updates never overwrite the opening forecast or trigger another model call on a schedule.
   They share the existing turn and time limits and do not consume a research tool slot.
2. The panel gets the briefing and the entire visible investigation in order, including the
   researcher's messages, arguments, outputs, errors, corrections, image references and final
   report. The image inputs follow the text. Sources travel with the calls and results.
   We exclude all private forecast calls and replies by tool identity and never forward provider
   reasoning fields. The peer transcript and public report redact recognizable forecast
   blocks and explicit personal estimates. Other evidence, including attributed odds and
   conditional calculations, stays in order. Source results and Markdown block quotes
   keep third-party forecasts. Only a researcher’s own query, document question or Python code
   can trigger argument redaction. Exact echoes of withheld input and output from private
   calculations are withheld too. Other tool fields stay visible. Free prose and images
   can still disclose estimates, so the researcher must keep its own answer private.
3. The researcher continues its own conversation to forecast independently. It retains the
   initial estimate, updates, Python session, files and provider cache context. Its research tools still work in
   that turn, inside the continuation's own time and step limits. The panel starts when the turn ends and
   gets any late tool calls, results and images after the transcript. It never gets what the researcher wrote
   in that turn, its Python there, plots it saved and viewed there, or its forecast. This forecast counts as a regular member.
4. Only the briefing and a completed report enter the public research section. Publication still
   uses the existing aggregation, survivor, size and close-time rules. Internal research archives
   retain the replay messages, including private calls. Never use those raw messages as peer input.

The free `make score_ghosts` comparison joins `GHOST_PRE_JSON` to the same run's raw
`MEMBER_FORECAST` with `forecast_method=continuation` through the post and question ID map.
The scorer also counts recorded, invalid and missing estimates by model across all
`RESEARCH_SESSION` attempts, even before resolution. Keep fallback and single-call cases separate. The initial estimate already includes
provider research. The difference also includes additional reasoning and any anchoring on that
estimate, so it cannot isolate a causal effect of external evidence. Date scoring needs resolved
date records supplied separately. See [telemetry](telemetry_markers.md).

## Working with sources

`search_news` and `search_web` find leads. `fetch` opens a source, with `start_char` for the
next text window. `read_document` looks for passages relevant to an ask. The shared ladder
still applies robots, host, time, size and retry policies. The paid Gemini reader is the last
resort; when it retrieves nothing, the tool returns an error instead of an answer from memory. The question platforms
remain blocked and benchmarking and fast paths skip the loop.

A workspace starts before the providers. The initial request lists available files, sizes,
origins and dates where supplied. A cited source read from the Wayback Machine is listed as an
archived copy with its capture date. A completed download has a distinct read-only path in
`../inputs`, even when text extraction fails. Navigation and previews are separate from
the original bytes. For ZIPs use an exact member name, then a sheet for a workbook, or
read the archive directly with Python. A transfer that stops early never publishes its prefix.
The financial series tools also provide local files when available.

Robots checks, internal feed and archive lookups, throttle pages and refresh redirects do
not consume input space. The researcher receives resolution images separately. A file path
on an answer identifies the downloaded revision used for that answer. Later calls can
reopen the file after cache eviction without repeating the request or spending a document
read. A ZIP signature and its directory distinguish archives from Office packages. A ZIP
inventory reads directory entries before the researcher selects a member.

`run_python` shares one interpreter per question through the continuing forecast. Variables,
imports and functions survive between calls, including assignments before a Python exception.
Calls run serially. If a timeout or cancellation kills the interpreter, the next call starts
with an empty namespace in the same directory. Long output
shows both ends and gives a read-only path under `../outputs`. A tool result is bounded
before it enters the conversation. The panel sees exactly that result. It cannot inspect
the working directory. Print the dates, units, denominator and missingness needed to interpret
an aggregate. The workspace and the HTTP session are released when the last continuation finishes or is cancelled.

## Limits and verification

The Linux child requires Landlock ABI 3 and seccomp. It has a clean environment, read access
to runtime libraries and its own inputs, no network or child processes, and write access to
its work directory. The parent captures output and terminates timed out or cancelled work.
Limits in `constants.py` allow 512 MiB per `fetch` download, 1 GiB of inputs per question, 128 MiB
of work and output, 2 GiB of virtual address space and 120 seconds per Python call. File size
has a kernel limit. Aggregate work usage is checked periodically and at exit, so a burst
across multiple files can temporarily exceed the allowance.

A file whose declared size is over a limit is refused before it downloads, and the reply gives the
size. A download gets 60 seconds while bytes keep arriving and 20 seconds of silence. If a file runs out
of time past 40 MiB, the reply says how far it got. The archive and the paid reader are not tried, because
neither can read a file that size. Python can stream a large ZIP member without unpacking it to disk: on a 4-core
Linux host with Python limited to 2 GiB, counting 24 million rows in a 506 MiB ZIP (936 MiB
unpacked) with the `csv` module took 25.5 seconds and 12 MiB of memory.

Python calls sharing a directory run in order. Each execution allowance starts after the
workspace lock is acquired. The question deadline also covers the wait. Local image reads
release the lock after taking a snapshot, before decoding. A batch returns completed views
and reports individual timeouts. Polars receives the sandbox memory limit explicitly because
it cannot query the host through `/proc`. Its temporary directory counts against work space
and is cleared after each call.

For an offline runner check, run
`uv run pytest tests/test_agentic_python_tool.py tests/test_workspace_download.py tests/test_research_session.py tests/test_continuation_pipeline_e2e.py`.
On the development Linux host, four simultaneous calls in separate workspaces each imported
NumPy, pandas, Polars, SciPy, openpyxl, PyArrow and matplotlib and saved a two-point plot.
They took 1.94 to 2.35 seconds each. The children reported peak resident sizes of 486,584
to 486,776 KiB via `resource.getrusage`. Actual runner usage depends on the input and imports.

## Deadlines and recovery

The driver uses the smaller of its wall limit and remaining research time with a publication
margin. Tool and step limits reserve time to finish. Parallel results return in call order.
Only a cut imposed by the research phase counts toward degradation. Reaching the driver's
own time limit still ends the loop. Document acquisition, archive preview and digest share
one deadline. A parser that outlives its caller retains its slot until the thread finishes.

A normal answer with no calls is complete. When interrupted, completed exchanges survive,
outstanding calls get interruption replies and peers see the reason. An unfinished draft
stays out of the public report. A failed start can use the existing fallback within budget.
The continuing member has a separate bounded Python allowance and the usual single-call
fallback. The panel waits for its forecast turn, at most half of `FORECASTER_SOFT_DEADLINE`, and never past the
point where less than one full `FORECASTER_SOFT_DEADLINE` of the question's budget is left. A turn that fails or
times out releases the panel at once with whatever late results completed. The internal research archive is
written before the forecast turn, so `CONTINUATION_RESEARCH` counts late calls but their pages are not archived. No new provider, paid verification step or scheduled run is required.

The nonpublishing agent probe requires separate approval for each live run. It writes
per-question research records and private JSON containing the conversation and member
requests under the ignored `scratch_agent_probe/` directory. Compare those with the peer
transcript, comment and `probe.json` costs, timings and continuation cache usage. The
spending check runs between questions. The last question can exceed the threshold.

At merge, record the main-branch committer time in `performance_analysis/eras.py` separately
from the earlier roster change in PR #93. Historical structured research remains readable
under its original headings and telemetry.

## Fetch policy details

### The shared throttle check

A host that is throttling us answers HTTP 200 with a short interstitial in place of the page it was
asked for, so every status check on the ladder passes and the driver reads the refusal as the page's
content. Receipt: question 45191 (2026-08-10), where three parallel fetches of ogimet.com daily
summaries tripped that host's spacing rule and two came back as a 304-character body reading
"gsynext: Limit for old data queries exceeded. Permitted a query per 20 seconds per IP" under
`status="ok"` — which was then cached and replayed on the driver's own retry, so the exact-date
reference class it published came to 4 years instead of 6 and the forecast under-committed to the
winner it had already named.

The neutral `fetch_ladder.throttle.matched_throttle_phrase` predicate runs before either caller's
verdict presents an HTML or raw-text body. The size half is why it
is safe: the phrases alone would demote a real page that merely discusses rate limits, while a size
floor alone would demote every legitimately short source (a one-line official statement), which the
ladder deliberately keeps as `ok`. Bare "slow down" is left out on purpose, being ordinary English
where the rest are throttle idiom, and missing a throttle only preserves today's behaviour whereas a
false positive discards a page we really did read. `FETCH_THROTTLE_PAGE_MAX_CHARS` is 1,200 against
the receipt's 304-character body (303 stripped, which is what the cap sees). PDF bodies bypass this
detector. A direct throttle is terminal, so it does not launch the browser, consult an offsite rung,
or write a cache entry. A rendered throttle keeps `route=rendered` and the rendered attempt's
`outcome=throttled`. The FetchResult carries blank text plus only the matching phrase and stripped
character count needed for the existing marker. An interstitial is deliberately NOT cached, which
is the half question 45191 turned on: the body was cached under
`method="rendered"` and served straight back on the driver's retry, so that retry could not have
succeeded however many slots it spent.

### Why the question platforms' own hosts are refused

`fetch_outcomes._fetch_plain_url_block` refuses metaculus.com and `competitions.mantic.com` from our
runner IP, on the caller-supplied URL and again on every redirect hop. A Metaculus question page is a
JavaScript SPA whose near-empty plain fetch would escalate to headless Chromium, whose route guard
then permits the SPA's own XHR fan-out to the Metaculus API, all from our IP and on the same host the
critical API calls use. Refusing before the ladder runs kills both our-IP rungs. `read_document` runs
the same check first, before its free ladder and before the paid Gemini read, which dials from
Google's address and is the one rung the our-IP refusal could not otherwise reach: it would read a
platform page the driver handed it, other bots' forecasts included on a Mantic question page.
`FETCH_DESCRIPTION` also tells the driver not to fetch those hosts, and the resolution-source
pre-filter never cites one, so the driver only ever meets a platform URL it picked out of a search
result. The resolution-source ladder's own paid rung is closed to a self-reference the same way
(`rungs._url_context_rung_applies`).

### The free digest, and the one shape it refuses

`read_document` answers from text the ladder already holds with a deterministic BM25
passage digest. It runs in a worker thread rather than on the event loop:
`select_passages` tokenises every window of the whole document and holds a counter per
window, which measured a 1,365 ms contiguous stall for six concurrent 400-page digests,
inside a research phase whose wall discards work that already succeeded.

The digest is refused (and the paid reader runs instead) for exactly one shape: held text
under `GAP_FILL_V2_MIN_CONTENT_CHARS`, with no PDF parse behind it, whose digest selected
NO passage. That is a JavaScript shell whose browser rescue already failed. In the incident
that motivated this rule, digesting its navigation chrome stamped an unread page `fetched`
under the old URL-level tier rule, while the tool description said a zero-passage digest
meant the document did not discuss the ask. All three conditions are load-bearing: a thin-but-real
short page that matches the ask is still served free, a held parse is a real local read of
something a browser cannot help with, and a matching passage is the evidence that the text
is the page rather than its frame.

The paid rung's deadline arithmetic is fixed by design, and it can overrun. The wait is
`min(_READ_DOCUMENT_TIMEOUT_S, _READ_DOCUMENT_TOTAL_BUDGET_S − acquisition elapsed)`: 60 s
when acquisition failed fast, 40 s at the `_LOCAL_DOCUMENT_BUDGET_S` cap. The reader's own
in-thread ceiling is a FIXED 55 s (two attempts plus backoff, `tool_backends.py`), so past
about 10 s of acquisition the wait is the shorter of the two, and `wait_for` cannot cancel a
`to_thread` worker: a worker can outlive the wait by up to 15 s and finish a billed call
whose answer is discarded. What it cannot do is start a NEW billed request after the wait
fires: the last attempt begins by 28.5 s in, inside the 40 s floor. Sizing the attempts off
the variable wait instead would cut one attempt to 19 s on the handover path and fail reads
that succeed today, so the timeout values are unchanged and the overrun is documented rather
than traded away.

### The robots pre-check on the paid read

Before the paid `url_context` read (and only there; the free rungs are unaffected),
`read_document` fetches `<scheme>://<host>/robots.txt` once per host through the shared direct
fetch in the ladder (`fetch_ladder.direct_fetch._fetch_direct`, under
`robots_policy.ROBOTS_FETCH_TIMEOUT_S`, the bound the Tier-1 resolution-source reader shares), with the verdict cached process-wide and
filled single-flight, so concurrent callers on one host share one read. Only the
`Google-Extended` group is honoured,
because that is the product token Gemini's retrieval obeys: a host disallowing it refuses
the fetch server-side, so the read is spend with a known-zero return, which is what makes one
free request worth it. `urllib.robotparser` cannot express that:
`can_fetch("Google-Extended", url)` falls back to the `User-agent: *` group when no
Google-Extended group exists, which would skip the paid read on every host that merely
disallows generic crawlers. The group parser is therefore our own, in
`metaculus_bot/research/robots_policy.py` (shared with the Tier-1 url_context rung), and every ambiguity there resolves toward
PAYING rather than skipping (an unreadable robots.txt, an unmodelled rule shape, an absent
group all come back "not disallowed").

A disallow returns `status="robots_disallowed"` and logs `AGENTIC_URLCONTEXT_ROBOTS_SKIP`.

### The driver transport

`research/agentic/llm.py` sends the stable tool list on every turn through LiteLLM.
It preserves Anthropic thinking blocks and OpenRouter reasoning details for replay and
sets Anthropic cache breakpoints. Mantic uses the personal direct Anthropic route with
personal OpenRouter fallback. Donated-key failures on OpenRouter are recorded and can
fall back to the personal key. The continuation uses the same conversation context.
