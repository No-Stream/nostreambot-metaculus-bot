---
id: TASK-69
title: Peer transcript deduplication and Opus-flagged image forwarding
status: Done
assignee: []
created_date: '2026-12-06 02:59'
updated_date: '2026-12-06 04:12'
labels:
  - research
  - cost
  - priced-lever
dependencies: []
references:
  - scratch_docs_and_planning/agent_forecaster_fast_follow_plan_2026-12-05.md
priority: medium
type: enhancement
ordinal: 85000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Cut redundant input token spend on Astra ($8/$40 per 1M) and Sol while giving them selective multimodal parity with Opus.

1. Deduplicate `render_peer_transcript` (`metaculus_bot/research/agentic/peer_transcript.py`): strip `record_findings` tool calls and replies, `conclude` tool calls and replies, and rejected/duplicate tool-call chatter, because `## Agentic Research Findings` is already included in the research bundle above the transcript. Keep Opus's visible research notes, external tool calls, tool results, and `run_python` code/outputs verbatim.
2. Let Opus flag which images are worth forwarding to Astra and Sol (rather than blindly forwarding every image Opus viewed, since images are token-heavy): add an optional `forward_image_ids` field on `conclude` (capped at a small constant, e.g. 3) with fallback to images Opus cited in banked `evidence_kind="image"` findings, and deliver those normalized PNGs to Astra and Sol.
3. Implementation note: `forecasting_tools.GeneralLlm.model_input_to_message` enforces `list[dict[str, str]]` via `typeguard` and `VisionMessageData` supports only a single image, so multi-image delivery needs a clean wrapper/override in `FallbackOpenRouterLlm`.

Implementation plan: `scratch_docs_and_planning/agent_forecaster_fast_follow_plan_2026-12-05.md` (WI-3).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `render_peer_transcript` omits `record_findings`, `conclude`, and rejected/duplicate tool-call bookkeeping while preserving Opus notes, external tool calls/results, and `run_python` code/outputs verbatim
- [x] #2 Opus can flag up to a capped number of delivered `image_id`s to forward to Astra and Sol (defaulting to images cited in visual findings when not explicitly listed)
- [x] #3 Multi-image delivery works cleanly through `FallbackOpenRouterLlm` alongside existing single-image (`VisionMessageData`) and text-only callers
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Transcript deduplication: commit 3791b4e3. Image forwarding and multi-image transport: a1ae5e31 and fa696a62; explicit forward_image_ids are checked against delivered images (any viewed image), and an omitted selection defaults to images cited in image findings, capped at PEER_FORWARD_IMAGE_MAX (follow-up commit on 2026-12-06). Full offline gate green on 2026-12-06.
<!-- SECTION:NOTES:END -->
