---
id: TASK-74
title: >-
  Evaluate retiring dry_run_forecast from set_research_plan after 30-question
  check
status: Done
assignee: []
created_date: '2026-12-06 02:59'
updated_date: '2026-12-12 05:32'
labels:
  - research
  - prompts
  - cost
  - recorded-not-built
dependencies:
  - TASK-61
priority: low
type: task
ordinal: 90000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`dry_run_forecast` is already stripped before Astra and Sol read the peer transcript (`metaculus_bot/research/agentic/peer_transcript.py:40`), but it remains in Opus's own `context.messages` when Opus continues its conversation to forecast (`metaculus_bot/forecaster.py:137`). Under Terra (`decision-38`), the driver's final forecast equalled its pre-research dry run on 30 of 60 summer binaries.

**Big cache asterisk:** do NOT strip `dry_run_forecast` mid-conversation from Opus's messages — mutating turn 1 invalidates Anthropic's prompt cache for the entire loop and continuation, making it very expensive.

The only cache-safe option is to stop asking for `dry_run_forecast` in `set_research_plan` altogether once the first ~30 live `agent_forecaster` questions resolve (`TASK-61`) and confirm whether Opus is self-anchoring (`|Opus - GHOST_PRE|` vs `|Astra - GHOST_PRE|` and `|Sol - GHOST_PRE|`, plus exact-match rate `Opus == GHOST_PRE`). Note the tradeoff: removing `dry_run_forecast` eliminates ongoing `GHOST_PRE` pre/post research telemetry in `scripts/score_ghosts.py` in exchange for removing turn-1 self-anchoring and ceremony.
<!-- SECTION:DESCRIPTION:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Superseded on December 11, 2026 by tasks 79.4 and 79.7. The operator confirmed on December 11 that preliminary elicitation stays private and the mandatory plan goes. The historical comparison remains in task 61. Neither the 30-question comparison nor removal of the production dry run is claimed complete here.
<!-- SECTION:FINAL_SUMMARY:END -->
