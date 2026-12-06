---
id: TASK-61
title: 'Agent forecaster: post-merge checks on the first live batches'
status: To Do
assignee: []
created_date: '2026-12-04 18:05'
labels: []
dependencies: []
priority: high
ordinal: 77000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After the agent forecaster merge (backlog decision-41): make cost_report at or under about $3/question on Metaculus and $1.50 on Mantic (both simulated estimates until measured); no rise in publish_skipped_closed, WALLCLOCK_ABORT or forecaster drops; make close_margin_watch clear of its red line; count RESEARCH_LOOP_FALLBACK, MANTIC_SOLO_FALLBACK and continuation_fallback drops; confirm how an Opus refusal actually looks through OpenRouter (the loop assumes finish_reason refusal or an empty first-step stop); check GAP_FILL_V2 cache_read share per question. At 30 resolved questions, read scripts/score_ghosts.py's Opus continuation read (pre-research dry run vs final forecast) and per-member own score minus published, era-bucketed (plan section 11).

Additional 2026-12-05 checks on smoke run `47547060644` and the first live batches:
- Loop bureaucracy audit: count turns and tokens spent on `record_findings` provenance/`detachment_lint` rejections and `conclude` gate rejections to see whether Terra-era gates are shackling Opus or helping.
- Effort overhead: inspect Opus `high`-effort per-step thinking tokens and latency on routine tool-routing turns.
- Self-anchoring & agent-value diagnostics (at ~20-30 live questions): compare `|Opus - GHOST_PRE|` against `|Astra - GHOST_PRE|` and `|Sol - GHOST_PRE|` (plus exact-match rate `Opus == GHOST_PRE`, feeding `TASK-74`), and compare Opus's own score against Astra and Sol reading Opus's transcript (feeding `TASK-58` and `TASK-73`).
<!-- SECTION:DESCRIPTION:END -->
