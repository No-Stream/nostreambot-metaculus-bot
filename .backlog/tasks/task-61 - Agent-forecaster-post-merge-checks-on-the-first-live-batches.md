---
id: TASK-61
title: 'Agent forecaster: post-merge checks on the first live batches'
status: To Do
assignee: []
created_date: '2026-12-04 18:05'
updated_date: '2026-12-12 05:32'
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

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
December 11 partial audit. The 25 latest Metaculus artifacts with post-merge research transcripts contained 165 proposals in 45 record_findings calls. The harness rejected 17 proposals across 15 calls on 13 questions. Eleven exceeded 3,000 characters, including four pairs of Python excerpts. Six used banned words, including Most Probable in the official Lake Mead scenario name. The study projection was also in the provider bundle. Some proposals were accepted on retry. These are rejection counts, not lost facts, additional turns or token costs. See task-78 and scratch/residual_2026-12-11/dissent/harness/{proposals.csv,rejections.csv}.

December 11, 2026. Keep the existing operational checks and score the historical pairs when they resolve. Task 79.4 ends new dry runs when the redesign lands, independently of the number of available pairs. Task 80 covers the separate prospective comparison. Missing post-change pairs are expected.
<!-- SECTION:NOTES:END -->
