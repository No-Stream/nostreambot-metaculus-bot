---
id: TASK-76
title: Score per-bin (PMF) GHOST_PRE dry runs against published Opus forecasts
status: Done
assignee: []
created_date: '2026-12-06 05:08'
updated_date: '2026-12-06 06:09'
labels:
  - ghost
  - mantic
  - analysis
dependencies: []
priority: low
ordinal: 92000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since 2026-12-06 (TASK-70) a Mantic per-bin dry run logs GHOST_PRE_JSON with qtype=pmf and bin_probs, while the published Opus member logs qtype=numeric or date with elicitation=pmf. scripts/score_ghosts.py _score_opus_pair rejects the pair on qtype, so these dry runs go to the unscored bucket. Raised by the PR #90 Astra review. Not fixed then: saved scoring records lack the bin-grid metadata needed to map labelled bins onto the member's probability vector, and the collector excludes date records. Needs the grid stored with the record first. Mantic-only, analysis-only; no forecast is affected.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Ordered PMF grid labels are recorded with future dry runs and used to score same-run continuation pairs. Earlier markers without labels remain unmatched. The residual collector deliberately excludes dates; the scorer accepts supplied date records. The local telemetry archive contains no PMF dry-run markers.
<!-- SECTION:NOTES:END -->
