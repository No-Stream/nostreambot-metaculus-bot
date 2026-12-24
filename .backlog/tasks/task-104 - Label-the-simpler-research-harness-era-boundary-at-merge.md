---
id: TASK-104
title: Label the simpler research harness era boundary at merge
status: To Do
assignee: []
created_date: '2026-12-21 22:20'
labels:
  - operations
dependencies: []
priority: medium
ordinal: 133000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The branch simpler-research-harness changes production research behaviour, so its merge is a config-era boundary. eras.py needs the merge-to-main committer timestamp and SHA, so add the boundary right after the branch merges. The label covers:
- Opus 5.5 to 5.6 (e445b6a, 2026-12-21), which landed 3.5 hours earlier.
- The research brief no longer carries the generic evidence rules, and its stop rule asks for more thorough research.
- Opus can use its research tools during its forecast turn. Astra and Sol start after that turn and read its late tool results.
- Opus's forecast prompt gets the market and time-series clauses again when the briefing has those sections.
- Gemini's source tags are no longer checked against its links. A link that can't be confirmed keeps its URL, and a Gemini search answer with no confirmed link is kept when it shows that it did research.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 eras.py and docs/performance_analysis.md carry the new boundary, with the merge SHA and committer timestamp
- [ ] #2 On the first live batches, read CONTINUATION_RESEARCH, continuation fallbacks and FORECASTERS_SURVIVED to see how often late research happens and whether it ever costs Opus its continuation
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Labelled in eras.py as opus56_simpler_research at e445b6a, committer 2026-12-21T20:48:55Z. One era covers both e445b6a and the PR #103 merge (9dcc5ea, 2026-12-22T00:17:30Z), at the operator's choice.
<!-- SECTION:NOTES:END -->
