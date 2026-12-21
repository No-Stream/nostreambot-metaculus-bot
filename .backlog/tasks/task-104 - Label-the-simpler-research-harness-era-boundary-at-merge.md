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
The branch simpler-research-harness changes production research behaviour, so its merge is a config-era boundary. eras.py needs the merge-to-main committer timestamp and SHA, so add the boundary right after the branch merges. The Opus 5.6 change (e445b6a, 2026-12-21) has no boundary yet either. The label covers:
- The research brief no longer carries the generic evidence rules, and its stop rule asks for more thorough research.
- Opus can use its research tools during its forecast turn. Astra and Sol start after that turn and read its late tool results.
- Opus's forecast prompt gets the market and time-series clauses again when the briefing has those sections.
- Gemini's source tags are no longer checked against its links. A link that can't be confirmed keeps its URL, and a Gemini search answer with no confirmed link is kept when it shows that it did research.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 eras.py and docs/performance_analysis.md carry the new boundary, with the merge SHA and committer timestamp
- [ ] #2 On the first live batches, read CONTINUATION_RESEARCH, continuation fallbacks and FORECASTERS_SURVIVED to see how often late research happens and whether it ever costs Opus its continuation
<!-- AC:END -->
