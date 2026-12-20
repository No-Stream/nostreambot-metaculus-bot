---
id: TASK-102
title: Label the helium and research-brief era boundary at merge
status: To Do
assignee: []
created_date: '2026-12-19 05:11'
updated_date: '2026-12-20 00:28'
labels:
  - operations
dependencies: []
ordinal: 131000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Gemini research and reader models moved from gemini-4-hydrogen to gemini-helium on branch bench-bitter-vs-simple-research (commit eed97ec0, 2026-12-18). The same merge changes other production research behaviour, and the era label must cover all of it, so name the boundary fall_helium_research_brief instead:
- Gemini research and reader models on gemini-helium.
- The research brief no longer carries the forecasting template or its final-answer instructions; it lists the private tool's fields. Pre-research estimates change elicitation here.
- The peer-transcript redactor removes the researcher's prose estimates.
- The brief sends any simulation of the final outcome to the private continuation.
- AskNews out of credits returns an error status; search titles render on one line; extra pre-forecast keys are dropped.
- Tool failures are contained in the loop and reported in run status.
eras.py needs the merge-to-main committer timestamp and SHA, so add the boundary right after the branch merges.
<!-- SECTION:DESCRIPTION:END -->
