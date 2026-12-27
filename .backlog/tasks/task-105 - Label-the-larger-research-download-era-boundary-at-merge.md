---
id: TASK-105
title: Label the larger research download era boundary at merge
status: To Do
assignee: []
created_date: '2026-12-27 01:40'
labels:
  - operations
dependencies: []
priority: medium
ordinal: 134000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The branch raise-research-download-limit lets the research loop read official data files up to 512 MiB (it was 64 MiB), which changes production research on Mantic, so its merge is a config-era boundary. eras.py needs the merge-to-main committer timestamp and SHA. Receipt for the sizes: docs/constants.md "RESEARCH_FILE_BYTES, RESEARCH_INPUT_BYTES, ...".
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 eras.py and docs/performance_analysis.md carry the new boundary, with the merge SHA and committer timestamp
- [ ] #2 On the first live batches, read the "file not saved" lines, "Tool timed out" fetches and CLOSE_MARGIN to see how often a file still does not fit, and whether longer downloads crowd out other research
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Labelled in eras.py as larger_research_reads at 228c1c2, committer 2026-12-27T02:47:59Z. One era also covers PR #110 (1195b19, two requests per site) and PR #111 (9e3c5cc, pypdf 7.4.2). For criterion #2, compare `http=429` on the loop's fetch lines too: 46 of 2203 from 2026-12-23 to 2026-12-27, before the merge.
<!-- SECTION:NOTES:END -->
