---
id: TASK-79
title: >-
  Give the researcher a working directory and share the full research
  conversation
status: Done
assignee: []
created_date: '2026-12-12 05:29'
updated_date: '2026-12-12 06:21'
labels:
  - research
  - code-quality
dependencies: []
references:
  - scratch/residual_2026-12-11/dissent/harness/REDESIGN.md
priority: high
type: feature
ordinal: 95000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
December 11, 2026. Give one researcher the exact question, as-of briefing, ordinary tools, workspace and remaining budget. Let it decide what to investigate and when to stop. Trust its report. Give each forecaster the entire visible investigation before eliciting the final personal forecasts. Follow decisions 41 and 45. Keep providers, roster, forecast formats, aggregation and publication policy fixed.

In 25 archived Metaculus sessions, 66 of 241 tool-using turns involved only planning, recording findings or concluding. Some wrote useful analysis. The harness rejected 17 intermediate and three final proposals. Two Swiss ZIPs downloaded successfully but never reached Python. These observations motivate simplification and establish no score or cost gain. The private December 11 plan, review responses and measurements are in scratch/residual_2026-12-11/dissent/harness/. The tickets contain the working specification.

Start from merged main on a fresh implementation branch. Work test-first in small commits. Prove file access independently, retire the reporting protocol and verify every recipient. Keep one maintained production path. Separate evaluation from release. This plan authorizes neither live forecasts nor paid experiments.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The implementation children pass on both platforms, including interrupted sessions and the single-forecaster route.
- [x] #2 A researcher can use a file larger than context, change its mind and finish in ordinary prose without registering evidence. Every peer receives the same complete visible research record.
- [x] #3 Offline verification, documentation and historical compatibility are complete. The follow-up analysis has its own tickets and spending decisions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Work through tasks 79.1 to 79.8. Start task 80.1 alongside the workspace work so the comparison can be designed before the old protocol disappears. There is no dependency on a paid experiment or a target number of resolutions. The researcher records an initial forecast privately on turn one and makes a fresh private forecast in the continuation. Neither forecast goes to peers. Share all intervening research.

Implemented on research-harness-plan. Tasks 79.1 through 79.8 record offline verification. The paired forecast comparison measures change after the initial briefing, including further reasoning. It does not establish a causal research effect. Task 80 remains separate.
<!-- SECTION:NOTES:END -->
