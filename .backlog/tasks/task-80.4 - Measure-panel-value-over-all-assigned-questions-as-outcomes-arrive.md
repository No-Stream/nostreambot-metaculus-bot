---
id: TASK-80.4
title: Measure panel value over all assigned questions as outcomes arrive
status: To Do
assignee: []
created_date: '2026-12-12 05:31'
labels:
  - analysis
  - aggregation
dependencies:
  - TASK-80.2
parent_task_id: TASK-80
priority: medium
type: task
ordinal: 108000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow the prospective cohort. Use the actual aggregate each arm would have published under the deployed rules, including surviving single members and fallbacks. Tabulate paired publication success for all assignments, distinguishing unresolved outcomes, deadline failures and unavailable predictions. When both forecasts exist, measure paired spot peer differences through the maintained scoring helpers. Never score a missed publication as zero. Show how valuable the missing forecasts would have to be to reverse the conclusion.

Separate platforms, configuration eras and archive source classes. Respect the maintained exclusions and question ID mapping. Account for event clustering, including multiple forecasts of one event. Interpret early quality and timing evidence separately from noisy delayed scores.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Report assigned, publishable, resolved and common-publication denominators with uncertainty and the missing-forecast sensitivity analysis. State when forecast value remains unresolved.
- [ ] #2 Deliver inspectable results in the existing analysis workflow with a figure or notebook and raw case checks. Explain whether the design isolates protocol effects or only estimates a joint change.
<!-- AC:END -->
