---
id: TASK-79.8
title: Exercise the redesigned harness end to end before release
status: Done
assignee: []
created_date: '2026-12-12 05:31'
updated_date: '2026-12-12 06:21'
labels:
  - research
  - ops
  - timing
dependencies:
  - TASK-79.7
parent_task_id: TASK-79
priority: high
type: task
ordinal: 103000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the existing mocked pipeline and real handlers with network egress blocked. Verify workspace behavior before the protocol changes, then exercise the integrated flow. Check both platforms, continuation and fallback, benchmark exclusions, the short close-time path, and cancellation during a parallel batch and during Python. Inspect the exact information that reaches the researcher, each peer, public output and archived review.

Include the three Swiss captures, Lake Mead scenario title, border calculation, contradictory sources, changed inputs, large tables and unknown binaries. Also include a convincing news briefing missing a resolution clause, stale facts, sparse options, an absent base rate, a live tracker and a question needing no further search. Use synthetic or public fixtures for CI. Private captures remain local. Remove redundant code paths and document the new loop, tool surface and failure behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Unit and end-to-end tests exercise the actor-visible behavior without asserting prompt wording, a preferred sequence of calls or whether an agent made the right judgment.
- [x] #2 The repository's default offline tests, lint, format check, type check, dependency and import checks pass. Review CI including slow tests, report any audit failures and preserve all safeguards. No live smoke run or deployment is authorized.
- [x] #3 Record evidence of cleanup, complete handoff, timely fallback, current documentation and no new research spend by default. Arrange the configuration era entry using the actual merge timestamp. Evaluate model behavior separately.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The local CI command passed 10,117 tests with 31 skips and 91% coverage. All 39 slow tests passed. The package built, Ruff lint and formatting passed, basedpyright reported zero errors, deptry passed and all five import contracts passed. The dependency audit reported PYSEC-2026-4403 through PYSEC-2026-4406 for orjson 3.12.0 via AskNews with no fixed version listed. No suppression was added. Hosted CI requires a pull request. No paid calls or publication. See task 79.7 for the merge-time era entry.
<!-- SECTION:NOTES:END -->
