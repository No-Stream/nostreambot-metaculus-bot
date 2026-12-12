---
id: TASK-98
title: Require both type checkers and audit exception and import rules
status: Done
assignee: []
created_date: '2026-12-12 20:14'
updated_date: '2026-12-12 20:42'
labels:
  - ops
dependencies: []
priority: high
ordinal: 126000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The required lint job omitted ty, tests were exempt from module-level imports, and broad handlers could evade Ruff by logging. Repair the underlying types, audit every suppression and preserve the critical forecast fallback if research fails.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Run ty and basedpyright in required CI and make typecheck. Resolve diagnostics without loosening type rules or skipping files.
- [x] #2 Enforce module-level imports in tests and production. Review broad catches and restrict fallback to documented necessary boundaries.
- [x] #3 Verify build, lint, type checks, offline tests and hosted checks on a stacked PR.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Local Python 3.12 verification on the branch stacked on PR #94. The required lint job now rejects errors or warnings from either checker. The original ty run reported 279 diagnostics. Both checkers now report zero. Negative probes detected an invalid assignment and unused suppressions. Removed the blanket test import exemption and verified zero PLC0415 violations even with exemptions disabled. Ruff and the additional exception audit cover logged recoveries. Seven broad recovery sites remain for forecast continuity, including provider isolation, the optional research loop and retaining research if archive writes fail. Other broad handlers rethrow, classify retries or defer a rethrow until telemetry is recorded.

Four production assignments patch third-party functions or descriptors. Each remaining checker-specific exception identifies the precise assignment diagnostic. Negative tests exercise ten intentionally invalid calls or writes. No blanket type ignores remain. The default offline run passed 10,225 tests with 31 skips and 91% coverage. All 39 slow tests passed. Rechecked the paired model and plots after keeping the original chi-squared prior and handling models with no shared questions. Source and wheel builds, Ruff lint and format, dependency and import checks passed. The local advisory audit still reports the four orjson findings from TASK-92. No paid API calls.

The first hosted revision of PR #95 passed required lint and test plus secret scanning. Hosted Python 3.12 ran both checkers and passed 10,217 tests with 39 skips. See https://github.com/No-Stream/nostreambot-metaculus-bot/actions/runs/49023299678 . The audit reports only the same four orjson advisories. Restored direct coverage of malformed crops in test_invalid_crop_is_rejected so the tool layer cannot intercept the error first. All 44 image tests and both checkers passed locally. This brings the final count of deliberately invalid test sites to eleven.
<!-- SECTION:NOTES:END -->
