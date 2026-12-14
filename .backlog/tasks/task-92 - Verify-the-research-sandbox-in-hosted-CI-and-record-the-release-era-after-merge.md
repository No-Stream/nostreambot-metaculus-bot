---
id: TASK-92
title: >-
  Verify the research sandbox in hosted CI and record the release era after
  merge
status: In Progress
assignee: []
created_date: '2026-12-12 18:20'
updated_date: '2026-12-12 20:14'
labels:
  - research
  - ops
dependencies: []
priority: high
type: task
ordinal: 120000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. Follow up TASK-79.7 and TASK-79.8. On 2026-12-12, gh run list and gh pr list for research-harness-plan returned empty lists. .github/workflows/ci.yaml:4–6 triggers on pull requests and main pushes. Hosted tests use ubuntu-latest and Python 3.12. The local environment uses 3.13. metaculus_bot/research/agentic/python_runner.py:15 requires Landlock ABI 3 or newer and seccomp.

Before merge, inspect CI on the reviewed pull request revision once authorized. Verify the actual sandbox tests ran. If runtime library access fails, check sysconfig paths for that interpreter before changing permissions. The installed Landlock Ruleset.allow already iterates over paths, so an empty glob alone needs no special case. Keep isolation mandatory. After merge use the actual main committer time for the era boundary. No live probe, publication or merge is authorized by this task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Record hosted run links and results, including the real Python, download, session and continuation suites. Resolve actual runner failures without skipping isolation or weakening access controls. Review outstanding audit and slow-test results.
- [ ] #2 After merge add the research release boundary to metaculus_bot/performance_analysis/eras.py and its git boundary test. Verify the preceding roster boundary for PR #93 stays distinct and records on each side are assigned correctly.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-12 local verification on Linux with Python 3.12.11. The CI pytest command passed 10,207 tests with 31 skips and 91% coverage. The separate slow suite reported 39 passes. The real sandbox, download, session, continuation and mocked probe tests ran. Source and wheel builds, Ruff lint and format, basedpyright, deptry and all five import contracts passed. Advisory ty reported 279 diagnostics compared with 287 on the parent tree.

The dependency audit still reports PYSEC-2026-4403 through PYSEC-2026-4406 for orjson 3.12.0 via AskNews, with no fixed version listed. Check for a patched release and rerun the audit before merge. No suppression was added. The hosted branch run list is empty. Record the pull request checks when available and add the era boundary only from the actual main merge. No publication, paid probe or merge was performed.

PR #94, hosted Python 3.12. Required lint and test passed (10,199 passed, 39 skipped, 13 warnings). Coverage included python_tool (92%), workspace and loop (95% each) in https://github.com/No-Stream/nostreambot-metaculus-bot/actions/runs/49020023182/job/150779172895 . Slow suite passed in https://github.com/No-Stream/nostreambot-metaculus-bot/actions/runs/49020023236 . Secret scan passed. The advisory audit still flags four orjson findings (PYSEC-2026-4403 through 4406). No merge yet.
<!-- SECTION:NOTES:END -->
