---
id: TASK-86
title: Remove abandoned Python output and report file size exhaustion accurately
status: Done
assignee: []
created_date: '2026-12-12 18:18'
updated_date: '2026-12-12 19:40'
labels:
  - research
dependencies: []
priority: medium
type: bug
ordinal: 114000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. metaculus_bot/research/agentic/python_tool.py:73–93 skips output cleanup when _supervise propagates cancellation after stopping the child. A continuation inherits the charged output file without ever receiving a path. The exit check also misses the case where a work file uses the exact remaining space, stdout is empty and the child terminates from SIGXFSZ.

Clean up undisclosed output after the writer is stopped, preserving cancellation and any previously returned output. Identify actual file size limit failures using the child result and quota evidence. A successful write that exactly fits need not be treated as a failure.

A cancelled real child left outputs/1.txt behind. The kernel still enforced a 65,536 byte file limit in a separate check. Verify the signal-specific reporting case with a child that actually terminates from SIGXFSZ. Do not relax quota enforcement or lengthen the polling interval without measuring both overhead and temporary overage.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cancel after output is written. The child is reaped, the lock is free, abandoned output no longer counts and a subsequent call can still read earlier saved files.
- [x] #2 Cover a work-file limit failure with no stdout, stdout exhaustion, an unrelated nonzero exit and a successful exact fit. Verify the failure category and file availability without pinning prose.
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Cancelled runs remove undisclosed output after the child exits. Signal and remaining-space evidence identify file size failures while successful exact fits remain valid. tests/test_agentic_python_tool.py covers both output paths, cancellation and recovery. The existing quota polling interval is unchanged.
<!-- SECTION:FINAL_SUMMARY:END -->
