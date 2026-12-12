---
id: TASK-85
title: >-
  Give queued Python calls their execution time and release the image lock
  before decoding
status: To Do
assignee: []
created_date: '2026-12-12 18:18'
labels:
  - research
  - timing
dependencies: []
priority: high
type: bug
ordinal: 113000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. metaculus_bot/research/agentic/loop.py:106 starts wait_for before python_tool.py:37 acquires the shared lock. Two calls share the same 125 second dispatch window even though each child has a 120 second execution allowance. A first call taking 60 seconds leaves about 65 for the next. image_tools.py:124–132 also holds that lock while waiting for image normalization and compares a resolved file to an unresolved root.

Keep exclusive access for writers sharing a directory and quota. Separate queue time from execution time for serialized operations, keeping the outer research and forecast deadlines authoritative. Resolve both paths, validate containment and size, and snapshot local bytes under the lock. Normalize after release. Check continuation dispatch as well as research.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Use coordinated short calls that each fit individually but exceed one dispatch window together. Both finish in order when the phase allows. A hung child still times out, and an expired phase cancels waiters without starting more children.
- [ ] #2 With normalization deliberately blocked, Python can proceed after the snapshot. A plot under a symlinked temporary root opens, an escaping path is refused and concurrent writes cannot change the captured bytes.
<!-- AC:END -->
