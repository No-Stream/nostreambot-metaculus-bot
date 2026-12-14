---
id: TASK-78
title: Let research findings cite the relevant lines of Python output
status: Done
assignee: []
created_date: '2026-12-12 01:08'
updated_date: '2026-12-12 05:32'
labels:
  - research
dependencies: []
priority: medium
ordinal: 94000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
December 11, 2026. In 25 archived Metaculus agent transcripts, all 27 numbered Python excerpts occurred twice within their individual tool replies, repeating 39,005 characters. Four proposals citing two Python results exceeded the 3,000-character limit. Lake Mead (47084) and border encounters (47188) retained claims whose computed summaries appeared only after the excerpt ended. Test numbering contiguous output lines in place, linking each to the code and every input source, preserving the current budgets. Reuse the existing document offset renderer where it fits. Preserve access to output for longer programs and avoid offering document continuation to a Python tool with no such argument. In six scripted Swiss cases an offline prototype delivered the four totals once and allowed their citation in all three print orders. This does not measure model choices or score effects. Private receipts in scratch/residual_2026-12-11/dissent/harness/{spans.py,proposals.csv,rejections.csv,delivery_light.png}.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
An offline replay of the visible output for all 28 successful file-backed calculations made all 52,979 characters individually citable, up from 21,042. The revised experiment splits long lines and marks fragments. All replies fit with at least 1,076 characters to spare under the existing tool limit. Four historical replies had already been truncated. This measures coverage of the visible output, not recovered hidden content or which passages a model would actually choose. See scratch/residual_2026-12-11/dissent/harness/reflow.csv and coverage_light.png.

December 11 design proposal, pending discussion. The operator prefers a trusted researcher and very little validation. I recommend dropping the numbered excerpt approach along with the mandatory plan, typed findings and conclude protocol. Let the agent return a free-form report, preserve the transcript, and make successful downloads usable independently of preview extraction. This also covers task 77 and proposes revisiting task 74. No implementation decision yet. Private plan in scratch/residual_2026-12-11/dissent/harness/REDESIGN.md.
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Superseded December 11, 2026. Keep the measurement and retire the proposed numbered excerpt mechanism. Tasks 79.5 and 79.6 carry the actual goal forward through ordinary source context and the full visible transcript. No production implementation has shipped.
<!-- SECTION:FINAL_SUMMARY:END -->
