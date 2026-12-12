---
id: TASK-77
title: Test whether the research agent can count dated rows in downloaded archives
status: Done
assignee: []
created_date: '2026-12-11 23:27'
updated_date: '2026-12-12 05:32'
labels:
  - research
dependencies: []
priority: medium
ordinal: 93000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
December 11, 2026. Replay the two Swiss drought captures offline through the current research tools. On question 46422 the October file parsed, but all three forecasts cited unverified visual counts of 12 and 8. The table had zero of 38 regional medians at level 5 for each of the weeks starting November 2 and 9. On question 46570 the November file still exceeds the current parser's extracted character limit. Test access to the requested table within existing time and size limits. Distinguish blank rows from zeros and regional medians from a forecast of the national count. Check other archived questions before changing production. The two cases share a source and do not estimate score gains. Private receipts are in scratch/residual_2026-12-11/dissent/swiss.csv and swiss_light.png.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Offline replay on December 11 with the current research harness and scripted model decisions. All three routes (fetch, fetch with a member, read_document with a member) delivered the October counts and all 152 supporting values to both findings and peer transcript. All three failed on November before Python received a file. The parser exhausted its 2,000,000-character budget on weekly_current_stations.csv before reaching weekly_forecast_regions.csv, which needs only 37,444 characters. The prompt already asks for computed counts. The remaining investigation is selective archive access within existing bounds and its relevance beyond this case. Receipts and probe in scratch/residual_2026-12-11/dissent/harness/PLAN.md.

December 11 follow-up. The selective parser prototype read the requested table under the existing limits. A third question (47020) had the same failure on November 29. With the original ZIP available to Python, the prototype distinguished a blank November 23 observation week from two regional forecast medians at level 4 or higher, with the last forecast on December 14 for a January 1 target. Only two of 5,357 source captures were refusals of this particular Swiss CSV archive, out of 11 extracted-character refusals overall. Keep the archive case as a regression test and consider workbook sheet selection separately. Receipts in scratch/residual_2026-12-11/dissent/harness/third.json and archives/.
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Offline investigation completed December 11, 2026. The selective prototype accessed all three Swiss inputs and distinguished missing observations from forecast values. The production work and regression checks are tracked in tasks 79.2, 79.3 and 79.8. Agent choices and scores remain unmeasured.
<!-- SECTION:FINAL_SUMMARY:END -->
