# Lessons

Project-specific lessons (see `GovernanceFile.md`, rule 3). Newest first.

- **2026-12-25 — Compare detectors at equal review effort, not equal confidence.**
  I reported that 640 px tiles found twice as many butterfly mines at confidence 0.15.
  They also made 2.6 times as many proposals; with the same number reviewed, most
  of the advantage disappeared. Rule: compare settings or models by AP or by items found within
  the top N proposals, and state the proposal count next to any recall.

- **2026-12-25 — "Not published" needs the paper read, not only the data record.**
  I concluded that the DRC field's item positions were unavailable after checking
  the Zenodo files, and had the owner email the author. The dataset's own paper
  cites the tables that hold them. Rule: before calling data unavailable, search the
  paper's methods text for the attribute ("placement", "coordinates", "table"),
  follow every table and supplement it cites, and check related records.

- **2026-12-21 — Reproduce a UI bug before describing its trigger.** The evaluation
  said the confidence slider alone made `y`/`n`/`u` hit the wrong candidate. The
  list is sorted by confidence, so filtering only trims the end and cannot shift
  indices; the real trigger was a refresh after new detections arrived. Rule:
  write the failing browser test first, then state the trigger it proves.

## Rehearse paid or long runs on a sample of the real data first

- **What happened:** the GPU guide had passed review and synthetic tests, yet its last step
  would have failed on a missing optional dependency, and training began from a badly scaled
  loss that the synthetic test never looked at.
- **Rule:** before handing over a long or paid run, follow the written commands with only
  the packages they install, on a few real files, and read the numbers as well as the exit code.
