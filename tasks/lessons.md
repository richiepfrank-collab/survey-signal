# Lessons

Project-specific lessons (see `GovernanceFile.md`, rule 3). Newest first.

- **2026-12-26 — Check a suspected artefact in a second dataset before writing it down.**
  I recorded the white dot on the Binghamton mines as a possible giveaway added by the
  photographers. It is on every PFM-1 in the DRC images too, so it is part of the mine. Rule: before
  calling a visual feature an artefact, or designing training around removing it, look at the same
  object in another source.

- **2026-12-25 — A validation score from the training site cannot approve a model.**
  Validation AP50 reached about 75 over a three-hour run and I reported it as going well. On the
  held-out site the model then found a third of the mines, and on real drone images no butterfly
  mines. The baseline had never been scored on that validation split, and nothing from
  another site was checked until the end. Rule: before a long run, train briefly and score
  that on imagery from another site beside the baseline; choose checkpoints on a site not in
  training, never on the final test images.

- **2026-12-25 — Rehearse paid or long runs on a sample of the real data first.**
  The GPU guide had synthetic tests behind it, yet its last step would have failed on a
  missing optional dependency, and training began from a badly scaled loss nobody had
  looked at. Rule: before handing over a long or paid run, follow the written commands with
  only the packages they install, on a few real files, and read the numbers, not only the
  exit code.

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
