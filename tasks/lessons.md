# Lessons

Project-specific lessons (see `GovernanceFile.md`, rule 3). Newest first.

- **2026-12-31 — Measure how tight other people's boxes are before choosing what counts as found.** The labels in a new test set were typically
  1.43 times as long as the mine, so the usual overlap rule marked many well-placed finds as misses and even changed which side led. Rule: look at the
  boxes first, fix a rule that suits them before any detector runs, and still report the usual measure when it disagrees.
- **2026-12-27 — Settle the terms before publishing results on someone's data.** A test on a survey with no stated licence was
  written up before its owners had been asked. Rule: when a source states no terms, ask first, and keep results, pictures and positions out of commits, build titles and pull requests until the answer.
- **2026-12-27 — Three seeds show whether a data change did anything.** One retrained run was quieter on dry ground than the
  current detector and one far noisier. Alone, either would have looked like an effect of the new pictures. Rule: compare a change
  of training data over several seeds on both sides, and call it an effect only if it is larger than the spread between seeds.
- **2026-12-27 — A score that ignores false alarms cannot choose a quiet model.** The best gravel score picked the noisiest of
  the three runs. Rule: when false alarms are the goal, put empty ground of that kind in the checkpoint score.

- **2026-12-27 — A setting chosen on the test images needs other images.** Raising the second detector's cut-off to 0.30 looked
  free on the DRC images. On photos from another source it lost the gain. Rule: before recommending a setting found by looking
  at results, try it on data from a source that had no part in training or in the choice.
- **2026-12-27 — One good example is not the range.** The lens fix was built on one drone's calibration and refused another
  drone of the same model. The second photo had been on disk all along. Rule: before trusting a check that rejects input,
  run it over every real file at hand and explain each rejection.

- **2026-12-27 — A search window hides the errors it cannot contain.** Crops placed by a simple camera model cut off the
  photo corners, so the first accuracy figures were too good. In tilted photos only near targets were found, and a third of
  the 45 degree picks were stones. Rule: report how many targets in view were not scored and where they lie, and look at
  every pick, or a random sample and the worst ones, before quoting a figure.

- **2026-12-26 — Synthetic camera tags only test what I already believe.** Every position test passed while real
  mapping photos had their markers mirrored, because no made-up photo had a gimbal roll. Rule: check position code on
  original photos from each drone family, and use the ground's motion between overlapping photos as an independent
  check of heading and scale when there are no surveyed points.

- **2026-12-26 — After choosing a test subset, measure it again before running.** I planned a test
  with mines of about 43 px, the median of all photos, then kept only the photos looking down. Those were
  taken closer, most mines were over 65 px, and the result reversed once the size was right. Rule: check
  that the final subset has the property the plan relies on (size, ground, count) before scoring it.

- **2026-12-26 — Run the tests with the command CI uses.** All tests passed here with
  `python -m pytest`, then one failed on GitHub, which runs plain `pytest`: only the first puts the
  project folder on the import path. Rule: before pushing, run `pytest -q`, as `AGENTS.md` says.

- **2026-12-26 — Have the fixes from a review reviewed too, and test them with requests that fail.**
  I fixed a false "Every candidate has been reviewed" by letting only the newest list refresh count.
  When that newest request failed, the good list was thrown away and the same false message came
  back. My tests only delayed requests; none made one fail. Rule: after fixing review findings, get
  a fresh check of the fixes, and test screen code with requests that are slow, out of order, and
  failed.

- **2026-12-26 — Before blaming the data, check the model on its own training images.**
  Three runs got worse with every epoch, and I told the owner they were memorising the few mines.
  A one-minute check showed the opposite: confidence fell on the training photos too, which led to
  a fault in the library's loss that had affected every model trained so far. Rule: after any
  training run, measure confidence on training images first; if it is low there, look for a fault
  in the training, and do not pay for a longer run.

- **2026-12-26 — Enlarge the test objects and compare them with the training ones before quoting a
  score.** I told the owner a trial found 47 of 51 mines on sand it had never seen. A reviewer
  enlarged them: they were cut-outs pasted onto sand, mostly the same pictures of mines as in the
  training photos. I had already published a score on them as a real survey. Rule: before using
  any dataset as a test, view its objects at full zoom, and match them against the training objects.

- **2026-12-26 — Check a suspected artefact in a second dataset before writing it down.**
  I recorded the white dot on the Binghamton mines as a possible giveaway added by the
  photographers. It is on every PFM-1 in the DRC images too, always in the same place, so it is
  probably part of the mine; both sets come from one research group, so that is not proof. Rule:
  before calling a visual feature an artefact, look at the same object in another source,
  ideally from a different group.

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
