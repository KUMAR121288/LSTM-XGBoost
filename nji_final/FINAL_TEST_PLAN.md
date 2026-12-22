# Plan for the final test on new data

Fixed on 22 December 2026, before any model was run on the new data. The Git history shows the date.

## Data
- Training and validation: old PLC data, 1 March 2025 to 20 July 2026. This includes the old test period, which was
  reviewed many times and is no longer used as a test.
- Final test: 108 new daily files, 12 August to 14 December 2026. 20 November to 4 December and 12–13 December are missing.
- Known about the new data when this plan was written: file names, column names, rows per day, first and last time per day,
  and the share of DO readings above zero. No DO level, plot, error or alarm result had been seen.
- 21 July to 11 August 2026 is not available.

## What is frozen
Model code, features, search grids, EPOCHS = 20, PATIENCE = 4, band method, alarm rules and threshold rules are those of
notebook v9.1. The models are fitted again on the old data only. Weights, ridge alpha, alarm thresholds and the choice of
band come from validation. The new data choose nothing.

These choices were made after the old test had been seen. The new data are what makes this test independent.

## Planned questions (Stage 5f, table 21)

| | Question | Loss |
|---|---|---|
| Q1 (main) | Is linear + persistence better than persistence? | squared error |
| Q2 | Does A3 improve the hybrid (with A3 vs linear + persistence)? | squared error |
| Q3 | Is A3 alone better than persistence? | squared error |
| Q4 | Is the 95 % band without A3 as good as the band with A3's width? | interval score |

One pooled test per horizon (10, 30, 60, 120 min), all four sondes together with equal weight: loss divided by the
persistence error of that sonde and horizon on validation, averaged per day, Diebold–Mariano test on the daily values
(Newey–West lag 1, small-sample factor), Holm correction over the 4 horizons of each question.

"Better" or "worse" is claimed only when the Holm p-value is below 0.05 and the day-bootstrap 95 % interval excludes zero.
Everything else is reported as "not proven". The pooled test is new. It replaces no result: the 16 single
sonde-horizon results are reported next to it, for all four horizons and all four sondes.

## Also reported
- Coverage of the 95 % bands. Target 0.95; a mean between 0.93 and 0.97 counts as kept.
- Low DO (below 5 mg/L for at least 10 min): main rule = 15-min trend alarm, 60-min horizon. Share of first dips warned
  (no other dip in the 6 hours before), false alarms per day, warning time. With fewer than 10 first dips the result is
  only described. With none, the alarm is "not tested".
- Sudden drops: drop classifier vs trend rule (Stage 7b), without a claim of a significant difference.

## Rules
1. No setting is changed after the results are seen.
2. Every start is written to `FINAL_TEST_RUN_LOG.txt`. A restart after a crash is allowed and is reported.
3. All results go into the paper, also when the answer is "not proven" or "worse".

## Change 1 — 22 December 2026
Written before any final-test result had been shared in this project.

- Alarms for sudden drops (a fall of at least 0.5 mg/L; Stages 7a and 7b and the "decline" rows of Stage 1a-3) are no longer
  part of the main paper. On the old test they found about 55–64 % of the drops at about 1 false alarm per day, which is too
  weak for a proposal. The notebook still computes them. They are reported in one sentence or in the supplement.
- The early-warning part of the paper is the low-DO warning only (DO below 5 mg/L for at least 10 min), with the main rule
  given above: 15-min trend alarm, 60-min horizon.
- Q1–Q4, the tests, the models and the notebook are unchanged.

## Addendum — 22 December 2026, after the final result was known
The final test ran once (22 December 2026, 13:52 KST) and is closed. Its answers are in `RESULTS_FINAL_TEST.md` and stay the
main result. Everything below is exploratory and is labelled so in the paper.

- `AFTER_TEST_CHECK.ipynb`, `LAST_CHECK.ipynb`: explain the errors, no training.
- `SENSITIVITY_50_EPOCHS.ipynb`: does longer training change the conclusion about the deep models? Up to 50 epochs, stop after
  10 epochs without a better validation loss. A3 with its three hyperparameter settings, chosen by validation loss only; A0–A2
  with their selected setting; the chosen A3 once more on training + validation data. All runs are reported.
- A run that beats persistence there is a hint for a future test on data after 14 December 2026, not a finding.
- `FINAL_BEST_DT.ipynb`: the simplest twin that the results support (persistence, the band that widens with recent DO movement,
  the low-DO alarm of this plan, a sensor check), without training. The combination was chosen after the new data had been seen.
  The alarm rule is unchanged. Its band numbers replace those of `AFTER_TEST_CHECK.ipynb` in the paper (audit, M13).
