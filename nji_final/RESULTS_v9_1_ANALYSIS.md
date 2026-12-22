# v9.1 results: the 95 % band without A3 (old test period)

> **Update, 22 December 2026:** the forecast gain over persistence reported here did not repeat on new data. See `RESULTS_FINAL_TEST.md`.

Source: `PAPER_SUMMARY_v9_1.txt`, section 3g. Same forecast (linear + persistence), same test minutes, same 7-day
recalibration. Only the width signal differs. Validation chose the band that widens with recent DO movement in all 16 cells.

| Mean over 4 sondes | 10 min | 30 min | 60 min | 120 min |
|---|---|---|---|---|
| Coverage, width from A3 | 0.950 | 0.950 | 0.953 | 0.953 |
| Coverage, without A3 | 0.948 | 0.950 | 0.950 | 0.949 |
| Width (mg/L), width from A3 | 0.085 | 0.170 | 0.306 | 0.568 |
| Width (mg/L), without A3 | 0.086 | 0.141 | 0.241 | 0.480 |
| Interval score, width from A3 | 0.142 | 0.317 | 0.574 | 1.052 |
| Interval score, without A3 (lower = better) | 0.129 | 0.266 | 0.494 | 0.951 |

- Against A3's width: day-bootstrap interval better in 12 of 16 cells, unclear in 4, worse in 0. Diebold–Mariano with
  Holm: 0 of 16 (smallest p = 0.095). Reading: no evidence that A3 is needed for the band; that the simple band is
  better is likely but not confirmed by the stricter test.
- Linear + persistence against persistence, point forecast: bootstrap 8 / 8 / 0, Diebold–Mariano 0 of 16.
- Limit: when DO changes fast, the band without A3 covers only 40–75 % of the values (mean 60 % over the 16 cells), and
  A3's band is not better there. The 95 % holds for all minutes together, not for the fast ones.
- This is the old, often reviewed test period. The final answer comes from the new data (`FINAL_TEST_PLAN.md`).

## The plan for the new data was checked and not changed
Both tests ask about the same losses, but a few days carry most of the loss, so the Diebold–Mariano test finds small gains
only rarely. A simulation with 100 days and such uneven losses gave, for the planned pooled rule before Holm: a 20 % lower
loss is found in 86–99 % of runs, 10 % lower in 42–70 %, 5 % lower in 16–29 %. A test on daily log ratios found slightly
more (10 % lower: 55–75 %) but gave more false "better" answers (up to 10 % instead of 6 %), so the plan stays as fixed.
A squared-error loss that is 10 % lower equals an RMSE gain of about 5 %.
