# v9.0 results: what the reviewer checks showed

> **Update, 22 December 2026:** the forecast gain over persistence reported here did not repeat on new data. See `RESULTS_FINAL_TEST.md`.

Source: `PAPER_SUMMARY_v9_0.txt` from the full-data run. No deep model was re-trained; split, test period and v8.9
hybrid numbers are unchanged. These results replace two claims in `RESULTS_v8_9_ANALYSIS.md` (sections 1 and 2 below).

## 1. A3 adds nothing measurable to the hybrid

| | Hybrid with A3 | Linear + persistence only |
|---|---|---|
| Mean skill vs persistence, 16 cells | +3.47 % | +3.74 % |
| Cells better / unclear / worse (bootstrap 95 % CI) | 8 / 8 / 0 | 8 / 8 / 0 |

A3 improves the hybrid with 95 % confidence in 0 of 16 cells (mean −0.29 %). In SONDE_3 at 60 and 120 min the interval
lies below zero: −1.24 % [−2.4, −0.1] and −3.56 % [−7.1, −0.9]. The two versions are equal in practice. The 0.27-point
difference in the mean is not a reason to call the simple one better.

A3 still supplies the width of the 95 % band (its pred_std). Whether a band without A3 works as well has not been tested.

## 2. The gain over persistence is small and not confirmed by the stricter test

- 13 of 16 cells have lower error than persistence.
- Day-block bootstrap: 8 of 16 cells better, 0 worse. These intervals have no correction for 16 comparisons.
- Diebold–Mariano on daily mean errors: 0 of 16 significant after Holm. None is below 0.05 before correction either
  (smallest p = 0.068, SONDE_3 at 60 min).

The daily gain varies about 4 times as much as its mean or more, so it is uneven between days, and 49–55 test days are too few
to settle it. Both tests must be reported. Another test should not be searched for until one gives p < 0.05.

Mean gain of the hybrid at 30 / 60 min: 6.10 / 3.81 %. Without SONDE_3: 3.06 / 1.67 %.

Wording for the paper: "The hybrid had lower RMSE than persistence in 13 of 16 sonde-horizons. Day-block bootstrap
intervals excluded zero in eight, but no difference was significant in a Diebold–Mariano test on daily mean errors."

## 3. Low-DO months, May–September 2025 (Stage 5d)

41 dips below 5 mg/L, all in SONDE_1 and SONDE_3 (control tanks). Linear model fitted on earlier data only, alarm rules
fixed in advance.

| Alarm | Horizon | Dips warned | False alarms/day | Median warning (of monthly medians) |
|---|---|---|---|---|
| 15-min trend | 30 min | 40 / 41 | 0.12 | 29 min |
| 15-min trend | 60 min | 41 / 41 | 0.31 | 65 min |
| Linear forecast < 5 | 30 min | 37 / 41 | 0.06 | 17 min |
| Linear forecast < 5 | 60 min | 38 / 41 | 0.08 | 24 min |
| DO now < 5.5 | 60 min | 27 / 41 | 0.22 | 39 min |

Mean skill of the linear model in these months: 26 / 21 / 13 / 5 % at 10 / 30 / 60 / 120 min.

Limits: dips close together are counted separately, so 41 dips are fewer than 41 independent events. The experimental
tanks had none. These months were already known to have low DO, so this is supporting evidence, not independent validation.
A3 and the hybrid could not be tested here because A3 was trained on these months.

## 4. Alarms for sudden drops (Stage 7b), threshold target <= 1 false alarm/day

| Alarm | Horizon | Caught by its own new alarm | False alarms/day in test | Alarm on, % of time |
|---|---|---|---|---|
| Drop classifier | 30 / 60 / 120 | 0.55 / 0.64 / 0.59 | 1.29 / 0.99 / 0.94 | 0.9 / 1.0 / 1.1 |
| 15-min trend | 30 / 60 / 120 | 0.51 / 0.53 / 0.53 | 1.36 / 1.06 / 1.19 | 1.4 / 1.2 / 1.3 |
| Hybrid twin | 30 / 60 / 120 | 0.65 / 0.44 / 0.36 | 3.00 / 3.18 / 4.90 | 2.8 / 4.2 / 43.5 |
| A3 | 30 / 60 / 120 | 0.20 / 0.27 / 0.19 | 4.53 / 3.61 / 2.05 | 46.6 / 53.2 / 67.9 |

Rule: false-alarm target and alarm on <= 10 % of the validation time. The 10 % limit did not transfer to the test for A3
or for the hybrid at 120 min. The drop classifier (logistic regression) is slightly ahead of the trend rule, but the
difference has no confidence interval. The 10-min horizon rests on one tank with 5 drops.

One-to-one matching lowered the trend baseline from 0.77 / 0.86 / 0.90 to 0.51 / 0.53 / 0.53: v8.9 credited one alarm to
several drops. The summary table "alarm was already on before the window" now also contains these shared alarms, so its
title is too narrow and it should not be quoted.

## 5. RMSE (mg/L) / R2 on the same test minutes

| Sonde | Min | Persistence | A3 | Linear | Linear + persistence | Hybrid (with A3) |
|---|---|---|---|---|---|---|
| SONDE_1 | 10 | 0.0497 / 0.9975 | 0.0520 / 0.9973 | 0.0550 / 0.9970 | 0.0498 / 0.9975 | 0.0502 / 0.9975 |
| SONDE_1 | 30 | 0.0940 / 0.9911 | 0.0950 / 0.9909 | 0.1066 / 0.9886 | 0.0932 / 0.9913 | 0.0922 / 0.9915 |
| SONDE_1 | 60 | 0.1489 / 0.9776 | 0.1490 / 0.9776 | 0.1733 / 0.9697 | 0.1474 / 0.9781 | 0.1462 / 0.9784 |
| SONDE_1 | 120 | 0.2328 / 0.9448 | 0.2361 / 0.9433 | 0.2626 / 0.9298 | 0.2328 / 0.9448 | 0.2361 / 0.9433 |
| SONDE_2 | 10 | 0.0379 / 0.9987 | 0.0392 / 0.9986 | 0.0375 / 0.9987 | 0.0372 / 0.9988 | 0.0370 / 0.9988 |
| SONDE_2 | 30 | 0.0698 / 0.9956 | 0.0705 / 0.9955 | 0.0712 / 0.9955 | 0.0687 / 0.9958 | 0.0679 / 0.9959 |
| SONDE_2 | 60 | 0.1079 / 0.9895 | 0.1082 / 0.9895 | 0.1106 / 0.9890 | 0.1059 / 0.9899 | 0.1057 / 0.9900 |
| SONDE_2 | 120 | 0.1663 / 0.9751 | 0.1688 / 0.9744 | 0.1675 / 0.9748 | 0.1649 / 0.9755 | 0.1688 / 0.9744 |
| SONDE_3 | 10 | 0.0339 / 0.9993 | 0.0333 / 0.9994 | 0.0295 / 0.9995 | 0.0297 / 0.9995 | 0.0298 / 0.9995 |
| SONDE_3 | 30 | 0.0815 / 0.9962 | 0.0805 / 0.9963 | 0.0679 / 0.9973 | 0.0688 / 0.9973 | 0.0691 / 0.9972 |
| SONDE_3 | 60 | 0.1447 / 0.9879 | 0.1443 / 0.9880 | 0.1275 / 0.9906 | 0.1283 / 0.9905 | 0.1299 / 0.9903 |
| SONDE_3 | 120 | 0.2427 / 0.9660 | 0.2490 / 0.9643 | 0.2252 / 0.9708 | 0.2311 / 0.9692 | 0.2394 / 0.9670 |
| SONDE_4 | 10 | 0.0244 / 0.9997 | 0.0246 / 0.9997 | 0.0239 / 0.9997 | 0.0239 / 0.9997 | 0.0239 / 0.9997 |
| SONDE_4 | 30 | 0.0476 / 0.9988 | 0.0473 / 0.9989 | 0.0441 / 0.9990 | 0.0454 / 0.9989 | 0.0454 / 0.9989 |
| SONDE_4 | 60 | 0.0802 / 0.9967 | 0.0791 / 0.9968 | 0.0756 / 0.9971 | 0.0793 / 0.9968 | 0.0792 / 0.9968 |
| SONDE_4 | 120 | 0.1320 / 0.9910 | 0.1303 / 0.9913 | 0.1294 / 0.9914 | 0.1315 / 0.9911 | 0.1298 / 0.9913 |

R2 is above 0.94 everywhere, persistence included, so it says little here. Compare RMSE and skill.
