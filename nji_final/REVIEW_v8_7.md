# NJI WQ16 v8.7 — complete weakness review

This file lists every weakness found in the reviews up to 18 Dec 2026. For each one it gives the status in the v8.7 notebook and what the paper should say about it. The status takes one of three values:

- **Fixed in code**: the notebook now handles it, and a rerun gives the corrected number.
- **Reported, not fixable by code**: a limit of the data or the design. The notebook measures it, and the paper must state it.
- **Needs new data**: only more data can remove it.

No version of the code can turn a data limit into a strength. The goal of v8.7 is that each claim in the paper matches what the data can support, so a reviewer finds the limits stated by you first.

## A. Data

| # | Weakness | Status | What the notebook does | What the paper says |
|---|---|---|---|---|
| A1 | PLC outage (11 Feb – 24 Jun 2026) written as zeros | Fixed in code | Step 0b rebuilds each minute from the raw ~10-second readings and removes zeros before the median. Nothing is filled. Forecast windows never cross a gap. | "Minutes without a valid raw reading were left missing; no interpolation was used." |
| A2 | Old 1-minute file labelled minutes by their start (59 s look-ahead) | Fixed in code | Each minute is labelled by its end time. | Same sentence as A1. |
| A3 | Frozen DO sensor | Fixed in code | DO readings unchanged for 120 min are masked. | Give the 120-minute rule in the methods. |
| A4 | Test period mixes data before and after the outage | Fixed in code (reported separately) | Stage 4 and Stage 5b report coverage and skill before and after the outage. | Report both periods. If they differ, say the system changed after the restart. |
| A5 | Single farm, one experiment | Reported, not fixable | — | State it in the limitations. |

## B. DO forecasting

| # | Weakness | Status | What the notebook does | What the paper says |
|---|---|---|---|---|
| B1 | PG-GMamba-DT (A3) is no better than persistence (skill −4.7 % to +1.7 % in the real run) | Reported, not fixable by code | Stage 5b mixes each model with persistence (weight chosen on validation) and now gives a 95 % confidence interval from a day-block bootstrap. | Do not claim better point accuracy. At 1-minute resolution, persistence is hard to beat for 10–120 min. The contribution is the uncertainty-aware warning and fault detection (B4, B5). |
| B2 | Negative training loss for A3 | Not a weakness | A3 uses the Gaussian negative log-likelihood, which is negative when the predicted spread is small. | One sentence in the methods: A3 is trained with Gaussian NLL; A0–A2 with MSE; losses are not comparable, RMSE is. |
| B3 | Graph models assume independent tanks (identity graph) | Reported, not fixable by code | Stage 1a prints the graph source `VERIFIED_PHYSICAL_INDEPENDENT_TANKS`. | Do not claim learned interaction between tanks. Any difference between A1/A2 and A0 comes from model size and structure, not from a graph. Consider describing A1–A3 as multi-sonde models. |
| B4 | Physics guidance is limited (DO saturation and deficit only) | Reported | `physics_lambda` is tuned on validation (often 0.05–0.1). | Describe it as a weak physical prior, not a process model. |

## C. Uncertainty

| # | Weakness | Status | What the notebook does | What the paper says |
|---|---|---|---|---|
| C1 | Conformal band covers 88.4 % instead of 95 % (SONDE_4 ~83 %) | Fixed in code as far as the data allow | Stage 4 recalibrates the band online with delayed feedback (no look-ahead). It prints one line `>>> REPORT THIS` with the mean coverage of the band actually used, and the coverage before and after the outage. | Report the Stage 4 number. If it is still below 0.95, say so and give the worst tank and horizon. |

## D. Early warning

| # | Weakness | Status | What the notebook does | What the paper says |
|---|---|---|---|---|
| D1 | False-alarm rate was 100 % (probability rounded to 0) | Fixed in v8.3 | Alarm scores use z-values. | — |
| D2 | Thresholds tuned on the test set | Fixed in v8 | Every threshold comes from validation. | "All alarm thresholds were set on the validation period and applied once to the test period." |
| D3 | Tied scores pushed the false-alarm rate above the target | Fixed in v8.6 | Strict threshold when many scores are equal. | — |
| D4 | A correct warning was counted as a miss (alarm timing) | Fixed in v8.6 | An alarm before the fall is reached counts as caught. Median warning time is printed. | Report detection at ≤ 1 and ≤ 3 false alarms per day, and the warning time. |
| D5 | Very few drop episodes at 10–60 min | Reported | Rows with fewer than 30 event minutes (Section 3) or 5 episodes (Stage 7b) are left out of the headline, and the counts are printed. | Report results only at the horizons with enough events (mainly 60 and 120 min). |
| D6 | Weak for SONDE_3 and SONDE_4 | Reported | — | State that the warning works for SONDE_1 and SONDE_2 only. |

## E. Sensor faults

| # | Weakness | Status | What the notebook does | What the paper says |
|---|---|---|---|---|
| E1 | Faults are injected (synthetic), not recorded faults | Reported | Stage 8 injects dropout, stuck, offset and ramp faults. | Say "synthetic fault injection". Report the false alarms on clean data (about 6 per day per tank in the last run). |

## F. Lab chemistry and treatment

| # | Weakness | Status | What the notebook does | What the paper says |
|---|---|---|---|---|
| F1 | Lab files have only the date, no clock time | Fixed in code (leak-free default) | Stage 1a-2 uses PLC readings only before the sampling day starts (`LAB_SAMPLE_TIME = "00:00"`). If the real sampling time is known, set it. | "Sensor features were computed from the 1, 6, 12 and 24 hours before sampling." |
| F2 | Same-day PLC median used readings taken after the sample | Fixed in code | As F1. | — |
| F3 | Every lab sample got the PLC data of all four sondes | Fixed in code | Each group uses its own sondes. They are found from lab water temperature vs sonde temperature, and the table is printed so you can confirm it against the real tank layout. | Name the sondes of each group. |
| F4 | Only 34 sampling days; the 4 rows per group-day are not independent | Reported, needs new data | The 4 rows of a group-day are averaged. Cross-validation holds out whole days (both groups together). | Effective sample size = 34 days × 2 groups. |
| F5 | The date alone predicted TAN, nitrate and CO2 as well as the sensors | Tested properly in v8.7 | Compares date-only, sensors-only and date + sensors, in leave-one-day-out and in 5-block cross-validation. | If date + sensors does not beat date alone, report it: the chemistry changed slowly over the experiment and the PLC sensors did not add information with 34 days. This is an honest negative result. |
| F6 | CO2 may be calculated from pH (circular prediction) | Open question | — | If CO2 is calculated, do not present it as predicted from sensors. |
| F7 | Experimental water was 1.5 °C warmer than control | Reported, not fixable | Stage 10 compares the groups at matched temperature. | Treatment and temperature are partly confounded. Present the temperature-matched result as the main one. |

## G. Evaluation design

| # | Weakness | Status | What the notebook does | What the paper says |
|---|---|---|---|---|
| G1 | The test period was looked at many times during development | Needs new data | `FIXED_TEST_START` in Step 0b evaluates once on new data that nobody has seen. | Until new PLC data after 20 Jul 2026 exist, call the test period a "hold-out period". If new data come, set `FIXED_TEST_START` and run once, without changing any setting. |
| G2 | Differences of 1–3 % presented as gains | Fixed in code | Stage 5 flags differences under 3 %. Stage 5b gives 95 % confidence intervals. | Claim a gain only where the interval is above 0. |

## What v8.7 changed

1. Stage 1a-2 rebuilt (F1–F5).
2. Sections 2 and 3 run only once, in Stage 1a-2 and Stage 1a-3.
3. Stage 5b adds 95 % confidence intervals (G2).
4. Stage 13 writes all paper numbers into `FINAL_RESULTS_V4/PAPER_SUMMARY_v8_7.txt`.

Earlier fixes (v8.1–v8.6) are listed in the first cell of the notebook.
