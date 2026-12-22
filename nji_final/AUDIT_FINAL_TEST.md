# Leakage and method audit of the final test (22 December 2026)

Audited: `NJI_FINAL_TEST_NEWDATA.ipynb`, the notebook that gave the final result. It was not changed.

## 1. Leakage experiment
On synthetic data with the same file format, all water-quality readings after one moment in the test period (29 December 2025 12:00) were
changed: DO by about 2.4 mg/L, temperature +6 °C, pH −1.5, salinity −20 %. The complete notebook then ran again with shortened
training. If anything before that moment had used later data, it would have changed.

**Result: no leakage found.** Up to the changed moment everything is identical:

| Checked | Values compared | Largest difference |
|---|---|---|
| Forecasts of A0–A3, persistence, linear, XGBoost, RF, hybrid, Simple DT | 194,784 rows per model file | 0.00000000000001 mg/L (rounding) |
| All 95 % bands (Stages 1a, 4, 5c, 5e) | 194,784 rows per file | 0.00000000000001 mg/L (rounding) |
| Validation forecasts, training history, hyperparameters | all | 0 |
| Blend weights, band calibration, alarm thresholds | all | 0 |

After that moment the forecasts change by 2.25 mg/L on average, so the changed data did reach the models.

This test covers the code. It cannot see choices made by people after looking at results, see M9.

## 2. Step by step

| Step | What could leak | What the code does | Verdict |
|---|---|---|---|
| Raw data to 1 minute | later readings in a minute | median of the minute, labelled with the END of the minute | clean |
| Outage zeros, missing values | filling from the future | set to missing, no interpolation, no backward fill | clean |
| Frozen-sensor mask | looking ahead to detect it | trailing 120-min window only | clean |
| Split | random or overlapping windows | by time; 120 min left out before validation and before the test | clean |
| Scaling, filling values for the deep models | test statistics | mean, SD and median from training rows only | clean |
| Input windows | values after the forecast time | minutes t−59 to t only | clean |
| Classical inputs | future lags | past differences (1–60 min) and values at t | clean |
| Hyperparameters | chosen on the test | chosen on validation | clean |
| Early stopping, learning rate | test loss | validation loss | clean |
| Blend weights | test error | validation error | clean |
| 95 % band | errors not yet known | an error counts only after its target time t+h | clean |
| Alarm thresholds | test quantiles | validation (Stages 6–8) or fixed beforehand (5 mg/L) | clean |
| Saved targets | shifted time | equal to the raw data at t+h in all 16 cells | clean |
| Lab chemistry (table 07) | neighbouring days in training | 5-fold by day, so the days before and after a test day are in training | **not clean: do not use in the paper** |

Two notes. A test origin needs 120 minutes of continuous data after it. That selects which minutes are scored and gives the
models no information. Table 07 has nothing to do with the DO forecasts.

## 3. Methodological issues

| # | Issue | Why it matters | What to do |
|---|---|---|---|
| M1 | **The deep models never trained on January–July 2026.** After tuning, the linear, XGBoost and RF models were refitted on training + validation data. A0–A3 were not. | Unequal treatment. The deep models were 7 months older when the test started. A reviewer can say the comparison is unfair to them. | Say it in the methods. Checked in `SENSITIVITY_50_EPOCHS.ipynb` (A3 refit). |
| M2 | **Validation is used several times**: hyperparameters, early stopping, blend weights, start of the band. | A3's validation error is a little too good, so the blend can trust A3 too much. In the final test A3 got a weight of up to 0.80. | State it. The Simple DT does not have this problem. |
| M3 | **One training per deep model** (seed 42). | The order of A0–A3 can change by chance. | No claims about which deep model is best, or about single model parts. |
| M4 | **Small hyperparameter search**: 3 settings per deep model, 5 epochs, 60,000 of 407,188 windows. | Fine for a baseline, weak for the claim "optimised". | Write "limited search". All three A3 settings are trained at full length in the new notebook. |
| M5 | **Absolute levels as inputs** (temperature, salinity, pH, DO), without a limit for values outside the training range. | Fits the constant offset of A3 since October 2026. Not proven to be the cause. | Limitation and future work. Do not change it and test again on these data. |
| M6 | **The graph has no connections.** The four tanks are independent, so each tank only sees itself. | A1 against A0 tests extra layers, not graph learning. | Say so, and make no claim about graph learning. |
| M7 | **The physics term is weak.** Without flow and equipment data it holds only oxygen deficit and a constant consumption. | "Physics-guided" promises more than it does. | Describe it as a small penalty for unrealistic oxygen balance. |
| M8 | **"Digital twin"**: the system watches and warns. It controls nothing. | Reviewers may object to the name. | Use "monitoring digital twin" or "digital shadow". |
| M9 | **The new data have now been seen.** The planned test ran once and is valid. | Every later model tested on them is exploratory. | Keep the planned answers as the main result. |
| M10 | **No DO below 5 mg/L in the new data.** | The alarm is not tested on new data. | Report the 2025 result with this limit. |
| M11 | **One farm, four tanks.** | No proof for other farms. | Limitation. |
| M12 | **pH of S1 and S3 varies much more than in training.** | Possible sensor fault. | Ask the farm; see `LAST_CHECK.ipynb`. |
| M13 | **The band learned only from forecasts whose next 120 minutes were complete** (the last 2 hours before each gap were left out). | No future DO value is used, but a live system cannot know that a gap is coming. | Corrected in `FINAL_BEST_DT.ipynb`: the band learns from every error already known, and coverage is also given for all valid minutes. |

M1 and M5 concern the deep models only. They do not touch the comparison of the simple model with persistence or the band
without A3.

Correction for the paper text: in this version drops are **not** weighted more in the loss (`DROP_LOSS_WEIGHT = 1.0`). A0 and A1 use
the plain mean squared error, A2 adds the small physics term, A3 uses the Gaussian negative log-likelihood plus the physics term.

## 4. Training length
The final test allowed 20 epochs and stopped after 4 epochs without a better validation loss. The best epoch is always the one
that is kept. Three earlier full runs on the real data have complete training logs. Best epoch / epochs run:

| Run | A0 | A1 | A2 | A3 |
|---|---|---|---|---|
| 10 December 2026 | 11 / 15 | 4 / 8 | 9 / 13 | 1 / 5 |
| 16 December 2026 | 3 / 7 | 1 / 5 | 5 / 9 | 1 / 5 |
| 17 December 2026 | 7 / 11 | 1 / 5 | 2 / 6 | 3 / 7 |

None of the 12 trainings reached the limit of 20. Every one was stopped because validation no longer improved, while the training
loss kept falling. In the last A3 run it fell from −2.20 (epoch 3) to −2.46 (epoch 7) and validation went from −2.46 up to −2.31.
That is overfitting. A higher epoch limit is therefore not expected to help. A best epoch of 1 points the other way: a lower
learning rate or stronger regularisation would be the thing to try on future data.

The training of the final test itself is in `08_deep_training_history.csv` on the user's PC. Step 0 of the new notebook prints it.

`SENSITIVITY_50_EPOCHS.ipynb` trains up to 50 epochs and stops after 10 without improvement. Rules, fixed before it runs:
1. Only the training length changes. A3 is also trained with its two other hyperparameter settings, and once more on training +
   validation data (M1).
2. The A3 setting is chosen by validation loss only.
3. All runs are reported, also if they look better or worse than the final test.
4. The planned answers Q1–Q4 stay the main result. If a run beats persistence here, that is a hint for a future test on data
   after 14 December 2026, not a finding.
