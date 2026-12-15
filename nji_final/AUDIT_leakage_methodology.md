# Leakage and methodology audit — DO digital-twin study (fresh run, 10 Dec 2026)

Source audited: `NJI_FINAL_fresh_run.ipynb` with its saved outputs (Stage 1 run time 175.5 min, results in `FINAL_RESULTS_V4`).
Stages 1–7b and 11 ran. **Stages 8, 9 and 10 have no output: they were never run**, so Fig. 4 (soft sensor) and Fig. 6 (treatment) were drawn from Stage 1 tables only.

Data and split (from the Stage 1 log): PLC data 2025-03-01 → 2026-07-20, 1-min.
Train = 2025-03 → 2025-11-19, validation = 2025-11-19 → 2026-01-15 (8 weeks, winter), locked test = 2026-01-15 → 2026-07-20.

---

## 1. Verdict

The core forecasting pipeline is clean. The split is chronological and purged by the longest horizon. Scaling uses training rows only. Conformal calibration uses validation only, and targets line up exactly with time *t + h* (alignment check = 1.00).

The leakage sits in the parts built **around** that pipeline:

- one feature set that looks into the future (classical models),
- evaluation thresholds computed on the test data,
- cross-validation of the lab chemistry that lets neighbouring days into training,
- repeated runs compared on the same test period.

None of these changes the main forecasting conclusion, which was already negative: no learned model beats persistence. The audit checks (run 15 Dec 2026 on the real data) show the future-feature leak (A1) did **not** inflate any score. Three claims the paper currently makes do fall, though:

1. the chemistry risk flag (Fig. 4): the sampling date alone predicts it as well as the sensors do (A5);
2. low-DO early warning: validation and test contain **no** DO < 5 mg/L episodes at all (B3);
3. the low-DO alarm table (Stage 6): its threshold comes from the test data and its design is not an early warning (A2, B8).

---

## 2. Findings

Severity: **High** = a paper claim is wrong or unsupported as written; **Medium** = the number is biased or the method must be disclosed; **Low** = minor or cosmetic.

### A. Data leakage (information the model or the evaluation should not have had)

| # | Where | What happens | Evidence | Severity |
|---|---|---|---|---|
| A1 | Stage 1, classical models (`build_research_delta_table`, `_future_mean_action`) | The `planned_action_*` features are the actuator ON/OFF state **averaged over t+1 … t+h**, i.e. after the forecast is made. The deep models only see the state at *t* (code comment "REAL-TIME SAFE"), so the two families are not compared on equal information. | **Measured (CHECK 2):** adding the future actuator states made a Ridge model *worse* on the locked test (mean −11.8 %; 15 of 16 tank-horizons worse). The leak did **not** inflate the classical scores. | **Medium.** A real-time design flaw (remove the features), but no published number is too good because of it. |
| A2 | Stage 6 (B0–B2 low-DO alarm) | The "low-DO" threshold is the **10th percentile of DO in the test period itself**. The test data define the event the test then scores. The thresholds (SONDE_1 7.84, SONDE_3 7.17 mg/L) are also not low DO in any biological sense. | Stage 6 printout; code `thr[nd] = np.nanpercentile(vals, LOWDO_PCT)` on `y_true` of the test file. | **High** for Stage 6 as a result. |
| A3 | Stage 1 Section 3 (old early-warning headline) | Low-DO reference = 10th percentile of the **whole** series, test period included. | `low_ref[node] = s.quantile(LOW_DO_QUANTILE)` on the full 1-min file. | Medium (already moved to the supplement). |
| A4 | Stage 1 Section 2, chemistry soft sensor | Leave-one-day-out puts the days just before and after the test day in training. Lab chemistry drifts slowly, so the model can "recognise the period". Moving to contiguous time blocks drops R² sharply: TAN 0.64 → 0.33, nitrate 0.83 → 0.35, CO₂ 0.25 → −0.01, nitrite 0.19 → 0.00. | Section 2 printout (both tables are in the run). | **High** for Fig. 4. |
| A5 | Stage 1 Section 2, risk classification (AUC 0.93–0.97) | Tested **only** with leave-one-day-out, never with time blocks. The 75th-percentile "high-risk" cut-off is computed on all samples, held-out day included. Warning sign: nitrite gets AUC 0.965 although its regression R² is 0.19 (LODO) and 0.00 (blocked). That pattern fits a classifier that recognises *when* a sample was taken rather than its chemistry. | **Measured (CHECK 5):** the flag keeps its AUC under time blocks (0.96–0.98) and with a training-only threshold. But the **sampling date alone, with no sensor at all, reaches the same AUC** (TAN 0.974, nitrite 0.971, nitrate 0.954, CO₂ 0.969 vs sensor model 0.93–0.97). All 34 lab days fall within 8 weeks (2025-05-09 → 2025-07-03), and chemistry drifts steadily over that time. The sensors add nothing measurable beyond the calendar. | **High.** The risk flag cannot be presented as sensor-based chemistry estimation; it is indistinguishable from a time trend. |
| A6 | Stage 1 Section 2, PLC inputs | Each lab sample is matched to the **median of the whole calendar day**, including hours after the sample was taken. All 8 samples of a day (control and experimental) therefore get identical inputs, so the effective sample size is 34 days, not 272 samples. The model also cannot tell control from experimental. | Code `daily = df.groupby("__day__")[feats].median()`; CHECK 5 prints how many distinct inputs a day has. | Medium. |
| A7 | Stage 1 table 07 (nested CV, R² TAN 0.81, nitrate 0.87, CO₂ 0.93–0.97) | `GroupKFold` by day has the same neighbouring-day problem as A4. Possible circularity: if lab CO₂ was **calculated** from pH and alkalinity rather than measured, predicting CO₂ from pH is partly definitional. | Table 07 in the Stage 1 output; predictors are lab pH, WT, DO, flow, group code. | **High** if table 07 is quoted. **Needs your answer: how was CO₂ measured?** |
| A8 | Earlier analysis versions (already fixed in v2) | Old step 3: ACI updated with outcomes not yet observable (look-ahead; inflated coverage by up to 6.6 points at 120 min). Old step 4c: alarm threshold tuned on test; wrong persistence baseline. | v1 vs v2 table in Stage 4 output. | Fixed. Disclose in methods. |
| A9 | Stage 1 context-column ranking | Sensor columns are ranked by availability over the whole period, test included. No target information is used. | `rank_global_context`. | Low. |

### B. Methodological problems (not leakage, but they limit or bias conclusions)

| # | What | Evidence | Severity |
|---|---|---|---|
| B1 | **The test period was looked at many times.** At least 12 result folders exist (Sep–Dec 2026) with SONDE_2 10-min coverage ranging 0.53 – 1.00. Choosing settings after seeing test results turns the "locked" test into a tuning set. | Stage 3 table "SONDE_2 10-min coverage in each run folder". | **High** — must be disclosed; the fix is a fresh, untouched hold-out (new data after 2026-07-20). |
| B2 | **Distribution shift between splits.** Validation is 8 winter weeks and the calmest period of all. SD of the 30-min DO change: train 0.08–0.20, **validation 0.027–0.048**, test 0.045–0.104 mg/L. Mean DO is also higher on test (8.7–9.6) than in training (7.8–8.3). Intervals calibrated on the calm validation weeks are too narrow on test (SONDE_2 10-min coverage 0.53). | CHECK 4 split statistics; Stage 1 training log; Stage 3 coverage table. | Medium (rolling recalibration in Stage 4 repairs coverage to 0.934). |
| B3 | **All real low-DO events are in the training period.** CHECK 4: 42 of 42 episodes (< 5 mg/L, ≥ 10 min) are in training (SONDE_1: 7, SONDE_3: 35). Validation and test contain **zero** episodes and zero minutes below 5 mg/L. | CHECK 4. | **High.** Early warning of real low DO cannot be evaluated with this split at all. |
| B4 | **Validation used three times**: hyperparameter search, early stopping and conformal calibration, all on the same 8 weeks. | Code. | Medium — disclose, or split validation into a tuning part and a calibration part. |
| B5 | **"Graph" without edges.** The verified physical graph has no tank-to-tank edges (independent tanks), so the graph layer can only mix a tank with itself. A1 vs A0 measures extra layers, not graph learning. | Log: `Graph source: VERIFIED_PHYSICAL_INDEPENDENT_TANKS`; `ResearchGraphLayer` masks all zero edges. | **High** for the model name and the ablation text. |
| B6 | **One seed per model.** Ablation differences (A3 vs A0: +0.052 RMSE) have no error bar. | `SEED = 42`, single run. | Medium — 3–5 seeds or a block bootstrap of test errors. |
| B7 | **Deep models: flat ~0.3 mg/L error.** The code **is** anchored (the models predict the change from current DO), so the earlier explanation "they predict the level" was wrong. CHECK 1 also rules out a constant bias for A0 (bias −0.008, spread 0.334 mg/L at 10 min). A3 does carry a bias of −0.24 mg/L, A1 −0.14, A2 +0.15. The main error is spread: A0's predicted 10-min change scatters by 0.33 mg/L, while persistence errors are only 0.02–0.06 mg/L. The error barely grows with horizon, so it does not come from forecasting the future. The most likely cause is input shift (test DO and sensor levels outside the training range, B2). **Not yet proven** — next check: error by test month. | CHECK 1. | Medium — explains why A0–A3 lose to persistence. |
| B8 | **Stage 6 design.** B0 and B1 are the same rule in code (duplicate row). Alarms are counted per minute, not per episode. Most "events" are minutes when DO is already below the line, so B0 (DO now) scores recall 0.99 without forecasting anything. | Stage 6 code and printout (B0 = B1 in every row; B2-U up to 1007 false-alarm minutes per day). | **High** — the table is not an early-warning result. Stage 7a (decline, validation-calibrated, episodes) is the valid version. |
| B9 | **Treatment test.** The temperature-adjusted ANCOVA uses all 272 samples, so repeated same-day samples count as independent (HC3 does not fix clustering) → p-values such as 3e-22 are too small. Water temperature differs by 1.5 °C between groups (p = 1e-33); if the treatment causes that difference, adjusting for it removes part of the effect. If each group is one tank or one system, treatment and tank cannot be separated. | Table 06 in Stage 1; Stage 10 (not run) addresses collinearity. | **High** for Fig. 6. **Needs your answer: how many tanks per group?** |
| B10 | **MPC "what-if" optimisation.** Effects of actuators are learned from observational data. CHECK 3: DO barely moves before the oxygen generators switch on (−0.003 and −0.033 mg/L in 15 min), and rises clearly after (+0.38 and +0.35 mg/L in 15 min). So the oxygen generators are mostly **not** switched in reaction to DO, and their effect is visible in the data. The degassing pump and blower do switch on after DO falls (−0.12, −0.14 mg/L), but only 14–16 times. | Code label `DATA_DERIVED_REFERENCE_NOT_SAFETY`; CHECK 3. | Low–Medium — oxygen-generator effects are credible; degassing effects rest on too few events. |
| B11 | **Fault test inconsistency.** The forced-dropout test also removes the current-DO anchor, which falls back to the training mean; training augmentation never removed the anchor. | `_predict_loader(forced_drop_node=...)` vs `ResearchWindowDataset`. | Low. |
| B12 | **Provenance.** Stage 5 read `ALL_RESULTS_20261203_100904\...09_deep_model_comparison.csv` (an older copy, found by a file search) instead of the fresh `FINAL_RESULTS_V4\tables` file. The numbers match this time, but the path must be fixed. | Stage 5 printout "Using: …". | Low (my notebook's bug). |

### C. What is done correctly (keep and state in the paper)

- Chronological split on eligible windows, with a gap of the longest horizon (120 min) between train/val/test.
- Scaling, imputation medians and the flow-proxy statistics fitted on training rows only.
- Windows never cross a data gap (segment check at both ends).
- Classical models tuned on validation, refitted on train + validation, scored once on test.
- Deep-model inputs use only information available at time *t*.
- Conformal quantiles from validation; coverage measured on test; temporal alignment verified (1.00 in every tank × horizon).
- Validation predictions now saved, so Stage 7a sets its alarm threshold on validation, not test.
- MPC DO reference taken from the training period only.

---

## 3. Draft answers to the three questions (edit before sending)

Items in **[brackets]** only you can confirm.

**1. Prior awareness of data leakage.**
We were aware of the standard risks for time series: random splits, scaling on all data, and overlapping windows across partitions. The main pipeline was designed against them from [date/version]. We were **not** aware of the forms found in this audit:

- a feature computed over the forecast horizon (future actuator states),
- evaluation thresholds computed on the evaluation data,
- leave-one-day-out letting neighbouring days into training for slowly drifting lab chemistry,
- re-running the pipeline while comparing results on the same test period.

The look-ahead in the adaptive interval (ACI) and the test-tuned alarm threshold were found in [month] and corrected (v2 scripts). [Adjust to what you actually knew.]

**2. Why they were not identified during development and validation.**

- *Checks covered the core pipeline only.* The leakage checks (split, scaling, alignment) were run on the forecasting pipeline. The analysis scripts added later (thresholds, alarm tables, soft-sensor CV) were not put through the same checklist.
- *The feature name hid its timing.* "Planned action" sounds like a known control schedule. Nobody checked whether those actuators are in fact switched automatically in response to DO.
- *Leave-one-day-out looked honest.* It does prevent same-day leakage. The time-blocked comparison that exposed the problem was added late. Its result was printed but not used to change the conclusion.
- *No fixed evaluation protocol before the test period was opened.* Each new run was judged against the same test months, so problems that improved test scores were less likely to be questioned.
- *Plausible numbers.* High R² values (0.92–0.99) were read as success. The comparison against persistence, which shows every learned model losing, came late.

**3. Do similar issues exist in the digital-twin study?**
Yes, in the places listed in Section 2: A1, A2, A4/A5 and B1 are of the same type as the issues already corrected. Measured on the real data, A1 turned out harmless to the scores (future features made the model worse), while A5 and B3 change what the paper can claim. The core forecasting results (persistence best; A0 best deep model; calibrated intervals with rolling recalibration at 0.934 mean coverage) are not affected by them.

---

## 4. What to do next

1. ~~Run `NJI_audit_checks.ipynb`~~ — done 15 Dec 2026; results are written into A1, A5, B2, B3, B7 and B10 above. CSVs in `FINAL_RESULTS_V4\audit_checks`.
2. **Run Stages 8, 9 and 10** of the fresh-run notebook. Stage 9 adds the date-only baseline and the time-shift null for the chemistry. Stage 10 handles the treatment–temperature collinearity.
3. **Answer two design questions:** how lab CO₂ was obtained (measured or calculated), and how many tanks per group.
4. **Fixes before submission** (code changes, then one re-run of Stage 1):
   - remove the `planned_action_*` features from the classical models, or keep them only in a separately labelled "known-schedule" scenario;
   - set every alarm threshold from training or validation data, or use the fixed 5 mg/L;
   - drop Stage 6 or rebuild it on onsets only (DO above the line now);
   - report the chemistry with time-blocked CV and a date-only baseline;
   - rename "Graph-Mamba" or add real edges;
   - check the deep-model error by test month (B7), use 3 seeds, and point Stage 5 at `FINAL_RESULTS_V4\tables`;
   - for early warning, choose a split whose validation and test periods contain real low-DO episodes (e.g. blocked folds over the summer 2025 events), or present early warning as future work.
5. **Disclose B1 in the paper.** The cleanest fix is a new hold-out period after 2026-07-20 that no model or setting has seen.

## 5. Corrections applied in `NJI_FINAL_corrected.ipynb` (15 Dec 2026)

| Finding | Stage | What changed |
|---|---|---|
| A1 | 1 (classical models) | `planned_action_*` now holds the actuator state at time t, not the mean over t+1..t+h. The deep models already used the state at t (forward-filled), so they are unchanged. |
| A3 | 1 (Section 3) | low-DO reference percentile computed only from rows before the first test origin |
| A5, A6 | 1 (Section 2) | new `softsensor_comparison_vs_date.csv` (sensors vs date-only R², LODO and blocked); risk cut-off computed inside each training fold; risk table gains `AUC_blocked`, `AUC_date_only` and a verdict |
| B9 | 1 (treatment test) | ANCOVA standard errors clustered by sampling day instead of HC3 per sample |
| B12 | 5 | reads `FINAL_RESULTS_V4\tables\09_deep_model_comparison.csv` first |
| A2, B8 | 6 | threshold and bands from validation; duplicate B1 removed; onset-only scores; prints the number of test minutes below 5 mg/L |
| A5 | 11 (Fig. 4) | each bar for the sensors is drawn next to the date-only baseline |
| — | 12 (new) | the audit checks run at the end of every full run |

Not changed, pending decisions: the 16-column input set, three seeds, the Graph-Mamba name, and a new split with low-DO events in validation and test. Stages 8–10 are unchanged and still need to be run once.
