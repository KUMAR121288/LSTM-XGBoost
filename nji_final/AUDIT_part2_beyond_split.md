# Audit part 2: leakage and method problems beyond the train/val/test split

Checked file: `nji_final/NJI_FINAL_corrected.ipynb` (version 3, 15 Dec 2026).
Method: line-by-line reading of every stage. Code was not run on the real data.
The split itself (chronological, purged, train-only scaling) is covered in `AUDIT_leakage_methodology.md` and is not repeated here.

## New problems

| ID | Severity | Where (cell 4 = Stage 1) | Problem | Fix |
|---|---|---|---|---|
| N1 | High | Stage 1, Section 3, `recall_at_far` | The alarm threshold for "5% false alarms" is computed from the **test** non-events, then recall is read on the same test data. This gives an oracle threshold. | Compute the threshold on validation predictions, then apply it unchanged to test. |
| N2 | High | Stage 9 (`operational_alarm.py`) | (a) The threshold sweep and the "detection at ≤1 and ≤3 false alarms/day" points are read off the **test** curve. (b) False alarms are counted in fired **minutes**, so one 60-minute false alarm counts about 56 times. (c) An alarm that fires up to h minutes **after** an episode starts is not counted as false, even though it is late. | Choose thresholds on validation. Count alarm events (rising edges). Count alarms after the start as late, not caught. |
| N3 | High | Section 3 headline; Stage 9 | Weak baseline. The text says persistence is "structurally blind" to declines (AUC 0.5 by definition) and calls every AUC above 0.5 value that "only the twin can provide". Stage 7a already showed that a plain DO-level rule ranks declines well (AUC about 0.27, which means 0.73 with the sign reversed). Stage 9 compares deep models only with each other. | Add simple non-AI baselines everywhere: DO level, the last 10–30 min slope, and time of day. Claim value only above the best simple rule. |
| N4 | High for any control claim | Stage 1, `run_risk_aware_mpc` (B4 what-if / MPC) | Recommended actions are scored only by the same model that proposes them, with no real outcome. CHECK 3 shows the oxygen generators are switched by feedback control (DO falls, then ON). So the model learns an association, not the causal effect of an action. | Present B4 as an illustration only, or validate it on real switch events (natural experiments). Do not report improvements from model-scored scenarios. |
| N5 | Medium | Stage 4 (`MAIN_BAND = "ROLL"`); `CONFORMAL_RECENT_FRAC` | The code comment says ROLL was chosen because of "93.4% mean on V4", which is a **test** result. The recent-50% calibration rule was added after the SONDE_2 test under-coverage was seen [confirm]. Both are method choices made on test. | Choose between ROLL and ACI on the second half of validation, or report both and state that the choice was post hoc. |
| N6 | Medium | Stage 1, `build_do_health_masks` | A sensor-day marked STUCK, SUSPICIOUS_FLAT or MISSING is removed from **both** inputs and scoring. The status uses the whole day, including hours that are still in the future at forecast time. The test score therefore assumes a perfect fault detector that knows the whole day in advance. | Also report test scores with flagged inputs kept (targets still masked), or flag faults causally, using past data only. |
| N7 | Medium | Stage 1, Section 2, `load_plc_daily` | The daily PLC median covers the whole day, including hours after the lab sample was taken. Control and experimental samples on the same day get **identical** inputs, so the soft sensor cannot tell the groups apart. Effective n = 34 days, not 272 samples. | Use PLC data up to the sampling time only. Report n = days. Do not claim group-level chemistry estimation. |
| N8 | Medium | Stage 10 (`chemistry_validation.py`) and table 07 | Predictors are lab values measured at the same time (pH, water temperature, DO, flow), not continuous sensors. If lab CO₂ is calculated from pH and alkalinity, R² 0.97 is a formula, not a prediction. | Answer the CO₂ question. If CO₂ is calculated, remove it or call it a consistency check. |
| N9 | Medium | Section 3, Stage 6, Stage 9 | Scores and AUCs are counted per minute on overlapping windows (n ≈ 76,000), but the effective n is far smaller. Any CI or p-value that does not use blocks is too narrow. Stages 4 and 7a already use a 1-day block bootstrap. | Use the same day-block bootstrap for every reported metric. |
| N10 | Medium | Stage 7a, A0–A3 comparison, 16 tank-horizons | Many comparisons, no correction. "2 of 14 twin better" is about what chance gives at 5%. Holm correction is used only in the treatment table. | Apply Holm or Benjamini–Hochberg, or report effect sizes with block CIs and no "significant" wording. |
| N11 | Low | Stage 1 preprocessing (`MAX_INTERP_MINUTES = 2`) | Interpolation is two-sided, so a filled value at time t can use t+1 or t+2. The shortest horizon is 10 min, so the effect is negligible. | State it in Methods, or switch to forward-fill. |
| N12 | Low | Stage 1, `rank_global_context` | Context columns are ranked by coverage over the whole timeline, test included. No target information is used. | Rank on train rows only. |
| N13 | Low | Single seed (SEED 42) | A0–A3 differences may be within seed-to-seed noise. Already listed in part 1. | 3 seeds; report mean ± SD. |

## Checked and correct

- Scaling (`fit_scale_pack`) and the flow z-score use training rows only.
- Deep models use actuator states at time t only (forward fill in `future_action_summaries`).
- Stage 4 ROLL and ACI use an error only after its outcome time (origin + h) has passed.
- Conformal calibration uses validation only. The MPC DO reference comes from training rows only.
- Classical targets do not cross segment boundaries, and masked DO is excluded from the targets.
- The graph is diagonal, so no information passes between tanks.

## The same problems in the digital-twin part

Most new problems sit in the twin layer, not in the forecaster:
- the threshold was chosen on test in three places (N1, N2, N5);
- a weak baseline was used for the early-warning value (N3);
- the control/what-if layer is scored by the model itself (N4).

The A0 forecaster itself has no further leak beyond those in part 1.

## What it means for the paper

| Claim | Status after part 2 |
|---|---|
| DO forecasting accuracy (A0, persistence) | Holds. Add the 2-minute interpolation note and 3 seeds. |
| Calibrated uncertainty (ROLL 93.4%) | Holds only as a post-hoc choice, unless it is re-selected on validation (N5). |
| Early warning (Section 3, Stage 9) | Not supported yet: test-chosen thresholds (N1, N2), weak baselines (N3), and no DO<5 events in test. |
| Chemistry soft sensor | Not supported as a sensor (N7, N8, and the date-only result from part 1). |
| B4 what-if / MPC control | Illustration only (N4). |
| Treatment effect | Depends on tanks per group and on the temperature overlap (Stage 10). |
