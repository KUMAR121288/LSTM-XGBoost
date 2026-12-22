# v8.9 results: final numbers for the paper

> **Updated by v9.0:** the hybrid claims below are too strong. A3 adds nothing measurable to the hybrid, and the
> Diebold–Mariano test finds no significant gain over persistence. Use `RESULTS_v9_0_ANALYSIS.md` for paper text.

Source: `PAPER_SUMMARY_v8_9.txt` (short v8.9 run: Step 0 → Stage 5b → Stage 5c → Stage 7b → Stage 13).
Sections 1–3b, 4, 5a–5c and 6–8b are identical to v8.7; see `RESULTS_v8_7_ANALYSIS.md` for them.
This file covers what is new: the hybrid twin, the corrected alarm numbers, classical-model CIs,
the treatment checks and low-DO hours inside the lab dates.

## 1. Hybrid digital twin (Stage 5c): the forecasting result for the paper

Forecast = wA3 × A3 + wLIN × linear model + wP × current DO. The weights come from validation only.
Skill vs persistence on the locked test, 95 % day-block CI:

| sonde | 10 min | 30 min | 60 min | 120 min |
|---|---|---|---|---|
| S1 | −1.1 [−3.3, 3.3] | +1.9 [−2.4, 6.7] | +1.8 [−1.3, 4.7] | −1.4 [−7.8, 1.9] |
| S2 | **+2.3** [0.4, 8.1] | **+2.7** [0.1, 9.2] | **+2.0** [0.4, 5.2] | −1.5 [−9.1, 1.7] |
| S3 | **+12.3** [2.7, 18.9] | **+15.2** [7.8, 19.7] | **+10.2** [6.5, 13.0] | +1.4 [−2.0, 3.6] |
| S4 | +2.2 [−0.3, 5.9] | **+4.5** [1.2, 7.4] | **+1.2** [0.6, 2.0] | +1.6 [−2.7, 7.0] |

Counts over the same 16 sonde-horizons:

| model | better (95 %) | no clear difference | worse (95 %) | mean skill | worst cell |
|---|---|---|---|---|---|
| A3 alone | 0 | 16 | 0 | −0.6 % | −4.7 % |
| linear alone (Stage 5c) | 3 | 11 | 2 | +0.5 % | −16.4 % |
| Linear-Delta (Stage 1a) | 1 | 13 | 2 | — | −16.1 % |
| **hybrid** | **8** | 8 | **0** | **+3.5 %** | −1.5 % |

- The hybrid beats both of its parts. On S2 at 10 min, A3 alone is −3.5 % and the linear model +1.0 %, but
  the mix is +2.3 %. The two models make different errors, so mixing them cancels part of each.
- At 120 min validation gave A3 most of the weight (0.8–1.0), so the hybrid there is close to A3 and gains nothing.
- Stable through the outage: mean skill +4.6 / +6.7 / +4.6 / +1.5 % before and +4.2 / +6.1 / +3.6 / −0.3 % after
  (10 / 30 / 60 / 120 min). A0–A2 lost 25–98 % after the outage.
- 95 % band (A3 pred_std, recalibrated from the last 7 days of known errors): coverage 0.945–0.957 in all 16
  cells (ROLL band from Stage 4: 0.913–0.945). The width is 0.77–1.01 × the ROLL width: never more than 1 %
  wider, and up to 23 % narrower (S3 30 min, S4 120 min).

Caveat to state in the paper: the hybrid was added after the first test evaluation showed that a linear model
beat A3 on S3. Its weights and alpha use validation only, and it is scored once, but the decision to build it
was informed by the test. Say this in one sentence in the methods. Its stable skill before and after the
outage helps the case.

Paper sentence: "A hybrid twin combining the physics-guided deep model, a linear change model and the
current state improved on persistence in 8 of 16 sonde-horizons (up to 15 % at 30 min) and was never
significantly worse, with 95 % intervals covering 94.5–95.7 % of test values."

## 2. Classical models with CIs (table 16b)
Linear-Delta (Stage 1a): only S3 30 min is significantly better (+17.8 % [1.4, 25.6]). S3 10 and 60 min
(+14.7, +11.3 %) have CIs that touch zero. It is significantly worse on S2 at 60 and 120 min.
RF-PhysicsResidual: 0 better, 8 worse. XGBoost-Delta: 0 better, 11 worse. So the earlier "+15–18 % on S3"
claim must be reported with its wide CI.

## 3. Operational alarms (Stage 7b): the v8.7 numbers were an artefact

With the alarm limit set on validation for ≤ 1 false alarm/day:

| model | alarm on (% of time), 10/30/60/120 min | caught by a NEW alarm | caught only because an old alarm was on |
|---|---|---|---|
| A3 (point) | 26 / 53 / 61 / 76 % | 0.20 / 0.31 / 0.37 / 0.16 | 67 / 66 / 58 / 84 % |
| A3_uncertainty | 17 / 30 / 29 / 31 % | 0.40 / 0.08 / 0.11 / 0.25 | 60 / 90 / 66 / 71 % |
| A0–A2 | 1–36 % | 0.00–0.80 | 0–100 % |
| **15-min trend** | **1.4 / 1.4 / 1.2 / 1.3 %** | **0.40 / 0.77 / 0.86 / 0.90** | **0 %** |

- The v8.7 result (A3: 90–100 % detection, 240 min warning) came from alarms that stayed on most of the time.
  An alarm that is on 76 % of the time "catches" every drop but tells the operator nothing.
- The 15-minute trend alarm behaves like a real alarm: on about 1.3 % of the time, 1.1–1.4 false alarms/day,
  catches 77–90 % of drops at 30–120 min, median warning 16 / 57 / 95 min at 30 / 60 / 120 min.
- The reason: the threshold rule limits only the number of alarm switch-ons per day. A low threshold that keeps
  the alarm on for hours produces few switch-ons, so it passes. A fair rule also limits the alarm-on time.
- Stage 7a still holds: the twin ranks decline risk better than the trend at 120 min (AUC). That ranking has not
  yet been turned into a practical alarm. Write it as a limitation, or run the optional fix (alarm-time limit).
- Small samples: 2–31 drop episodes per sonde-horizon in the test.

## 4. Early-warning recall (Stage 1a-3)
The validation threshold for 5 % false alarms kept ≤ 10 % false alarms on the test in only 3 of 24 rows. Do not
report recall@FAR5. Report AUC only.

## 5. Treatment effect (Holm-corrected, three analyses)
- Robust: TAN lower (significant in 3 of 3), CO2 lower (2 of 3), pH higher (3 of 3). Matched-temperature Holm p:
  TAN 0.040, CO2 0.024, pH 0.004.
- Nitrate and nitrite change sign between analyses: do not claim.
- Turbidity: same sign, significant in 1 of 3: weak. DO (lab): no difference.

## 6. Low DO inside the lab-experiment dates (2025-05-09 → 2025-07-03, 1,344 h per sonde)

| sonde | group | min DO | h < 5 | h < 4 | h < 3 | minutes at 14.00 |
|---|---|---|---|---|---|---|
| S1 | Control | 3.72 | 49.5 | 16.6 | 0 | 961 |
| S3 | Control | 2.00 | 143.4 | 44.3 | 26.5 | 349 |
| S2 | Experimental | 5.27 | 0 | 0 | 0 | 3 (max 9.50) |
| S4 | Experimental | 5.34 | 0 | 0 | 0 | 2 (max 9.26) |

- Almost all of S1's low-DO time in the whole 16-month record (49.7 h) happened during the experiment (49.5 h).
- Control DO swung between 2.0 mg/L and the sensor ceiling of 14.00 mg/L; experimental DO stayed within
  5.3–9.5 mg/L. Paper sentence: "During the experiment, the control sondes recorded 193 h below 5 mg/L and
  26.5 h below 3 mg/L, while the experimental sondes never fell below 5.27 mg/L."
- 14.00 mg/L is a sensor upper limit (S3: 8,176 minutes at exactly 14.00 over the whole record). Values at
  the limit are clipped; true DO may have been higher. Say so in the methods.
- Caveats from v8.7 still apply: two sondes per group; tank effect vs treatment; experimental water 1.5 °C warmer.

## Updated claims
1. Leakage-audited evaluation (unchanged).
2. **Hybrid twin: better than persistence in 8 of 16 sonde-horizons, never worse, stable through a 133-day
   outage; A3 alone equals persistence.**
3. **Hybrid band: 94.5–95.7 % coverage with equal or narrower width than the recalibrated A3 band.**
4. Decline risk ranking better than a trend baseline at 120 min (AUC); operational alarm still best from the trend.
5. Sonde-to-group mapping from temperature (unchanged).
6. Treatment: lower TAN and CO2, higher pH; no DO below 5.27 mg/L in the experimental group during the experiment.

## Claims to avoid (additions)
- Any A3 alarm detection rate or warning time without its alarm-on time.
- "The linear model improves forecasts by 15–18 %" without the CI.
- The hybrid as if it had been planned before the first test evaluation.
