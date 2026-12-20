# v8.7 real-data results: what can go in the paper

Source: `PAPER_SUMMARY_v8_7.txt` from the full v8.7 run (results folder `D:\NJI_WQ16_RESULTS`).
Test period 2026-01-09 → 2026-07-20. The PLC outage (2026-02-11 → 2026-06-24) sits inside it, so the
test has about 33 days before the outage and about 26 days after it.

## Verdict per result

| # | Result | Verdict | Number to report |
|---|---|---|---|
| 1 | Target alignment, no leakage (Stage 3) | **Strong** | 16/16 tank-horizons match the raw file (1.0), 0 mismatched targets |
| 2 | A3 point accuracy vs persistence | **Limitation** | skill −4.7 % to +1.7 %; 0 of 16 CIs exclude zero |
| 3 | A3 stability through the outage | **Strong, with caveat** | A3 after outage −2.1 % to +0.3 %; A0 −40 % to −98 %; A2 −25 % to −92 % |
| 4 | Linear-Delta on S3/S4 | **Report** (CI comes in v8.8) | S3 +14.7 / +17.8 / +11.3 % at 10 / 30 / 60 min |
| 5 | 95 % band coverage | **Good, small gap left** | static 0.82–0.94 → ROLL 0.941–0.945 at 10 min, 0.913–0.930 at 120 min |
| 6 | Decline warning vs 15-min trend | **Strong at 120 min** | twin better in 4/4 sondes at 120 min (ΔAUC +0.13 to +0.32), 2/4 at 60 min |
| 7 | Low-DO level alarm | **Limitation** | level alarm ≈ persistence; onset recall 0.73–0.89 costs 5.5–47 false alarms/day |
| 8 | Operational warning time (Stage 7b) | **Do not report the v8.7 numbers** | A3 median = exactly 2 × horizon (cap) → fixed in v8.8 |
| 9 | Synthetic sensor faults | **Proof of concept** | dropout / offset 100 % in 2 min; stuck 100 % in 13–14 min (flatline); 4.7–7.4 false alarms/day |
| 10 | Sonde → lab group mapping | **Strong** | S1, S3 → Control; S2, S4 → Experimental (MAE 0.13–0.16 °C vs 1.36–1.58 °C) |
| 11 | Chemistry from PLC sensors | **Negative result** | no variable beats the date trend in blocked CV |
| 12 | Chemistry from hand-held lab meters | **Report with care** | CO2 R² 0.97, TAN 0.80; CO2 may be calculated from pH |
| 13 | Treatment effect | **Strong for TAN, CO2, pH. Not for nitrate, nitrite** | nitrate and nitrite change sign between analyses |
| 14 | Low DO per group | **Strong (descriptive)** | control sondes 238 h below 5 mg/L; experimental sondes never below 5.27 mg/L |

## Details and caveats

### 1. No leakage in target alignment
Stage 3 compares every saved test target with the raw 1-minute file at origin + horizon. All 16 tank-horizons
give 1.0 and zero mismatches. The mean absolute difference between target and current DO grows with horizon
(0.012–0.019 mg/L at 10 min, 0.060–0.105 at 120 min), which is what a correctly shifted target looks like.
Put this table in the supplement and cite it in the reply to the leakage comment.

### 2. A3 does not beat persistence on point accuracy
Table 16, A3 alone: −4.7 % to +1.7 %, and every 95 % day-block CI contains zero (16/16). The blend weight
from validation is 1.0 in 10 of 16 cells, so validation did not see a problem either. Count of cells where the
model alone is better / unclear / worse than persistence (95 % CI):

| model | better | no clear difference | worse |
|---|---|---|---|
| A3_PG_GMamba_DT | 0 | 16 | 0 |
| A2_PG_GraphMamba | 3 (S3 30/60/120) | 6 | 7 |
| A1_GraphMamba | 0 | 11 | 5 |
| A0_MambaOnly | 2 (S3 60/120) | 11 | 3 |

Paper sentence: "At one-minute resolution, no deep model improved point forecasts over persistence in a
consistent way; A3 stayed within ±5 % of persistence in every sonde and horizon." Do not claim higher accuracy.

### 3. A3 is the only deep model that did not break after the outage
Mean skill over the four sondes (table 17):

| model | before outage (10/30/60/120 min) | after outage |
|---|---|---|
| A3 | +0.3 / +0.4 / +0.6 / +0.8 % | −2.1 / −0.1 / +0.3 / −1.5 % |
| A0 | −0.4 / +0.9 / +1.7 / +2.4 % | −98 / −54 / −43 / −40 % |
| A1 | −20 / −3.3 / +1.0 / +1.3 % | −83 / −21 / −4.2 / −0.9 % |
| A2 | −7.6 / −1.7 / −4.1 / −3.3 % | −92 / −38 / −25 / −28 % |
| Linear-Delta | +3.8 / +7.6 / +4.5 / −1.8 % | +3.7 / +4.0 / −0.2 / −6.9 % |
| XGBoost-Delta | −1.7 / +7.2 / +5.0 / +6.1 % | −34 / −51 / −55 / −83 % |

The collapse of A0–A2 sits mostly in S2 and S4 (whole-test skill down to −145 % and −173 %).
Caveats a reviewer will raise:
- A3 is stable partly because it stays close to persistence. Say so. The useful property is that it never fails
  badly, in any sonde, horizon or period.
- The after-outage period is summer and may follow a sensor service. The data cannot separate the two causes.
- The validation-weighted blend rescues A1 (after the outage −0.6 to +0.9 %) and mostly A2 (−4.9 to +1.4 %),
  but not A0 (−8.7 to −18.8 %).

### 4. A simple linear model is the best point forecaster on S3 and S4
Linear-Delta: S3 +14.7 / +17.8 / +11.3 / −1.0 % and S4 +2.7 / +8.3 / +6.9 / +3.3 % at 10 / 30 / 60 / 120 min.
RF-PhysicsResidual: S3 +18.5 % at 10 min; S4 +6.0 / +10.1 / +7.2 %. On S1 and S2 every classical model is
worse than persistence. Linear-Delta also kept its skill after the outage. v8.8 adds the 95 % CI for these
models (table 16b); report them after that run. A reviewer will ask why a deep model is needed when a linear
model forecasts better. The honest answer: the deep model supplies the predictive distribution used for the
band, the decline alarm and fault checks; for point forecasts, the linear model is the better choice.

### 5. Coverage
The static conformal band under-covers on the test (0.82–0.94, S4 worst at 0.82–0.86), because validation
(Nov–Jan) and test differ. ROLL recalibration with labels delayed by the horizon gives 0.941–0.945 at 10 min,
0.935–0.941 at 30 min, 0.930–0.935 at 60 min and 0.913–0.930 at 120 min. Widths grow, e.g. S4 10 min
0.044 → 0.067 mg/L and S1 120 min 0.66 → 0.79 mg/L. ACI falls to 0.85 at 120 min. Report ROLL (it was
chosen on validation) and state the 2–4 point gap at 120 min as a cost of the 2-hour label delay.

### 6. Decline warning: the clearest added value
Stage 7a, twin minus 15-minute trend, AUC difference with bootstrap CI:
- 120 min: S1 +0.13, S2 +0.22, S3 +0.28, S4 +0.32. All four CIs above zero.
- 60 min: S1 +0.10 and S2 +0.15 above zero; S3 +0.20 [−0.007, 0.375] just misses; S4 no difference.
- 30 min, S4: the trend is better (−0.41).
- Twin vs DO level: better only at S2 and S4 120 min; level better at S4 30 min.

Persistence has AUC 0.5 for declines by construction, so compare against the trend, never against persistence.
In Stage 1a-3 the validation threshold for 5 % false alarms gave 32–42 % false alarms on the test for S1 and
S2 declines. The recall@FAR5 values there (0.80–1.00) are not fair numbers; use AUC. v8.8 Stage 13 marks
these rows `threshold_ok_on_test = NO`.

### 7. Low-DO level alarm
"Low DO" in Stage 1a-3 and Stage 6 means below each sonde's 10th percentile. For S2 and S4 that is about
6.7 mg/L, which is not hypoxia. Call these "relative low-DO events". Model AUC equals persistence (≈ 1.0)
except S1 at 30–120 min (0.94 vs 0.85 and 0.86 vs 0.66). In Stage 6 all configurations catch 92–99.9 % of
low-DO minutes, because a low-DO period is still low a few minutes later. Onsets are the hard part: the level
alarm (B0) caught 0 onsets; the uncertainty alarms (B1-U, B2-U) caught 73–89 % on S3 and S4 at 5.5–47 false
alarms/day, and 33–40 % on S2 at 10–30 min with 0.7–1.0 false alarms/day. Operators will not accept 20+
false alarms a day, so this is a limitation.

### 8. Operational alarms: a measurement problem, fixed in v8.8
The v8.7 median warning time for A3 and A0 is exactly 20 / 60 / 120 / 240 min, which is 2 × horizon, the
largest value the rule allows. It happens when the alarm is already on when the warning window opens, so it
measures an alarm that was switched on earlier, not a new warning. The same rule lets a long-lasting alarm
"catch" every drop while counting as one false alarm. v8.8 Stage 7b now reports:
- detection by a NEW alarm (switched on inside the warning window),
- warning time counted from that switch-on,
- the share of catches made by an alarm that was already on,
- % of test time the alarm is on.

My test data showed the effect clearly: A3's alarm was on 45 % of the time and 45 % of its catches came from
an old alarm. Also note: at a validation target of 1 false alarm/day, A3 gave 1.6–5.6 on the test while the
trend baseline gave 1.1–1.4. Episode counts are small (S2–S4 have only 2 episodes at 10 min). Wait for the
v8.8 numbers before writing this section.

### 9. Synthetic sensor faults
With the recalibrated band: dropout and offsets (0.5 / 1 / 2 mg/L) were detected in 100 % of 200 episodes
after a median of 2 min; the 0–1 mg/L ramp in 97.5–100 % after 4 min; a stuck sensor only with the flatline
rule (100 % after 13–14 min; band alone 4–7.5 %). Clean data gave 4.7–6.6 false alarms/day (band) against
5.1–33.8 with the original band, so recalibration cut S4 from 34 to 7 per day.
Limits that must be in the paper:
- The faults are injected, not real.
- `reading_lift` is the same (0.15–0.16) for 0.5, 1 and 2 mg/L offsets. The forecast is anchored on the
  current reading, so after 10 minutes the band follows the faulty value. Only the jump is detected; a constant
  offset is invisible afterwards.
- The ramp adds 1 mg/L in 60 minutes. Real probe fouling drifts over days to weeks and would not be caught.
- 5–7 false alarms per sonde per day is still too many for routine use.

### 10. Sonde to lab group mapping
Daily sonde temperature vs lab water temperature: S1 and S3 match Control (MAE 0.13–0.14 °C), S2 and S4 match
Experimental (0.14–0.16 °C); the wrong group gives 1.36–1.58 °C. All four are "clear". S2 and S4 also both have
about 8,000 fewer test minutes than S1 and S3, which fits two sondes sharing one system. This is a useful,
data-driven result. Ask the farm to confirm it. Note that it is not the {1,2} / {3,4} split one might assume.

### 11. Chemistry from the PLC sensors: negative result
With leak-free windows (previous 1–24 h, own group's sondes, outage days excluded):

| variable | date only (LODO / blocked) | PLC windows (LODO / blocked) | date + PLC (LODO / blocked) |
|---|---|---|---|
| TAN | 0.86 / 0.59 | 0.58 / 0.33 | 0.85 / 0.53 |
| Nitrate | 0.92 / 0.44 | 0.77 / 0.38 | 0.94 / 0.49 |
| CO2 | 0.59 / 0.20 | 0.29 / −0.14 | 0.57 / 0.11 |
| Nitrite | 0.24 / 0.09 | 0.33 / −0.21 | 0.29 / −0.23 |
| Turbidity | −0.15 / −0.02 | −0.04 / −0.17 | −0.01 / −0.20 |

Sensors never add 0.05 R² beyond the date in both CVs. Report it as a finding: "the four online variables do
not carry daily chemistry information beyond the seasonal trend, with 34 sampling days". This also answers the
leakage concern, because the earlier same-day result disappears under a leak-free design.

### 12. Chemistry from hand-held lab meters (Stage 9)
CO2 R² 0.973 vs 0.533 for the day index; TAN 0.803 vs 0.728 (shift test p = 0.031, the smallest value the test
can give). Nitrate does not beat the day index (0.871 vs 0.894). These models use pH, temperature and DO read
from the same water sample, so they are not online soft sensors. If CO2 is calculated from pH (common with a
nomogram or carbonate formula), the CO2 result is circular and must be dropped. The paper has to explain why
item 11 (PLC: no) and item 12 (lab meters: yes) differ: different instruments, no common clock time, and
same-sample readings in item 12.

### 13. Treatment vs control
Three analyses: raw (34 paired days), temperature-adjusted regression, and matched temperature (22 paired
days). Experimental minus control:

| variable | raw | temp-adjusted | matched temp | Holm p (matched, paired t) | verdict |
|---|---|---|---|---|---|
| TAN (mg/L) | −0.030 | −0.109 | −0.095 | 0.040 | robust, lower |
| CO2 (mg/L) | −2.12 | −5.07 | −4.27 | 0.024 | robust, lower |
| pH | +0.049 | +0.138 | +0.121 | 0.004 | robust, higher |
| Nitrate | **+0.25** | −0.50 | −0.40 | 0.040 | sign changes: do not claim |
| Nitrite | **+0.023** | −0.004 | −0.008 | 0.024 | sign changes: do not claim |
| Turbidity | −0.043 | −0.006 | −0.14 | 0.010 | same sign, significant once: weak |
| DO (lab) | +0.03 | +0.26 | +0.22 | 0.378 | no difference |

The experimental group is 1.50 °C warmer (paired dz 9.1). Temperature also rises over the season, together
with nitrate build-up, which is why nitrate flips sign. Biggest design caveat: if each group is one tank, the
four rows per day are repeated measures of that tank, and any difference may be a tank effect, not the
treatment. State the number of tanks per group in the methods.

### 14. Low DO per group
Whole record: S1 49.7 h below 5 mg/L (16.6 h below 4); S3 188.3 h below 5 (73.7 h below 4, 38.3 h below 3).
S2 and S4 never fell below 5 mg/L (minimum 5.27 and 5.34). With the mapping, all real low-DO time is in the
control group, even though the experimental water is warmer (warmer water holds less oxygen). Caveats:
- The record covers Mar 2025–Jul 2026, while the lab experiment ran 2025-05-09 → 2025-07-03. v8.8 Stage 13
  (section 9b) gives the hours inside the lab dates; use those for the treatment claim.
- S1 and S3 differ a lot (50 h vs 188 h) although they are in the same group, so placement matters.
- The maximum is exactly 14.00 mg/L in S1–S3, which looks like the sensor's upper limit. Section 9b counts
  the minutes at the maximum.
- Hypoxia warning can only be tested on S1 and S3.

## Claims the paper can make
1. A leakage-audited evaluation: verified target alignment, validation-only thresholds and weights,
   day-block bootstrap CIs, and a before/after-outage split.
2. At one-minute resolution, deep models do not beat persistence for point forecasts; a linear model does on
   the two most variable sondes.
3. Adaptive recalibration with delayed labels brings band coverage to 0.94 at 10 min and 0.91–0.93 at 120 min.
4. The twin's decline warning beats a fair trend baseline at 120 min in all four sondes.
5. A3 stays within about 2 % of persistence after a 133-day data outage, while A0 and A2 lose 25–98 % at
   every horizon.
6. Sondes can be assigned to experimental groups from their temperature signature alone.
7. The experimental group had lower TAN and CO2, higher pH, and no DO below 5 mg/L, with the temperature
   confound stated.

## Claims to avoid
- "A3 forecasts DO more accurately than baselines."
- Any v8.7 Stage 7b warning time (the 240-min values).
- recall@FAR5 values from rows where the test false-alarm rate was far above 5 %.
- "The twin estimates TAN / nitrate / CO2 from online sensors."
- Nitrate or nitrite treatment effects.
- Detection of slow sensor drift.
- "Hypoxia warning" for S2 and S4.

## Next run (v8.8, about 10 minutes, no re-training)
Step 0 → Stage 5b → Stage 7b → Stage 13. Then send `D:\NJI_WQ16_RESULTS\FINAL_RESULTS_V4\PAPER_SUMMARY_v8_8.txt`.

## Questions for the farm (answers change the text, not the code)
1. What are the 4 rows per day: 4 tanks, 4 replicate samples, or 4 times?
2. How many tanks are in each group?
3. Is CO2 measured with its own instrument, or calculated from pH?
4. Does the mapping S1, S3 = Control and S2, S4 = Experimental match the real installation?
5. What is the treatment, and is the 1.5 °C difference part of it?
