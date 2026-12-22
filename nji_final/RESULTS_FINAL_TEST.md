# Final test on new data (12 August – 14 December 2026)

Source: `PAPER_SUMMARY_FINAL_TEST.txt`. Plan: `FINAL_TEST_PLAN.md`, fixed on 22 December 2026 (change 1 at 11:54 KST).
The run started once, at 13:52 KST on the same day.

## Planned answers (table 21, 107 days, four sondes together)

| Question | 10 min | 30 min | 60 min | 120 min | Answer |
|---|---|---|---|---|---|
| Q1 linear + persistence vs persistence (squared-error loss) | −3.9 % | −10.7 % | −6.8 % | −3.7 % | not proven at any horizon |
| Q2 hybrid with A3 vs linear + persistence | −9.3 % | −20.4 % | −56.6 % | −63.1 % | worse, Holm p ≤ 0.0001 at all horizons |
| Q3 A3 alone vs persistence | −113 % | −145 % | −252 % | −347 % | worse, Holm p < 0.0001 at all horizons |
| Q4 95 % band without A3 vs band with A3's width (interval score) | +16.6 % | +26.4 % | +27.4 % | +26.7 % | better, Holm p ≤ 0.0002 at all horizons |

Positive = the first method has the lower loss.

## Mean RMSE over the 16 sonde-horizon cells (mg/L)

| Model | Old test | New data | New data: mean change against persistence |
|---|---|---|---|
| Persistence | 0.1059 | **0.0654** | reference |
| Simple DT (linear + persistence) | 0.1024 | 0.0685 | −4.8 % |
| Linear-Delta | 0.1081 | 0.0748 | −11.8 % |
| Hybrid DT (with A3) | – | 0.0836 | −23.1 % |
| XGBoost-Delta | 0.1669 | 0.1225 | −68.1 % |
| A1 GraphMamba | 0.1144 | 0.1292 | −103.2 % |
| A3 PG-GMamba-DT | 0.1067 | 0.1318 | −87.1 % |
| A2 PG-GraphMamba | 0.1335 | 0.1371 | −99.9 % |
| A0 Mamba | 0.1442 | 0.1868 | −181.6 % |
| RF-PhysicsResidual | 0.1445 | 0.1913 | −160.9 % |

- Simple DT against persistence, single cells: bootstrap better 0, unclear 8, worse 8 of 16. It is slightly better in S2 and S4
  (+1.4 to +3.8 %) and worse in S1 and S3 (−0.6 to −29 %). None of these differences is significant after Holm.
- The gain of the old test (+3.7 % simple, +3.5 % hybrid) did not repeat. It must not be reported as a finding without this result.
- "A3 is the best deep model" also does not hold clearly: A1 has the lower mean RMSE on the new data.

## 95 % band
Simple DT with the band that widens with recent DO movement: coverage 0.940–0.950 in the 16 cells, mean 0.947. The planned
range was 0.93–0.97, so the coverage is kept. During fast DO changes it covers only 35–49 % (mean per horizon).
Its interval score is better than persistence with a constant width in 12 of 16 cells by bootstrap and 3 of 16 after Holm.
The planned test used this band around the Simple DT forecast. For the band around persistence see the exploratory check below.

## Low DO
No sonde fell below 5 mg/L for 10 minutes. By the plan, the low-DO alarm is **not tested** on the new data. The 41 of 41
warned dips come from 2025 only.

## Sudden drops (supplement, see change 1)
At the 1-per-day setting the 15-min trend rule caught 62, 67 and 75 % of the drops with their own new alarm at 30, 60 and 120 min,
with 0.3–1.0 false alarms per day, and was on less than 1 % of the time. A3 was on 44–52 % of the time. The number of drops is
small in S2, S3 and S4 (2–14 per horizon).

## Is the result real?
- Leakage was tested again after the run (`AUDIT_FINAL_TEST.md`): none found.
- Saved targets equal the raw data in all 16 cells. Training ends before validation, validation before 12 August 2026.
- All seven trained models lost against persistence compared with the old test, in two independent code paths (deep, classical).
  A single programming error is an unlikely explanation.
- The new period differs from the old one. Persistence error is 38 % lower (calmer DO). The share of minutes below the old
  10th percentile of DO is 19, 23, 8 and 32 % in S1–S4, where about 10 % would be expected.
- The cause was looked at afterwards, see the next section.

## Exploratory check after the test (`AFTER_TEST_CHECK.ipynb`)
Written after the result was seen. It explains the result and does not change the planned answers.

**Why A3 failed.** A3 was close to persistence in August and September 2026 (−1 to −7 %). Its error grew in October
(−77 to −288 %), was largest in November (−185 to −504 %) and stayed high in December (−75 to −198 %).
- A3 forecasts were too low in all four sondes: on average 0.06–0.11 mg/L at 60 min and 0.11–0.20 mg/L at 120 min. On
  validation this offset was at most 0.015 mg/L.
- At 60 min, 62–88 % of the squared error of A3 is a constant offset inside each day. Without that offset its RMSE equals
  persistence. This is a diagnosis that uses the real DO of the same day, not a possible forecast.
- The correlation between the DO change forecast by A3 and the real change is −0.01 to 0.04. A3 carried almost no
  information about DO changes in this period.

**Why the linear model failed.** It has no offset. It forecasts changes of a realistic size in S1 and S3, but they hardly
agree with the real changes (correlation −0.10 to 0.13). In S2 and S4 the correlation is 0.17–0.28.

**Inputs that moved.** DO stayed inside the training range (0–3 % of minutes outside the 1–99 % range). Others did not:
salinity in S1 and S4 (36 and 31 % outside), temperature in S2 and S4 (33 %), pH in S1 (19 %). The pH of S1 and S3 varied
much more than in training (std 0.84 and 1.14 against 0.23 and 0.37), so a sensor problem is possible. pH in S1 and S3
cannot explain the errors in S2 and S4, because each tank is forecast from its own sensors only. Which input caused the
offset is not known yet (`LAST_CHECK.ipynb`).

**False low-DO alarms.** The 15-min trend rule gave 0, 5, 15 and 32 false alarms at 10, 30, 60 and 120 min in 412
sonde-days. At 60 min this is 0.036 per sonde and day, 10 of the 15 in S1. The lowest DO was 5.21 mg/L (S1). A period
without dips says nothing about how many dips the alarm catches.

**The band around persistence.** Same band rule, centred on the current DO instead of the Simple DT forecast:

| Interval score (lower is better) | 10 min | 30 min | 60 min | 120 min | Mean coverage |
|---|---|---|---|---|---|
| Persistence + recent movement | **0.0994** | **0.1979** | **0.3178** | **0.5270** | 0.943–0.949 |
| Simple DT + recent movement | 0.1026 | 0.2082 | 0.3318 | 0.5409 | 0.944–0.949 |
| Persistence + constant width | 0.1129 | 0.2452 | 0.3974 | 0.6384 | 0.941–0.948 |

By day bootstrap the first band beats the second in 9 of 16 cells (6 unclear, 1 worse) and the third in 16 of 16. This
comparison was not in the plan and has no correction for multiple tests.

## What the paper can say
1. On independent later data no trained model proved better than persistence for DO 10–120 min ahead.
2. Adding the deep model A3 made the forecast worse at every horizon.
3. A band driven only by recent DO movement kept about 95 % coverage and beat the band driven by A3 at every horizon.
4. The low-DO trend alarm warned before 41 of 41 dips in 2025. It still needs a test in a new low-DO season.
