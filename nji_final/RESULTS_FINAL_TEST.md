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
This band was tested around the Simple DT forecast. It was not tested around persistence.

## Low DO
No sonde fell below 5 mg/L for 10 minutes. By the plan, the low-DO alarm is **not tested** on the new data. The 41 of 41
warned dips come from 2025 only.

## Sudden drops (supplement, see change 1)
At the 1-per-day setting the 15-min trend rule caught 62, 67 and 75 % of the drops with their own new alarm at 30, 60 and 120 min,
with 0.3–1.0 false alarms per day, and was on less than 1 % of the time. A3 was on 44–52 % of the time. The number of drops is
small in S2, S3 and S4 (2–14 per horizon).

## Is the result real?
- Saved targets equal the raw data in all 16 cells. Training ends before validation, validation before 12 August 2026.
- All seven trained models lost against persistence compared with the old test, in two independent code paths (deep, classical).
  A single programming error is an unlikely explanation.
- The new period differs from the old one. Persistence error is 38 % lower (calmer DO). The share of minutes below the old
  10th percentile of DO is 19, 23, 8 and 32 % in S1–S4, where about 10 % would be expected.
- The likely cause is this change of conditions together with offsets learned by the models. It is not confirmed yet: the bias
  per day and the shift of temperature, pH and salinity still have to be looked at. That check is exploratory.

## What the paper can say
1. On independent later data no trained model proved better than persistence for DO 10–120 min ahead.
2. Adding the deep model A3 made the forecast worse at every horizon.
3. A band driven only by recent DO movement kept about 95 % coverage and beat the band driven by A3 at every horizon.
4. The low-DO trend alarm warned before 41 of 41 dips in 2025. It still needs a test in a new low-DO season.
