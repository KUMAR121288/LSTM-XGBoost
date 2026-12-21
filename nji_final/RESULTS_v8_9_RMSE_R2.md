# All models: RMSE and R² on the locked test (NJI WQ16 v8.9)

Source: PAPER_SUMMARY_v8_9.txt — section 3a (tables/09_deep_model_comparison.csv) and 3b (tables/05_classical_DO_models.csv).
Test period from 2026-01-09 11:10. RMSE in mg/L. Lower RMSE is better; higher R² is better. Bold = lowest RMSE in that column.

\* Hybrid twin and linear change model: Stage 5c reports skill, not RMSE/R². Their values here are computed from skill:
RMSE = RMSE_persistence × (1 − skill), R² = 1 − (1 − R²_persistence) × (1 − skill)². This assumes the same test rows as persistence;
for A3 the same formula reproduces the table-09 RMSE within 0.2%, so the error is small. Exact values need one extra line in Stage 5c.

## Sonde 1

| Model | RMSE 10 | RMSE 30 | RMSE 60 | RMSE 120 | R² 10 | R² 30 | R² 60 | R² 120 |
|---|---|---|---|---|---|---|---|---|
| Persistence | **0.0497** | 0.0940 | 0.1489 | 0.2328 | 0.9975 | 0.9911 | 0.9776 | 0.9448 |
| Hybrid twin (v8.9) * | 0.0502 | **0.0922** | **0.1462** | 0.2361 | 0.9975 | 0.9914 | 0.9784 | 0.9432 |
| A3 PG-GMamba-DT | 0.0520 | 0.0950 | 0.1490 | 0.2361 | 0.9973 | 0.9909 | 0.9776 | 0.9432 |
| A2 PG-GraphMamba | 0.0512 | 0.0999 | 0.1671 | 0.2788 | 0.9974 | 0.9900 | 0.9718 | 0.9209 |
| A1 GraphMamba | 0.0548 | 0.0944 | 0.1466 | **0.2322** | 0.9970 | 0.9910 | 0.9783 | 0.9451 |
| A0 Mamba | 0.0592 | 0.1007 | 0.1538 | 0.2469 | 0.9965 | 0.9898 | 0.9761 | 0.9379 |
| Linear change model (5c) * | 0.0550 | 0.1066 | 0.1733 | 0.2626 | 0.9970 | 0.9886 | 0.9697 | 0.9298 |
| Linear-Delta | 0.0527 | 0.0982 | 0.1596 | 0.2570 | 0.9972 | 0.9903 | 0.9743 | 0.9328 |
| RF-PhysicsResidual | 0.0520 | 0.1000 | 0.1677 | 0.2781 | 0.9973 | 0.9899 | 0.9716 | 0.9213 |
| XGBoost-Delta | 0.0797 | 0.1714 | 0.2350 | 0.3028 | 0.9936 | 0.9704 | 0.9442 | 0.9067 |

## Sonde 2

| Model | RMSE 10 | RMSE 30 | RMSE 60 | RMSE 120 | R² 10 | R² 30 | R² 60 | R² 120 |
|---|---|---|---|---|---|---|---|---|
| Persistence | 0.0379 | 0.0698 | 0.1079 | **0.1663** | 0.9987 | 0.9956 | 0.9895 | 0.9751 |
| Hybrid twin (v8.9) * | **0.0370** | **0.0679** | **0.1057** | 0.1688 | 0.9988 | 0.9959 | 0.9900 | 0.9744 |
| A3 PG-GMamba-DT | 0.0392 | 0.0705 | 0.1082 | 0.1688 | 0.9986 | 0.9955 | 0.9895 | 0.9744 |
| A2 PG-GraphMamba | 0.0821 | 0.1232 | 0.1882 | 0.3095 | 0.9940 | 0.9864 | 0.9681 | 0.9138 |
| A1 GraphMamba | 0.0694 | 0.0884 | 0.1179 | 0.1735 | 0.9957 | 0.9930 | 0.9875 | 0.9729 |
| A0 Mamba | 0.0929 | 0.1507 | 0.2475 | 0.4076 | 0.9923 | 0.9797 | 0.9450 | 0.8505 |
| Linear change model (5c) * | 0.0375 | 0.0712 | 0.1106 | 0.1675 | 0.9987 | 0.9955 | 0.9890 | 0.9747 |
| Linear-Delta | 0.0381 | 0.0734 | 0.1181 | 0.1930 | 0.9987 | 0.9952 | 0.9875 | 0.9665 |
| RF-PhysicsResidual | 0.0542 | 0.1054 | 0.2745 | 0.3413 | 0.9974 | 0.9900 | 0.9322 | 0.8951 |
| XGBoost-Delta | 0.0662 | 0.1191 | 0.1523 | 0.3948 | 0.9961 | 0.9873 | 0.9791 | 0.8597 |

## Sonde 3

| Model | RMSE 10 | RMSE 30 | RMSE 60 | RMSE 120 | R² 10 | R² 30 | R² 60 | R² 120 |
|---|---|---|---|---|---|---|---|---|
| Persistence | 0.0339 | 0.0815 | 0.1447 | 0.2427 | 0.9993 | 0.9962 | 0.9879 | 0.9661 |
| Hybrid twin (v8.9) * | 0.0298 | 0.0691 | 0.1299 | 0.2394 | 0.9995 | 0.9972 | 0.9903 | 0.9670 |
| A3 PG-GMamba-DT | 0.0333 | 0.0805 | 0.1443 | 0.2490 | 0.9994 | 0.9963 | 0.9880 | 0.9643 |
| A2 PG-GraphMamba | 0.0329 | 0.0766 | 0.1384 | 0.2349 | 0.9994 | 0.9966 | 0.9889 | 0.9682 |
| A1 GraphMamba | 0.0424 | 0.0822 | 0.1430 | 0.2399 | 0.9990 | 0.9961 | 0.9882 | 0.9668 |
| A0 Mamba | 0.0334 | 0.0769 | 0.1385 | 0.2316 | 0.9994 | 0.9966 | 0.9889 | 0.9691 |
| Linear change model (5c) * | 0.0295 | 0.0680 | **0.1275** | **0.2252** | 0.9995 | 0.9973 | 0.9906 | 0.9708 |
| Linear-Delta | 0.0289 | **0.0670** | 0.1284 | 0.2452 | 0.9995 | 0.9974 | 0.9905 | 0.9654 |
| RF-PhysicsResidual | **0.0276** | 0.1008 | 0.1937 | 0.3471 | 0.9996 | 0.9941 | 0.9784 | 0.9305 |
| XGBoost-Delta | 0.0308 | 0.0939 | 0.1947 | 0.4838 | 0.9995 | 0.9949 | 0.9781 | 0.8651 |

## Sonde 4

| Model | RMSE 10 | RMSE 30 | RMSE 60 | RMSE 120 | R² 10 | R² 30 | R² 60 | R² 120 |
|---|---|---|---|---|---|---|---|---|
| Persistence | 0.0245 | 0.0476 | 0.0802 | 0.1320 | 0.9997 | 0.9988 | 0.9967 | 0.9910 |
| Hybrid twin (v8.9) * | 0.0239 | 0.0455 | 0.0792 | 0.1298 | 0.9997 | 0.9989 | 0.9968 | 0.9913 |
| A3 PG-GMamba-DT | 0.0246 | 0.0473 | 0.0791 | 0.1303 | 0.9997 | 0.9989 | 0.9968 | 0.9913 |
| A2 PG-GraphMamba | 0.0669 | 0.0728 | 0.0863 | **0.1274** | 0.9977 | 0.9973 | 0.9962 | 0.9917 |
| A1 GraphMamba | 0.0611 | 0.0673 | 0.0856 | 0.1312 | 0.9981 | 0.9977 | 0.9962 | 0.9911 |
| A0 Mamba | 0.0617 | 0.0789 | 0.0982 | 0.1283 | 0.9980 | 0.9968 | 0.9951 | 0.9915 |
| Linear change model (5c) * | 0.0239 | 0.0441 | 0.0756 | 0.1294 | 0.9997 | 0.9990 | 0.9971 | 0.9914 |
| Linear-Delta | 0.0238 | 0.0436 | 0.0746 | 0.1276 | 0.9997 | 0.9990 | 0.9971 | 0.9916 |
| RF-PhysicsResidual | **0.0230** | **0.0428** | **0.0744** | 0.1300 | 0.9997 | 0.9991 | 0.9972 | 0.9913 |
| XGBoost-Delta | 0.0258 | 0.0499 | 0.1180 | 0.1527 | 0.9997 | 0.9987 | 0.9929 | 0.9880 |

## Mean over the 4 sondes (quick view only — sondes differ, so report the per-sonde tables in the paper)

| Model | RMSE 10 | RMSE 30 | RMSE 60 | RMSE 120 | R² 10 | R² 30 | R² 60 | R² 120 |
|---|---|---|---|---|---|---|---|---|
| Persistence | 0.0365 | 0.0732 | 0.1204 | 0.1935 | 0.9988 | 0.9954 | 0.9879 | 0.9693 |
| Hybrid twin (v8.9) * | 0.0352 | 0.0687 | 0.1153 | 0.1935 | 0.9989 | 0.9959 | 0.9889 | 0.9690 |
| A3 PG-GMamba-DT | 0.0373 | 0.0733 | 0.1201 | 0.1960 | 0.9987 | 0.9954 | 0.9880 | 0.9683 |
| A2 PG-GraphMamba | 0.0583 | 0.0931 | 0.1450 | 0.2377 | 0.9971 | 0.9926 | 0.9813 | 0.9486 |
| A1 GraphMamba | 0.0570 | 0.0831 | 0.1233 | 0.1942 | 0.9974 | 0.9945 | 0.9876 | 0.9690 |
| A0 Mamba | 0.0618 | 0.1018 | 0.1595 | 0.2536 | 0.9965 | 0.9907 | 0.9763 | 0.9373 |
| Linear change model (5c) * | 0.0365 | 0.0725 | 0.1218 | 0.1962 | 0.9987 | 0.9951 | 0.9866 | 0.9667 |
| Linear-Delta | 0.0359 | 0.0706 | 0.1202 | 0.2057 | 0.9988 | 0.9955 | 0.9873 | 0.9641 |
| RF-PhysicsResidual | 0.0392 | 0.0873 | 0.1776 | 0.2741 | 0.9985 | 0.9933 | 0.9698 | 0.9346 |
| XGBoost-Delta | 0.0506 | 0.1086 | 0.1750 | 0.3335 | 0.9972 | 0.9878 | 0.9736 | 0.9049 |

## How to read these numbers

- R² is 0.90–0.999 for every model, persistence included, because 1-minute DO changes slowly. R² cannot separate the models, so do not use it to rank them. Use RMSE, or skill vs persistence with its 95% interval (tables 16, 16b and 18).
- The lowest RMSE in one cell is not always a real win. RF-PhysicsResidual has the lowest RMSE in S4 at 10–60 min and in S3 at 10 min, but its 95% interval crosses zero in those cells, and it is clearly worse than persistence in 8 of 16 cells (up to −154% in S2). The hybrid twin is the only model that is never clearly worse.
- At 120 min no model is clearly better than persistence in any sonde.
