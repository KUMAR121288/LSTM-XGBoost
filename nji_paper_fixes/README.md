# Corrected step 3 / 4c / 8 scripts (NJI paper)

These replace `step3_calibration_fix.py`, `step4c_decline_clean.py` and
`step8_fault_resilience.py`. They read the V4 output files only; nothing in
the main pipeline needs to be re-run.

## How to run

Each script is self-contained. Either paste each one into its own Jupyter
cell, or save it as a `.py` file and run it from a terminal. Run them in this
order:

```
python step3_calibration_fix_v2.py
python step4c_decline_clean_v2.py
python step8_fault_resilience_v2.py
```

Step 8 uses the interval file that step 3 writes, so step 3 must run first.
Step 3 takes about 1–3 minutes; the others take under a minute.

The scripts look for data in `C:\Users\User\Desktop\수질에너지`. If that folder
does not exist, they use the folder you run them from.

## What each script fixes

| Script | Problem in the old version | Fix |
|---|---|---|
| `step3_calibration_fix_v2.py` | The ACI band learned from forecast errors h minutes before they are observable (look-ahead). | Each error is used only after `origin_timestamp + h`. Coverage gets a 1-day block-bootstrap 95% CI and is reported after the warm-up. |
| `step4c_decline_clean_v2.py` | `-DO_now` was labelled persistence; the 5% false-alarm threshold was set on test data; overlapping minutes were counted as separate events. | Persistence = AUC 0.5 by definition. A separate current-DO level rule (sign chosen on calibration data). Threshold set on calibration data. Episode counts, false-alarm episodes per day, a paired CI for twin vs level. |
| `step8_fault_resilience_v2.py` | Used the under-covering original band (47% of clean SONDE_2 readings flagged); "stuck" was really a 30-min delay; the printed interpretation contradicted the table. | Uses the step 3 v2 band (original shown for comparison). Injects 60-min fault episodes, flags with a 3-of-5 rule, reports detection rate, time to detect and clean false alarms per day. Interpretation is generated from the numbers. |

## Optional: save validation predictions (better threshold for step 4c)

Without validation predictions, step 4c sets its threshold on the first 30% of
the test period and evaluates on the remaining 70%. To use the validation set
instead, add one line to `calibrate_conformal` in the main pipeline, right
after `vp` is computed:

```python
    _, vp = _predict_loader(full_model, _make_loader(vds, False), device, sp, df, store_rows=True)
    vp.to_csv(OUTPUT_DIR / "predictions" / "PG_GMamba_DT_validation_predictions.csv", index=False, encoding="utf-8-sig")  # NEW
```

Step 4c picks the file up automatically on its next run. This needs a
pipeline re-run, so it is optional.

## Known limitation not fixed here

The main pipeline uses the same validation set for hyperparameter tuning,
early stopping and conformal calibration. Validation errors are therefore
slightly optimistic, which narrows the original intervals. Fixing it means
splitting validation into a tuning half and a calibration half and
re-training. The adaptive band in step 3 v2 does not depend on this.

## Tested

All three scripts were run end to end on synthetic data with the same
columns as `PG_GMamba_DT_locked_test_with_intervals.csv` (including a data
gap). They have not been run on the real V4 files.
