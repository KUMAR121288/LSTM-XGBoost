# -*- coding: utf-8 -*-
# step8_fault_resilience_v2.py
# =====================================================================
# STEP 8 (v2) - B3 sensor-fault detection (SYNTHETIC injected faults)
#
# What changed from v1:
#  1. Intervals. v1 used the original V4 band, which under-covers
#     SONDE_2 (47% of CLEAN readings were flagged). v2 runs on the
#     adaptive band from step 3 v2 (and the original band side by
#     side, for comparison). Run step 3 v2 first.
#  2. Real fault episodes. v1 replaced every reading with the value
#     30 min earlier (a delay, not a stuck sensor) and scored single
#     readings. v2 injects 60-minute fault EPISODES at random times:
#       dropout : reading = 0
#       stuck   : reading frozen at the value at episode start
#       offset  : reading + 0.5 / 1.0 / 2.0 mg/L
#       ramp    : reading + a drift growing from 0 to 1.0 mg/L
#  3. Detection rule. A single reading outside the band is not an
#     alarm. v2 flags a fault when K of the last M readings are outside
#     the band (default 3 of 5). It reports, per fault type:
#       episode detection rate, median minutes to detect,
#       and the rule's false-alarm episodes per day on CLEAN data.
#     The per-reading rate is kept, next to the clean rate, as "lift".
#  4. The interpretation is printed from the numbers (v1 had a fixed
#     sentence that contradicted its own table).
#
# Read-only. Run:  python step8_fault_resilience_v2.py
# =====================================================================

import os
import numpy as np
import pandas as pd


# ---- shared helpers (inlined so this file runs on its own, e.g. pasted into one Jupyter cell) ----
import os
import glob
import numpy as np
import pandas as pd

BASE = r"C:\Users\User\Desktop\수질에너지"
if not os.path.isdir(BASE):
    BASE = os.getcwd()

V4_TEST = os.path.join(BASE, "FINAL_RESULTS_V4", "predictions",
                       "PG_GMamba_DT_locked_test_with_intervals.csv")
# Written only after the optional one-line patch in README (calibrate_conformal).
V4_VAL = os.path.join(BASE, "FINAL_RESULTS_V4", "predictions",
                      "PG_GMamba_DT_validation_predictions.csv")
DIAG_DIR = os.path.join(BASE, "SONDE2_DIAGNOSIS")
B_DIR = os.path.join(BASE, "B0_B4_COMPARISON")
ACI_V2 = os.path.join(DIAG_DIR, "ADAPTIVE_intervals_v2.csv")

NODES = ["SONDE_1", "SONDE_2", "SONDE_3", "SONDE_4"]


def find_v4_test():
    if os.path.isfile(V4_TEST):
        return V4_TEST
    hits = [f for f in glob.glob(os.path.join(BASE, "**", "*.csv"), recursive=True)
            if "locked_test_with_intervals" in os.path.basename(f) and "V4" in f]
    return hits[0] if hits else None


def load_preds(path):
    df = pd.read_csv(path)
    df["origin_timestamp"] = pd.to_datetime(df["origin_timestamp"])
    return df


def day_blocks(ts):
    """Integer day id per row (block for the block bootstrap)."""
    d = pd.to_datetime(pd.Series(ts)).dt.floor("D")
    return pd.factorize(d)[0]


def block_boot_mean_ci(x, blocks, n_boot=1000, seed=0):
    """95% CI of mean(x) resampling whole days (keeps autocorrelation inside a day)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, blocks = x[ok], np.asarray(blocks)[ok]
    if len(x) == 0:
        return np.nan, np.nan
    ub, inv = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inv, weights=x)
    cnts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ub), size=(n_boot, len(ub)))
    est = sums[pick].sum(1) / np.maximum(cnts[pick].sum(1), 1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def block_boot_indices(blocks, n_boot, seed=0):
    """Yield row-index arrays for a day-block bootstrap."""
    blocks = np.asarray(blocks)
    order = np.argsort(blocks, kind="stable")
    ub, start = np.unique(blocks[order], return_index=True)
    end = np.r_[start[1:], len(order)]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, len(ub), size=len(ub))
        yield np.concatenate([order[start[p]:end[p]] for p in pick])


def auc(y, s):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank(method="average").to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def to_minutes(ts):
    """Minutes since 1970 as float, whatever the datetime resolution (ns/us/ms)."""
    t = pd.to_datetime(pd.Series(ts)).to_numpy("datetime64[ns]")
    return t.astype("int64") / 60e9
# ---- end of shared helpers ----

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 240)

HZ = 10
EP_LEN = 60          # minutes per injected fault episode
N_EP = 200           # episodes per tank per fault type
K, M = 3, 5          # flag when K of last M readings are outside the band
SEED = 42
FAULTS = ["dropout", "stuck", "offset_0.5", "offset_1.0", "offset_2.0", "ramp_0_to_1.0"]
BAD_CLEAN_RATE = 0.15
# Flatline (stuck-sensor) check: the band cannot see a sensor frozen at a
# plausible value, so the combined detector also flags a reading that has not
# changed at all (range <= FLAT_EPS) over the last FLAT_N minutes.
FLAT_N = 15
FLAT_EPS = 1e-6
DETECTORS = ["band", "band+flatline"]


def rule_flags(outside):
    """True where at least K of the last M readings (incl. this one) are outside."""
    c = np.convolve(outside.astype(int), np.ones(M, int), mode="full")[:len(outside)]
    return c >= K


def onsets(flag, ts_min):
    """Number of separate alarm episodes (rising edges, or a time gap > M min)."""
    idx = np.flatnonzero(flag)
    if len(idx) == 0:
        return 0
    t = ts_min[idx]
    return int(np.sum(np.r_[True, (np.diff(idx) > 1) | (np.diff(t) > M)]))


def inject(kind, y_seg):
    if kind == "dropout":
        return np.zeros_like(y_seg)
    if kind == "stuck":
        return np.full_like(y_seg, y_seg[0])
    if kind.startswith("offset_"):
        return y_seg + float(kind.split("_")[1])
    if kind.startswith("ramp_"):
        return y_seg + np.linspace(0.0, float(kind.split("_")[-1]), len(y_seg))
    raise ValueError(kind)


def contiguous_starts(ts_min):
    """Start indices where the next EP_LEN readings are 1 minute apart (no gap)."""
    ok = np.r_[np.diff(ts_min) <= 1.5, False]
    run = np.convolve(ok.astype(int), np.ones(EP_LEN - 1, int), mode="valid")
    starts = np.flatnonzero(run == EP_LEN - 1)
    return starts[starts >= max(M, FLAT_N)]   # need clean history before the start


def flat_flags(y):
    """True where the last FLAT_N readings (incl. this one) vary by <= FLAT_EPS."""
    s = pd.Series(y)
    rng_ = s.rolling(FLAT_N, min_periods=FLAT_N).max() - s.rolling(FLAT_N, min_periods=FLAT_N).min()
    return (rng_ <= FLAT_EPS).to_numpy()


def run_band(g, lo, up, band_name, rng, detector="band"):
    yt = g["y_true"].to_numpy(float)
    ts_min = to_minutes(g["origin_timestamp"])
    m = np.isfinite(yt) & np.isfinite(lo) & np.isfinite(up)
    yt, lo, up, ts_min = yt[m], lo[m], up[m], ts_min[m]
    out_clean = (yt < lo) | (yt > up)
    days = max((ts_min.max() - ts_min.min()) / 1440.0, 1e-9)
    clean_rate = float(out_clean.mean())
    use_flat = detector == "band+flatline"
    clean_alarm = rule_flags(out_clean)
    if use_flat:
        clean_alarm = clean_alarm | flat_flags(yt)
    clean_fa_day = onsets(clean_alarm, ts_min) / days

    starts = contiguous_starts(ts_min)
    if len(starts) == 0:
        return None
    # non-overlapping random episodes
    rng.shuffle(starts)
    chosen, used = [], np.zeros(len(yt), bool)
    for s in starts:
        if not used[s:s + EP_LEN].any():
            chosen.append(s)
            used[max(0, s - max(M, FLAT_N)):s + EP_LEN] = True
        if len(chosen) == N_EP:
            break

    row = dict(band=band_name, detector=detector, n=len(yt), clean_outside_rate=round(clean_rate, 3),
               clean_false_alarms_per_day=round(clean_fa_day, 1))
    for kind in FAULTS:
        det, t_det, read_rate = 0, [], []
        for s in chosen:
            seg = slice(s, s + EP_LEN)
            yf = inject(kind, yt[seg])
            out_f = (yf < lo[seg]) | (yf > up[seg])
            read_rate.append(out_f.mean())
            hist = np.r_[out_clean[s - (M - 1):s], out_f]
            fl = rule_flags(hist)[M - 1:]
            if use_flat:
                yh = np.r_[yt[s - (FLAT_N - 1):s], yf]
                fl = fl | flat_flags(yh)[FLAT_N - 1:]
            if fl.any():
                det += 1
                t_det.append(int(np.argmax(fl)))
        row[f"{kind}_detect"] = round(det / len(chosen), 3)
        row[f"{kind}_min_to_detect"] = float(np.median(t_det)) if t_det else np.nan
        row[f"{kind}_reading_lift"] = round(float(np.mean(read_rate)) - clean_rate, 3)
    row["episodes"] = len(chosen)
    return row


def main():
    print("=" * 76)
    print("STEP 8 v2 - B3 SENSOR-FAULT DETECTION (synthetic fault episodes)")
    print("=" * 76)
    bands = {}
    if os.path.isfile(ACI_V2):
        a = load_preds(ACI_V2)
        a = a[a["horizon_min"] == HZ]
        if "warmup" in a.columns:
            a = a[~a["warmup"].astype(bool)]
        bands["RECAL_v2"] = a
        print("Recalibrated band (step 3 v2):", ACI_V2)
    else:
        print("ADAPTIVE_intervals_v2.csv not found - run step3_calibration_fix_v2.py first.")
    path = find_v4_test()
    if path:
        o = load_preds(path)
        bands["ORIGINAL"] = o[o["horizon_min"] == HZ]
        print("Original band:", path)
    if not bands:
        raise SystemExit(1)
    print(f"Horizon {HZ} min | {EP_LEN}-min episodes | rule = {K} of last {M} readings outside")

    rows = []
    for name, df in bands.items():
        for nd in NODES:
            g = df[df["node"] == nd].sort_values("origin_timestamp")
            if len(g) < 1000:
                continue
            for det in DETECTORS:
                r = run_band(g, g["lower95"].to_numpy(float), g["upper95"].to_numpy(float),
                             name, np.random.default_rng(SEED), detector=det)
                if r:
                    rows.append(dict(node=nd, **r))
    res = pd.DataFrame(rows)

    det_cols = ["node", "band", "detector", "clean_outside_rate", "clean_false_alarms_per_day"] + \
               [f"{k}_detect" for k in FAULTS]
    print("\nEPISODE DETECTION RATE (fraction of injected episodes flagged)")
    print(res[det_cols].to_string(index=False))
    print("\nMEDIAN MINUTES TO DETECT")
    print(res[["node", "band", "detector"] + [f"{k}_min_to_detect" for k in FAULTS]].to_string(index=False))
    print("\nPER-READING LIFT over the clean outside-rate (0 = indistinguishable from clean)")
    print(res[res["detector"] == "band"][["node", "band"] + [f"{k}_reading_lift" for k in FAULTS]]
          .to_string(index=False))

    print("\nINTERPRETATION (from the numbers above):")
    for (name, det), sub in res.groupby(["band", "detector"], sort=False):
        print(f"  [{name} | detector: {det}]")
        bad = sub[sub["clean_outside_rate"] > BAD_CLEAN_RATE]["node"].tolist()
        if bad:
            print(f"    band too narrow on clean data (> {BAD_CLEAN_RATE:.0%} outside): {bad}"
                  " -> detection there is not meaningful; left out of the means below")
            sub = sub[~sub["node"].isin(bad)]
            if sub.empty:
                continue
        for k in FAULTS:
            d = sub[f"{k}_detect"].mean()
            lift = sub[f"{k}_reading_lift"].mean()
            word = "reliably" if d >= 0.9 else "partly" if d >= 0.5 else "NOT"
            print(f"    {k:14s}: {word} detected (episodes {d:.2f}, band reading lift {lift:+.2f})")
        print(f"    clean false alarms: {sub['clean_false_alarms_per_day'].mean():.1f} per day per tank")
    print("  These are SYNTHETIC faults on the locked-test period, not real sensor failures.")

    os.makedirs(B_DIR, exist_ok=True)
    fp = os.path.join(B_DIR, "B3_fault_detection_v2.csv")
    res.to_csv(fp, index=False)
    print("\nSaved:", fp)
    print("=" * 76)


if __name__ == "__main__":
    main()
