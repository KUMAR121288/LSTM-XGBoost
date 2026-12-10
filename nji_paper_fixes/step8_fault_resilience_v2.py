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

from common import find_v4_test, load_preds, ACI_V2, B_DIR, NODES, to_minutes

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 240)

HZ = 10
EP_LEN = 60          # minutes per injected fault episode
N_EP = 200           # episodes per tank per fault type
K, M = 3, 5          # flag when K of last M readings are outside the band
SEED = 42
FAULTS = ["dropout", "stuck", "offset_0.5", "offset_1.0", "offset_2.0", "ramp_0_to_1.0"]
BAD_CLEAN_RATE = 0.15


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
    return starts[starts >= M]          # need M-1 clean readings before the start


def run_band(g, lo, up, band_name, rng):
    yt = g["y_true"].to_numpy(float)
    ts_min = to_minutes(g["origin_timestamp"])
    m = np.isfinite(yt) & np.isfinite(lo) & np.isfinite(up)
    yt, lo, up, ts_min = yt[m], lo[m], up[m], ts_min[m]
    out_clean = (yt < lo) | (yt > up)
    days = max((ts_min.max() - ts_min.min()) / 1440.0, 1e-9)
    clean_rate = float(out_clean.mean())
    clean_fa_day = onsets(rule_flags(out_clean), ts_min) / days

    starts = contiguous_starts(ts_min)
    if len(starts) == 0:
        return None
    # non-overlapping random episodes
    rng.shuffle(starts)
    chosen, used = [], np.zeros(len(yt), bool)
    for s in starts:
        if not used[s:s + EP_LEN].any():
            chosen.append(s)
            used[max(0, s - M):s + EP_LEN] = True
        if len(chosen) == N_EP:
            break

    row = dict(band=band_name, n=len(yt), clean_outside_rate=round(clean_rate, 3),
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
        bands["ACI_v2"] = a
        print("Adaptive band:", ACI_V2)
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
            r = run_band(g, g["lower95"].to_numpy(float), g["upper95"].to_numpy(float),
                         name, np.random.default_rng(SEED))
            if r:
                rows.append(dict(node=nd, **r))
    res = pd.DataFrame(rows)

    det_cols = ["node", "band", "clean_outside_rate", "clean_false_alarms_per_day"] + \
               [f"{k}_detect" for k in FAULTS]
    print("\nEPISODE DETECTION RATE (fraction of injected episodes flagged)")
    print(res[det_cols].to_string(index=False))
    print("\nMEDIAN MINUTES TO DETECT")
    print(res[["node", "band"] + [f"{k}_min_to_detect" for k in FAULTS]].to_string(index=False))
    print("\nPER-READING LIFT over the clean outside-rate (0 = indistinguishable from clean)")
    print(res[["node", "band"] + [f"{k}_reading_lift" for k in FAULTS]].to_string(index=False))

    print("\nINTERPRETATION (from the numbers above):")
    for name in res["band"].unique():
        sub = res[res["band"] == name]
        print(f"  [{name}]")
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
            word = "reliably" if d >= 0.9 and lift > 0.3 else "partly" if lift > 0.1 else "NOT"
            print(f"    {k:14s}: {word} detected (episodes {d:.2f}, reading lift {lift:+.2f})")
        print(f"    clean false alarms: {sub['clean_false_alarms_per_day'].mean():.1f} per day per tank")
    print("  These are SYNTHETIC faults on the locked-test period, not real sensor failures.")

    os.makedirs(B_DIR, exist_ok=True)
    fp = os.path.join(B_DIR, "B3_fault_detection_v2.csv")
    res.to_csv(fp, index=False)
    print("\nSaved:", fp)
    print("=" * 76)


if __name__ == "__main__":
    main()
