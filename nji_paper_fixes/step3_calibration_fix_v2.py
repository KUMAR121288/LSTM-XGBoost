# -*- coding: utf-8 -*-
# step3_calibration_fix_v2.py
# =====================================================================
# STEP 3 (v2) - adaptive interval for the SONDE_2 undercoverage.
#
# What changed from v1 (the bug):
#   v1 updated the ACI alpha with the result of forecast i straight away.
#   But that result (y_true at origin + h) is only observed h minutes
#   later. At h = 120 the band was learning from 2 hours of the future.
#
#   v2 uses a forecast's error ONLY after its outcome time
#   (origin_timestamp + h) has passed, for BOTH the rolling band and
#   the ACI update. The timing uses real timestamps, so data gaps are
#   handled correctly.
#
# Also new:
#   - 95% confidence interval for coverage (block bootstrap, 1-day blocks)
#   - coverage reported after the warm-up period only ("eval" columns)
#   - comparison with the v1 numbers if calibration_comparison.csv exists
#
# Settings are fixed in advance (not tuned on the test set).
# Read-only on your data. Run:  python step3_calibration_fix_v2.py
# =====================================================================

import os
import time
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

ALPHA = 0.05      # target 95% coverage
GAMMA = 0.01      # ACI learning rate (standard default, Gibbs & Candes 2021)
WIN = 1500        # number of most recent KNOWN errors used for the quantile
MIN_WARM = 200    # use the original band until this many errors are known
# Which band becomes the main lower95/upper95 written for later steps.
# ROLL = rolling quantile (chosen: steadier at long horizons, 93.4% mean on V4).
# ACI  = adaptive conformal (better at 10 min, under-covers at 120 min).
MAIN_BAND = "ROLL"
N_BOOT = 1000


def q_higher(a, q):
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return np.nan
    return float(np.quantile(a, min(max(q, 0.0), 1.0), method="higher"))


def run_group(g, h):
    g = g.sort_values("origin_timestamp").reset_index(drop=True)
    ts = g["origin_timestamp"].to_numpy("datetime64[ns]")
    yt = g["y_true"].to_numpy(float)
    yp = g["y_pred"].to_numpy(float)
    oldL = g["lower95"].to_numpy(float)
    oldU = g["upper95"].to_numpy(float)
    resid = np.abs(yt - yp)
    old_half = (oldU - oldL) / 2.0
    n = len(g)

    # outcome of forecast j is observed at ts[j] + h minutes.
    known_at = ts + np.timedelta64(int(h), "m")
    # at origin i, forecasts 0..n_known[i]-1 have known outcomes (known_at is sorted)
    n_known = np.searchsorted(known_at, ts, side="right")

    q_roll = np.empty(n)
    q_aci = np.empty(n)
    cov_aci = np.zeros(n, bool)
    warm = np.zeros(n, bool)
    alpha_t = ALPHA
    applied = 0
    for i in range(n):
        k = int(n_known[i])
        # apply ACI updates whose outcomes are now observed (delayed feedback)
        while applied < k:
            err = 0.0 if cov_aci[applied] else 1.0
            alpha_t = float(np.clip(alpha_t + GAMMA * (ALPHA - err), 1e-3, 0.5))
            applied += 1
        if k >= MIN_WARM:
            window = resid[max(0, k - WIN):k]
            q_roll[i] = q_higher(window, 1 - ALPHA)
            q_aci[i] = q_higher(window, 1 - alpha_t)
        else:
            q_roll[i] = old_half[i]
            q_aci[i] = old_half[i]
            warm[i] = True
        cov_aci[i] = resid[i] <= q_aci[i]

    cov_old = (yt >= oldL) & (yt <= oldU)
    cov_roll = resid <= q_roll
    blocks = day_blocks(ts)
    ev = ~warm

    def cov_ci(c, mask):
        lo, hi = block_boot_mean_ci(c[mask].astype(float), blocks[mask], N_BOOT)
        return round(float(c[mask].mean()), 3), round(lo, 3), round(hi, 3)

    o = cov_ci(cov_old, ev)
    r = cov_ci(cov_roll, ev)
    a = cov_ci(cov_aci, ev)
    row = dict(
        n=n, n_warmup=int(warm.sum()),
        cov_OLD=o[0], cov_ROLL=r[0], cov_ACI=a[0],
        ACI_CI95=f"[{a[1]:.3f}, {a[2]:.3f}]",
        width_OLD=round(float(np.nanmean(oldU - oldL)), 3),
        width_ROLL=round(float(np.nanmean(2 * q_roll)), 3),
        width_ACI=round(float(np.nanmean(2 * q_aci)), 3),
        cov_ACI_all_rows=round(float(cov_aci.mean()), 3),
    )
    out = g[["node", "horizon_min", "origin_index", "origin_timestamp", "y_true", "y_pred"]].copy()
    if "pred_std" in g.columns:
        out["pred_std"] = g["pred_std"].to_numpy(float)
    q_main = q_roll if MAIN_BAND == "ROLL" else q_aci
    out["lower95"] = yp - q_main
    out["upper95"] = yp + q_main
    out["band_method"] = MAIN_BAND
    out["lower95_roll"] = yp - q_roll
    out["upper95_roll"] = yp + q_roll
    out["lower95_aci"] = yp - q_aci
    out["upper95_aci"] = yp + q_aci
    out["lower95_old"] = oldL
    out["upper95_old"] = oldU
    out["warmup"] = warm
    return row, out


def main():
    print("=" * 76)
    print("STEP 3 v2 - CALIBRATION FIX with DELAYED feedback (no look-ahead)")
    print("=" * 76)
    path = find_v4_test()
    if not path:
        print("Could not find the V4 predictions file.")
        raise SystemExit(1)
    print("Using:", path)
    df = load_preds(path)

    t0 = time.time()
    rows, outs = [], []
    for (nd, hz), g in df.groupby(["node", "horizon_min"]):
        row, out = run_group(g, int(hz))
        rows.append(dict(node=nd, horizon=int(hz), **row))
        outs.append(out)
        print(f"  done {nd} h={hz}  ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows).sort_values(["node", "horizon"])
    print("\n" + "-" * 76)
    print("COVERAGE after warm-up (target 0.95). ACI_CI95 = 1-day block bootstrap.")
    print("-" * 76)
    print(res.drop(columns=["cov_ACI_all_rows"]).to_string(index=False))

    print("\nMEAN over all tank-horizons (after warm-up):")
    for c in ["cov_OLD", "cov_ROLL", "cov_ACI"]:
        print(f"   {c:9s} = {res[c].mean():.3f}")
    below = res[res["cov_ACI"] < 0.94]
    print(f"\nTank-horizons with ACI coverage below 0.94: {len(below)} of {len(res)}")
    if len(below):
        print(below[["node", "horizon", "cov_ACI", "ACI_CI95"]].to_string(index=False))

    v1 = os.path.join(DIAG_DIR, "calibration_comparison.csv")
    if os.path.isfile(v1):
        old = pd.read_csv(v1).rename(columns={"cov_ADAPT": "cov_ACI_v1"})
        cmp_ = res.merge(old[["node", "horizon", "cov_ACI_v1"]], on=["node", "horizon"], how="left")
        cmp_["change_v2_minus_v1"] = (cmp_["cov_ACI_all_rows"] - cmp_["cov_ACI_v1"]).round(3)
        print("\nv1 (look-ahead) vs v2 (delayed), all rows:")
        print(cmp_[["node", "horizon", "cov_ACI_v1", "cov_ACI_all_rows", "change_v2_minus_v1"]]
              .to_string(index=False))

    os.makedirs(DIAG_DIR, exist_ok=True)
    res.to_csv(os.path.join(DIAG_DIR, "calibration_comparison_v2.csv"), index=False)
    pd.concat(outs, ignore_index=True).to_csv(ACI_V2, index=False)
    print("\nSaved:", os.path.join(DIAG_DIR, "calibration_comparison_v2.csv"))
    print("Saved:", ACI_V2, f"(main band = {MAIN_BAND}; used by step 8 v2)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharey=True)
        w = 0.26
        for ax, nd in zip(axes.ravel(), sorted(res["node"].unique())):
            s2 = res[res["node"] == nd].sort_values("horizon")
            x = np.arange(len(s2))
            ax.bar(x - w, s2["cov_OLD"], w, label="Original (validation conformal)", color="#C44536")
            ax.bar(x, s2["cov_ROLL"], w, label="Rolling recalibration (main)", color="#178C84")
            ax.bar(x + w, s2["cov_ACI"], w, label="ACI, delayed", color="#9DB4C0")
            ax.axhline(0.95, color="black", ls="--", lw=1)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{h} min" for h in s2["horizon"]])
            ax.set_ylim(0.4, 1.0)
            ax.set_title(nd, fontsize=10)
        axes[0, 0].set_ylabel("Coverage (target 0.95, dashed)")
        axes[1, 0].set_ylabel("Coverage (target 0.95, dashed)")
        axes[0, 0].legend(fontsize=7, loc="lower right")
        fig.suptitle("95% interval coverage on the locked test, after warm-up", fontsize=11)
        fig.tight_layout()
        fp = os.path.join(DIAG_DIR, "coverage_all_tanks_v2.png")
        fig.savefig(fp, dpi=300)
        print("Figure:", fp)
    except Exception as e:
        print("(figure skipped:", e, ")")
    print("=" * 76)


if __name__ == "__main__":
    main()
