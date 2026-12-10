# -*- coding: utf-8 -*-
"""
Shared helpers for the corrected step 3 / 4c / 8 scripts.
Put this file in the same folder as the three step scripts.
"""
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
