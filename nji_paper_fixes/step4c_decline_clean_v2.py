# -*- coding: utf-8 -*-
# step4c_decline_clean_v2.py
# =====================================================================
# STEP 4c (v2) - decline early warning, with a fair baseline and a
# threshold that is NOT chosen on the evaluation data.
#
# What changed from v1:
#  1. Baselines.
#     v1 called "-DO_now" persistence. It is not: persistence predicts
#     zero change, so it has no score to rank declines (AUC = 0.5 by
#     definition, it cannot raise a decline alarm). "-DO_now" is a
#     LEVEL rule, and its AUC was often far below 0.5 (e.g. 0.27),
#     meaning the opposite sign ("DO is high now -> it will fall")
#     works well. v2 reports:
#       B1  persistence     : AUC 0.5 by definition (no decline signal)
#       B1L current-DO level: score = +/- DO_now, sign chosen on the
#                             CALIBRATION part only
#       B2  AI twin         : predicted drop = DO_now - y_pred
#       B2U AI twin + unc.  : predicted drop / pred_std
#  2. Threshold. v1 set the 5%-false-alarm threshold on the TEST
#     non-events. v2 sets it on calibration data and then applies it
#     to the evaluation data, so the false-alarm rate there is
#     measured, not forced.
#       - if PG_GMamba_DT_validation_predictions.csv exists (see README
#         patch): calibration = validation, evaluation = full test
#       - otherwise: calibration = first 30% of the test period,
#         evaluation = last 70% (with an h-minute purge gap)
#  3. Overlap. Consecutive decline minutes are mostly the same event.
#     v2 also counts EPISODES (event minutes merged when < 30 min
#     apart) and reports episode recall and false-alarm episodes/day.
#  4. Uncertainty. 95% CIs by 1-day block bootstrap, and a paired CI
#     for AUC(B2) - AUC(B1L): if its lower end is > 0 the twin beats
#     the level rule in that tank-horizon.
#
# Read-only. Run:  python step4c_decline_clean_v2.py
# =====================================================================

import os
import numpy as np
import pandas as pd

from common import (find_v4_test, load_preds, V4_VAL, B_DIR, NODES,
                    day_blocks, block_boot_indices, auc, to_minutes)

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 240)

DROP = 0.5              # a decline = DO falls >= 0.5 mg/L over the horizon
FAR = 0.05              # target false-alarm rate (set on calibration data)
CAL_FRAC = 0.30         # fallback: first 30% of test period = calibration
EPISODE_GAP_MIN = 30    # event minutes closer than this = one episode
N_BOOT = 200
MIN_EVENTS = 10


def add_do_now(df):
    """DO observed at the forecast origin, taken from y_true of any forecast
    that landed on that row (origin_index + horizon)."""
    out = []
    for nd, gm in df.groupby("node"):
        s = pd.Series(gm["y_true"].to_numpy(float),
                      index=(gm["origin_index"] + gm["horizon_min"]).to_numpy(int))
        s = s[np.isfinite(s.to_numpy())]
        s = s[~s.index.duplicated()]
        g = gm.copy()
        g["do_now"] = s.reindex(g["origin_index"].to_numpy(int)).to_numpy()
        out.append(g)
    return pd.concat(out)


def episodes(ts_min, flag):
    """Episode id for each True in flag (merge when gap <= EPISODE_GAP_MIN); -1 elsewhere."""
    ep = np.full(len(flag), -1)
    idx = np.flatnonzero(flag)
    if len(idx) == 0:
        return ep, 0
    t = ts_min[idx]
    new = np.r_[True, np.diff(t) > EPISODE_GAP_MIN]
    ep[idx] = np.cumsum(new) - 1
    return ep, int(new.sum())


def scores_for(g, sign_level):
    s = {"B1L_level": sign_level * g["do_now"].to_numpy(float),
         "B2_AI_twin": (g["do_now"] - g["y_pred"]).to_numpy(float)}
    if "pred_std" in g.columns:
        s["B2U_AI_twin_unc"] = s["B2_AI_twin"] / np.maximum(g["pred_std"].to_numpy(float), 1e-6)
    return s


def evaluate(cal, ev, nd, hz):
    yc = ((cal["do_now"] - cal["y_true"]) >= DROP).to_numpy()
    ye = ((ev["do_now"] - ev["y_true"]) >= DROP).to_numpy()
    if yc.sum() < 1 or ye.sum() < MIN_EVENTS:
        return []
    # sign of the level rule chosen on calibration only
    a_pos = auc(yc, cal["do_now"].to_numpy(float))
    sign = 1.0 if (np.isfinite(a_pos) and a_pos >= 0.5) else -1.0
    sc_cal = scores_for(cal, sign)
    sc_ev = scores_for(ev, sign)

    ts_min = to_minutes(ev["origin_timestamp"])
    days = max((ts_min.max() - ts_min.min()) / 1440.0, 1e-9)
    ev_id, n_ep = episodes(ts_min, ye)
    blocks = day_blocks(ev["origin_timestamp"])

    rows = [dict(node=nd, horizon=hz, config="B1_persistence", events_min=int(ye.sum()),
                 episodes=n_ep, AUC=0.5, AUC_CI95="by definition",
                 realized_FAR=np.nan, recall_min=np.nan, episode_recall=np.nan,
                 precision=np.nan, false_alarm_episodes_per_day=np.nan, note="predicts no change")]

    boot = {k: [] for k in sc_ev}
    for bi in block_boot_indices(blocks, N_BOOT, seed=hz):
        for k, s in sc_ev.items():
            boot[k].append(auc(ye[bi], s[bi]))
    boot = {k: np.asarray(v, float) for k, v in boot.items()}

    for name, s_ev in sc_ev.items():
        s_cal = sc_cal[name]
        neg = s_cal[(~yc) & np.isfinite(s_cal)]
        tau = float(np.quantile(neg, 1 - FAR))
        alarm = np.isfinite(s_ev) & (s_ev >= tau)
        a = auc(ye, s_ev)
        lo, hi = np.nanpercentile(boot[name], [2.5, 97.5])
        caught = len(np.unique(ev_id[alarm & ye])) if n_ep else 0
        _, n_fa_ep = episodes(ts_min, alarm & ~ye)
        rows.append(dict(
            node=nd, horizon=hz, config=name, events_min=int(ye.sum()), episodes=n_ep,
            AUC=round(a, 3), AUC_CI95=f"[{lo:.3f}, {hi:.3f}]",
            realized_FAR=round(float(alarm[~ye].mean()), 3),
            recall_min=round(float(alarm[ye].mean()), 3),
            episode_recall=round(caught / n_ep, 3) if n_ep else np.nan,
            precision=round(float(ye[alarm].mean()), 3) if alarm.any() else np.nan,
            false_alarm_episodes_per_day=round(n_fa_ep / days, 2),
            note=("level sign = +DO_now (high DO -> decline)" if (name == "B1L_level" and sign > 0)
                  else "level sign = -DO_now" if name == "B1L_level" else "")))

    d = boot["B2_AI_twin"] - boot["B1L_level"]
    dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
    diff = dict(node=nd, horizon=hz,
                AUC_twin_minus_level=round(sc_auc(ye, sc_ev, "B2_AI_twin") - sc_auc(ye, sc_ev, "B1L_level"), 3),
                CI95=f"[{dlo:.3f}, {dhi:.3f}]",
                verdict=("twin better" if dlo > 0 else "level better" if dhi < 0 else "no clear difference"))
    return rows, diff


def sc_auc(y, sc, k):
    return auc(y, sc[k])


def main():
    print("=" * 76)
    print("STEP 4c v2 - DECLINE EARLY WARNING (fair baseline, threshold not set on eval data)")
    print("=" * 76)
    path = find_v4_test()
    if not path:
        print("Missing V4 predictions file.")
        raise SystemExit(1)
    test = add_do_now(load_preds(path))
    use_val = os.path.isfile(V4_VAL)
    if use_val:
        val = add_do_now(load_preds(V4_VAL))
        print("Calibration = VALIDATION file:", V4_VAL)
        print("Evaluation  = full locked test")
    else:
        print("Validation predictions not found -> calibration = first "
              f"{int(CAL_FRAC * 100)}% of the test period, evaluation = the rest.")
        print("(Apply the README patch and re-run the pipeline to use validation instead.)")

    all_rows, diffs = [], []
    for nd in NODES:
        for hz in sorted(test["horizon_min"].unique()):
            g = test[(test["node"] == nd) & (test["horizon_min"] == hz)]
            g = g[np.isfinite(g["do_now"]) & np.isfinite(g["y_true"]) & np.isfinite(g["y_pred"])]
            g = g.sort_values("origin_timestamp")
            if use_val:
                c = val[(val["node"] == nd) & (val["horizon_min"] == hz)]
                c = c[np.isfinite(c["do_now"]) & np.isfinite(c["y_true"]) & np.isfinite(c["y_pred"])]
                e = g
            else:
                cut = g["origin_timestamp"].quantile(CAL_FRAC)
                c = g[g["origin_timestamp"] + pd.Timedelta(minutes=int(hz)) <= cut]
                e = g[g["origin_timestamp"] >= cut]
            if len(c) < 400 or len(e) < 400:
                continue
            out = evaluate(c, e, nd, int(hz))
            if out:
                rows, diff = out
                all_rows += rows
                diffs.append(diff)

    res = pd.DataFrame(all_rows)
    dif = pd.DataFrame(diffs)
    for nd in NODES:
        sub = res[res["node"] == nd]
        if len(sub):
            print(f"\n=== {nd} ===")
            print(sub.drop(columns="node").to_string(index=False))

    print("\n" + "-" * 76)
    print("AI twin vs current-DO level rule: AUC difference, paired block-bootstrap CI")
    print("-" * 76)
    print(dif.to_string(index=False))
    print("\nVerdict counts:", dif["verdict"].value_counts().to_dict())

    print("\n" + "-" * 76)
    print("SUMMARY (mean over tank-horizons; evaluation data only)")
    print("-" * 76)
    cols = ["AUC", "realized_FAR", "recall_min", "episode_recall", "false_alarm_episodes_per_day"]
    summ = res[res["config"] != "B1_persistence"].groupby("config")[cols].mean().round(3)
    print(summ.to_string())
    print("\nRead recall against realized_FAR: recall close to the false-alarm")
    print("rate means the alarm is no better than chance at that threshold.")

    os.makedirs(B_DIR, exist_ok=True)
    res.to_csv(os.path.join(B_DIR, "decline_clean_v2.csv"), index=False)
    dif.to_csv(os.path.join(B_DIR, "decline_twin_vs_level_v2.csv"), index=False)
    print("\nSaved:", os.path.join(B_DIR, "decline_clean_v2.csv"))
    print("Saved:", os.path.join(B_DIR, "decline_twin_vs_level_v2.csv"))
    print("=" * 76)


if __name__ == "__main__":
    main()
