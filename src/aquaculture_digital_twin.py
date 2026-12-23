# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
import re
import math
import warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

"""
FINAL_AQUACULTURE_DT_NO_ENERGY_RESEARCH.py
==========================================
ONE end-to-end research pipeline for the aquaculture water-treatment study.

Fault-aware, physics-guided, multi-source Digital Twin using real PLC data and
Control/Experimental laboratory chemistry. Energy data are NOT used.

CORRECTIONS APPLIED IN THIS VERSION
-----------------------------------
1. Implemented the missing `_predict_loader(...)` helper. It was called by the
   deep-model training/evaluation, the fault-dropout test, and conformal
   calibration, but had no definition, so the whole deep-learning half of the
   pipeline raised NameError. It now runs a deep model over a DataLoader and
   returns (metrics_df, predictions_df) in absolute DO space.
2. The final report now records the ACTUAL selected Mamba backend instead of a
   hardcoded "OFFICIAL_MAMBA" string.
3. Future actuator look-ahead. Earlier versions conditioned every non-persistence
   model (Linear/XGBoost/RF-Physics "planned_action_*" features and every deep
   variant's action encoder) on the mean of the ACTUAL logged actuator states
   over t+1..t+h. That information does not exist at forecast time, and under
   DO-feedback control it encodes the future DO trajectory, so locked-test
   metrics and skill-vs-persistence were optimistic. The behaviour is now set by
   ACTION_INPUT_MODE; the default "HOLD_CURRENT" uses only information available
   at the forecast origin. "FUTURE_REALIZED" reproduces the old behaviour and
   must be reported only as a labelled oracle upper bound.
4. Sensor-fault realism. DO_DEFICIT (= DO_SAT - DO) was computed before bad
   sensor-days were masked, and the fault augmentation / forced-dropout test
   zeroed only the DO channel, so DO stayed recoverable from DO_DEFICIT. Both
   channels are now masked together, and DO_DEFICIT is NaN wherever DO is bad.
5. Fair deep hyperparameter selection. Validation scores used for candidate
   selection and early stopping included the physics penalty, which biased the
   physics-weight search toward the smallest weight. Selection now uses the
   prediction loss only, and every candidate starts from the same random seed.
6. Matched persistence. Deep-model skill vs persistence is now computed against
   persistence on exactly the same test rows as the deep model.
7. Mixed Korean/English column names across raw files are merged into one
   canonical column instead of leaving half-empty duplicates.
8. Paths can be set with the DT_BASE_DIR environment variable, and
   DT_QUICK_CHECK=1 runs a small, fast configuration to check that every stage
   runs before the full (multi-hour) run. Unused physics-tuning code removed.
"""

import os


# ===== EMBEDDED CORRECTED RAW QC V2 =====
warnings.filterwarnings('ignore')
# Data root. Override with the DT_BASE_DIR environment variable if needed.
DATA_ROOT = Path(os.environ.get("DT_BASE_DIR", r"C:\Users\User\Desktop\수질에너지"))
WQ_DIR = DATA_ROOT / "WQ"
OUT_DIR = WQ_DIR / '_FINAL_QC_V2'
RESAMPLE_RULE = '1min'
DO_PHYSICAL_MIN = 0.0
DO_PHYSICAL_MAX = 25.0
DO_LOW = 5.0
DO_VERY_LOW = 4.0
MIN_VALID_POINTS_FOR_DAY = 30
SUSPICIOUS_FLAT_MINUTES = 120.0
ZERO_GLITCH_MAX_MINUTES = 2.0
ZERO_GLITCH_NEIGHBOR_THRESHOLD = 2.0
ZERO_GLITCH_CONTEXT_MINUTES = 5.0
MAX_INTERP_MINUTES = 2

def qc_read_csv_flexible(path: Path, nrows=None):
    last = None
    for enc in ['utf-8-sig', 'utf-8', 'cp949', 'euc-kr', 'latin1']:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False, nrows=nrows)
        except Exception as e:
            last = e
    raise last

def qc_normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out

def qc_norm(s: str) -> str:
    return re.sub('\\s+', '', str(s).strip().lower())

def qc_find_time_col(cols):
    preferred = ['시각', 'timestamp', 'datetime', '일시', '시간', 'time', 'date']
    for key in preferred:
        for c in cols:
            if qc_norm(c) == qc_norm(key):
                return c
    return None

def qc_classify(c: str) -> str:
    s = str(c).strip()
    n = qc_norm(s)
    if '.run' in n or n.endswith('_run') or n == 'run':
        return 'RUN'
    if 'dissolved_oxygen' in n or re.search('(^|[._])do[0-9_]', n) or n.endswith('.do') or (n == 'do'):
        return 'DO'
    if 'temperature' in n or '수온' in s:
        return 'TEMP'
    if re.search('(^|[._])ph($|[._])', n) or n.endswith('.ph'):
        return 'PH'
    if 'salinity' in n or '염도' in s:
        return 'SALINITY'
    if 'conductivity' in n or 'condutivity' in n or '전도' in s:
        return 'CONDUCTIVITY'
    if 'orp' in n:
        return 'ORP'
    if '유량' in s or 'flow' in n:
        return 'FLOW'
    if '수위' in s or 'level' in n:
        return 'LEVEL'
    return 'OTHER'
MEASUREMENT_TYPES = {'DO', 'TEMP', 'PH', 'SALINITY', 'CONDUCTIVITY', 'ORP', 'FLOW', 'LEVEL'}

def qc_sampling_seconds(ts: pd.Series) -> float:
    x = pd.to_datetime(ts, errors='coerce').dropna().sort_values()
    if len(x) < 2:
        return np.nan
    d = x.diff().dt.total_seconds()
    d = d[(d > 0) & np.isfinite(d)]
    return float(d.median()) if len(d) else np.nan

def qc_longest_flat_minutes(values: pd.Series, ts: pd.Series) -> float:
    v = pd.to_numeric(values, errors='coerce').reset_index(drop=True)
    t = pd.to_datetime(ts, errors='coerce').reset_index(drop=True)
    ok = v.notna() & t.notna()
    if ok.sum() < 2:
        return np.nan
    v = v[ok].reset_index(drop=True)
    t = t[ok].reset_index(drop=True)
    groups = v.ne(v.shift()).cumsum()
    tmp = pd.DataFrame({'v': v, 't': t, 'g': groups})
    runs = tmp.groupby('g').agg(start=('t', 'min'), end=('t', 'max'))
    mins = (runs['end'] - runs['start']).dt.total_seconds() / 60.0
    return float(mins.max()) if len(mins) else np.nan

def qc_classify_measurement_day(series, ts, category):
    x = pd.to_numeric(series, errors='coerce')
    n_total = len(x)
    n_valid = int(x.notna().sum())
    base = {'n_total': n_total, 'n_valid': n_valid, 'missing_pct': 100.0 if n_total == 0 else 100.0 * (1 - n_valid / n_total), 'unique': 0, 'min': np.nan, 'mean': np.nan, 'max': np.nan, 'std': np.nan, 'longest_flat_min': np.nan, 'low5_pct': np.nan, 'low4_pct': np.nan, 'invalid_physical_n': 0}
    if n_valid == 0:
        return ('MISSING', base)
    xv = x.dropna()
    base['unique'] = int(xv.nunique())
    base['min'] = float(xv.min())
    base['mean'] = float(xv.mean())
    base['max'] = float(xv.max())
    base['std'] = float(xv.std()) if len(xv) > 1 else 0.0
    base['longest_flat_min'] = qc_longest_flat_minutes(x, ts)
    if category == 'DO':
        base['low5_pct'] = float(100 * (xv < DO_LOW).mean())
        base['low4_pct'] = float(100 * (xv < DO_VERY_LOW).mean())
        base['invalid_physical_n'] = int(((xv < DO_PHYSICAL_MIN) | (xv > DO_PHYSICAL_MAX)).sum())
        if base['unique'] == 1 and n_valid >= MIN_VALID_POINTS_FOR_DAY:
            only = float(xv.iloc[0])
            if math.isclose(only, 0.0, abs_tol=1e-12):
                status = 'STUCK_ZERO'
            else:
                status = 'STUCK_NONZERO'
        elif base['invalid_physical_n'] > 0:
            status = 'SUSPICIOUS_RANGE'
        elif np.isfinite(base['longest_flat_min']) and base['longest_flat_min'] >= SUSPICIOUS_FLAT_MINUTES:
            status = 'SUSPICIOUS_FLAT'
        elif base['low5_pct'] > 0:
            status = 'LOW_DO_CANDIDATE'
        else:
            status = 'GOOD'
    elif n_valid < MIN_VALID_POINTS_FOR_DAY:
        status = 'LOW_COVERAGE'
    elif base['unique'] == 1:
        status = 'CONSTANT_CANDIDATE'
    elif np.isfinite(base['longest_flat_min']) and base['longest_flat_min'] >= SUSPICIOUS_FLAT_MINUTES:
        status = 'SUSPICIOUS_FLAT'
    else:
        status = 'GOOD'
    return (status, base)

def qc_classify_run_day(series):
    x = pd.to_numeric(series, errors='coerce')
    xv = x.dropna()
    if len(xv) == 0:
        return ('RUN_MISSING', {'runtime_pct': np.nan, 'on_count': 0, 'off_count': 0, 'switches': 0})
    b = (xv > 0.5).astype(int)
    runtime_pct = float(100 * b.mean())
    switches = int((b != b.shift()).sum() - 1) if len(b) else 0
    switches = max(0, switches)
    if b.nunique() == 1:
        status = 'RUN_ON_ALL_DAY' if int(b.iloc[0]) == 1 else 'RUN_OFF_ALL_DAY'
    else:
        status = 'RUN_SWITCHING'
    return (status, {'runtime_pct': runtime_pct, 'on_count': int((b == 1).sum()), 'off_count': int((b == 0).sum()), 'switches': switches})

def qc_mark_short_zero_glitches(series: pd.Series, ts: pd.Series):
    """
    Returns:
      cleaned series
      list of zero-glitch event dictionaries

    Only short isolated zero runs surrounded by clearly non-low DO are removed.
    Longer zero periods are preserved as candidates for later physical review.
    """
    x = pd.to_numeric(series, errors='coerce').copy()
    t = pd.to_datetime(ts, errors='coerce')
    df = pd.DataFrame({'x': x, 't': t}).dropna(subset=['t']).sort_values('t')
    events = []
    if df.empty:
        return (x, events)
    zero = df['x'].eq(0.0)
    groups = zero.ne(zero.shift()).cumsum()
    for _, g in df.groupby(groups):
        if not bool(g['x'].eq(0.0).all()):
            continue
        start = g['t'].iloc[0]
        end = g['t'].iloc[-1]
        duration_min = max(0.0, (end - start).total_seconds() / 60.0)
        if duration_min > ZERO_GLITCH_MAX_MINUTES:
            continue
        before_start = start - pd.Timedelta(minutes=ZERO_GLITCH_CONTEXT_MINUTES)
        after_end = end + pd.Timedelta(minutes=ZERO_GLITCH_CONTEXT_MINUTES)
        before = df.loc[(df['t'] >= before_start) & (df['t'] < start), 'x']
        after = df.loc[(df['t'] > end) & (df['t'] <= after_end), 'x']
        before_med = float(before.median()) if before.notna().any() else np.nan
        after_med = float(after.median()) if after.notna().any() else np.nan
        is_glitch = np.isfinite(before_med) and np.isfinite(after_med) and (before_med > ZERO_GLITCH_NEIGHBOR_THRESHOLD) and (after_med > ZERO_GLITCH_NEIGHBOR_THRESHOLD)
        if is_glitch:
            original_index = g.index
            x.loc[original_index] = np.nan
            events.append({'start': start, 'end': end, 'duration_min': duration_min, 'before_median': before_med, 'after_median': after_med, 'action': 'REMOVED_AS_SHORT_ZERO_GLITCH'})
    return (x, events)

def qc_clean_measurement_for_model(series, ts, status, category):
    x = pd.to_numeric(series, errors='coerce').copy()
    zero_events = []
    if status == 'MISSING':
        return (pd.Series(np.nan, index=series.index, dtype=float), zero_events)
    if category == 'DO':
        if status in {'STUCK_ZERO', 'STUCK_NONZERO'}:
            return (pd.Series(np.nan, index=series.index, dtype=float), zero_events)
        x = x.mask((x < DO_PHYSICAL_MIN) | (x > DO_PHYSICAL_MAX))
        x, zero_events = qc_mark_short_zero_glitches(x, ts)
    return (x, zero_events)

def qc_date_from_file(path: Path, ts=None):
    m = re.search('(20\\d{6})', path.stem)
    if m:
        return m.group(1)
    if ts is not None:
        z = pd.to_datetime(ts, errors='coerce').dropna()
        if len(z):
            return z.iloc[0].strftime('%Y%m%d')
    return path.stem

def qc_get_canonical_columns(files):
    measurement_cols = set()
    run_cols = set()
    for p in files:
        try:
            h = qc_normalize_columns(qc_read_csv_flexible(p, nrows=0))
            for c in h.columns:
                cat = qc_classify(c)
                if cat in MEASUREMENT_TYPES:
                    measurement_cols.add(c)
                elif cat == 'RUN':
                    run_cols.add(c)
        except Exception:
            pass
    return (sorted(measurement_cols), sorted(run_cols))

def qc_main():
    if not WQ_DIR.exists():
        raise FileNotFoundError(f'WQ folder not found:\n{WQ_DIR}')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(WQ_DIR.glob('*.csv'))
    if not files:
        raise FileNotFoundError(f'No CSV files found:\n{WQ_DIR}')
    print('=' * 72)
    print('FINAL AQUACULTURE QC V2')
    print('=' * 72)
    print(f'Files: {len(files)}')
    print('\nPass 1: finding canonical columns...')
    measurement_cols, run_cols = qc_get_canonical_columns(files)
    all_output_cols = measurement_cols + run_cols
    print(f'Measurement columns: {len(measurement_cols)}')
    print(f'RUN columns        : {len(run_cols)}')
    quality_rows = []
    run_rows = []
    zero_glitch_rows = []
    low_do_rows = []
    daily_rows = []
    bad_files = []
    model_file = OUT_DIR / 'model_ready_1min_v2.csv'
    if model_file.exists():
        model_file.unlink()
    wrote_header = False
    print('\nPass 2: processing files...')
    for i, path in enumerate(files, 1):
        print(f'[{i:03d}/{len(files)}] {path.name}', end='')
        try:
            df = qc_normalize_columns(qc_read_csv_flexible(path))
            if df.empty:
                daily_rows.append({'file': path.name, 'date': qc_date_from_file(path), 'day_status': 'EMPTY_FILE', 'rows': 0})
                print(' -> EMPTY')
                continue
            time_col = qc_find_time_col(list(df.columns))
            if time_col is None:
                bad_files.append((path.name, 'No timestamp column'))
                print(' -> NO TIMESTAMP')
                continue
            df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
            bad_ts = int(df[time_col].isna().sum())
            df = df.dropna(subset=[time_col]).sort_values(time_col)
            if df.empty:
                daily_rows.append({'file': path.name, 'date': qc_date_from_file(path), 'day_status': 'NO_VALID_TIMESTAMP', 'rows': 0})
                print(' -> NO VALID TIMESTAMP')
                continue
            day = qc_date_from_file(path, df[time_col])
            samp = qc_sampling_seconds(df[time_col])
            status_map = {}
            cleaned_continuous = {}
            measurement_failures = 0
            measurement_suspicious = 0
            low_do_count = 0
            for c in measurement_cols:
                if c not in df.columns:
                    status = 'MISSING'
                    d = {'n_total': len(df), 'n_valid': 0, 'missing_pct': 100.0, 'unique': 0, 'min': np.nan, 'mean': np.nan, 'max': np.nan, 'std': np.nan, 'longest_flat_min': np.nan, 'low5_pct': np.nan, 'low4_pct': np.nan, 'invalid_physical_n': 0}
                    series = pd.Series(np.nan, index=df.index)
                    category = qc_classify(c)
                else:
                    series = df[c]
                    category = qc_classify(c)
                    status, d = qc_classify_measurement_day(series, df[time_col], category)
                status_map[c] = status
                if category == 'DO' and status in {'STUCK_ZERO', 'STUCK_NONZERO'}:
                    measurement_failures += 1
                if status in {'SUSPICIOUS_FLAT', 'SUSPICIOUS_RANGE', 'CONSTANT_CANDIDATE'}:
                    measurement_suspicious += 1
                if category == 'DO' and status == 'LOW_DO_CANDIDATE':
                    low_do_count += 1
                    low_do_rows.append({'date': day, 'file': path.name, 'sensor': c, 'min': d['min'], 'mean': d['mean'], 'max': d['max'], 'pct_below_5': d['low5_pct'], 'pct_below_4': d['low4_pct']})
                quality_rows.append({'date': day, 'file': path.name, 'sensor': c, 'category': category, 'status': status, 'n_total': d['n_total'], 'n_valid': d['n_valid'], 'missing_pct': d['missing_pct'], 'unique': d['unique'], 'min': d['min'], 'mean': d['mean'], 'max': d['max'], 'std': d['std'], 'longest_flat_min': d['longest_flat_min'], 'low_DO_lt5_pct': d['low5_pct'], 'low_DO_lt4_pct': d['low4_pct'], 'invalid_physical_n': d['invalid_physical_n'], 'sampling_sec': samp})
                cleaned, zero_events = qc_clean_measurement_for_model(series, df[time_col], status, category)
                cleaned_continuous[c] = cleaned
                if category == 'DO' and zero_events:
                    for ev in zero_events:
                        zero_glitch_rows.append({'date': day, 'file': path.name, 'sensor': c, **ev})
            cleaned_runs = {}
            for c in run_cols:
                if c not in df.columns:
                    status = 'RUN_MISSING'
                    rd = {'runtime_pct': np.nan, 'on_count': 0, 'off_count': 0, 'switches': 0}
                    xrun = pd.Series(np.nan, index=df.index)
                else:
                    status, rd = qc_classify_run_day(df[c])
                    xrun = pd.to_numeric(df[c], errors='coerce')
                run_rows.append({'date': day, 'file': path.name, 'equipment': c, 'status': status, 'runtime_pct': rd['runtime_pct'], 'on_count': rd['on_count'], 'off_count': rd['off_count'], 'switches': rd['switches']})
                cleaned_runs[c] = xrun
            work = pd.DataFrame(index=df.index)
            work['timestamp'] = df[time_col]
            for c in measurement_cols:
                work[c] = cleaned_continuous[c]
            for c in run_cols:
                work[c] = cleaned_runs[c]
            work = work.dropna(subset=['timestamp']).sort_values('timestamp')
            work = work.set_index('timestamp')
            parts = []
            if measurement_cols:
                cont = work[measurement_cols].resample(RESAMPLE_RULE).median()
                for c in measurement_cols:
                    cont[c] = cont[c].interpolate(method='time', limit=MAX_INTERP_MINUTES, limit_area='inside')
                parts.append(cont)
            if run_cols:
                run = work[run_cols].resample(RESAMPLE_RULE).last()
                parts.append(run)
            minute = pd.concat(parts, axis=1).sort_index()
            minute = minute.reindex(columns=all_output_cols)
            minute.insert(0, 'source_file', path.name)
            minute = minute.reset_index()
            minute.to_csv(model_file, mode='a', header=not wrote_header, index=False, encoding='utf-8-sig')
            wrote_header = True
            if measurement_failures > 0:
                day_status = 'PARTIAL_DO_SENSOR_FAILURE'
            elif measurement_suspicious > 0:
                day_status = 'USABLE_WITH_FLAGS'
            else:
                day_status = 'USABLE'
            daily_rows.append({'date': day, 'file': path.name, 'rows': len(df), 'bad_timestamp_rows': bad_ts, 'sampling_sec': samp, 'do_sensor_failures': measurement_failures, 'measurement_flags': measurement_suspicious, 'low_do_candidate_sensors': low_do_count, 'day_status': day_status})
            print(f' -> {day_status} | DO_fail={measurement_failures}, flags={measurement_suspicious}, lowDO={low_do_count}')
        except Exception as e:
            bad_files.append((path.name, repr(e)))
            print(f' -> ERROR: {e}')
    q = pd.DataFrame(quality_rows)
    r = pd.DataFrame(run_rows)
    z = pd.DataFrame(zero_glitch_rows)
    low = pd.DataFrame(low_do_rows)
    d = pd.DataFrame(daily_rows)
    q.to_csv(OUT_DIR / 'measurement_sensor_day_quality_v2.csv', index=False, encoding='utf-8-sig')
    r.to_csv(OUT_DIR / 'equipment_run_summary_v2.csv', index=False, encoding='utf-8-sig')
    z.to_csv(OUT_DIR / 'do_short_zero_glitches_removed_v2.csv', index=False, encoding='utf-8-sig')
    low.to_csv(OUT_DIR / 'low_DO_candidates_v2.csv', index=False, encoding='utf-8-sig')
    d.to_csv(OUT_DIR / 'daily_quality_summary_v2.csv', index=False, encoding='utf-8-sig')
    if not q.empty:
        doq = q[q['category'] == 'DO'].copy()
        doq.to_csv(OUT_DIR / 'DO_quality_all_days_v2.csv', index=False, encoding='utf-8-sig')
        pivot = doq.pivot_table(index='date', columns='sensor', values='status', aggfunc='first').reset_index()
        pivot.to_csv(OUT_DIR / 'DO_status_matrix_v2.csv', index=False, encoding='utf-8-sig')
    with open(OUT_DIR / 'bad_files_v2.txt', 'w', encoding='utf-8') as f:
        for name, err in bad_files:
            f.write(f'{name}\t{err}\n')
    with open(OUT_DIR / 'FINAL_QC_REPORT_V2.txt', 'w', encoding='utf-8') as f:
        f.write('FINAL AQUACULTURE DATA QUALITY REPORT V2\n')
        f.write('=' * 72 + '\n\n')
        f.write(f'Files found: {len(files)}\n')
        f.write(f'Files with processing errors: {len(bad_files)}\n\n')
        if not d.empty:
            f.write('DAY STATUS COUNTS\n')
            f.write(d['day_status'].value_counts(dropna=False).to_string())
            f.write('\n\n')
        if not q.empty:
            f.write('MEASUREMENT SENSOR STATUS COUNTS\n')
            f.write(q['status'].value_counts(dropna=False).to_string())
            f.write('\n\n')
            doq = q[q['category'] == 'DO']
            f.write('DO STATUS COUNTS\n')
            f.write(doq['status'].value_counts(dropna=False).to_string())
            f.write('\n\n')
        if not r.empty:
            f.write('RUN EQUIPMENT STATUS COUNTS\n')
            f.write(r['status'].value_counts(dropna=False).to_string())
            f.write('\n\n')
            f.write('TOP EQUIPMENT BY SWITCHING EVENTS\n')
            top = r.groupby('equipment')['switches'].sum().sort_values(ascending=False).head(20)
            f.write(top.to_string())
            f.write('\n\n')
        f.write(f'LOW-DO CANDIDATE SENSOR-DAYS: {len(low)}\n')
        f.write(f'SHORT ZERO GLITCH EVENTS REMOVED: {len(z)}\n\n')
        f.write('QC RULES\n')
        f.write('- RUN=0 all day is valid equipment OFF, not sensor failure.\n')
        f.write('- RUN=1 all day is valid equipment ON, not sensor failure.\n')
        f.write('- Only whole-day constant DO is auto-excluded as stuck.\n')
        f.write('- Constant TEMP/pH/FLOW/LEVEL/etc are flagged, not deleted.\n')
        f.write('- Changing DO below 5 mg/L is retained as LOW_DO_CANDIDATE.\n')
        f.write(f'- Short DO=0 runs <= {ZERO_GLITCH_MAX_MINUTES} min with normal neighbors are removed as likely glitches.\n')
        f.write('- Longer/credible low-DO periods are retained for physical validation.\n')
        f.write(f'- Final data are resampled to {RESAMPLE_RULE}.\n')
        f.write(f'- Only gaps <= {MAX_INTERP_MINUTES} min are interpolated.\n')
        f.write('- No long forward-fill is used.\n')
    print('\n' + '=' * 72)
    print('QC V2 COMPLETE')
    print('=' * 72)
    print(f'Output: {OUT_DIR}')
    print('\nSEND THESE 3 FILES NEXT:')
    print('1. FINAL_QC_REPORT_V2.txt')
    print('2. DO_status_matrix_v2.csv')
    print('3. equipment_run_summary_v2.csv')
    print('\nDo NOT start model training until these are checked.')

# ===== ANALYSIS / DIGITAL TWIN =====

import json
import random
from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Optional, Tuple

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from scipy import stats
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

try:
    import statsmodels.formula.api as smf
    HAS_STATSMODELS = True
except Exception:
    HAS_STATSMODELS = False

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

try:
    import joblib
except Exception:
    joblib = None

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

# Mamba backend selection.
# Preferred: official mamba_ssm.
# Windows fallback: mambapy, a pure-PyTorch Mamba implementation.
HAS_OFFICIAL_MAMBA = False
HAS_MAMBAPY = False
MAMBA_BACKEND = "NONE"

try:
    from mamba_ssm import Mamba as OfficialMamba
    HAS_OFFICIAL_MAMBA = True
    MAMBA_BACKEND = "OFFICIAL_MAMBA_SSM"
except Exception:
    OfficialMamba = None

try:
    from mambapy.mamba import Mamba as PyTorchMamba
    from mambapy.mamba import MambaConfig as PyTorchMambaConfig
    HAS_MAMBAPY = True
    if not HAS_OFFICIAL_MAMBA:
        MAMBA_BACKEND = "PURE_PYTORCH_MAMBAPY"
except Exception:
    PyTorchMamba = None
    PyTorchMambaConfig = None

warnings.filterwarnings("ignore")


# =============================================================================
# 1. USER CONFIG — REAL FOLDERS
# =============================================================================

BASE_DIR = DATA_ROOT

WQ_DIR = BASE_DIR / "WQ"
PREFERRED_WQ_FILE = (
    WQ_DIR / "_FINAL_QC_V2" / "model_ready_1min_v2.csv"
)
PREFERRED_QUALITY_FILE = (
    WQ_DIR / "_FINAL_QC_V2" / "measurement_sensor_day_quality_v2.csv"
)

LAB_DIR = BASE_DIR

PHYSICAL_ADJ_FILE = BASE_DIR / "physical_adjacency.csv"

# How actuator (.RUN) states enter the forecast as conditioning inputs.
#   "HOLD_CURRENT"    : the actuator state at origin t, held constant over the
#                       horizon. Available at forecast time, and consistent with
#                       how the MPC scores constant candidate actions.
#   "NONE"            : no action conditioning at all. Past actuator states in
#                       the look-back window are still ordinary inputs.
#   "FUTURE_REALIZED" : mean of the ACTUAL logged actuator states over t+1..t+h.
#                       NOT available at forecast time; under feedback control it
#                       leaks the future DO trajectory. Oracle upper bound only.
# Run the pipeline once per mode; each mode writes to its own output folder.
ACTION_INPUT_MODE = os.environ.get("DT_ACTION_INPUT_MODE", "HOLD_CURRENT")
_VALID_ACTION_INPUT_MODES = ("HOLD_CURRENT", "NONE", "FUTURE_REALIZED")
if ACTION_INPUT_MODE not in _VALID_ACTION_INPUT_MODES:
    raise ValueError(f"ACTION_INPUT_MODE must be one of {_VALID_ACTION_INPUT_MODES}")

OUTPUT_DIR = BASE_DIR / f"FINAL_DT_GRAPH_MAMBA_WINDOWS_OUTPUT_{ACTION_INPUT_MODE}"

DO_TARGETS = {
    "SONDE_1": "PLCA.Instrument.Water_Quality_1.DISSOLVED_OXYGEN",
    "SONDE_2": "PLCA.Instrument.Water_Quality_2.DISSOLVED_OXYGEN",
    "SONDE_3": "PLCA.Instrument.Water_Quality_3.DISSOLVED_OXYGEN",
    "SONDE_4": "PLCA.Instrument.Water_Quality_4.DISSOLVED_OXYGEN",
}

WQ_NODE_PREFIXES = {
    "SONDE_1": "PLCA.Instrument.Water_Quality_1.",
    "SONDE_2": "PLCA.Instrument.Water_Quality_2.",
    "SONDE_3": "PLCA.Instrument.Water_Quality_3.",
    "SONDE_4": "PLCA.Instrument.Water_Quality_4.",
}

KOREAN_WQ_NODE_PREFIXES = {
    "SONDE_1": "PLCA.계측기.수질1.",
    "SONDE_2": "PLCA.계측기.수질2.",
    "SONDE_3": "PLCA.계측기.수질3.",
    "SONDE_4": "PLCA.계측기.수질4.",
}

KOREAN_DO_TARGET_ALIASES = {
    "SONDE_1": "PLCA.계측기.수질1.DISSOLVED_OXYGEN",
    "SONDE_2": "PLCA.계측기.수질2.DISSOLVED_OXYGEN",
    "SONDE_3": "PLCA.계측기.수질3.DISSOLVED_OXYGEN",
    "SONDE_4": "PLCA.계측기.수질4.DISSOLVED_OXYGEN",
}

HORIZONS = [10, 30, 60]
LOOKBACK = 60
MAX_GAP_MIN = 2.0

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

SEED = 42

REQUIRE_MAMBA_BACKEND = True
BATCH_SIZE = 256
EPOCHS = 20
PATIENCE = 4
NUM_WORKERS = 0
FAULT_MASK_PROB = 0.35
FAULT_MASK_RECENT_MIN = 30
CONFORMAL_ALPHA = 0.05

DEEP_HYPERPARAMETERS = {
    "d_model": 64,
    "d_state": 16,
    "d_conv": 4,
    "expand": 2,
    "n_mamba_blocks": 2,
    "dropout": 0.15,
    "learning_rate": 2e-4,
    "weight_decay": 1e-4,
    "grad_clip": 2.0,
    "physics_weight": 0.05,
}

RF_PHYSICS_RIDGE_ALPHA_GRID = [0.1, 1.0, 10.0]

DEEP_HP_CANDIDATES = [
    {
        "candidate_id": "D1",
        "d_model": 48, "d_state": 8, "d_conv": 3, "expand": 2,
        "n_mamba_blocks": 1, "dropout": 0.10, "learning_rate": 3e-4,
        "weight_decay": 1e-4, "grad_clip": 1.0, "batch_size": 256,
    },
    {
        "candidate_id": "D2",
        "d_model": 64, "d_state": 16, "d_conv": 4, "expand": 2,
        "n_mamba_blocks": 2, "dropout": 0.15, "learning_rate": 2e-4,
        "weight_decay": 1e-4, "grad_clip": 2.0, "batch_size": 256,
    },
    {
        "candidate_id": "D3",
        "d_model": 96, "d_state": 16, "d_conv": 4, "expand": 2,
        "n_mamba_blocks": 2, "dropout": 0.20, "learning_rate": 1e-4,
        "weight_decay": 5e-5, "grad_clip": 2.0, "batch_size": 192,
    },
]

DEEP_TUNE_EPOCHS = 3
DEEP_TUNE_MAX_TRAIN_WINDOWS = 60_000
DEEP_TUNE_MAX_VAL_WINDOWS = 20_000
DEEP_PHYSICS_WEIGHT_GRID = [0.01, 0.03, 0.05, 0.10]

FINAL_DEEP_EPOCHS = 20
FINAL_DEEP_PATIENCE = 4


WINDOW_STRIDE = 1

MAX_GLOBAL_CONTEXT = 30
MAX_ACTION_COLS = 12

RIDGE_ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
XGB_PARAM_GRID = [
    {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.03, "min_child_weight": 3, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 3.0, "reg_alpha": 0.0},
    {"n_estimators": 600, "max_depth": 4, "learning_rate": 0.03, "min_child_weight": 5, "subsample": 0.90, "colsample_bytree": 0.90, "reg_lambda": 5.0, "reg_alpha": 0.05},
    {"n_estimators": 450, "max_depth": 5, "learning_rate": 0.04, "min_child_weight": 5, "subsample": 0.85, "colsample_bytree": 0.90, "reg_lambda": 5.0, "reg_alpha": 0.05},
    {"n_estimators": 700, "max_depth": 3, "learning_rate": 0.025, "min_child_weight": 5, "subsample": 0.90, "colsample_bytree": 0.85, "reg_lambda": 8.0, "reg_alpha": 0.10},
]
RF_PHYSICS_PARAM_GRID = [
    {"n_estimators": 250, "max_depth": 16, "min_samples_leaf": 3, "max_features": 0.70, "max_samples": 0.50},
    {"n_estimators": 350, "max_depth": 18, "min_samples_leaf": 4, "max_features": 0.70, "max_samples": 0.50},
    {"n_estimators": 300, "max_depth": 22, "min_samples_leaf": 5, "max_features": 0.80, "max_samples": 0.40},
]
CLASSICAL_TUNE_MAX_TRAIN_ROWS = 180_000
CLASSICAL_TUNE_MAX_VAL_ROWS = 80_000

CHEM_RIDGE_ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
CHEM_RF_PARAM_GRID = [
    {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 2, "max_features": 0.8},
    {"n_estimators": 500, "max_depth": 8, "min_samples_leaf": 2, "max_features": 1.0},
    {"n_estimators": 500, "max_depth": 6, "min_samples_leaf": 4, "max_features": 0.8},
]
CHEM_XGB_PARAM_GRID = [
    {"n_estimators": 250, "max_depth": 2, "learning_rate": 0.03, "min_child_weight": 3, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 3.0},
    {"n_estimators": 350, "max_depth": 3, "learning_rate": 0.03, "min_child_weight": 3, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 5.0},
    {"n_estimators": 250, "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 5, "subsample": 0.85, "colsample_bytree": 0.9, "reg_lambda": 5.0},
]

APPROVED_DO_SAFETY_THRESHOLD = None  # e.g. 5.0 only if officially justified

MAX_OPTIMIZABLE_ACTIONS = 8
MIN_ACTION_SWITCHES_FOR_OPTIMIZATION = 10
MAX_ACTION_COMBINATIONS = 256
OPTIMIZATION_DECISION_POINTS = 80
OPT_RUNTIME_WEIGHT = 0.20
OPT_SWITCH_WEIGHT = 0.25
OPT_DO_RISK_WEIGHT = 5.0
OPT_UNCERTAINTY_WEIGHT = 0.50
DATA_REFERENCE_DO_QUANTILE = 0.05

CHEMISTRY_KEYWORDS = [
    "TAN", "AMMONIA", "NITRITE", "NITRATE", "CO2", "CO₂", "TURBIDITY",
    "암모니아", "아질산", "질산", "탁도",
]

BAD_DO_STATUSES = {
    "STUCK_ZERO", "STUCK_NONZERO", "SUSPICIOUS_FLAT", "MISSING"
}

SUPPORTED_TABLE_EXT = {".csv", ".xlsx", ".xls", ".xlsm", ".txt", ".parquet"}

# Quick check: DT_QUICK_CHECK=1 shrinks every stage so the whole pipeline can be
# verified in minutes before the full run. Results from a quick check are NOT
# research results; they go to a separate folder.
QUICK_CHECK = os.environ.get("DT_QUICK_CHECK", "0") == "1"
if QUICK_CHECK:
    OUTPUT_DIR = OUTPUT_DIR.with_name(OUTPUT_DIR.name + "_QUICK_CHECK")
    DEEP_HP_CANDIDATES = [dict(c, d_model=16, d_state=4, batch_size=128) for c in DEEP_HP_CANDIDATES[:2]]
    DEEP_PHYSICS_WEIGHT_GRID = DEEP_PHYSICS_WEIGHT_GRID[:2]
    DEEP_TUNE_EPOCHS = 1
    DEEP_TUNE_MAX_TRAIN_WINDOWS = 2_000
    DEEP_TUNE_MAX_VAL_WINDOWS = 1_000
    FINAL_DEEP_EPOCHS = 2
    FINAL_DEEP_PATIENCE = 1
    QUICK_MAX_DEEP_WINDOWS = 4_000
    RIDGE_ALPHA_GRID = RIDGE_ALPHA_GRID[:2]
    XGB_PARAM_GRID = [dict(g, n_estimators=50) for g in XGB_PARAM_GRID[:2]]
    RF_PHYSICS_PARAM_GRID = [dict(g, n_estimators=30) for g in RF_PHYSICS_PARAM_GRID[:1]]
    CHEM_RF_PARAM_GRID = [dict(g, n_estimators=50) for g in CHEM_RF_PARAM_GRID[:2]]
    CHEM_XGB_PARAM_GRID = [dict(g, n_estimators=50) for g in CHEM_XGB_PARAM_GRID[:2]]
    OPTIMIZATION_DECISION_POINTS = 5
else:
    QUICK_MAX_DEEP_WINDOWS = None

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
for sub in ["tables", "models", "predictions", "audits", "figures"]:
    (OUTPUT_DIR / sub).mkdir(exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)

if HAS_TORCH:
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

REBUILD_QC_FROM_RAW = "AUTO"  # "AUTO", True/FORCE, or False


# =============================================================================
# 2. UTILITIES
# =============================================================================

def log(msg: str):
    print(msg, flush=True)


def safe_name(x: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(x)).strip("_")


def regression_metrics(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[ok]
    yp = yp[ok]

    if len(yt) == 0:
        return dict(n=0, MAE=np.nan, RMSE=np.nan, R2=np.nan)

    return dict(
        n=int(len(yt)),
        MAE=float(mean_absolute_error(yt, yp)),
        RMSE=float(np.sqrt(mean_squared_error(yt, yp))),
        R2=float(r2_score(yt, yp)) if len(yt) > 1 else np.nan,
    )


def skill_vs_persistence(model_rmse, persistence_rmse):
    if (
        not np.isfinite(model_rmse)
        or not np.isfinite(persistence_rmse)
        or persistence_rmse == 0
    ):
        return np.nan
    return 1.0 - model_rmse / persistence_rmse


def read_csv_flexible(path: Path) -> pd.DataFrame:
    last = None
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr"]:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except Exception as e:
            last = e
    raise last


def read_table(path: Path, sheet_name=0) -> pd.DataFrame:
    ext = path.suffix.lower()

    if ext in {".xlsx", ".xls", ".xlsm"}:
        return pd.read_excel(path, sheet_name=sheet_name)
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext == ".txt":
        for sep in [",", "\t", None]:
            try:
                if sep is None:
                    return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
                return pd.read_csv(path, sep=sep, encoding="utf-8-sig", low_memory=False)
            except Exception:
                pass
        return pd.read_csv(path, sep=None, engine="python", encoding="cp949")
    return read_csv_flexible(path)


def numeric_series(s):
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def try_parse_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


# =============================================================================
# 3. PRE-FLIGHT AUDIT — DO THIS BEFORE TRAINING
# =============================================================================

def resolve_wq_file() -> Path:
    if PREFERRED_WQ_FILE.exists():
        return PREFERRED_WQ_FILE

    exact = sorted(WQ_DIR.rglob("model_ready_1min_v2.csv"))
    if exact:
        return exact[0]

    candidates = sorted(
        p for p in WQ_DIR.rglob("*.csv")
        if "model_ready" in p.name.lower() and "1min" in p.name.lower()
    )
    if candidates:
        return candidates[0]

    raise FileNotFoundError(
        f"Could not find cleaned one-minute WQ data under:\n{WQ_DIR}"
    )


def resolve_quality_file() -> Optional[Path]:
    if PREFERRED_QUALITY_FILE.exists():
        return PREFERRED_QUALITY_FILE

    hits = sorted(WQ_DIR.rglob("measurement_sensor_day_quality_v2.csv"))
    return hits[0] if hits else None


def top_level_lab_files() -> List[Path]:
    files = []
    for p in LAB_DIR.iterdir():
        if p.is_file() and p.suffix.lower() in SUPPORTED_TABLE_EXT:
            if "FINAL_DIGITAL_TWIN" not in p.name.upper():
                files.append(p)
    return sorted(files)


def workbook_group_sheets(path: Path):
    if path.suffix.lower() not in {".xlsx", ".xls", ".xlsm"}:
        return {}
    try:
        xls = pd.ExcelFile(path)
    except Exception:
        return {}

    out = {}
    for s in xls.sheet_names:
        sl = s.lower()
        if any(k in sl for k in ["control", "ctrl", "대조"]):
            out["CONTROL"] = s
        if any(k in sl for k in ["experimental", "experiment", "exp", "실험"]):
            out["EXPERIMENTAL"] = s
    return out


def discover_lab_sources():
    """
    Returns:
      {
        "CONTROL": (path, sheet_or_0),
        "EXPERIMENTAL": (path, sheet_or_0)
      }
    Does NOT guess unrelated files.
    """
    files = top_level_lab_files()
    sources = {}

    for p in files:
        nl = p.name.lower()

        if "CONTROL" not in sources and any(
            k in nl for k in ["control group", "control_group", "control", "ctrl", "대조군", "대조"]
        ):
            sources["CONTROL"] = (p, 0)

        if "EXPERIMENTAL" not in sources and any(
            k in nl for k in [
                "experimental group", "experiment group", "experimental_group",
                "experimental", "experiment", "exp", "실험군", "실험"
            ]
        ):
            sources["EXPERIMENTAL"] = (p, 0)

    if "CONTROL" not in sources or "EXPERIMENTAL" not in sources:
        for p in files:
            sheet_map = workbook_group_sheets(p)
            for group, sheet in sheet_map.items():
                if group not in sources:
                    sources[group] = (p, sheet)

    return sources, files


def preflight_research():
    """Validate ONLY the data used in this no-energy research pipeline."""
    log("=" * 95)
    log("PRE-FLIGHT RESEARCH DATA AUDIT — NO ENERGY DATA")
    log("=" * 95)

    wq_path = resolve_wq_file()
    quality_path = resolve_quality_file()

    log(f"WQ cleaned file      : {wq_path}")
    log(f"WQ quality file      : {quality_path if quality_path else 'NOT FOUND'}")

    lab_sources, lab_candidates = discover_lab_sources()
    log(f"\nLaboratory folder     : {LAB_DIR}")
    for q in lab_candidates:
        log(f"  - {q.name}")

    problems = []
    for group in ["CONTROL", "EXPERIMENTAL"]:
        if group in lab_sources:
            log(f"{group.title():<20}: {lab_sources[group]}")
        else:
            problems.append(f"{group} laboratory file/sheet was not identified.")

    if problems:
        log("\nPRE-FLIGHT STOP:")
        for q in problems:
            log(f"  - {q}")
        raise RuntimeError("Research pre-flight failed. Fix the laboratory paths/files above.")

    audit = {
        "wq_path": str(wq_path),
        "quality_path": str(quality_path) if quality_path else None,
        "lab_sources": {
            k: {"path": str(v[0]), "sheet": str(v[1])}
            for k, v in lab_sources.items()
        },
        "energy_data_used": False,
    }
    with open(OUTPUT_DIR / "audits" / "00_preflight_paths.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    log("\nPRE-FLIGHT PASSED. Energy data are intentionally excluded.")
    log("=" * 95)
    return wq_path, quality_path, lab_sources


# =============================================================================
# 4. FULL PLC/SCADA LOAD + SENSOR HEALTH MASKS
# =============================================================================


def normalize_final_wq_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Canonicalize the four main PLCA Water_Quality_1..4 channels to the
    exact English names supplied by the user.
    """
    out = df.copy()

    rename_map = {}

    for node in DO_TARGETS:
        eng_prefix = WQ_NODE_PREFIXES[node]
        kor_prefix = KOREAN_WQ_NODE_PREFIXES[node]

        for role in [
            "TEMPERATURE",
            "DISSOLVED_OXYGEN",
            "PH",
            "CONDUCTIVITY",
            "SALINITY",
            "ORP",
        ]:
            eng = eng_prefix + role
            kor = kor_prefix + role

            if kor in out.columns:
                if eng in out.columns:
                    # Some raw files use Korean names, others English: merge.
                    out[eng] = pd.to_numeric(out[eng], errors="coerce").fillna(
                        pd.to_numeric(out[kor], errors="coerce"))
                    out = out.drop(columns=[kor])
                else:
                    rename_map[kor] = eng

    if "timestamp" not in out.columns:
        for c in ["Timestamp", "TIMESTAMP", "시각", "일시", "시간"]:
            if c in out.columns:
                rename_map[c] = "timestamp"
                break

    if rename_map:
        out = out.rename(columns=rename_map)

    return out


def resolve_primary_do_targets(df: pd.DataFrame) -> Dict[str, str]:
    """Verify the exact four primary DO target columns after schema normalization."""
    resolved = {}
    missing = []

    for node, canonical in DO_TARGETS.items():
        if canonical in df.columns:
            resolved[node] = canonical
        else:
            missing.append(canonical)

    if missing:
        raise ValueError(
            "The following exact Water_Quality DO columns are missing after "
            "schema normalization:\n" + "\n".join(missing)
        )

    return resolved


def load_full_wq(wq_path: Path) -> pd.DataFrame:
    log("\n[1/10] Loading FULL PLC/SCADA dataset...")

    df = read_csv_flexible(wq_path)
    df = clean_columns(df)
    df = normalize_final_wq_schema(df)

    if "timestamp" not in df.columns:
        raise ValueError("Column 'timestamp' is missing from cleaned WQ file.")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = (
        df.dropna(subset=["timestamp"])
        .sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )

    for c in df.columns:
        if c not in {"timestamp", "source_file"}:
            df[c] = numeric_series(df[c])

    missing_targets = [c for c in DO_TARGETS.values() if c not in df.columns]
    if missing_targets:
        raise ValueError(
            "Missing primary DO target columns:\n" + "\n".join(missing_targets)
        )

    gap = df["timestamp"].diff().dt.total_seconds().div(60.0)
    df["segment_id"] = (
        gap.isna() | (gap > MAX_GAP_MIN) | (gap <= 0)
    ).cumsum()

    log(f"Rows loaded          : {len(df):,}")
    log(f"Date range           : {df['timestamp'].min()} -> {df['timestamp'].max()}")
    log(f"Time segments        : {df['segment_id'].nunique():,}")
    log("71-day filter        : NOT USED")

    return df


def parse_qc_date(series):
    s = series.astype(str).str.replace(r"\.0$", "", regex=True)
    return pd.to_datetime(s, format="%Y%m%d", errors="coerce")


def build_do_health_masks(df: pd.DataFrame, quality_path: Optional[Path]):
    log("\n[2/10] Building fault-aware DO masks...")

    work = df.copy()
    mask = pd.DataFrame(index=work.index)
    mask["timestamp"] = work["timestamp"]

    q = None
    if quality_path and quality_path.exists():
        q = read_csv_flexible(quality_path)
        q = clean_columns(q)
        if {"date", "sensor", "status"}.issubset(q.columns):
            q["date_parsed"] = parse_qc_date(q["date"])
            q = q.dropna(subset=["date_parsed"])
        else:
            q = None

    date_key = work["timestamp"].dt.normalize()

    rows = []

    for node, col in DO_TARGETS.items():
        valid = work[col].notna().astype(np.float32)

        if q is not None:
            sensor_names = {col, KOREAN_DO_TARGET_ALIASES.get(node, col)}
            # A day can have one QC row per name (English and Korean). The name
            # that was absent from that day's file is always "MISSING", so prefer
            # the row for the name that was actually present.
            sq = q[q["sensor"].isin(sensor_names)][["date_parsed", "status"]].copy()
            sq["_missing"] = sq["status"].eq("MISSING")
            sq = (
                sq.sort_values(["date_parsed", "_missing"], kind="stable")
                .drop_duplicates("date_parsed")
                .drop(columns="_missing")
            )
            status_map = dict(zip(sq["date_parsed"], sq["status"]))
            status = date_key.map(status_map)
            bad = status.isin(BAD_DO_STATUSES)

            valid.loc[bad] = 0.0
            work.loc[bad, col] = np.nan

        mask[f"{node}_MASK"] = valid

        rows.append({
            "node": node,
            "target_column": col,
            "valid_rows": int(valid.sum()),
            "availability_pct": float(valid.mean() * 100),
        })

    availability = pd.DataFrame(rows)
    availability.to_csv(
        OUTPUT_DIR / "tables" / "01_DO_availability.csv",
        index=False,
        encoding="utf-8-sig",
    )

    log(availability.to_string(index=False))
    return work, mask


# =============================================================================
# 5. FEATURE CONSTRUCTION
# =============================================================================

def sonde_local_columns(df: pd.DataFrame, node: str) -> List[str]:
    """Local variables for one exact PLCA Water_Quality node."""
    prefix = WQ_NODE_PREFIXES[node]

    return [
        c for c in df.columns
        if c.startswith(prefix)
        and c not in {"timestamp", "segment_id", "source_file"}
    ]


def oxygen_saturation_mgL(temp_c, salinity):
    T = np.asarray(temp_c, dtype=float)
    S = np.asarray(salinity, dtype=float)
    out = np.full_like(T, np.nan, dtype=float)

    ok = np.isfinite(T) & np.isfinite(S) & (T > -2.5) & (T < 50)
    if not np.any(ok):
        return out

    Tv = T[ok]
    Sv = S[ok]
    Ts = np.log((298.15 - Tv) / (273.15 + Tv))

    A0, A1, A2, A3, A4, A5 = (
        5.80871, 3.20291, 4.17887, 5.10006, -9.86643e-2, 3.80369
    )
    B0, B1, B2, B3 = (
        -7.01577e-3, -7.70028e-3, -1.13864e-2, -9.51519e-3
    )
    C0 = -2.75915e-7

    ln_c = (
        A0 + A1*Ts + A2*Ts**2 + A3*Ts**3 + A4*Ts**4 + A5*Ts**5
        + Sv*(B0 + B1*Ts + B2*Ts**2 + B3*Ts**3)
        + C0*Sv**2
    )

    out[ok] = np.exp(ln_c) * 0.032
    return out


def rank_global_context(df: pd.DataFrame) -> List[str]:
    rows = []

    for c in df.columns:
        if c in {"timestamp", "segment_id", "source_file"}:
            continue

        if any(
            c.startswith(WQ_NODE_PREFIXES[node])
            for node in WQ_NODE_PREFIXES
        ):
            continue

        if not any(k in c for k in [
            "Flow_Rate", "Water_Flow", "Water_Level",
            "Inlet_Water_Flow", "Outlet_Water_Flow",
            "Treated_Water_Flow", "Storage_Tank_Water_Level",
            "Tank_1_Water_Level", "Tank_2_Water_Level",
            "LV1", "LV2", ".RUN",
            "유량", "수위",
        ]):
            continue

        s = numeric_series(df[c])
        coverage = float(s.notna().mean())
        unique = int(s.nunique(dropna=True))
        std = float(s.std()) if np.isfinite(s.std()) else 0.0

        if coverage < 0.05 or unique <= 1:
            continue

        score = coverage * (1.0 + math.log1p(unique))

        rows.append({
            "column": c,
            "coverage": coverage,
            "unique": unique,
            "std": std,
            "score": score,
        })

    rank = pd.DataFrame(rows)
    if len(rank):
        rank = rank.sort_values("score", ascending=False)

    rank.to_csv(
        OUTPUT_DIR / "tables" / "02_global_context_rank.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if len(rank) == 0:
        return []

    return rank["column"].head(MAX_GLOBAL_CONTEXT).tolist()


def build_arrays(df: pd.DataFrame, do_health: pd.DataFrame):
    log("\n[3/10] Building masked multi-node feature arrays...")

    node_names = list(DO_TARGETS.keys())
    node_roles = [
        "DO",
        "TEMPERATURE",
        "PH",
        "SALINITY",
        "ORP",
        "CONDUCTIVITY",
        "DO_SAT",
        "DO_DEFICIT",
    ]

    all_node_values = []
    all_node_masks = []
    manifest = []

    for node in node_names:
        target = DO_TARGETS[node]
        local = sonde_local_columns(df, node)

        role_map = {
            "DO": target,
            "TEMPERATURE": next((c for c in local if "TEMPERATURE" in c.upper()), None),
            "PH": next((c for c in local if c.upper().endswith(".PH") or ".PH" in c.upper()), None),
            "SALINITY": next((c for c in local if "SALINITY" in c.upper()), None),
            "ORP": next((c for c in local if "ORP" in c.upper()), None),
            "CONDUCTIVITY": next((c for c in local if "CONDUCT" in c.upper()), None),
        }

        cols = []
        masks = []

        for role in node_roles[:6]:
            c = role_map.get(role)
            if c is None:
                arr = np.full(len(df), np.nan, dtype=np.float32)
            else:
                arr = numeric_series(df[c]).to_numpy(dtype=np.float32)

            cols.append(arr)
            masks.append(np.isfinite(arr).astype(np.float32))
            manifest.append({
                "node": node,
                "role": role,
                "column": c if c else "NOT_FOUND",
            })

        temp = cols[1]
        sal = cols[3]
        do = cols[0]

        do_sat = oxygen_saturation_mgL(temp, sal).astype(np.float32)
        do_deficit = (do_sat - do).astype(np.float32)

        cols += [do_sat, do_deficit]
        masks += [
            np.isfinite(do_sat).astype(np.float32),
            np.isfinite(do_deficit).astype(np.float32),
        ]

        values = np.stack(cols, axis=1)
        m = np.stack(masks, axis=1)

        do_m = do_health[f"{node}_MASK"].to_numpy(dtype=np.float32)
        m[:, 0] = do_m
        values[do_m == 0, 0] = np.nan
        # DO_DEFICIT is derived from DO, so it is invalid wherever DO is invalid.
        values[do_m == 0, 7] = np.nan
        m[:, 7] = np.isfinite(values[:, 7]).astype(np.float32)

        all_node_values.append(values)
        all_node_masks.append(m)

    node_values = np.stack(all_node_values, axis=1)
    node_masks = np.stack(all_node_masks, axis=1)

    context_cols = rank_global_context(df)

    run_all = [c for c in df.columns if str(c).endswith(".RUN")]
    priority_keys = [
        "Oxygen_Generator", "산소발생기",
        "Degassing_Pump", "탈기펌프",
        "Degassing_Blower", "탈기블로와",
        "Makeup_Water_Pump", "보충수펌프",
        "Heat_Exchange_Pump", "열교환펌프",
        "Heat_Pump", "히트펌프",
        "UV",
    ]
    variable_runs = []
    for c in run_all:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() >= 0.05 and s.nunique(dropna=True) > 1:
            pri = next((i for i, k in enumerate(priority_keys) if k in c), len(priority_keys))
            variable_runs.append((pri, c))
    variable_runs = [c for _, c in sorted(variable_runs, key=lambda z: (z[0], z[1]))][:MAX_ACTION_COLS]
    for c in variable_runs:
        if c not in context_cols:
            context_cols.append(c)

    if context_cols:
        context_raw = (
            df[context_cols]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .to_numpy(dtype=np.float32)
        )
        context_mask = np.isfinite(context_raw).astype(np.float32)
    else:
        context_cols = ["DUMMY_CONTEXT"]
        context_raw = np.zeros((len(df), 1), dtype=np.float32)
        context_mask = np.ones_like(context_raw, dtype=np.float32)

    targets_raw = np.stack([
        numeric_series(df[DO_TARGETS[node]]).to_numpy(dtype=np.float32)
        for node in node_names
    ], axis=1)

    target_mask = np.stack([
        do_health[f"{node}_MASK"].to_numpy(dtype=np.float32)
        for node in node_names
    ], axis=1)

    target_mask *= np.isfinite(targets_raw).astype(np.float32)

    pd.DataFrame(manifest).to_csv(
        OUTPUT_DIR / "tables" / "03_node_feature_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )

    schema_rows = []
    for node, prefix in WQ_NODE_PREFIXES.items():
        for role in [
            "TEMPERATURE",
            "DISSOLVED_OXYGEN",
            "PH",
            "CONDUCTIVITY",
            "SALINITY",
            "ORP",
        ]:
            schema_rows.append({
                "node": node,
                "role": role,
                "exact_column": prefix + role,
                "present": (prefix + role) in df.columns,
            })

    pd.DataFrame(schema_rows).to_csv(
        OUTPUT_DIR / "tables" / "03A_exact_WQ_schema_check.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame({"context_column": context_cols}).to_csv(
        OUTPUT_DIR / "tables" / "04_context_columns.csv",
        index=False,
        encoding="utf-8-sig",
    )

    action_cols = [c for c in variable_runs if c in context_cols][:MAX_ACTION_COLS]

    log(f"Global context cols  : {len(context_cols)}")
    log(f"Action columns       : {len(action_cols)}")

    meta = {
        "node_names": node_names,
        "node_roles": node_roles,
        "context_cols": context_cols,
        "action_cols": action_cols,
    }

    return (
        node_values,
        node_masks,
        context_raw,
        context_mask,
        targets_raw,
        target_mask,
        meta,
    )


# =============================================================================
# 6. ALL ELIGIBLE WINDOWS + PURGED CHRONOLOGICAL SPLIT
# =============================================================================

def all_eligible_endpoints(
    df: pd.DataFrame,
    target_mask: np.ndarray,
):
    seg = df["segment_id"].to_numpy()
    n = len(df)
    max_h = max(HORIZONS)

    idxs = []

    for t in range(LOOKBACK - 1, n - max_h, WINDOW_STRIDE):
        if seg[t - LOOKBACK + 1] != seg[t]:
            continue
        if seg[t + max_h] != seg[t]:
            continue

        future_count = 0
        for h in HORIZONS:
            future_count += int(target_mask[t + h].sum())

        if future_count > 0:
            idxs.append(t)

    return np.asarray(idxs, dtype=np.int64)


def split_eligible_endpoints(all_idx: np.ndarray):
    if len(all_idx) < 1000:
        raise RuntimeError(
            f"Only {len(all_idx)} eligible full-data sequence windows were found."
        )

    n = len(all_idx)
    i_val = int(n * TRAIN_FRAC)
    i_test = int(n * (TRAIN_FRAC + VAL_FRAC))

    val_start = int(all_idx[i_val])
    test_start = int(all_idx[i_test])
    max_h = max(HORIZONS)

    train_idx = all_idx[(all_idx + max_h) < val_start]
    val_idx = all_idx[
        (all_idx >= val_start)
        & ((all_idx + max_h) < test_start)
    ]
    test_idx = all_idx[all_idx >= test_start]

    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise RuntimeError(
            "Chronological eligible-window split produced an empty partition.\n"
            f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
        )

    return train_idx, val_idx, test_idx, val_start, test_start


# =============================================================================
# 7. TRAIN-ONLY SCALING + FUTURE ACTION SUMMARIES
# =============================================================================

@dataclass
class ScalePack:
    node_median: np.ndarray
    node_mean: np.ndarray
    node_std: np.ndarray
    ctx_median: np.ndarray
    ctx_mean: np.ndarray
    ctx_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray


def fit_scale_pack(
    node_values,
    context_raw,
    targets_raw,
    target_mask,
    train_row_end,
):
    nv = node_values[:train_row_end]
    cx = context_raw[:train_row_end]

    node_median = np.nanmedian(nv, axis=0)
    node_mean = np.nanmean(nv, axis=0)
    node_std = np.nanstd(nv, axis=0)

    ctx_median = np.nanmedian(cx, axis=0)
    ctx_mean = np.nanmean(cx, axis=0)
    ctx_std = np.nanstd(cx, axis=0)

    node_median[~np.isfinite(node_median)] = 0.0
    node_mean[~np.isfinite(node_mean)] = 0.0
    node_std[~np.isfinite(node_std) | (node_std < 1e-8)] = 1.0

    ctx_median[~np.isfinite(ctx_median)] = 0.0
    ctx_mean[~np.isfinite(ctx_mean)] = 0.0
    ctx_std[~np.isfinite(ctx_std) | (ctx_std < 1e-8)] = 1.0

    n_nodes = targets_raw.shape[1]
    tmean = np.zeros(n_nodes, dtype=np.float32)
    tstd = np.ones(n_nodes, dtype=np.float32)

    for ni in range(n_nodes):
        vals = targets_raw[:train_row_end, ni]
        m = target_mask[:train_row_end, ni] > 0.5
        vals = vals[m & np.isfinite(vals)]

        if len(vals):
            tmean[ni] = np.mean(vals)
            sd = np.std(vals)
            tstd[ni] = sd if np.isfinite(sd) and sd > 1e-8 else 1.0

    return ScalePack(
        node_median=node_median,
        node_mean=node_mean,
        node_std=node_std,
        ctx_median=ctx_median,
        ctx_mean=ctx_mean,
        ctx_std=ctx_std,
        target_mean=tmean,
        target_std=tstd,
    )


def transform_inputs(node_values, node_masks, context_raw, context_mask, sp):
    nv = node_values.copy()
    cx = context_raw.copy()

    for ni in range(nv.shape[1]):
        for fi in range(nv.shape[2]):
            bad = ~np.isfinite(nv[:, ni, fi])
            nv[bad, ni, fi] = sp.node_median[ni, fi]

    for fi in range(cx.shape[1]):
        bad = ~np.isfinite(cx[:, fi])
        cx[bad, fi] = sp.ctx_median[fi]

    nv = (nv - sp.node_mean) / sp.node_std
    cx = (cx - sp.ctx_mean) / sp.ctx_std

    nv = np.nan_to_num(nv, nan=0.0, posinf=0.0, neginf=0.0)
    cx = np.nan_to_num(cx, nan=0.0, posinf=0.0, neginf=0.0)

    return (
        nv.astype(np.float32),
        node_masks.astype(np.float32),
        cx.astype(np.float32),
        context_mask.astype(np.float32),
    )


def target_to_scaled(targets_raw, target_mask, sp):
    ys = (targets_raw - sp.target_mean[None, :]) / sp.target_std[None, :]
    ys = np.where(
        (target_mask > 0.5) & np.isfinite(ys),
        ys,
        0.0,
    )
    return ys.astype(np.float32)


def future_action_summaries(
    context_raw,
    context_cols,
    action_cols,
):
    """
    Action conditioning for each origin t and horizon h, per ACTION_INPUT_MODE:
      HOLD_CURRENT    -> action state at t, repeated for every horizon.
      NONE            -> zeros with a zero mask (no conditioning).
      FUTURE_REALIZED -> mean of the logged action state over t+1 ... t+h
                         (oracle: not available at forecast time).
    """
    n = len(context_raw)
    H = len(HORIZONS)

    if not action_cols:
        vals = np.zeros((n, H, 1), dtype=np.float32)
        masks = np.ones_like(vals, dtype=np.float32)
        return vals, masks, ["DUMMY_ACTION"]

    idx = [context_cols.index(c) for c in action_cols]
    a = context_raw[:, idx].astype(np.float64)
    valid = np.isfinite(a)

    if ACTION_INPUT_MODE == "NONE":
        out = np.zeros((n, H, a.shape[1]), dtype=np.float32)
        return out, np.zeros_like(out), action_cols

    if ACTION_INPUT_MODE == "HOLD_CURRENT":
        cur = np.where(valid, a, 0.0).astype(np.float32)
        out = np.repeat(cur[:, None, :], H, axis=1)
        out_mask = np.repeat(valid.astype(np.float32)[:, None, :], H, axis=1)
        return out, out_mask, action_cols

    # FUTURE_REALIZED (oracle)

    filled = np.where(valid, a, 0.0)

    csum = np.vstack([
        np.zeros((1, a.shape[1])),
        np.cumsum(filled, axis=0),
    ])
    ccnt = np.vstack([
        np.zeros((1, a.shape[1])),
        np.cumsum(valid.astype(np.float64), axis=0),
    ])

    out = np.zeros((n, H, a.shape[1]), dtype=np.float32)
    out_mask = np.zeros_like(out, dtype=np.float32)

    for hi, h in enumerate(HORIZONS):
        end_idx = np.arange(n) + h + 1
        start_idx = np.arange(n) + 1
        usable = end_idx <= n

        sums = np.zeros((n, a.shape[1]), dtype=np.float64)
        cnts = np.zeros_like(sums)

        sums[usable] = csum[end_idx[usable]] - csum[start_idx[usable]]
        cnts[usable] = ccnt[end_idx[usable]] - ccnt[start_idx[usable]]

        ok = cnts > 0
        means = np.zeros_like(sums)
        means[ok] = sums[ok] / cnts[ok]

        out[:, hi, :] = means.astype(np.float32)
        out_mask[:, hi, :] = ok.astype(np.float32)

    return out, out_mask, action_cols


# =============================================================================
# 8. CLASSICAL DO FORECASTING — VALIDATION-TUNED HYPERPARAMETERS
# =============================================================================

def _subsample_frame(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df
    idx = np.linspace(0, len(df) - 1, max_rows, dtype=int)
    return df.iloc[idx]


def _available_columns(df, patterns):
    return [c for c in df.columns if any(p.lower() in str(c).lower() for p in patterns)]


def build_global_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create data-calibrated hydraulic/action physics proxies once for all targets."""
    g = pd.DataFrame(index=df.index)

    inlet = _available_columns(df, ["Inlet_Water_Flow_Rate", "유입수유량"])
    outlet = _available_columns(df, ["Outlet_Water_Flow_Rate", "배출수유량"])
    treated = _available_columns(df, ["Treated_Water_Flow_Rate", "처리수유량"])
    level = _available_columns(df, ["Tank_1_Water_Level", "Tank_2_Water_Level", "Storage_Tank_Water_Level", "수조", "저류조수위"])
    o2 = _available_columns(df, ["Oxygen_Generator", "산소발생기"])
    run = [c for c in df.columns if str(c).endswith(".RUN")]

    def numsum(cols):
        if not cols:
            return pd.Series(np.nan, index=df.index)
        return df[cols].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)

    def nummean(cols):
        if not cols:
            return pd.Series(np.nan, index=df.index)
        return df[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)

    g["inlet_flow_sum"] = numsum(inlet)
    g["outlet_flow_sum"] = numsum(outlet)
    g["treated_flow_sum"] = numsum(treated)
    g["flow_balance_proxy"] = g["inlet_flow_sum"] - g["outlet_flow_sum"] - g["treated_flow_sum"].fillna(0.0)
    g["level_mean"] = nummean(level)
    g["level_delta1"] = g["level_mean"].diff()
    g["o2_run_sum"] = numsum(o2)
    g["all_run_sum"] = numsum(run)

    manifest = pd.DataFrame({
        "role": ["inlet", "outlet", "treated", "level", "oxygen_action", "all_actions"],
        "columns": [";".join(inlet), ";".join(outlet), ";".join(treated), ";".join(level), ";".join(o2), ";".join(run)],
    })
    manifest.to_csv(OUTPUT_DIR / "audits" / "04_physics_feature_manifest.csv", index=False, encoding="utf-8-sig")
    return g


def _future_mean_action(series: pd.Series, horizon: int) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(x)
    filled = np.where(valid, x, 0.0)
    csum = np.concatenate([[0.0], np.cumsum(filled)])
    ccnt = np.concatenate([[0], np.cumsum(valid.astype(np.int64))])
    n = len(x)
    i = np.arange(n, dtype=np.int64)
    a = i + 1
    b = np.minimum(n, i + horizon + 1)
    cnt = ccnt[b] - ccnt[a]
    sums = csum[b] - csum[a]
    out = np.full(n, np.nan, dtype=float)
    ok = cnt > 0
    out[ok] = sums[ok] / cnt[ok]
    return pd.Series(out, index=series.index)


def _action_conditioning_feature(series: pd.Series, horizon: int) -> pd.Series:
    """Classical-model counterpart of future_action_summaries()."""
    if ACTION_INPUT_MODE == "FUTURE_REALIZED":
        return _future_mean_action(series, horizon)
    if ACTION_INPUT_MODE == "HOLD_CURRENT":
        return pd.to_numeric(series, errors="coerce")
    raise RuntimeError("No action conditioning features are built when ACTION_INPUT_MODE == 'NONE'.")


def build_research_delta_table(df, do_health, node, target, horizon, global_phys, planned_action_cols=None):
    f = pd.DataFrame({
        "timestamp": df["timestamp"],
        "segment_id": df["segment_id"],
        "do_t0": numeric_series(df[target]),
    })

    for lag in [1, 2, 5, 10, 15, 30, 60]:
        same = df["segment_id"].shift(lag).eq(df["segment_id"])
        f[f"lag{lag}"] = f["do_t0"].shift(lag).where(same)

    f["delta1"] = f["do_t0"] - f["lag1"]
    f["delta5"] = f["do_t0"] - f["lag5"]
    f["delta10"] = f["do_t0"] - f["lag10"]
    f["delta30"] = f["do_t0"] - f["lag30"]

    local = sonde_local_columns(df, node)
    role_patterns = {
        "temp": "TEMPERATURE",
        "ph": ".PH",
        "salinity": "SALINITY",
        "conductivity": "CONDUCT",
        "orp": "ORP",
    }
    for role, pat in role_patterns.items():
        c = next((c for c in local if pat in c.upper()), None)
        f[role] = numeric_series(df[c]) if c else np.nan

    f["do_sat"] = oxygen_saturation_mgL(f["temp"].to_numpy(), f["salinity"].to_numpy())
    f["do_deficit"] = f["do_sat"] - f["do_t0"]

    for c in global_phys.columns:
        f[c] = global_phys[c]

    planned_action_cols = planned_action_cols or []
    for j, c in enumerate(planned_action_cols):
        f[f"planned_action_{j}"] = _action_conditioning_feature(df[c], horizon)

    same_future = df["segment_id"].shift(-horizon).eq(df["segment_id"])
    y = numeric_series(df[target]).shift(-horizon).where(same_future)
    future_mask = pd.Series(do_health[f"{node}_MASK"].to_numpy(), index=f.index).shift(-horizon)
    y = y.where(future_mask == 1)
    f["y_future"] = y
    f["delta_target"] = y - f["do_t0"]
    return f


def _fit_ridge_delta(train, val, test, features, persistence_rmse):
    best = None
    for alpha in RIDGE_ALPHA_GRID:
        model = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ])
        model.fit(train[features], train["delta_target"])
        pv = val["do_t0"].to_numpy() + model.predict(val[features])
        m = regression_metrics(val["y_future"], pv)
        if best is None or m["RMSE"] < best[0]:
            best = (m["RMSE"], alpha)

    alpha = best[1]
    final = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=alpha)),
    ])
    tv = pd.concat([train, val], ignore_index=True)
    final.fit(tv[features], tv["delta_target"])
    p = test["do_t0"].to_numpy() + final.predict(test[features])
    m = regression_metrics(test["y_future"], p)
    return final, m, {"alpha": alpha, "validation_RMSE": best[0]}


def _fit_xgb_delta(train, val, test, features):
    if not HAS_XGBOOST:
        return None, None, None

    tr_tune = _subsample_frame(train, CLASSICAL_TUNE_MAX_TRAIN_ROWS)
    va_tune = _subsample_frame(val, CLASSICAL_TUNE_MAX_VAL_ROWS)
    best = None
    for params in XGB_PARAM_GRID:
        model = XGBRegressor(
            **params,
            objective="reg:squarederror",
            random_state=SEED,
            n_jobs=-1,
            tree_method="hist",
        )
        model.fit(tr_tune[features], tr_tune["delta_target"], verbose=False)
        pv = va_tune["do_t0"].to_numpy() + model.predict(va_tune[features])
        rmse = regression_metrics(va_tune["y_future"], pv)["RMSE"]
        if best is None or rmse < best[0]:
            best = (rmse, params)

    params = best[1]
    final = XGBRegressor(
        **params,
        objective="reg:squarederror",
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )
    tv = pd.concat([train, val], ignore_index=True)
    final.fit(tv[features], tv["delta_target"], verbose=False)
    p = test["do_t0"].to_numpy() + final.predict(test[features])
    m = regression_metrics(test["y_future"], p)
    hp = dict(params)
    hp["validation_RMSE"] = best[0]
    return final, m, hp


def _fit_rf_physics(
    train,
    val,
    test,
    all_features,
    physics_features,
):
    """Hybrid RF-Physics benchmark. Validation-tuned, locked-test evaluation."""
    tr_tune_base = _subsample_frame(train, CLASSICAL_TUNE_MAX_TRAIN_ROWS)
    va_tune_base = _subsample_frame(val, CLASSICAL_TUNE_MAX_VAL_ROWS)

    best = None

    for phys_alpha in RF_PHYSICS_RIDGE_ALPHA_GRID:
        phys = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=phys_alpha)),
        ])
        phys.fit(tr_tune_base[physics_features], tr_tune_base["delta_target"])

        def make_residual_frame(z):
            out = z.copy()
            out["physics_delta"] = phys.predict(out[physics_features])
            out["rf_residual_target"] = out["delta_target"] - out["physics_delta"]
            return out

        trr = make_residual_frame(tr_tune_base)
        var = make_residual_frame(va_tune_base)
        rf_features = list(all_features) + ["physics_delta"]

        for params in RF_PHYSICS_PARAM_GRID:
            model = Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("model", RandomForestRegressor(**params, random_state=SEED, n_jobs=-1)),
            ])
            model.fit(trr[rf_features], trr["rf_residual_target"])
            delta = var["physics_delta"].to_numpy() + model.predict(var[rf_features])
            pv = var["do_t0"].to_numpy() + delta
            rmse = regression_metrics(var["y_future"], pv)["RMSE"]

            if best is None or rmse < best[0]:
                best = (rmse, float(phys_alpha), dict(params))

    best_rmse, best_alpha, best_params = best

    tv = pd.concat([train, val], ignore_index=True)

    phys = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=best_alpha)),
    ])
    phys.fit(tv[physics_features], tv["delta_target"])

    def final_residual_frame(z):
        out = z.copy()
        out["physics_delta"] = phys.predict(out[physics_features])
        out["rf_residual_target"] = out["delta_target"] - out["physics_delta"]
        return out

    tvr = final_residual_frame(tv)
    ter = final_residual_frame(test)
    rf_features = list(all_features) + ["physics_delta"]

    rf = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(**best_params, random_state=SEED, n_jobs=-1)),
    ])
    rf.fit(tvr[rf_features], tvr["rf_residual_target"])

    delta = ter["physics_delta"].to_numpy() + rf.predict(ter[rf_features])
    p = ter["do_t0"].to_numpy() + delta
    m = regression_metrics(ter["y_future"], p)

    hp = dict(best_params)
    hp["physics_ridge_alpha"] = best_alpha
    hp["validation_RMSE"] = best_rmse

    return {"physics": phys, "rf": rf, "rf_features": rf_features}, m, hp


def run_classical_models(df, do_health, val_start, test_start):
    log("\n[4/11] Validation-tuned classical DO forecasting models...")
    global_phys = build_global_physics_features(df)
    rows, hp_rows = [], []

    run_candidates = [c for c in df.columns if str(c).endswith(".RUN")]
    action_rank = []
    for c in run_candidates:
        s = pd.to_numeric(df[c].iloc[:val_start], errors="coerce")
        if s.nunique(dropna=True) > 1:
            action_rank.append((c, int(((s.dropna() > 0.5).astype(int).diff().abs() == 1).sum())))
    action_rank.sort(key=lambda z: z[1], reverse=True)
    planned_action_cols = [c for c, sw in action_rank[:MAX_OPTIMIZABLE_ACTIONS] if sw > 0]
    if ACTION_INPUT_MODE == "NONE":
        planned_action_cols = []
    log(f"  Action input mode     : {ACTION_INPUT_MODE} ({len(planned_action_cols)} action features)")

    base_features = [
        "do_t0", "lag1", "lag2", "lag5", "lag10", "lag15", "lag30", "lag60",
        "delta1", "delta5", "delta10", "delta30",
        "temp", "ph", "salinity", "conductivity", "orp", "do_sat", "do_deficit",
        "inlet_flow_sum", "outlet_flow_sum", "treated_flow_sum", "flow_balance_proxy",
        "level_mean", "level_delta1", "o2_run_sum", "all_run_sum",
    ] + [f"planned_action_{j}" for j in range(len(planned_action_cols))]
    physics_features = [
        "do_deficit", "flow_balance_proxy", "level_delta1", "o2_run_sum", "temp", "salinity",
    ]

    for node, target in DO_TARGETS.items():
        for h in HORIZONS:
            f = build_research_delta_table(df, do_health, node, target, h, global_phys, planned_action_cols)
            idx = np.arange(len(f))
            train = f[(idx + h < val_start)].dropna(subset=["delta_target"]).copy()
            val = f[(idx >= val_start) & (idx + h < test_start)].dropna(subset=["delta_target"]).copy()
            test = f[(idx >= test_start)].dropna(subset=["delta_target"]).copy()

            te_p = test.dropna(subset=["do_t0", "y_future"])
            pm = regression_metrics(te_p["y_future"], te_p["do_t0"])
            rows.append({"model": "Persistence", "node": node, "horizon_min": h, **pm, "skill_vs_persistence": 0.0})

            model, m, hp = _fit_ridge_delta(train, val, test, base_features, pm["RMSE"])
            rows.append({"model": "Linear-Delta", "node": node, "horizon_min": h, **m,
                         "skill_vs_persistence": skill_vs_persistence(m["RMSE"], pm["RMSE"])})
            hp_rows.append({"model": "Linear-Delta", "node": node, "horizon_min": h, **hp})
            if joblib:
                joblib.dump(model, OUTPUT_DIR / "models" / f"LinearDelta_{node}_H{h}.joblib")

            if HAS_XGBOOST:
                model, m, hp = _fit_xgb_delta(train, val, test, base_features)
                rows.append({"model": "XGBoost-Delta", "node": node, "horizon_min": h, **m,
                             "skill_vs_persistence": skill_vs_persistence(m["RMSE"], pm["RMSE"])})
                hp_rows.append({"model": "XGBoost-Delta", "node": node, "horizon_min": h,
                                "params_json": json.dumps(hp, ensure_ascii=False)})
                if joblib:
                    joblib.dump(model, OUTPUT_DIR / "models" / f"XGBDelta_{node}_H{h}.joblib")

            bundle, m, hp = _fit_rf_physics(train, val, test, base_features, physics_features)
            rows.append({"model": "RF-PhysicsResidual", "node": node, "horizon_min": h, **m,
                         "skill_vs_persistence": skill_vs_persistence(m["RMSE"], pm["RMSE"])})
            hp_rows.append({"model": "RF-PhysicsResidual", "node": node, "horizon_min": h,
                            "params_json": json.dumps(hp, ensure_ascii=False)})
            if joblib:
                joblib.dump(bundle, OUTPUT_DIR / "models" / f"RFPhysics_{node}_H{h}.joblib")

            log(f"  {node} H{h}: Persistence RMSE={pm['RMSE']:.4f}")

    out = pd.DataFrame(rows)
    hp = pd.DataFrame(hp_rows)
    out.to_csv(OUTPUT_DIR / "tables" / "05_classical_DO_models.csv", index=False, encoding="utf-8-sig")
    hp.to_csv(OUTPUT_DIR / "tables" / "05A_classical_best_hyperparameters.csv", index=False, encoding="utf-8-sig")
    return out, hp


# =============================================================================
# 9. CONTROL vs EXPERIMENTAL + CHEMISTRY SOFT SENSOR
# =============================================================================

def harmonize_lab_group(df: pd.DataFrame, group: str) -> pd.DataFrame:
    """Convert F/H suffixes into common scientific variable names."""
    out = pd.DataFrame()
    clean = clean_columns(df)

    day_col = next((c for c in clean.columns if str(c).strip().lower() == "day"), None)
    out["Day"] = numeric_series(clean[day_col]) if day_col else np.arange(len(clean), dtype=float)
    out["Group"] = group
    out["group_code"] = 0 if group == "CONTROL" else 1

    canonical = {
        "TAN": ["tan"],
        "Nitrate": ["nitrate"],
        "Turbidity": ["turbidity"],
        "Nitrite": ["nitrite"],
        "CO2": ["co2", "co₂"],
        "pH": ["ph"],
        "WT": ["wt", "temperature", "water temperature"],
        "DO": ["do", "dissolved oxygen"],
        "Flow": ["flow rates", "flow rate", "flow"],
    }

    used = set()
    for name, keys in canonical.items():
        candidates = []
        for c in clean.columns:
            if c == day_col:
                continue
            z = str(c).strip().lower()
            z = re.sub(r"[-_\s]+[fh]\s*$", "", z)
            if any(z == k or z.startswith(k) for k in keys):
                candidates.append(c)
        c = next((c for c in candidates if c not in used), None)
        if c is not None:
            out[name] = numeric_series(clean[c])
            used.add(c)
        else:
            out[name] = np.nan
    return out


def _cohens_d(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    s = math.sqrt(((len(a)-1)*np.var(a, ddof=1) + (len(b)-1)*np.var(b, ddof=1)) / (len(a)+len(b)-2))
    return float((np.mean(b) - np.mean(a)) / s) if s > 0 else np.nan


def run_treatment_response_analysis(control: pd.DataFrame, experimental: pd.DataFrame):
    rows = []
    variables = ["TAN", "Nitrate", "Turbidity", "Nitrite", "CO2", "pH", "WT", "DO", "Flow"]
    both = pd.concat([control, experimental], ignore_index=True)

    for v in variables:
        a = control[v].dropna().to_numpy(float)
        b = experimental[v].dropna().to_numpy(float)
        if len(a) < 3 or len(b) < 3:
            continue
        rec = {
            "variable": v,
            "control_n": len(a), "experimental_n": len(b),
            "control_mean": float(np.mean(a)), "experimental_mean": float(np.mean(b)),
            "control_sd": float(np.std(a, ddof=1)), "experimental_sd": float(np.std(b, ddof=1)),
            "mean_difference_exp_minus_control": float(np.mean(b) - np.mean(a)),
            "cohens_d": _cohens_d(a, b),
        }
        if HAS_SCIPY:
            rec["welch_t_p"] = float(stats.ttest_ind(a, b, equal_var=False, nan_policy="omit").pvalue)
            try:
                rec["mannwhitney_p"] = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
            except Exception:
                rec["mannwhitney_p"] = np.nan
        else:
            rec["welch_t_p"] = rec["mannwhitney_p"] = np.nan

        pa = control[["Day", v]].dropna().rename(columns={v: "control"})
        pb = experimental[["Day", v]].dropna().rename(columns={v: "experimental"})
        paired = pa.merge(pb, on="Day", how="inner")
        rec["paired_n"] = len(paired)
        if HAS_SCIPY and len(paired) >= 5:
            rec["paired_t_p"] = float(stats.ttest_rel(paired["experimental"], paired["control"]).pvalue)
        else:
            rec["paired_t_p"] = np.nan

        rec["group_day_interaction_beta"] = np.nan
        rec["group_day_interaction_p"] = np.nan
        if HAS_STATSMODELS:
            z = both[["Day", "Group", v]].dropna().rename(columns={v: "value"})
            if len(z) >= 30 and z["Day"].nunique() >= 5:
                try:
                    fit = smf.ols("value ~ C(Group) * Day", data=z).fit(cov_type="HC3")
                    key = next((k for k in fit.params.index if ":Day" in k and "C(Group)" in k), None)
                    if key:
                        rec["group_day_interaction_beta"] = float(fit.params[key])
                        rec["group_day_interaction_p"] = float(fit.pvalues[key])
                except Exception:
                    pass
        rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "tables" / "06_control_vs_experimental_response.csv", index=False, encoding="utf-8-sig")
    return out


def _make_chem_estimator(model_name, params):
    if model_name == "Ridge":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=params["alpha"])),
        ])
    if model_name == "RandomForest":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(**params, random_state=SEED, n_jobs=-1)),
        ])
    if model_name == "XGBoost":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", XGBRegressor(**params, objective="reg:squarederror", random_state=SEED,
                                   n_jobs=-1, tree_method="hist")),
        ])
    raise ValueError(model_name)


def _chem_param_candidates(model_name):
    if model_name == "Ridge":
        return [{"alpha": a} for a in CHEM_RIDGE_ALPHA_GRID]
    if model_name == "RandomForest":
        return CHEM_RF_PARAM_GRID
    if model_name == "XGBoost":
        return CHEM_XGB_PARAM_GRID
    return []


def _cv_splits_for_lab(X, groups):
    unique = pd.Series(groups).nunique()
    if unique >= 5:
        return list(GroupKFold(n_splits=5).split(X, groups=groups))
    return list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(X))


def nested_lab_cv(data: pd.DataFrame, target: str, model_name: str, predictors: List[str]):
    y = numeric_series(data[target])
    valid = y.notna()
    X = data.loc[valid, predictors].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)
    groups = data.loc[valid, "Day"].round(6).astype(str).reset_index(drop=True)
    outer = _cv_splits_for_lab(X, groups)
    oof = np.full(len(y), np.nan)
    chosen = []

    candidates = _chem_param_candidates(model_name)
    for tr_idx, te_idx in outer:
        Xtr, ytr = X.iloc[tr_idx], y.iloc[tr_idx]
        gtr = groups.iloc[tr_idx]
        Xte = X.iloc[te_idx]
        inner = _cv_splits_for_lab(Xtr, gtr)
        best = None
        for params in candidates:
            fold_rmse = []
            for a, b in inner:
                model = _make_chem_estimator(model_name, params)
                model.fit(Xtr.iloc[a], ytr.iloc[a])
                p = model.predict(Xtr.iloc[b])
                fold_rmse.append(regression_metrics(ytr.iloc[b], p)["RMSE"])
            score = float(np.nanmean(fold_rmse))
            if best is None or score < best[0]:
                best = (score, params)
        chosen.append(best[1])
        model = _make_chem_estimator(model_name, best[1])
        model.fit(Xtr, ytr)
        oof[te_idx] = model.predict(Xte)

    metrics = regression_metrics(y, oof)

    full_splits = _cv_splits_for_lab(X, groups)
    best = None
    for params in candidates:
        scores = []
        for a, b in full_splits:
            model = _make_chem_estimator(model_name, params)
            model.fit(X.iloc[a], y.iloc[a])
            scores.append(regression_metrics(y.iloc[b], model.predict(X.iloc[b]))["RMSE"])
        score = float(np.nanmean(scores))
        if best is None or score < best[0]:
            best = (score, params)

    final = _make_chem_estimator(model_name, best[1])
    final.fit(X, y)
    return metrics, oof, y.to_numpy(), best[1], final


def run_lab_research(lab_sources):
    log("\n[5/11] Control-vs-Experimental treatment analysis + chemistry soft sensing...")
    raw = {}
    for group in ["CONTROL", "EXPERIMENTAL"]:
        path, sheet = lab_sources[group]
        d = clean_columns(read_table(path, sheet_name=sheet))
        raw[group] = harmonize_lab_group(d, group)
        log(f"  {group}: {path.name} | rows={len(d)}")

    control = raw["CONTROL"]
    experimental = raw["EXPERIMENTAL"]
    control.to_csv(OUTPUT_DIR / "audits" / "05_control_harmonized.csv", index=False, encoding="utf-8-sig")
    experimental.to_csv(OUTPUT_DIR / "audits" / "05_experimental_harmonized.csv", index=False, encoding="utf-8-sig")

    treatment = run_treatment_response_analysis(control, experimental)
    combined = pd.concat([control, experimental], ignore_index=True)

    predictors = [c for c in ["pH", "WT", "DO", "Flow", "group_code"] if combined[c].notna().sum() >= 20]
    targets = [c for c in ["TAN", "Nitrate", "Turbidity", "Nitrite", "CO2"] if combined[c].notna().sum() >= 30]
    results, preds, hp_rows = [], [], []

    for target in targets:
        for model_name in ["Ridge", "RandomForest"] + (["XGBoost"] if HAS_XGBOOST else []):
            m, p, y, best_params, final = nested_lab_cv(combined, target, model_name, predictors)
            results.append({"target": target, "model": model_name, **m})
            hp_rows.append({"target": target, "model": model_name,
                            "best_params_json": json.dumps(best_params, ensure_ascii=False)})
            preds.append(pd.DataFrame({"target": target, "model": model_name, "y_true": y, "y_pred_cv": p}))
            if joblib:
                joblib.dump({"model": final, "predictors": predictors, "target": target},
                            OUTPUT_DIR / "models" / f"Chem_{safe_name(target)}_{model_name}.joblib")

    result_df = pd.DataFrame(results)
    hp_df = pd.DataFrame(hp_rows)
    result_df.to_csv(OUTPUT_DIR / "tables" / "07_chemistry_nested_CV.csv", index=False, encoding="utf-8-sig")
    hp_df.to_csv(OUTPUT_DIR / "tables" / "07A_chemistry_best_hyperparameters.csv", index=False, encoding="utf-8-sig")
    if preds:
        pd.concat(preds, ignore_index=True).to_csv(OUTPUT_DIR / "predictions" / "chemistry_nested_CV_predictions.csv",
                                                    index=False, encoding="utf-8-sig")
    return {"treatment": treatment, "chemistry": result_df, "chem_hyperparameters": hp_df,
            "combined": combined, "predictors": predictors}


# =============================================================================
# 10. MAMBA / GRAPH-MAMBA / PHYSICS-GUIDED DIGITAL TWIN
# =============================================================================

# Node feature channels that carry the DO measurement: DO (0) and DO_DEFICIT (7).
# A simulated DO sensor fault must hide both.
DO_DERIVED_FEATURES = [0, 7]


if HAS_TORCH:

    class ResearchWindowDataset(Dataset):
        def __init__(
            self,
            endpoints,
            node_values,
            node_masks,
            context,
            context_masks,
            y_scaled,
            y_raw,
            y_mask,
            do_sat_raw,
            flow_proxy_z,
            future_actions,
            future_action_masks,
            training=False,
        ):
            self.endpoints = np.asarray(endpoints, dtype=np.int64)
            self.node_values = node_values
            self.node_masks = node_masks
            self.context = context
            self.context_masks = context_masks
            self.y_scaled = y_scaled
            self.y_raw = y_raw
            self.y_mask = y_mask
            self.do_sat_raw = do_sat_raw
            self.flow_proxy_z = flow_proxy_z
            self.future_actions = future_actions
            self.future_action_masks = future_action_masks
            self.training = training

        def __len__(self):
            return len(self.endpoints)

        def __getitem__(self, i):
            t = int(self.endpoints[i])
            s = t - LOOKBACK + 1

            xn = self.node_values[s:t+1].copy()
            mn = self.node_masks[s:t+1].copy()
            xc = self.context[s:t+1].copy()
            mc = self.context_masks[s:t+1].copy()

            if self.training and np.random.rand() < FAULT_MASK_PROB:
                ni = np.random.randint(0, xn.shape[1])
                recent = min(FAULT_MASK_RECENT_MIN, xn.shape[0])
                xn[-recent:, ni, DO_DERIVED_FEATURES] = 0.0
                mn[-recent:, ni, DO_DERIVED_FEATURES] = 0.0

            ys = np.stack([self.y_scaled[t+h] for h in HORIZONS], axis=0).astype(np.float32)
            yr = np.stack([np.nan_to_num(self.y_raw[t+h], nan=0.0) for h in HORIZONS], axis=0).astype(np.float32)
            ym = np.stack([self.y_mask[t+h] for h in HORIZONS], axis=0).astype(np.float32)

            current_raw = np.nan_to_num(self.y_raw[t], nan=0.0).astype(np.float32)
            current_mask = self.y_mask[t].astype(np.float32)
            current_sat = np.nan_to_num(self.do_sat_raw[t], nan=0.0).astype(np.float32)
            current_sat_mask = np.isfinite(self.do_sat_raw[t]).astype(np.float32)

            return (
                torch.from_numpy(xn),
                torch.from_numpy(mn),
                torch.from_numpy(xc),
                torch.from_numpy(mc),
                torch.from_numpy(self.future_actions[t]),
                torch.from_numpy(self.future_action_masks[t]),
                torch.from_numpy(ys),
                torch.from_numpy(yr),
                torch.from_numpy(ym),
                torch.from_numpy(current_raw),
                torch.from_numpy(current_mask),
                torch.from_numpy(current_sat),
                torch.from_numpy(current_sat_mask),
                torch.tensor(float(self.flow_proxy_z[t]), dtype=torch.float32),
                torch.tensor(t, dtype=torch.long),
            )


    class ResearchGraphLayer(nn.Module):
        def __init__(self, d_model, init_adj):
            super().__init__()
            init = torch.tensor(init_adj, dtype=torch.float32)
            self.A_logits = nn.Parameter(torch.log(init + 1e-4))
            self.self_lin = nn.Linear(d_model, d_model)
            self.neigh_lin = nn.Linear(d_model, d_model)
            self.norm = nn.LayerNorm(d_model)

        def adjacency(self):
            return torch.softmax(self.A_logits, dim=-1)

        def forward(self, x):
            A = self.adjacency()
            neigh = torch.einsum("ij,btjd->btid", A, x)
            return self.norm(torch.relu(self.self_lin(x) + self.neigh_lin(neigh)))


    class ResearchMambaTemporal(nn.Module):
        """
        Mamba temporal backbone with transparent backend selection.

        Backend priority:
          1) official mamba_ssm.Mamba
          2) mambapy pure-PyTorch Mamba (Windows-compatible fallback)
        """
        def __init__(self, d_model, hp):
            super().__init__()
            self.backend = MAMBA_BACKEND

            if self.backend == "OFFICIAL_MAMBA_SSM":
                self.blocks = nn.ModuleList([
                    OfficialMamba(
                        d_model=d_model,
                        d_state=hp["d_state"],
                        d_conv=hp["d_conv"],
                        expand=hp["expand"],
                    )
                    for _ in range(hp["n_mamba_blocks"])
                ])
                self.norms = nn.ModuleList([
                    nn.LayerNorm(d_model) for _ in self.blocks
                ])
                self.model = None

            elif self.backend == "PURE_PYTORCH_MAMBAPY":
                cfg = PyTorchMambaConfig(
                    d_model=d_model,
                    n_layers=int(hp["n_mamba_blocks"]),
                    d_state=int(hp["d_state"]),
                    d_conv=int(hp["d_conv"]),
                    expand_factor=int(hp["expand"]),
                    pscan=True,
                    use_cuda=False,
                )
                self.model = PyTorchMamba(cfg)
                self.blocks = None
                self.norms = None

            else:
                raise RuntimeError(
                    "No Mamba backend is installed. On Windows run:\n"
                    "python -m pip install mambapy\n"
                    "Then restart the Jupyter kernel and rerun the code."
                )

        def forward(self, x):
            if self.backend == "OFFICIAL_MAMBA_SSM":
                for block, norm in zip(self.blocks, self.norms):
                    x = x + block(norm(x))
                return x
            return self.model(x)


    class PGGMambaDT(nn.Module):
        def __init__(
            self,
            node_feat_dim,
            ctx_dim,
            action_dim,
            n_nodes,
            init_adj,
            hp,
            use_graph=True,
            use_physics=True,
            use_uncertainty=True,
        ):
            super().__init__()
            self.use_graph = use_graph
            self.use_physics = use_physics
            self.use_uncertainty = use_uncertainty
            self.n_nodes = n_nodes
            self.n_h = len(HORIZONS)
            self.hp = hp

            d_model = hp["d_model"]
            node_input = node_feat_dim * 2 + ctx_dim * 2
            self.node_encoder = nn.Sequential(
                nn.Linear(node_input, d_model),
                nn.GELU(),
                nn.Dropout(hp["dropout"]),
                nn.Linear(d_model, d_model),
            )
            self.graph = ResearchGraphLayer(d_model, init_adj) if use_graph else None
            self.temporal = ResearchMambaTemporal(d_model, hp)
            self.action_encoder = nn.Sequential(
                nn.Linear(action_dim * 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.mean_head = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Dropout(hp["dropout"]),
                nn.Linear(d_model, 1),
            )
            if use_uncertainty:
                self.logvar_head = nn.Sequential(
                    nn.Linear(d_model * 2, d_model),
                    nn.GELU(),
                    nn.Linear(d_model, 1),
                )

            if use_physics:
                self.raw_kla = nn.Parameter(torch.full((n_nodes,), -1.5))
                self.raw_o2 = nn.Parameter(torch.full((n_nodes,), -2.0))
                self.flow_beta = nn.Parameter(torch.zeros(n_nodes))
                self.raw_resp = nn.Parameter(torch.full((n_nodes,), -3.0))

        def forward(self, x_node, m_node, x_ctx, m_ctx, future_actions, future_action_masks):
            B, T, N, F = x_node.shape
            ctx = x_ctx.unsqueeze(2).expand(B, T, N, x_ctx.shape[-1])
            ctxm = m_ctx.unsqueeze(2).expand(B, T, N, m_ctx.shape[-1])
            z = torch.cat([x_node, m_node, ctx, ctxm], dim=-1)
            z = self.node_encoder(z)
            if self.graph is not None:
                z = self.graph(z)

            z = z.permute(0, 2, 1, 3).reshape(B*N, T, -1)
            z = self.temporal(z)
            z = z[:, -1].reshape(B, N, -1)

            a = torch.cat([future_actions, future_action_masks], dim=-1)
            a = self.action_encoder(a)
            zh = z.unsqueeze(1).expand(B, self.n_h, N, z.shape[-1])
            ah = a.unsqueeze(2).expand(B, self.n_h, N, a.shape[-1])
            q = torch.cat([zh, ah], dim=-1)
            mean = self.mean_head(q).squeeze(-1)
            if self.use_uncertainty:
                logvar = torch.clamp(self.logvar_head(q).squeeze(-1), -8.0, 4.0)
            else:
                logvar = torch.zeros_like(mean)
            return mean, logvar


def assert_research_backend():
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for the research models.")
    if REQUIRE_MAMBA_BACKEND and MAMBA_BACKEND == "NONE":
        raise RuntimeError(
            "No Mamba backend is installed.\n"
            "For your Windows torch-gpu environment run:\n"
            "    python -m pip install mambapy\n"
            "Then restart the Jupyter kernel and rerun this research code.\n"
            "The code will keep Graph-Mamba and PG-GMamba-DT; it will not replace Mamba with GRU."
        )


def load_research_graph(node_names):
    if PHYSICAL_ADJ_FILE.exists():
        a = pd.read_csv(PHYSICAL_ADJ_FILE, index_col=0)
        missing = [n for n in node_names if n not in a.index or n not in a.columns]
        if missing:
            raise ValueError(f"physical_adjacency.csv is missing nodes: {missing}")
        a = a.loc[node_names, node_names]
        arr = np.maximum(a.to_numpy(dtype=np.float32), 0.0)
        arr += np.eye(len(node_names), dtype=np.float32)
        arr /= arr.sum(axis=1, keepdims=True) + 1e-8
        return arr, "VERIFIED_PHYSICAL_FILE"

    arr = np.ones((len(node_names), len(node_names)), dtype=np.float32)
    arr /= arr.sum(axis=1, keepdims=True)

    template = pd.DataFrame(np.eye(len(node_names)), index=node_names, columns=node_names)
    template.to_csv(BASE_DIR / "physical_adjacency_TEMPLATE.csv", encoding="utf-8-sig")
    return arr, "PROVISIONAL_LEARNABLE_FULL_GRAPH"


def build_deep_physics_arrays(df, node_values, train_row_end):
    do_sat = node_values[:, :, 6].astype(np.float32)
    inlet = _available_columns(df, ["Inlet_Water_Flow_Rate", "유입수유량"])
    outlet = _available_columns(df, ["Outlet_Water_Flow_Rate", "배출수유량"])
    treated = _available_columns(df, ["Treated_Water_Flow_Rate", "처리수유량"])

    def total(cols):
        if not cols:
            return pd.Series(np.nan, index=df.index)
        return df[cols].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)

    flow = total(inlet) - total(outlet) - total(treated).fillna(0.0)
    med = float(np.nanmedian(flow.iloc[:train_row_end])) if flow.iloc[:train_row_end].notna().any() else 0.0
    sd = float(np.nanstd(flow.iloc[:train_row_end])) if flow.iloc[:train_row_end].notna().any() else 1.0
    if not np.isfinite(sd) or sd < 1e-8:
        sd = 1.0
    flow_z = ((flow.fillna(med).to_numpy(dtype=np.float32) - med) / sd).astype(np.float32)
    return do_sat, flow_z, {"flow_proxy_train_median": med, "flow_proxy_train_std": sd,
                            "inlet_cols": inlet, "outlet_cols": outlet, "treated_cols": treated}


def _choose_action_o2_indices(action_cols):
    idx = [i for i, c in enumerate(action_cols) if "oxygen_generator" in c.lower() or "산소발생기" in c]
    return idx


def _physics_loss(model, mean_scaled, y_mask, current_do, current_mask, current_sat,
                  current_sat_mask, flow_z, future_actions, action_cols, sp, physics_weight):
    if not model.use_physics or physics_weight <= 0:
        return torch.tensor(0.0, device=mean_scaled.device)

    dev = mean_scaled.device
    tmean = torch.as_tensor(sp.target_mean, dtype=torch.float32, device=dev)
    tstd = torch.as_tensor(sp.target_std, dtype=torch.float32, device=dev)
    pred_raw = mean_scaled * tstd[None, None, :] + tmean[None, None, :]

    kla = torch.nn.functional.softplus(model.raw_kla)[None, None, :]
    o2b = torch.nn.functional.softplus(model.raw_o2)[None, None, :]
    flowb = model.flow_beta[None, None, :]
    resp = torch.nn.functional.softplus(model.raw_resp)[None, None, :]

    deficit = (current_sat - current_do)[:, None, :]
    fz = flow_z[:, None, None]
    o2_idx = _choose_action_o2_indices(action_cols)
    if o2_idx:
        o2 = future_actions[:, :, o2_idx].mean(dim=-1, keepdim=True)
    else:
        o2 = torch.zeros((pred_raw.shape[0], pred_raw.shape[1], 1), device=dev)

    rate = kla * deficit + o2b * o2 + flowb * fz - resp
    hours = torch.tensor([h/60.0 for h in HORIZONS], dtype=torch.float32, device=dev)[None, :, None]
    phys_pred = current_do[:, None, :] + hours * rate

    valid = (
        (y_mask > 0.5)
        & (current_mask[:, None, :] > 0.5)
        & (current_sat_mask[:, None, :] > 0.5)
        & torch.isfinite(phys_pred)
    )
    if not valid.any():
        dyn = torch.tensor(0.0, device=dev)
    else:
        dyn = torch.nn.functional.smooth_l1_loss(pred_raw[valid], phys_pred[valid])

    sat_cap = torch.clamp(current_sat[:, None, :] * 1.20, min=1.0)
    lower_pen = torch.relu(-pred_raw).pow(2)
    upper_pen = torch.relu(pred_raw - sat_cap).pow(2)
    bound_mask = y_mask * current_sat_mask[:, None, :]
    bounds = ((lower_pen + upper_pen) * bound_mask).sum() / torch.clamp(bound_mask.sum(), min=1.0)
    return physics_weight * (dyn + 0.10 * bounds)


def _prediction_loss(model, mean, logvar, y, mask):
    valid = mask > 0.5
    if not valid.any():
        return None
    if model.use_uncertainty:
        nll = 0.5 * (logvar + (y - mean).pow(2) * torch.exp(-logvar))
        return nll[valid].mean()
    return ((y - mean).pow(2))[valid].mean()


def _make_loader(ds, shuffle=False, batch_size=None):
    bs = int(batch_size or BATCH_SIZE)
    return DataLoader(
        ds,
        batch_size=bs,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def _evaluate_validation_loss(model, loader, device, sp, action_cols, physics_weight):
    model.eval(); vals = []
    with torch.no_grad():
        for batch in loader:
            (xn, mn, xc, mc, fa, fam, ys, yr, ym, cur, curm, sat, satm, flowz, tidx) = batch
            xn, mn, xc, mc, fa, fam, ys, ym = [z.to(device) for z in [xn, mn, xc, mc, fa, fam, ys, ym]]
            cur, curm, sat, satm, flowz = [z.to(device) for z in [cur, curm, sat, satm, flowz]]
            mean, logvar = model(xn, mn, xc, mc, fa, fam)
            # Selection/early-stopping criterion: prediction loss only. Adding the
            # physics penalty here would make scores incomparable across physics
            # weights and bias the search toward the smallest weight.
            loss = _prediction_loss(model, mean, logvar, ys, ym)
            if loss is None:
                continue
            if torch.isfinite(loss):
                vals.append(float(loss.cpu()))
    return float(np.mean(vals)) if vals else np.inf


def _predict_loader(
    model,
    loader,
    device,
    sp,
    df,
    store_rows=False,
    forced_drop_node=None,
):
    """
    Run one deep model over a DataLoader and return (metrics_df, predictions_df).

    metrics_df columns : node, horizon_min, n, MAE, RMSE, R2
    predictions_df cols: node, horizon_min, y_true, y_pred, pred_std,
                         origin_index [, timestamp]

    NOTE (correction): this helper was referenced by the deep-model training,
    the fault-dropout test, and conformal calibration but was never defined in
    the original script. Predictions are produced in ABSOLUTE (raw) DO space by
    inverting the train-only target normalization, and only masked-valid future
    targets are kept, so a missing target sensor at the forecast origin never
    contaminates the metrics. When forced_drop_node is given, that sonde's DO
    history channel is zeroed before inference to emulate a sensor failure.
    """
    model.eval()

    node_names = list(DO_TARGETS.keys())
    tmean = np.asarray(sp.target_mean, dtype=np.float64)
    tstd = np.asarray(sp.target_std, dtype=np.float64)
    node_lookup = np.asarray(node_names, dtype=object)
    horizons = np.asarray(HORIZONS, dtype=np.int64)

    node_chunks = []
    horizon_chunks = []
    ytrue_chunks = []
    ypred_chunks = []
    ystd_chunks = []
    origin_chunks = []
    persist_chunks = []

    with torch.no_grad():
        for batch in loader:
            (xn, mn, xc, mc, fa, fam, ys, yr, ym, cur, curm, sat, satm, flowz, tidx) = batch

            xn = xn.to(device)
            mn = mn.to(device)
            xc = xc.to(device)
            mc = mc.to(device)
            fa = fa.to(device)
            fam = fam.to(device)

            if forced_drop_node is not None:
                xn[:, :, forced_drop_node, DO_DERIVED_FEATURES] = 0.0
                mn[:, :, forced_drop_node, DO_DERIVED_FEATURES] = 0.0

            mean, logvar = model(xn, mn, xc, mc, fa, fam)

            mean = mean.detach().cpu().numpy().astype(np.float64)
            std_scaled = np.sqrt(np.exp(logvar.detach().cpu().numpy().astype(np.float64)))

            pred = mean * tstd[None, None, :] + tmean[None, None, :]
            predstd = std_scaled * tstd[None, None, :]

            yr_np = yr.numpy().astype(np.float64)
            ym_np = ym.numpy()
            t_np = tidx.numpy().astype(np.int64)
            # Persistence forecast on the same rows: DO at the origin, if valid.
            persist_np = np.where(curm.numpy() > 0.5, cur.numpy().astype(np.float64), np.nan)

            valid = ym_np > 0.5
            bidx, hidx, nidx = np.where(valid)
            if len(bidx) == 0:
                continue

            node_chunks.append(node_lookup[nidx])
            horizon_chunks.append(horizons[hidx])
            ytrue_chunks.append(yr_np[bidx, hidx, nidx])
            ypred_chunks.append(pred[bidx, hidx, nidx])
            ystd_chunks.append(predstd[bidx, hidx, nidx])
            origin_chunks.append(t_np[bidx])
            persist_chunks.append(persist_np[bidx, nidx])

    if node_chunks:
        preds = pd.DataFrame({
            "node": np.concatenate(node_chunks),
            "horizon_min": np.concatenate(horizon_chunks),
            "y_true": np.concatenate(ytrue_chunks),
            "y_pred": np.concatenate(ypred_chunks),
            "pred_std": np.concatenate(ystd_chunks),
            "origin_index": np.concatenate(origin_chunks),
            "y_persistence": np.concatenate(persist_chunks),
        })
    else:
        preds = pd.DataFrame(
            columns=["node", "horizon_min", "y_true", "y_pred", "pred_std", "origin_index", "y_persistence"]
        )

    if store_rows and len(preds):
        ts = df["timestamp"].to_numpy()
        preds["timestamp"] = ts[preds["origin_index"].to_numpy()]

    met_rows = []
    if len(preds):
        for (node, h), g in preds.groupby(["node", "horizon_min"]):
            m = regression_metrics(g["y_true"], g["y_pred"])
            gm = g[np.isfinite(g["y_persistence"].to_numpy(float))]
            if len(gm):
                rm = regression_metrics(gm["y_true"], gm["y_pred"])["RMSE"]
                rp = regression_metrics(gm["y_true"], gm["y_persistence"])["RMSE"]
            else:
                rm = rp = np.nan
            met_rows.append({
                "node": node, "horizon_min": int(h), **m,
                "n_matched": len(gm), "RMSE_matched": rm, "persistence_RMSE_matched": rp,
                "skill_vs_persistence": skill_vs_persistence(rm, rp),
            })
    else:
        for node in node_names:
            for h in HORIZONS:
                met_rows.append({"node": node, "horizon_min": int(h),
                                 "n": 0, "MAE": np.nan, "RMSE": np.nan, "R2": np.nan,
                                 "n_matched": 0, "RMSE_matched": np.nan,
                                 "persistence_RMSE_matched": np.nan,
                                 "skill_vs_persistence": np.nan})

    met = pd.DataFrame(met_rows)
    return met, preds


def _train_model_variant(
    name,
    model,
    train_loader,
    val_loader,
    device,
    sp,
    action_cols,
    physics_weight,
    epochs=EPOCHS,
    save_model=True,
    patience=None,
):
    """Train one deep model using the hyperparameters stored in model.hp."""
    hp = model.hp
    patience = FINAL_DEEP_PATIENCE if patience is None else int(patience)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(hp["learning_rate"]),
        weight_decay=float(hp["weight_decay"]),
    )

    best_val = np.inf
    best_state = None
    wait = 0
    hist = []

    for epoch in range(1, int(epochs) + 1):
        model.train()
        losses = []

        for batch in train_loader:
            (xn, mn, xc, mc, fa, fam, ys, yr, ym, cur, curm, sat, satm, flowz, tidx) = batch

            xn, mn, xc, mc, fa, fam, ys, ym = [
                z.to(device, non_blocking=True)
                for z in [xn, mn, xc, mc, fa, fam, ys, ym]
            ]
            cur, curm, sat, satm, flowz = [
                z.to(device, non_blocking=True)
                for z in [cur, curm, sat, satm, flowz]
            ]

            opt.zero_grad(set_to_none=True)
            mean, logvar = model(xn, mn, xc, mc, fa, fam)

            loss = _prediction_loss(model, mean, logvar, ys, ym)
            if loss is None:
                continue

            loss = loss + _physics_loss(
                model, mean, ym, cur, curm, sat, satm, flowz,
                fa, action_cols, sp, physics_weight,
            )

            if not torch.isfinite(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(hp["grad_clip"]))
            opt.step()
            losses.append(float(loss.detach().cpu()))

        va = _evaluate_validation_loss(model, val_loader, device, sp, action_cols, physics_weight)
        tr = float(np.mean(losses)) if losses else np.nan

        hist.append({
            "model": name,
            "epoch": epoch,
            "train_loss": tr,
            "val_loss": va,
            "candidate_id": hp.get("candidate_id", "FINAL"),
            "learning_rate": hp["learning_rate"],
            "weight_decay": hp["weight_decay"],
            "d_model": hp["d_model"],
            "d_state": hp["d_state"],
            "d_conv": hp["d_conv"],
            "expand": hp["expand"],
            "n_mamba_blocks": hp["n_mamba_blocks"],
            "dropout": hp["dropout"],
            "batch_size": hp.get("batch_size", BATCH_SIZE),
            "physics_weight": physics_weight,
        })

        log(f"    {name} epoch {epoch:02d}: train={tr:.6f} val={va:.6f}")

        if va < best_val:
            best_val = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is None:
        raise RuntimeError(f"{name} did not produce a finite validation checkpoint.")

    model.load_state_dict(best_state)

    if save_model:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "name": name,
                "hyperparameters": model.hp,
                "physics_weight": physics_weight,
            },
            OUTPUT_DIR / "models" / f"{safe_name(name)}.pt",
        )

    return model, pd.DataFrame(hist), best_val


def _reseed_all(seed):
    """Give every hyperparameter candidate the same initialization/shuffle stream."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sample_sequence_indices(idx, max_n):
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) <= max_n:
        return idx
    take = np.linspace(0, len(idx) - 1, max_n, dtype=int)
    return idx[take]


def tune_deep_variant_hyperparameters(
    variant_name,
    base_args,
    train_idx,
    val_idx,
    arrays,
    sp,
    action_cols,
    init_adj,
    device,
    use_graph,
    use_physics,
    use_uncertainty,
):
    """Validation-only two-stage hyperparameter selection for every deep model."""
    tune_train_idx = _sample_sequence_indices(train_idx, DEEP_TUNE_MAX_TRAIN_WINDOWS)
    tune_val_idx = _sample_sequence_indices(val_idx, DEEP_TUNE_MAX_VAL_WINDOWS)

    ds_tr = ResearchWindowDataset(tune_train_idx, *arrays, training=True)
    ds_va = ResearchWindowDataset(tune_val_idx, *arrays, training=False)

    trials = []
    best_arch = None

    # Stage A: architecture/optimizer
    for hp0 in DEEP_HP_CANDIDATES:
        hp = dict(hp0)
        batch_size = int(hp["batch_size"])

        ltr = _make_loader(ds_tr, shuffle=True, batch_size=batch_size)
        lva = _make_loader(ds_va, shuffle=False, batch_size=batch_size)

        trial_physics = DEEP_HYPERPARAMETERS["physics_weight"] if use_physics else 0.0

        _reseed_all(SEED)
        model = PGGMambaDT(
            **base_args, init_adj=init_adj, hp=hp,
            use_graph=use_graph, use_physics=use_physics, use_uncertainty=use_uncertainty,
        ).to(device)

        _, _, score = _train_model_variant(
            f"{variant_name}_ARCH_{hp['candidate_id']}", model, ltr, lva, device, sp,
            action_cols, trial_physics, epochs=DEEP_TUNE_EPOCHS, save_model=False,
            patience=DEEP_TUNE_EPOCHS,
        )

        trials.append({
            "variant": variant_name, "stage": "ARCHITECTURE",
            "candidate_id": hp["candidate_id"], "physics_weight": trial_physics,
            "validation_loss": score, "hyperparameters_json": json.dumps(hp, ensure_ascii=False),
        })

        if best_arch is None or score < best_arch[0]:
            best_arch = (score, hp)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if best_arch is None:
        raise RuntimeError(f"No valid hyperparameter candidate for {variant_name}.")

    best_hp = dict(best_arch[1])
    best_physics = DEEP_HYPERPARAMETERS["physics_weight"] if use_physics else 0.0

    # Stage B: physics lambda
    if use_physics:
        best_w = None

        for w in DEEP_PHYSICS_WEIGHT_GRID:
            ltr = _make_loader(ds_tr, shuffle=True, batch_size=int(best_hp["batch_size"]))
            lva = _make_loader(ds_va, shuffle=False, batch_size=int(best_hp["batch_size"]))

            _reseed_all(SEED)
            model = PGGMambaDT(
                **base_args, init_adj=init_adj, hp=best_hp,
                use_graph=use_graph, use_physics=True, use_uncertainty=use_uncertainty,
            ).to(device)

            _, _, score = _train_model_variant(
                f"{variant_name}_PHYS_{w}", model, ltr, lva, device, sp,
                action_cols, float(w), epochs=DEEP_TUNE_EPOCHS, save_model=False,
                patience=DEEP_TUNE_EPOCHS,
            )

            trials.append({
                "variant": variant_name, "stage": "PHYSICS_WEIGHT",
                "candidate_id": best_hp["candidate_id"], "physics_weight": float(w),
                "validation_loss": score, "hyperparameters_json": json.dumps(best_hp, ensure_ascii=False),
            })

            if best_w is None or score < best_w[0]:
                best_w = (score, float(w))

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        best_physics = best_w[1]

    # If the selected physics weight is the smallest or largest value tried, the
    # optimum may lie outside the grid: extend DEEP_PHYSICS_WEIGHT_GRID in that
    # direction and re-run (still validation-only; never look at test results).
    at_edge = bool(use_physics and len(DEEP_PHYSICS_WEIGHT_GRID) > 1 and best_physics in
                   (min(DEEP_PHYSICS_WEIGHT_GRID), max(DEEP_PHYSICS_WEIGHT_GRID)))
    if at_edge:
        log(f"    NOTE: {variant_name} physics weight {best_physics} is at the edge of the grid "
            f"{DEEP_PHYSICS_WEIGHT_GRID}; consider extending the grid.")

    best_row = {
        "variant": variant_name,
        "candidate_id": best_hp["candidate_id"],
        "physics_weight": best_physics,
        "physics_weight_at_grid_edge": at_edge,
        **best_hp,
    }

    return best_hp, best_physics, pd.DataFrame(trials), best_row


def train_deep_research_models(
    df,
    node_values,
    node_masks,
    context_raw,
    context_mask,
    targets_raw,
    target_mask,
    meta,
    train_idx,
    val_idx,
    test_idx,
    val_start,
    classical_results,
):
    log("\n[6/11] Hyperparameter tuning + training Mamba ablations and PG-GMamba-DT...")

    assert_research_backend()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"  Torch device          : {device}")
    log(f"  Temporal backend      : {MAMBA_BACKEND}")

    sp = fit_scale_pack(node_values, context_raw, targets_raw, target_mask, train_row_end=val_start)

    nv, nm, cx, cm = transform_inputs(node_values, node_masks, context_raw, context_mask, sp)
    ys = target_to_scaled(targets_raw, target_mask, sp)
    fa, fam, action_cols = future_action_summaries(context_raw, meta["context_cols"], meta["action_cols"])
    do_sat, flowz, phys_meta = build_deep_physics_arrays(df, node_values, val_start)

    arrays = (nv, nm, cx, cm, ys, targets_raw, target_mask, do_sat, flowz, fa, fam)

    init_adj, graph_source = load_research_graph(meta["node_names"])
    log(f"  Graph source          : {graph_source}")

    base_args = dict(
        node_feat_dim=nv.shape[-1],
        ctx_dim=cx.shape[-1],
        action_dim=fa.shape[-1],
        n_nodes=nv.shape[1],
    )

    specs = [
        ("A0_MambaOnly", False, False, False),
        ("A1_GraphMamba", True, False, False),
        ("A2_PG_GraphMamba", True, True, False),
        ("A3_PG_GMamba_DT", True, True, True),
    ]

    metric_frames = []
    histories = []
    hp_trials = []
    hp_best_rows = []

    full_model = None
    full_pred = None
    selected_full_hp = None
    selected_full_physics = 0.0

    # Skill vs persistence is computed inside _predict_loader on the deep model's
    # own test rows (matched persistence), not taken from the classical table.
    if QUICK_MAX_DEEP_WINDOWS:
        train_idx = _sample_sequence_indices(train_idx, QUICK_MAX_DEEP_WINDOWS)
        val_idx = _sample_sequence_indices(val_idx, QUICK_MAX_DEEP_WINDOWS // 2)
        test_idx = _sample_sequence_indices(test_idx, QUICK_MAX_DEEP_WINDOWS // 2)

    for (name, use_graph, use_physics, use_unc) in specs:
        log(f"\n  Hyperparameter tuning: {name}")

        best_hp, best_physics, trial_df, best_row = tune_deep_variant_hyperparameters(
            variant_name=name,
            base_args=base_args,
            train_idx=train_idx,
            val_idx=val_idx,
            arrays=arrays,
            sp=sp,
            action_cols=action_cols,
            init_adj=init_adj,
            device=device,
            use_graph=use_graph,
            use_physics=use_physics,
            use_uncertainty=use_unc,
        )

        hp_trials.append(trial_df)
        hp_best_rows.append(best_row)

        log(
            f"    Selected {name}: {best_hp['candidate_id']} | "
            f"d_model={best_hp['d_model']} | d_state={best_hp['d_state']} | "
            f"blocks={best_hp['n_mamba_blocks']} | lr={best_hp['learning_rate']} | "
            f"physics_lambda={best_physics}"
        )

        trds = ResearchWindowDataset(train_idx, *arrays, training=True)
        vads = ResearchWindowDataset(val_idx, *arrays, training=False)
        teds = ResearchWindowDataset(test_idx, *arrays, training=False)

        trl = _make_loader(trds, shuffle=True, batch_size=best_hp["batch_size"])
        val_loader = _make_loader(vads, shuffle=False, batch_size=best_hp["batch_size"])
        test_loader = _make_loader(teds, shuffle=False, batch_size=best_hp["batch_size"])

        _reseed_all(SEED)
        model = PGGMambaDT(
            **base_args, init_adj=init_adj, hp=best_hp,
            use_graph=use_graph, use_physics=use_physics, use_uncertainty=use_unc,
        ).to(device)

        model, hist, _ = _train_model_variant(
            name, model, trl, val_loader, device, sp, action_cols, best_physics,
            epochs=FINAL_DEEP_EPOCHS, save_model=True, patience=FINAL_DEEP_PATIENCE,
        )
        histories.append(hist)

        met, pred = _predict_loader(
            model, test_loader, device, sp, df,
            store_rows=(name == "A3_PG_GMamba_DT"),
        )

        met.insert(0, "model", name)

        metric_frames.append(met)

        # Structured fault test.
        fault_rows = []
        for ni, node in enumerate(meta["node_names"]):
            fm, _ = _predict_loader(
                model, test_loader, device, sp, df,
                forced_drop_node=ni, store_rows=False,
            )
            fm = fm[fm["node"] == node].copy()
            fm.insert(0, "model", name)
            fm["fault_scenario"] = f"DROP_{node}_DO_HISTORY"
            fault_rows.append(fm)

        if fault_rows:
            pd.concat(fault_rows, ignore_index=True).to_csv(
                OUTPUT_DIR / "tables" / f"09_fault_test_{safe_name(name)}.csv",
                index=False, encoding="utf-8-sig",
            )

        if name == "A3_PG_GMamba_DT":
            full_model = model
            full_pred = pred
            selected_full_hp = dict(best_hp)
            selected_full_physics = best_physics

            pred.to_csv(
                OUTPUT_DIR / "predictions" / "PG_GMamba_DT_locked_test_predictions.csv",
                index=False, encoding="utf-8-sig",
            )

            if model.graph is not None:
                A = model.graph.adjacency().detach().cpu().numpy()
                pd.DataFrame(A, index=meta["node_names"], columns=meta["node_names"]).to_csv(
                    OUTPUT_DIR / "tables" / "10_learned_adjacency.csv", encoding="utf-8-sig",
                )

            if model.use_physics:
                params = pd.DataFrame({
                    "node": meta["node_names"],
                    "kLa_proxy": torch.nn.functional.softplus(model.raw_kla).detach().cpu().numpy(),
                    "oxygen_action_gain": torch.nn.functional.softplus(model.raw_o2).detach().cpu().numpy(),
                    "flow_gain": model.flow_beta.detach().cpu().numpy(),
                    "respiration_proxy": torch.nn.functional.softplus(model.raw_resp).detach().cpu().numpy(),
                })
                params.to_csv(
                    OUTPUT_DIR / "tables" / "10A_learned_physics_proxy_parameters.csv",
                    index=False, encoding="utf-8-sig",
                )
        else:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    allmet = pd.concat(metric_frames, ignore_index=True)
    allmet.to_csv(OUTPUT_DIR / "tables" / "09_deep_model_comparison.csv", index=False, encoding="utf-8-sig")

    pd.concat(histories, ignore_index=True).to_csv(
        OUTPUT_DIR / "tables" / "08_deep_training_history.csv", index=False, encoding="utf-8-sig")

    trial_out = pd.concat(hp_trials, ignore_index=True)
    trial_out.to_csv(OUTPUT_DIR / "tables" / "08B_deep_hyperparameter_trials.csv", index=False, encoding="utf-8-sig")

    best_out = pd.DataFrame(hp_best_rows)
    best_out.to_csv(OUTPUT_DIR / "tables" / "08C_deep_best_hyperparameters.csv", index=False, encoding="utf-8-sig")

    hp_export = {
        "search_candidates": DEEP_HP_CANDIDATES,
        "physics_weight_grid": DEEP_PHYSICS_WEIGHT_GRID,
        "tuning_epochs": DEEP_TUNE_EPOCHS,
        "tuning_max_train_windows": DEEP_TUNE_MAX_TRAIN_WINDOWS,
        "tuning_max_validation_windows": DEEP_TUNE_MAX_VAL_WINDOWS,
        "final_epochs": FINAL_DEEP_EPOCHS,
        "final_patience": FINAL_DEEP_PATIENCE,
        "fault_mask_probability": FAULT_MASK_PROB,
        "fault_mask_recent_minutes": FAULT_MASK_RECENT_MIN,
        "graph_source": graph_source,
        "mamba_backend": MAMBA_BACKEND,
        "official_mamba": bool(HAS_OFFICIAL_MAMBA),
        "windows_pure_pytorch_mamba": bool(HAS_MAMBAPY and not HAS_OFFICIAL_MAMBA),
        "physics_meta": phys_meta,
        "selected_models": best_out.to_dict(orient="records"),
    }

    with open(OUTPUT_DIR / "tables" / "08A_deep_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(hp_export, f, ensure_ascii=False, indent=2)

    state = {
        "sp": sp,
        "nv": nv, "nm": nm, "cx": cx, "cm": cm, "ys": ys,
        "targets_raw": targets_raw,
        "target_mask": target_mask,
        "do_sat": do_sat,
        "flowz": flowz,
        "future_actions": fa,
        "future_action_masks": fam,
        "action_cols": action_cols,
        "test_idx": test_idx,
        "val_idx": val_idx,
        "device": device,
        "meta": meta,
        "graph_source": graph_source,
        "physics_weight": selected_full_physics,
        "selected_deep_hyperparameters": selected_full_hp,
    }

    torch.save(
        {
            "state_dict": full_model.state_dict(),
            "model_name": "A3_PG_GMamba_DT",
            "deep_hyperparameters": selected_full_hp,
            "physics_weight": selected_full_physics,
            "graph_source": graph_source,
            "meta": meta,
            "action_cols": action_cols,
            "scale_pack": {
                "node_median": sp.node_median,
                "node_mean": sp.node_mean,
                "node_std": sp.node_std,
                "ctx_median": sp.ctx_median,
                "ctx_mean": sp.ctx_mean,
                "ctx_std": sp.ctx_std,
                "target_mean": sp.target_mean,
                "target_std": sp.target_std,
            },
        },
        OUTPUT_DIR / "models" / "PG_GMamba_DT_FULL_BUNDLE.pt",
    )

    return full_model, state, allmet, full_pred


# =============================================================================
# 11. VALIDATION-ONLY CONFORMAL UNCERTAINTY + LOCKED-TEST COVERAGE
# =============================================================================

def calibrate_conformal(full_model, state, df):
    log("\n[7/11] Calibrating uncertainty on validation only...")
    sp = state["sp"]; device = state["device"]
    arrays = (state["nv"], state["nm"], state["cx"], state["cm"], state["ys"], state["targets_raw"],
              state["target_mask"], state["do_sat"], state["flowz"], state["future_actions"], state["future_action_masks"])
    vds = ResearchWindowDataset(state["val_idx"], *arrays, training=False)
    tds = ResearchWindowDataset(state["test_idx"], *arrays, training=False)
    _, vp = _predict_loader(full_model, _make_loader(vds, False), device, sp, df, store_rows=True)
    _, tp = _predict_loader(full_model, _make_loader(tds, False), device, sp, df, store_rows=True)

    cal_rows = []; test_rows = []
    for (node, h), g in vp.groupby(["node", "horizon_min"]):
        std = np.maximum(g["pred_std"].to_numpy(float), 1e-6)
        score = np.abs(g["y_true"].to_numpy(float) - g["y_pred"].to_numpy(float)) / std
        q = float(np.quantile(score, 1 - CONFORMAL_ALPHA, method="higher"))
        cal_rows.append({"node": node, "horizon_min": h, "alpha": CONFORMAL_ALPHA, "std_residual_q": q, "n_cal": len(g)})

        z = tp[(tp["node"] == node) & (tp["horizon_min"] == h)].copy()
        margin = q * np.maximum(z["pred_std"].to_numpy(float), 1e-6)
        z["lower95"] = z["y_pred"] - margin; z["upper95"] = z["y_pred"] + margin
        coverage = float(((z["y_true"] >= z["lower95"]) & (z["y_true"] <= z["upper95"])).mean()) if len(z) else np.nan
        width = float(np.mean(2 * margin)) if len(z) else np.nan
        test_rows.append({"node": node, "horizon_min": h, "n_test": len(z), "coverage": coverage, "mean_interval_width": width})
        tp.loc[z.index, "lower95"] = z["lower95"]; tp.loc[z.index, "upper95"] = z["upper95"]

    cal = pd.DataFrame(cal_rows); cov = pd.DataFrame(test_rows)
    cal.to_csv(OUTPUT_DIR / "tables" / "11_conformal_validation_calibration.csv", index=False, encoding="utf-8-sig")
    cov.to_csv(OUTPUT_DIR / "tables" / "11A_locked_test_uncertainty_coverage.csv", index=False, encoding="utf-8-sig")
    tp.to_csv(OUTPUT_DIR / "predictions" / "PG_GMamba_DT_locked_test_with_intervals.csv", index=False, encoding="utf-8-sig")
    return cal, cov, tp


# =============================================================================
# 12. RISK-AWARE MPC OPTIMIZATION — NO ENERGY DATA
# =============================================================================

def _count_switches_binary(s: pd.Series):
    x = pd.to_numeric(s, errors="coerce").dropna()
    if len(x) < 2:
        return 0
    b = (x > 0.5).astype(int)
    return int((b != b.shift()).sum() - 1)


def select_optimizable_actions(df, action_cols):
    rows = []
    for c in action_cols:
        if c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        rows.append({
            "action": c,
            "coverage": float(s.notna().mean()),
            "unique": int(s.nunique(dropna=True)),
            "switches": _count_switches_binary(s),
            "on_fraction": float((s > 0.5).mean()) if s.notna().any() else np.nan,
        })
    rank = pd.DataFrame(rows)
    if len(rank):
        rank = rank.sort_values(["switches", "coverage"], ascending=False)
    rank.to_csv(OUTPUT_DIR / "tables" / "12_action_switching_audit.csv", index=False, encoding="utf-8-sig")
    eligible = rank[(rank["unique"] > 1) & (rank["switches"] >= MIN_ACTION_SWITCHES_FOR_OPTIMIZATION)]
    return eligible["action"].head(MAX_OPTIMIZABLE_ACTIONS).tolist(), rank


def _conformal_lookup(calibration):
    return {(r.node, int(r.horizon_min)): float(r.std_residual_q) for r in calibration.itertuples()}


def _single_model_inputs(t, state):
    s = t - LOOKBACK + 1
    xn = torch.from_numpy(state["nv"][s:t+1][None]).to(state["device"])
    mn = torch.from_numpy(state["nm"][s:t+1][None]).to(state["device"])
    xc = torch.from_numpy(state["cx"][s:t+1][None]).to(state["device"])
    mc = torch.from_numpy(state["cm"][s:t+1][None]).to(state["device"])
    return xn, mn, xc, mc


def _predict_candidate(full_model, t, candidate_full, state, calibration):
    sp = state["sp"]
    device = state["device"]
    xn, mn, xc, mc = _single_model_inputs(t, state)
    H = len(HORIZONS)
    fa = np.tile(candidate_full[None, None, :], (1, H, 1)).astype(np.float32)
    fam = np.ones_like(fa, dtype=np.float32)
    with torch.no_grad():
        mean, logvar = full_model(
            xn, mn, xc, mc,
            torch.from_numpy(fa).to(device),
            torch.from_numpy(fam).to(device),
        )
    mean = mean.cpu().numpy()[0]
    std = np.sqrt(np.exp(logvar.cpu().numpy()[0]))
    pred = mean * sp.target_std[None, :] + sp.target_mean[None, :]
    predstd = std * sp.target_std[None, :]
    qmap = _conformal_lookup(calibration)
    lower = np.zeros_like(pred)
    upper = np.zeros_like(pred)
    for hi, h in enumerate(HORIZONS):
        for ni, node in enumerate(state["meta"]["node_names"]):
            q = qmap.get((node, h), 1.96)
            margin = q * max(float(predstd[hi, ni]), 1e-6)
            lower[hi, ni] = pred[hi, ni] - margin
            upper[hi, ni] = pred[hi, ni] + margin
    return pred, lower, upper


def _training_do_reference(state):
    vals = state["targets_raw"][: int(state["val_idx"][0])]
    mask = state["target_mask"][: int(state["val_idx"][0])] > 0.5
    refs = []
    for ni in range(vals.shape[1]):
        z = vals[:, ni][mask[:, ni] & np.isfinite(vals[:, ni])]
        refs.append(float(np.quantile(z, DATA_REFERENCE_DO_QUANTILE)) if len(z) else np.nan)
    refs = np.asarray(refs, dtype=float)
    if np.any(~np.isfinite(refs)):
        finite = refs[np.isfinite(refs)]
        fill = float(np.nanmedian(finite)) if len(finite) else 0.0
        refs[~np.isfinite(refs)] = fill
    return refs


def run_risk_aware_mpc(full_model, state, df, calibration):
    log("\n[8/11] Risk-aware MPC what-if optimization (NO ENERGY TERM)...")
    if ACTION_INPUT_MODE == "NONE":
        log("  Skipped: the model was trained without action conditioning, so it cannot score candidate actions.")
        pd.DataFrame([{"status": "SKIPPED_ACTION_INPUT_MODE_NONE"}]).to_csv(
            OUTPUT_DIR / "tables" / "13_optimizer_summary.csv", index=False, encoding="utf-8-sig")
        return pd.DataFrame(), pd.DataFrame()
    action_cols = state["action_cols"]
    opt_actions, rank = select_optimizable_actions(df, action_cols)
    if not opt_actions:
        log("  No actuator has enough historical switching variation for action optimization.")
        pd.DataFrame([{"status": "SKIPPED_NO_LEARNABLE_ACTIONS"}]).to_csv(
            OUTPUT_DIR / "tables" / "13_optimizer_summary.csv", index=False, encoding="utf-8-sig")
        return pd.DataFrame(), pd.DataFrame()

    action_index = {c: i for i, c in enumerate(action_cols)}
    opt_idx = [action_index[c] for c in opt_actions]
    log(f"  Optimizable actions   : {opt_actions}")

    ctx_idx = [state["meta"]["context_cols"].index(c) for c in action_cols]
    do_ref = _training_do_reference(state)
    if APPROVED_DO_SAFETY_THRESHOLD is not None:
        mode = "APPROVED_SAFETY_THRESHOLD"
        threshold_vec = np.full(len(do_ref), float(APPROVED_DO_SAFETY_THRESHOLD))
    else:
        mode = "DATA_DERIVED_REFERENCE_NOT_SAFETY"
        threshold_vec = do_ref
    log(f"  Constraint mode       : {mode}")

    test_idx = state["test_idx"]
    if len(test_idx) > OPTIMIZATION_DECISION_POINTS:
        positions = np.linspace(0, len(test_idx) - 1, OPTIMIZATION_DECISION_POINTS, dtype=int)
        origins = test_idx[positions]
    else:
        origins = test_idx

    all_rows = []
    best_rows = []
    for kk, t in enumerate(origins, 1):
        raw_action = state["future_actions"][t, 0].copy()
        for j, c in enumerate(action_cols):
            ci = state["meta"]["context_cols"].index(c)
            v = state["context_raw"][t, ci] if "context_raw" in state else np.nan
            if np.isfinite(v):
                raw_action[j] = 1.0 if v > 0.5 else 0.0

        combos = list(product([0.0, 1.0], repeat=len(opt_idx)))
        if len(combos) > MAX_ACTION_COMBINATIONS:
            combos = combos[:MAX_ACTION_COMBINATIONS]

        candidates = []
        for combo in combos:
            a = raw_action.copy()
            for pos, val in zip(opt_idx, combo):
                a[pos] = val
            pred, lower, upper = _predict_candidate(full_model, int(t), a, state, calibration)

            threshold = threshold_vec[None, :]
            shortfall = np.maximum(threshold - lower, 0.0)
            do_risk = float(np.nanmean(shortfall ** 2))
            hard_violation = bool(np.any(shortfall > 0)) if APPROVED_DO_SAFETY_THRESHOLD is not None else False
            runtime_proxy = float(np.mean(a[opt_idx]))
            switching = float(np.mean(np.abs(a[opt_idx] - raw_action[opt_idx])))
            uncertainty = float(np.nanmean(upper - lower))
            objective = (
                OPT_DO_RISK_WEIGHT * do_risk
                + OPT_RUNTIME_WEIGHT * runtime_proxy
                + OPT_SWITCH_WEIGHT * switching
                + OPT_UNCERTAINTY_WEIGHT * uncertainty
            )
            rec = {
                "origin_index": int(t),
                "origin_timestamp": df["timestamp"].iloc[int(t)],
                "constraint_mode": mode,
                "hard_violation": int(hard_violation),
                "objective": objective,
                "do_risk": do_risk,
                "runtime_proxy": runtime_proxy,
                "switching_penalty": switching,
                "uncertainty_width_mean": uncertainty,
                "min_predicted_DO": float(np.nanmin(pred)),
                "min_conservative_DO": float(np.nanmin(lower)),
            }
            for c, val in zip(action_cols, a):
                rec[f"ACTION::{c}"] = int(val > 0.5)
            candidates.append(rec)

        cand = pd.DataFrame(candidates)
        feasible = cand[cand["hard_violation"] == 0]
        if len(feasible) == 0:
            chosen = cand.sort_values("objective").iloc[0]
            status = "NO_FEASIBLE_ACTION_UNDER_APPROVED_THRESHOLD"
        else:
            chosen = feasible.sort_values("objective").iloc[0]
            status = "REFERENCE_ONLY" if APPROVED_DO_SAFETY_THRESHOLD is None else "FEASIBLE_RECOMMENDATION"
        chosen = chosen.to_dict(); chosen["decision_status"] = status
        best_rows.append(chosen)
        all_rows.extend(candidates)
        if kk % 10 == 0:
            log(f"  Optimized decision points: {kk}/{len(origins)}")

    all_df = pd.DataFrame(all_rows)
    best_df = pd.DataFrame(best_rows)
    all_df.to_csv(OUTPUT_DIR / "tables" / "13_all_what_if_action_scenarios.csv", index=False, encoding="utf-8-sig")
    best_df.to_csv(OUTPUT_DIR / "tables" / "13A_risk_aware_MPC_recommendations.csv", index=False, encoding="utf-8-sig")
    return all_df, best_df


# =============================================================================
# 13. RESIDUAL-BASED ANOMALY / MODEL-DISAGREEMENT FLAGS
# =============================================================================

def run_residual_anomaly_flags(test_predictions, calibration):
    rows = []
    q95 = _conformal_lookup(calibration)
    for (node, h), g in test_predictions.groupby(["node", "horizon_min"]):
        err = np.abs(g["y_true"] - g["y_pred"])
        q = q95.get((node, int(h)), np.nan)
        threshold = q * np.maximum(g["pred_std"].to_numpy(float), 1e-6)
        flag = err.to_numpy(float) > threshold
        rows.append({"node": node, "horizon_min": h, "n": len(g), "flag_rate_pct": float(100 * np.mean(flag))})
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "tables" / "14_residual_anomaly_flags.csv", index=False, encoding="utf-8-sig")
    return out


# =============================================================================
# 14. FIGURES
# =============================================================================

def _finish_fig(path):
    plt.tight_layout(); plt.savefig(path, dpi=300, bbox_inches="tight"); plt.close()


def generate_research_figures(classical, lab_state, deep_metrics, uncertainty_cov, optimizer_best):
    figdir = OUTPUT_DIR / "figures"; figdir.mkdir(exist_ok=True)
    created = []

    combined = pd.concat([
        classical[["model", "node", "horizon_min", "RMSE"]],
        deep_metrics[["model", "node", "horizon_min", "RMSE"]],
    ], ignore_index=True)
    for node in combined["node"].dropna().unique():
        g = combined[combined["node"] == node]
        plt.figure(figsize=(8, 5))
        for model in g["model"].unique():
            z = g[g["model"] == model].sort_values("horizon_min")
            plt.plot(z["horizon_min"], z["RMSE"], marker="o", label=model)
        plt.xlabel("Forecast horizon (min)"); plt.ylabel("RMSE (mg/L)")
        plt.title(f"{node}: DO forecasting model comparison"); plt.xticks(HORIZONS); plt.legend(fontsize=8)
        p = figdir / f"Fig_DO_model_comparison_{safe_name(node)}.png"; _finish_fig(p); created.append(p.name)

    tr = lab_state["treatment"]
    if len(tr):
        plt.figure(figsize=(8, 5))
        plt.bar(tr["variable"], tr["mean_difference_exp_minus_control"])
        plt.axhline(0, linewidth=1)
        plt.ylabel("Experimental - Control mean"); plt.xlabel("Water-quality variable")
        plt.title("Control vs Experimental treatment-response difference")
        plt.xticks(rotation=45, ha="right")
        p = figdir / "Fig_Control_Experimental_mean_difference.png"; _finish_fig(p); created.append(p.name)

    chem = lab_state["chemistry"]
    if len(chem):
        for target in chem["target"].unique():
            g = chem[chem["target"] == target].sort_values("RMSE")
            plt.figure(figsize=(6, 4.5)); plt.bar(g["model"], g["RMSE"])
            plt.ylabel("Nested-CV RMSE"); plt.title(f"Chemistry soft sensor: {target}")
            p = figdir / f"Fig_Chem_{safe_name(target)}.png"; _finish_fig(p); created.append(p.name)

    if uncertainty_cov is not None and len(uncertainty_cov):
        for node in uncertainty_cov["node"].unique():
            g = uncertainty_cov[uncertainty_cov["node"] == node].sort_values("horizon_min")
            plt.figure(figsize=(6.5, 4.5)); plt.plot(g["horizon_min"], g["coverage"], marker="o")
            plt.axhline(1 - CONFORMAL_ALPHA, linestyle="--")
            plt.ylim(0, 1.05); plt.xlabel("Forecast horizon (min)"); plt.ylabel("Empirical interval coverage")
            plt.title(f"{node}: locked-test conformal coverage")
            p = figdir / f"Fig_Uncertainty_{safe_name(node)}.png"; _finish_fig(p); created.append(p.name)

    if optimizer_best is not None and len(optimizer_best):
        plt.figure(figsize=(7, 5))
        plt.scatter(optimizer_best["runtime_proxy"], optimizer_best["min_conservative_DO"], alpha=0.65)
        plt.xlabel("Actuator runtime proxy (fraction ON)"); plt.ylabel("Minimum conservative predicted DO")
        plt.title("Risk-aware MPC operating trade-off (no energy data)")
        p = figdir / "Fig_Optimizer_runtime_DO_tradeoff.png"; _finish_fig(p); created.append(p.name)

    pd.DataFrame({"figure_file": created}).to_csv(OUTPUT_DIR / "tables" / "15_figure_manifest.csv", index=False, encoding="utf-8-sig")
    return created


# =============================================================================
# 15. FINAL SCIENTIFIC REPORT
# =============================================================================

def write_final_research_report(df, train_idx, val_idx, test_idx, classical, lab_state, deep_metrics,
                                calibration, coverage, optimizer_best, anomaly, graph_source):
    report = OUTPUT_DIR / "FINAL_RESEARCH_REPORT_NO_ENERGY.txt"
    with open(report, "w", encoding="utf-8") as f:
        f.write("FAULT-AWARE MULTI-SOURCE DIGITAL TWIN — NO-ENERGY RESEARCH REPORT\n")
        f.write("=" * 95 + "\n\n")
        f.write("DATA\n")
        f.write(f"PLC rows: {len(df):,}\n")
        f.write(f"Date range: {df['timestamp'].min()} -> {df['timestamp'].max()}\n")
        f.write(f"Continuous segments: {df['segment_id'].nunique()}\n")
        f.write("71-day complete-case filter: NOT USED\n")
        f.write(f"Train/Val/Test eligible windows: {len(train_idx):,} / {len(val_idx):,} / {len(test_idx):,}\n")
        f.write("Energy data used: NO\n")
        f.write("Energy-saving/kWh claim: NO\n")
        f.write(f"Action input mode: {ACTION_INPUT_MODE}\n\n")

        f.write("SCIENTIFIC MODEL PROGRESSION\n")
        f.write("Persistence -> Linear-Delta -> XGBoost-Delta -> RF-PhysicsResidual -> MambaOnly -> GraphMamba -> PG-GraphMamba -> PG-GMamba-DT\n")
        f.write(f"Graph source: {graph_source}\n")
        # CORRECTION: report the actual selected backend, not a hardcoded string.
        f.write(f"Temporal backend: {MAMBA_BACKEND}\n\n")

        f.write("CLASSICAL LOCKED-TEST RESULTS\n")
        f.write(classical.to_string(index=False)); f.write("\n\n")
        f.write("CONTROL vs EXPERIMENTAL RESPONSE\n")
        f.write(lab_state["treatment"].to_string(index=False)); f.write("\n\n")
        f.write("CHEMISTRY NESTED-CV RESULTS\n")
        f.write(lab_state["chemistry"].to_string(index=False)); f.write("\n\n")
        f.write("DEEP MODEL LOCKED-TEST RESULTS\n")
        f.write(deep_metrics.to_string(index=False)); f.write("\n\n")
        f.write("CONFORMAL CALIBRATION (VALIDATION ONLY)\n")
        f.write(calibration.to_string(index=False)); f.write("\n\n")
        f.write("LOCKED-TEST UNCERTAINTY COVERAGE\n")
        f.write(coverage.to_string(index=False)); f.write("\n\n")
        if optimizer_best is not None and len(optimizer_best):
            f.write("RISK-AWARE MPC SUMMARY — NO ENERGY OBJECTIVE\n")
            f.write(optimizer_best.head(20).to_string(index=False)); f.write("\n\n")
        f.write("RESIDUAL FLAGS\n"); f.write(anomaly.to_string(index=False)); f.write("\n\n")

        f.write("INTERPRETATION RULES / LIMITATIONS\n")
        f.write("1. Water_Quality_1..4 are sonde IDs; do not call them Tank1..Tank4 without physical mapping.\n")
        f.write("2. If graph_source is PROVISIONAL, learned edges are not physical hydraulic proof.\n")
        f.write("3. Control/Experimental data remain a separate low-frequency treatment/chemistry module; they are not minute-upsampled.\n")
        f.write("4. The RF-Physics and neural physics terms are data-calibrated physics proxies until plant topology, units, and parameters are verified.\n")
        f.write("5. Historical actuator actions are observational; what-if results are offline/shadow-mode, not causal field validation.\n")
        f.write("6. If APPROVED_DO_SAFETY_THRESHOLD is None, optimizer outputs are REFERENCE_ONLY and must not be described as safe autonomous control.\n")
        f.write("7. No energy data are used, so optimization minimizes operational burden/runtime proxy, switching, DO risk, and uncertainty — not energy consumption.\n")
        if ACTION_INPUT_MODE == "FUTURE_REALIZED":
            f.write("8. ORACLE RUN: models were given the ACTUAL logged actuator states over t+1..t+h. These are not known at forecast time, so the metrics above are an upper bound, not operational forecast accuracy.\n")
        elif ACTION_INPUT_MODE == "HOLD_CURRENT":
            f.write("8. Action conditioning uses only the actuator state at the forecast origin, held over the horizon; no future actuator information is used.\n")
        else:
            f.write("8. No action conditioning was used; MPC was skipped.\n")
    return report


# =============================================================================
# 16. MAIN — ONE TOP-TO-END RUN
# =============================================================================

def main():
    log("=" * 95)
    log("AQUACULTURE WATER-TREATMENT DIGITAL TWIN RESEARCH — FULL DATA / NO ENERGY")
    log("PLC 2025-03 -> 2026-07 + CONTROL/EXPERIMENTAL + OPTIMIZATION")
    log("=" * 95)

    qc_ready = PREFERRED_WQ_FILE.exists() and PREFERRED_QUALITY_FILE.exists()
    force_qc = REBUILD_QC_FROM_RAW is True or str(REBUILD_QC_FROM_RAW).upper() == "FORCE"
    auto_qc = str(REBUILD_QC_FROM_RAW).upper() == "AUTO"
    if force_qc or (auto_qc and not qc_ready):
        log("\n[0/11] Rebuilding corrected QC V2 from raw WQ files...")
        qc_main()
    elif auto_qc and qc_ready:
        log("\n[0/11] Reusing existing corrected QC V2 1-min dataset.")

    wq_path, quality_path, lab_sources = preflight_research()
    df = load_full_wq(wq_path)
    df, do_health = build_do_health_masks(df, quality_path)

    (node_values, node_masks, context_raw, context_mask, targets_raw, target_mask, meta) = build_arrays(df, do_health)
    all_idx = all_eligible_endpoints(df, target_mask)
    train_idx, val_idx, test_idx, val_start, test_start = split_eligible_endpoints(all_idx)
    log("\nChronological eligible-window split:")
    log(f"  Train       : {len(train_idx):,}")
    log(f"  Validation  : {len(val_idx):,}")
    log(f"  Locked test : {len(test_idx):,}")
    log(f"  Val starts  : {df['timestamp'].iloc[val_start]}")
    log(f"  Test starts : {df['timestamp'].iloc[test_start]}")

    classical, classical_hp = run_classical_models(df, do_health, val_start, test_start)
    lab_state = run_lab_research(lab_sources)

    full_model, deep_state, deep_metrics, full_pred = train_deep_research_models(
        df, node_values, node_masks, context_raw, context_mask, targets_raw, target_mask, meta,
        train_idx, val_idx, test_idx, val_start, classical
    )
    deep_state["context_raw"] = context_raw
    deep_state["context_scaled"] = deep_state["cx"]

    calibration, coverage, test_intervals = calibrate_conformal(full_model, deep_state, df)
    all_scenarios, optimizer_best = run_risk_aware_mpc(full_model, deep_state, df, calibration)
    anomaly = run_residual_anomaly_flags(test_intervals, calibration)
    figures = generate_research_figures(classical, lab_state, deep_metrics, coverage, optimizer_best)
    report = write_final_research_report(
        df, train_idx, val_idx, test_idx, classical, lab_state, deep_metrics, calibration, coverage,
        optimizer_best, anomaly, deep_state["graph_source"]
    )

    config_export = {
        "WQ_DIR": str(WQ_DIR),
        "LAB_DIR": str(LAB_DIR),
        "date_scope": "2025-03 to 2026-07 (actual loaded dates reported separately)",
        "energy_data_used": False,
        "action_input_mode": ACTION_INPUT_MODE,
        "horizons_min": HORIZONS,
        "lookback_min": LOOKBACK,
        "classical_grids": {
            "ridge_alpha": RIDGE_ALPHA_GRID,
            "xgboost": XGB_PARAM_GRID,
            "rf_physics": RF_PHYSICS_PARAM_GRID,
        },
        "chemistry_grids": {
            "ridge_alpha": CHEM_RIDGE_ALPHA_GRID,
            "random_forest": CHEM_RF_PARAM_GRID,
            "xgboost": CHEM_XGB_PARAM_GRID,
        },
        "deep_hyperparameter_candidates": DEEP_HP_CANDIDATES,
        "deep_physics_weight_grid": DEEP_PHYSICS_WEIGHT_GRID,
        "deep_tuning": {
            "tune_epochs": DEEP_TUNE_EPOCHS,
            "max_train_windows": DEEP_TUNE_MAX_TRAIN_WINDOWS,
            "max_validation_windows": DEEP_TUNE_MAX_VAL_WINDOWS,
            "final_epochs": FINAL_DEEP_EPOCHS,
            "final_patience": FINAL_DEEP_PATIENCE,
        },
        "rf_physics_ridge_alpha_grid": RF_PHYSICS_RIDGE_ALPHA_GRID,
        "mamba_backend": MAMBA_BACKEND,
        "mamba_backend_note": (
            "Official mamba_ssm" if HAS_OFFICIAL_MAMBA else
            "mambapy pure-PyTorch Mamba" if HAS_MAMBAPY else
            "not installed"
        ),
        "optimizer": {
            "runtime_weight": OPT_RUNTIME_WEIGHT,
            "switch_weight": OPT_SWITCH_WEIGHT,
            "do_risk_weight": OPT_DO_RISK_WEIGHT,
            "uncertainty_weight": OPT_UNCERTAINTY_WEIGHT,
            "approved_DO_threshold": APPROVED_DO_SAFETY_THRESHOLD,
        },
    }
    with open(OUTPUT_DIR / "tables" / "00_RESEARCH_HYPERPARAMETERS.json", "w", encoding="utf-8") as f:
        json.dump(config_export, f, ensure_ascii=False, indent=2)

    log("\n" + "=" * 95)
    log("RESEARCH PIPELINE COMPLETE")
    log(f"Output folder : {OUTPUT_DIR}")
    log(f"Final report  : {report}")
    log(f"Figures       : {len(figures)}")
    log("IMPORTANT: No energy data were used and no energy-saving claim was generated.")
    log("=" * 95)


if __name__ == "__main__":
    main()
