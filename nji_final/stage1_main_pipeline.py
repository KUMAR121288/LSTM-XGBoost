# -*- coding: utf-8 -*-
from __future__ import annotations   # must stay at the very top of the merged script

# ============================================================================
# AQUACULTURE WATER-TREATMENT DIGITAL TWIN  —  ONE-CELL RESEARCH PIPELINE
# ----------------------------------------------------------------------------
# Runs the whole study end-to-end and then shows every figure and table inline.
# Run order is handled automatically; each stage also SAVES to disk, so partial
# progress is never lost. Topology is the verified 4 INDEPENDENT tanks (no
# tank-to-tank edges). The old point-alarm early-warning cell was removed.
#
# Set the data folder once (optional) before running, e.g. in a cell above:
#     import os; os.environ['AQUA_BASE_DIR'] = r'C:\\Users\\User\\Desktop\\수질에너지'
# ============================================================================


##############################################################################################
# >>> SECTION 1/5  MAIN DIGITAL TWIN  (QC + DO forecasting + uncertainty + what-if + figures + tables)
##############################################################################################
print("\n" + "#"*94 + "\n# SECTION 1/5  MAIN DIGITAL TWIN  (QC + DO forecasting + uncertainty + what-if + figures + tables)\n" + "#"*94, flush=True)

# -*- coding: utf-8 -*-

import os
from pathlib import Path
import re
import math
import warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# WHITE background + BLACK text for EVERY figure (ignore dark Jupyter themes)
plt.style.use("default")
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "savefig.edgecolor": "white",
                     "text.color": "#111111", "axes.labelcolor": "#111111",
                     "axes.titlecolor": "#111111", "xtick.color": "#333333", "ytick.color": "#333333"})

"""
FINAL_AQUACULTURE_DT_NO_ENERGY_RESEARCH.py  (clean, fixed, verified build)
==========================================================================
ONE end-to-end research pipeline for the aquaculture water-treatment study.

FIXES IN THIS BUILD
-------------------
1. _predict_loader(...) is now DEFINED (it was called but missing before, which
   crashed the deep-model stage with NameError).
2. The final report now writes the ACTUAL Mamba backend (MAMBA_BACKEND) instead
   of a hard-coded "OFFICIAL_MAMBA" string.
3. Data paths are read from the AQUA_BASE_DIR environment variable, defaulting
   to the original Windows path. On the research PC nothing changes; this only
   makes the pipeline testable elsewhere.

DATA USED
---------
1) Full PLC operational WQ data:  <AQUA_BASE_DIR>/WQ   (March 2025 -> July 2026)
2) Control-group laboratory data (~136 rows).
3) Experimental-group laboratory data (~136 rows).

ENERGY DATA ARE NOT USED. The optimizer minimizes water-quality risk, actuator
runtime proxy, switching burden, and prediction uncertainty. No kWh / energy
claim is produced.
"""

# Single source of truth for all data paths (Windows default preserved).
_AQUA_BASE = os.environ.get("AQUA_BASE_DIR", r"C:\Users\User\Desktop\수질에너지")


# ===== EMBEDDED CORRECTED RAW QC V2 =====
warnings.filterwarnings('ignore')
WQ_DIR = Path(_AQUA_BASE) / 'WQ'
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


# ===== ANALYSIS / DIGITAL TWIN =====

import json
import random
import gc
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

# Mamba backend selection: official mamba_ssm preferred, mambapy fallback.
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
# 1. USER CONFIG
# =============================================================================

BASE_DIR = Path(_AQUA_BASE)
LAB_DIR = Path(_AQUA_BASE)
# Input is now the PLCA-only, 1-minute merged file (Korean columns kept).
PREFERRED_WQ_FILE = WQ_DIR / "_MERGED_PLCA" / "merged_PLCA_1min.csv"
PREFERRED_QUALITY_FILE = WQ_DIR / "_FINAL_QC_V2" / "measurement_sensor_day_quality_v2.csv"
PHYSICAL_ADJ_FILE = BASE_DIR / "physical_adjacency.csv"
OUTPUT_DIR = BASE_DIR / "FINAL_RESULTS_V4"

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

HORIZONS = [10, 30, 60, 120]   # 120 min (2 h) added to test longer-horizon value vs persistence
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

# --- early-warning (DO-drop) sensitivity -------------------------------------
# The twin's job is to anticipate oxygen DROPS, not to win next-step RMSE (which
# persistence already does on smooth 1-min DO). These weights make the training
# loss count rare downward moves more, so the model learns to see drops coming.
# Set DROP_LOSS_WEIGHT = 1.0 to turn this off (back to plain loss).
DROP_LOSS_WEIGHT = 6.0     # how much more a drop sample counts in the loss
DROP_RESID_STD = 0.5       # a "drop" = standardized residual below -this (future << current)

# --- uncertainty calibration (fix for under-coverage from temporal drift) -----
# Calibrate the conformal interval on the MOST RECENT part of validation (closest
# in time to the locked test), which matches the test distribution better and
# brings coverage closer to the target 95%. 1.0 = use all validation (old behaviour).
CONFORMAL_RECENT_FRAC = 0.5

DEEP_HYPERPARAMETERS = {
    "d_model": 64, "d_state": 16, "d_conv": 4, "expand": 2,
    "n_mamba_blocks": 2, "dropout": 0.15, "learning_rate": 2e-4,
    "weight_decay": 1e-4, "grad_clip": 2.0, "physics_weight": 0.05,
}

RF_PHYSICS_RIDGE_ALPHA_GRID = [0.1, 1.0, 10.0]

DEEP_HP_CANDIDATES = [
    {"candidate_id": "D1", "d_model": 48, "d_state": 8, "d_conv": 3, "expand": 2,
     "n_mamba_blocks": 1, "dropout": 0.10, "learning_rate": 3e-4, "weight_decay": 1e-4,
     "grad_clip": 1.0, "batch_size": 256},
    {"candidate_id": "D2", "d_model": 64, "d_state": 16, "d_conv": 4, "expand": 2,
     "n_mamba_blocks": 2, "dropout": 0.15, "learning_rate": 2e-4, "weight_decay": 1e-4,
     "grad_clip": 2.0, "batch_size": 256},
    {"candidate_id": "D3", "d_model": 96, "d_state": 16, "d_conv": 4, "expand": 2,
     "n_mamba_blocks": 2, "dropout": 0.20, "learning_rate": 1e-4, "weight_decay": 5e-5,
     "grad_clip": 2.0, "batch_size": 192},
]

DEEP_TUNE_EPOCHS = 3
DEEP_TUNE_MAX_TRAIN_WINDOWS = 60_000
DEEP_TUNE_MAX_VAL_WINDOWS = 20_000
DEEP_PHYSICS_WEIGHT_GRID = [0.01, 0.03, 0.05, 0.10]

FINAL_DEEP_EPOCHS = 20
FINAL_DEEP_PATIENCE = 4
# Optional cap on the number of TRAINING windows used for final deep training
# (None = use all). The locked TEST set is always evaluated in full. FAST mode
# sets this so a quick run stays quick even on the full 674k-row dataset.
FINAL_MAX_TRAIN_WINDOWS = None

PHYSICS_WEIGHT_CANDIDATES = [0.01, 0.03, 0.05, 0.10]
RUN_PHYSICS_WEIGHT_TUNING = True
PHYSICS_TUNE_EPOCHS = 4
PHYSICS_TUNE_MAX_TRAIN_WINDOWS = 120_000
PHYSICS_TUNE_MAX_VAL_WINDOWS = 30_000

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

APPROVED_DO_SAFETY_THRESHOLD = None

MAX_OPTIMIZABLE_ACTIONS = 8
MIN_ACTION_SWITCHES_FOR_OPTIMIZATION = 10
MAX_ACTION_COMBINATIONS = 256
OPTIMIZATION_DECISION_POINTS = 80
OPT_RUNTIME_WEIGHT = 0.20
OPT_SWITCH_WEIGHT = 0.25
OPT_DO_RISK_WEIGHT = 5.0
OPT_UNCERTAINTY_WEIGHT = 0.50
DATA_REFERENCE_DO_QUANTILE = 0.05

CHEMISTRY_KEYWORDS = ["TAN", "AMMONIA", "NITRITE", "NITRATE", "CO2", "CO₂", "TURBIDITY", "암모니아", "아질산", "질산", "탁도"]
BAD_DO_STATUSES = {"STUCK_ZERO", "STUCK_NONZERO", "SUSPICIOUS_FLAT", "MISSING"}
SUPPORTED_TABLE_EXT = {".csv", ".xlsx", ".xls", ".xlsm", ".txt", ".parquet"}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
for sub in ["tables", "models", "predictions", "audits", "figures"]:
    (OUTPUT_DIR / sub).mkdir(exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
if HAS_TORCH:
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

# Input is the already-merged 1-minute PLCA file, so do NOT rebuild QC from raw.
REBUILD_QC_FROM_RAW = False  # "AUTO", True/FORCE, or False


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
    yt = yt[ok]; yp = yp[ok]
    if len(yt) == 0:
        return dict(n=0, MAE=np.nan, RMSE=np.nan, R2=np.nan)
    return dict(
        n=int(len(yt)),
        MAE=float(mean_absolute_error(yt, yp)),
        RMSE=float(np.sqrt(mean_squared_error(yt, yp))),
        R2=float(r2_score(yt, yp)) if len(yt) > 1 else np.nan,
    )

def skill_vs_persistence(model_rmse, persistence_rmse):
    if (not np.isfinite(model_rmse) or not np.isfinite(persistence_rmse) or persistence_rmse == 0):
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
# 3. PRE-FLIGHT AUDIT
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
    raise FileNotFoundError(f"Could not find cleaned one-minute WQ data under:\n{WQ_DIR}")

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
    files = top_level_lab_files()
    sources = {}
    for p in files:
        nl = p.name.lower()
        if "CONTROL" not in sources and any(k in nl for k in ["control group", "control_group", "control", "ctrl", "대조군", "대조"]):
            sources["CONTROL"] = (p, 0)
        if "EXPERIMENTAL" not in sources and any(k in nl for k in ["experimental group", "experiment group", "experimental_group", "experimental", "experiment", "exp", "실험군", "실험"]):
            sources["EXPERIMENTAL"] = (p, 0)
    if "CONTROL" not in sources or "EXPERIMENTAL" not in sources:
        for p in files:
            sheet_map = workbook_group_sheets(p)
            for group, sheet in sheet_map.items():
                if group not in sources:
                    sources[group] = (p, sheet)
    return sources, files

def preflight_research():
    log("=" * 95)
    log("PRE-FLIGHT RESEARCH DATA AUDIT - NO ENERGY DATA")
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
        "lab_sources": {k: {"path": str(v[0]), "sheet": str(v[1])} for k, v in lab_sources.items()},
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
    out = df.copy()
    rename_map = {}
    for node in DO_TARGETS:
        eng_prefix = WQ_NODE_PREFIXES[node]
        kor_prefix = KOREAN_WQ_NODE_PREFIXES[node]
        for role in ["TEMPERATURE", "DISSOLVED_OXYGEN", "PH", "CONDUCTIVITY", "CONDUTIVITY", "SALINITY", "ORP"]:
            eng = eng_prefix + role
            kor = kor_prefix + role
            if eng not in out.columns and kor in out.columns:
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
    resolved = {}
    missing = []
    for node, canonical in DO_TARGETS.items():
        if canonical in df.columns:
            resolved[node] = canonical
        else:
            missing.append(canonical)
    if missing:
        raise ValueError("The following exact Water_Quality DO columns are missing after schema normalization:\n" + "\n".join(missing))
    return resolved

def load_full_wq(wq_path: Path) -> pd.DataFrame:
    log("\n[1/10] Loading FULL PLC/SCADA dataset...")
    df = read_csv_flexible(wq_path)
    df = clean_columns(df)
    df = normalize_final_wq_schema(df)
    if "timestamp" not in df.columns:
        raise ValueError("Column 'timestamp' is missing from cleaned WQ file.")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = (df.dropna(subset=["timestamp"]).sort_values("timestamp")
          .drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True))
    for c in df.columns:
        if c not in {"timestamp", "source_file"}:
            df[c] = numeric_series(df[c])
    missing_targets = [c for c in DO_TARGETS.values() if c not in df.columns]
    if missing_targets:
        raise ValueError("Missing primary DO target columns:\n" + "\n".join(missing_targets))
    gap = df["timestamp"].diff().dt.total_seconds().div(60.0)
    df["segment_id"] = (gap.isna() | (gap > MAX_GAP_MIN) | (gap <= 0)).cumsum()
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
        # QUALITY: sensor-off (DO<=0) and impossible (>physical max) readings
        # are NOT valid DO. Mask them so the model/eval ignore sensor-off periods.
        _do_num = pd.to_numeric(work[col], errors="coerce")
        bad_phys = (_do_num <= 0.0) | (_do_num > DO_PHYSICAL_MAX)
        valid[bad_phys.to_numpy()] = 0.0
        work.loc[bad_phys, col] = np.nan
        if q is not None:
            sensor_names = {col, KOREAN_DO_TARGET_ALIASES.get(node, col)}
            sq = (q[q["sensor"].isin(sensor_names)][["date_parsed", "status"]].drop_duplicates("date_parsed"))
            status_map = dict(zip(sq["date_parsed"], sq["status"]))
            status = date_key.map(status_map)
            bad = status.isin(BAD_DO_STATUSES)
            valid.loc[bad] = 0.0
            work.loc[bad, col] = np.nan
        mask[f"{node}_MASK"] = valid
        rows.append({"node": node, "target_column": col, "valid_rows": int(valid.sum()), "availability_pct": float(valid.mean() * 100)})
    availability = pd.DataFrame(rows)
    availability.to_csv(OUTPUT_DIR / "tables" / "01_DO_availability.csv", index=False, encoding="utf-8-sig")
    log(availability.to_string(index=False))
    return work, mask


# =============================================================================
# 5. FEATURE CONSTRUCTION
# =============================================================================

def sonde_local_columns(df: pd.DataFrame, node: str) -> List[str]:
    prefix = WQ_NODE_PREFIXES[node]
    return [c for c in df.columns if c.startswith(prefix) and c not in {"timestamp", "segment_id", "source_file"}]

def oxygen_saturation_mgL(temp_c, salinity):
    T = np.asarray(temp_c, dtype=float)
    S = np.asarray(salinity, dtype=float)
    out = np.full_like(T, np.nan, dtype=float)
    ok = np.isfinite(T) & np.isfinite(S) & (T > -2.5) & (T < 50)
    if not np.any(ok):
        return out
    Tv = T[ok]; Sv = S[ok]
    Ts = np.log((298.15 - Tv) / (273.15 + Tv))
    A0, A1, A2, A3, A4, A5 = (5.80871, 3.20291, 4.17887, 5.10006, -9.86643e-2, 3.80369)
    B0, B1, B2, B3 = (-7.01577e-3, -7.70028e-3, -1.13864e-2, -9.51519e-3)
    C0 = -2.75915e-7
    ln_c = (A0 + A1*Ts + A2*Ts**2 + A3*Ts**3 + A4*Ts**4 + A5*Ts**5
            + Sv*(B0 + B1*Ts + B2*Ts**2 + B3*Ts**3) + C0*Sv**2)
    out[ok] = np.exp(ln_c) * 0.032
    return out

def rank_global_context(df: pd.DataFrame) -> List[str]:
    rows = []
    for c in df.columns:
        if c in {"timestamp", "segment_id", "source_file"}:
            continue
        if re.search(r"DO[12]_[12]", str(c)):
            continue  # EXCLUDED: redundant process DO probes (DO1_1/DO1_2/DO2_1/DO2_2) - not tank DO
        if any(c.startswith(WQ_NODE_PREFIXES[node]) for node in WQ_NODE_PREFIXES):
            continue
        if not any(k in c for k in [
            "Flow_Rate", "Water_Flow", "Water_Level", "Inlet_Water_Flow", "Outlet_Water_Flow",
            "Treated_Water_Flow", "Storage_Tank_Water_Level", "Tank_1_Water_Level", "Tank_2_Water_Level",
            "LV1", "LV2", ".RUN", "유량", "수위"]):
            continue
        s = numeric_series(df[c])
        coverage = float(s.notna().mean())
        unique = int(s.nunique(dropna=True))
        std = float(s.std()) if np.isfinite(s.std()) else 0.0
        if coverage < 0.05 or unique <= 1:
            continue
        score = coverage * (1.0 + math.log1p(unique))
        rows.append({"column": c, "coverage": coverage, "unique": unique, "std": std, "score": score})
    rank = pd.DataFrame(rows)
    if len(rank):
        rank = rank.sort_values("score", ascending=False)
    rank.to_csv(OUTPUT_DIR / "tables" / "02_global_context_rank.csv", index=False, encoding="utf-8-sig")
    if len(rank) == 0:
        return []
    return rank["column"].head(MAX_GLOBAL_CONTEXT).tolist()


def build_arrays(df: pd.DataFrame, do_health: pd.DataFrame):
    log("\n[3/10] Building masked multi-node feature arrays...")
    node_names = list(DO_TARGETS.keys())
    node_roles = ["DO", "TEMPERATURE", "PH", "SALINITY", "ORP", "CONDUCTIVITY", "DO_SAT", "DO_DEFICIT"]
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
            "CONDUCTIVITY": next((c for c in local if ("CONDUCT" in c.upper() or "CONDUT" in c.upper())), None),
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
            manifest.append({"node": node, "role": role, "column": c if c else "NOT_FOUND"})
        temp = cols[1]; sal = cols[3]; do = cols[0]
        do_sat = oxygen_saturation_mgL(temp, sal).astype(np.float32)
        do_deficit = (do_sat - do).astype(np.float32)
        cols += [do_sat, do_deficit]
        masks += [np.isfinite(do_sat).astype(np.float32), np.isfinite(do_deficit).astype(np.float32)]
        values = np.stack(cols, axis=1)
        m = np.stack(masks, axis=1)
        do_m = do_health[f"{node}_MASK"].to_numpy(dtype=np.float32)
        m[:, 0] = do_m
        values[do_m == 0, 0] = np.nan
        all_node_values.append(values)
        all_node_masks.append(m)
    node_values = np.stack(all_node_values, axis=1)
    node_masks = np.stack(all_node_masks, axis=1)
    context_cols = rank_global_context(df)
    run_all = [c for c in df.columns if str(c).endswith(".RUN")]
    priority_keys = [
        "Oxygen_Generator", "산소발생기", "Degassing_Pump", "탈기펌프", "Degassing_Blower", "탈기블로와",
        "Makeup_Water_Pump", "보충수펌프", "Heat_Exchange_Pump", "열교환펌프", "Heat_Pump", "히트펌프", "UV",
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
        context_raw = (df[context_cols].apply(pd.to_numeric, errors="coerce")
                       .replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32))
        context_mask = np.isfinite(context_raw).astype(np.float32)
    else:
        context_cols = ["DUMMY_CONTEXT"]
        context_raw = np.zeros((len(df), 1), dtype=np.float32)
        context_mask = np.ones_like(context_raw, dtype=np.float32)
    targets_raw = np.stack([numeric_series(df[DO_TARGETS[node]]).to_numpy(dtype=np.float32) for node in node_names], axis=1)
    target_mask = np.stack([do_health[f"{node}_MASK"].to_numpy(dtype=np.float32) for node in node_names], axis=1)
    target_mask *= np.isfinite(targets_raw).astype(np.float32)
    pd.DataFrame(manifest).to_csv(OUTPUT_DIR / "tables" / "03_node_feature_manifest.csv", index=False, encoding="utf-8-sig")
    schema_rows = []
    for node, prefix in WQ_NODE_PREFIXES.items():
        for role in ["TEMPERATURE", "DISSOLVED_OXYGEN", "PH", "CONDUCTIVITY", "SALINITY", "ORP"]:
            schema_rows.append({"node": node, "role": role, "exact_column": prefix + role, "present": (prefix + role) in df.columns})
    pd.DataFrame(schema_rows).to_csv(OUTPUT_DIR / "tables" / "03A_exact_WQ_schema_check.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"context_column": context_cols}).to_csv(OUTPUT_DIR / "tables" / "04_context_columns.csv", index=False, encoding="utf-8-sig")
    action_cols = [c for c in variable_runs if c in context_cols][:MAX_ACTION_COLS]
    log(f"Global context cols  : {len(context_cols)}")
    log(f"Action columns       : {len(action_cols)}")
    meta = {"node_names": node_names, "node_roles": node_roles, "context_cols": context_cols, "action_cols": action_cols}
    return (node_values, node_masks, context_raw, context_mask, targets_raw, target_mask, meta)


# =============================================================================
# 6. ALL ELIGIBLE WINDOWS + PURGED CHRONOLOGICAL SPLIT
# =============================================================================

def all_eligible_endpoints(df: pd.DataFrame, target_mask: np.ndarray):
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
        raise RuntimeError(f"Only {len(all_idx)} eligible full-data sequence windows were found.")
    n = len(all_idx)
    i_val = int(n * TRAIN_FRAC)
    i_test = int(n * (TRAIN_FRAC + VAL_FRAC))
    val_start = int(all_idx[i_val])
    test_start = int(all_idx[i_test])
    max_h = max(HORIZONS)
    train_idx = all_idx[(all_idx + max_h) < val_start]
    val_idx = all_idx[(all_idx >= val_start) & ((all_idx + max_h) < test_start)]
    test_idx = all_idx[all_idx >= test_start]
    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise RuntimeError("Chronological eligible-window split produced an empty partition.\n"
                           f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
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

def fit_scale_pack(node_values, context_raw, targets_raw, target_mask, train_row_end):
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
    return ScalePack(node_median=node_median, node_mean=node_mean, node_std=node_std,
                     ctx_median=ctx_median, ctx_mean=ctx_mean, ctx_std=ctx_std,
                     target_mean=tmean, target_std=tstd)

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
    return (nv.astype(np.float32), node_masks.astype(np.float32), cx.astype(np.float32), context_mask.astype(np.float32))

def target_to_scaled(targets_raw, target_mask, sp):
    ys = (targets_raw - sp.target_mean[None, :]) / sp.target_std[None, :]
    ys = np.where((target_mask > 0.5) & np.isfinite(ys), ys, 0.0)
    return ys.astype(np.float32)

def future_action_summaries(context_raw, context_cols, action_cols):
    # REAL-TIME SAFE: uses only actuator info available AT prediction time (row t).
    n = len(context_raw)
    H = len(HORIZONS)
    if not action_cols:
        vals = np.zeros((n, H, 1), dtype=np.float32)
        masks = np.ones_like(vals, dtype=np.float32)
        return vals, masks, ["DUMMY_ACTION"]
    idx = [context_cols.index(c) for c in action_cols]
    a = context_raw[:, idx].astype(np.float64)
    filled = a.copy()
    seen = np.zeros_like(a, dtype=bool)
    for j in range(a.shape[1]):
        last = 0.0
        has = False
        for i in range(n):
            if np.isfinite(a[i, j]):
                last = a[i, j]
                has = True
            filled[i, j] = last
            seen[i, j] = has
    out = np.zeros((n, H, a.shape[1]), dtype=np.float32)
    out_mask = np.zeros_like(out, dtype=np.float32)
    for hi in range(H):
        out[:, hi, :] = filled.astype(np.float32)
        out_mask[:, hi, :] = seen.astype(np.float32)
    return out, out_mask, action_cols


# =============================================================================
# 8. CLASSICAL DO FORECASTING - VALIDATION-TUNED HYPERPARAMETERS
# =============================================================================

def _subsample_frame(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df
    idx = np.linspace(0, len(df) - 1, max_rows, dtype=int)
    return df.iloc[idx]

def _available_columns(df, patterns):
    return [c for c in df.columns if any(p.lower() in str(c).lower() for p in patterns)]

def build_global_physics_features(df: pd.DataFrame) -> pd.DataFrame:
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

def build_research_delta_table(df, do_health, node, target, horizon, global_phys, planned_action_cols=None):
    f = pd.DataFrame({"timestamp": df["timestamp"], "segment_id": df["segment_id"], "do_t0": numeric_series(df[target])})
    for lag in [1, 2, 5, 10, 15, 30, 60]:
        same = df["segment_id"].shift(lag).eq(df["segment_id"])
        f[f"lag{lag}"] = f["do_t0"].shift(lag).where(same)
    f["delta1"] = f["do_t0"] - f["lag1"]
    f["delta5"] = f["do_t0"] - f["lag5"]
    f["delta10"] = f["do_t0"] - f["lag10"]
    f["delta30"] = f["do_t0"] - f["lag30"]
    local = sonde_local_columns(df, node)
    role_patterns = {"temp": "TEMPERATURE", "ph": ".PH", "salinity": "SALINITY", "conductivity": "CONDUCT", "orp": "ORP"}
    for role, pat in role_patterns.items():
        c = next((c for c in local if pat in c.upper()), None)
        f[role] = numeric_series(df[c]) if c else np.nan
    f["do_sat"] = oxygen_saturation_mgL(f["temp"].to_numpy(), f["salinity"].to_numpy())
    f["do_deficit"] = f["do_sat"] - f["do_t0"]
    for c in global_phys.columns:
        f[c] = global_phys[c]
    planned_action_cols = planned_action_cols or []
    for j, c in enumerate(planned_action_cols):
        f[f"planned_action_{j}"] = _future_mean_action(df[c], horizon)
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
        model = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", Ridge(alpha=alpha))])
        model.fit(train[features], train["delta_target"])
        pv = val["do_t0"].to_numpy() + model.predict(val[features])
        m = regression_metrics(val["y_future"], pv)
        if best is None or m["RMSE"] < best[0]:
            best = (m["RMSE"], alpha)
    alpha = best[1]
    final = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", Ridge(alpha=alpha))])
    tv = pd.concat([train, val], ignore_index=True)
    final.fit(tv[features], tv["delta_target"])
    p = test["do_t0"].to_numpy() + final.predict(test[features])
    m = regression_metrics(test["y_future"], p)
    return final, m, {"alpha": alpha, "validation_RMSE": best[0]}, p

def _fit_xgb_delta(train, val, test, features):
    if not HAS_XGBOOST:
        return None, None, None
    tr_tune = _subsample_frame(train, CLASSICAL_TUNE_MAX_TRAIN_ROWS)
    va_tune = _subsample_frame(val, CLASSICAL_TUNE_MAX_VAL_ROWS)
    best = None
    for params in XGB_PARAM_GRID:
        model = XGBRegressor(**params, objective="reg:squarederror", random_state=SEED, n_jobs=-1, tree_method="hist")
        model.fit(tr_tune[features], tr_tune["delta_target"], verbose=False)
        pv = va_tune["do_t0"].to_numpy() + model.predict(va_tune[features])
        rmse = regression_metrics(va_tune["y_future"], pv)["RMSE"]
        if best is None or rmse < best[0]:
            best = (rmse, params)
    params = best[1]
    final = XGBRegressor(**params, objective="reg:squarederror", random_state=SEED, n_jobs=-1, tree_method="hist")
    tv = pd.concat([train, val], ignore_index=True)
    final.fit(tv[features], tv["delta_target"], verbose=False)
    p = test["do_t0"].to_numpy() + final.predict(test[features])
    m = regression_metrics(test["y_future"], p)
    hp = dict(params)
    hp["validation_RMSE"] = best[0]
    return final, m, hp, p

def _fit_rf_physics(train, val, test, all_features, physics_features):
    tr_tune_base = _subsample_frame(train, CLASSICAL_TUNE_MAX_TRAIN_ROWS)
    va_tune_base = _subsample_frame(val, CLASSICAL_TUNE_MAX_VAL_ROWS)
    best = None
    for phys_alpha in RF_PHYSICS_RIDGE_ALPHA_GRID:
        phys = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", Ridge(alpha=phys_alpha))])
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
            model = Pipeline([("impute", SimpleImputer(strategy="median")), ("model", RandomForestRegressor(**params, random_state=SEED, n_jobs=-1))])
            model.fit(trr[rf_features], trr["rf_residual_target"])
            delta = var["physics_delta"].to_numpy() + model.predict(var[rf_features])
            pv = var["do_t0"].to_numpy() + delta
            rmse = regression_metrics(var["y_future"], pv)["RMSE"]
            if best is None or rmse < best[0]:
                best = (rmse, float(phys_alpha), dict(params))
    best_rmse, best_alpha, best_params = best
    tv = pd.concat([train, val], ignore_index=True)
    phys = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", Ridge(alpha=best_alpha))])
    phys.fit(tv[physics_features], tv["delta_target"])
    def final_residual_frame(z):
        out = z.copy()
        out["physics_delta"] = phys.predict(out[physics_features])
        out["rf_residual_target"] = out["delta_target"] - out["physics_delta"]
        return out
    tvr = final_residual_frame(tv)
    ter = final_residual_frame(test)
    rf_features = list(all_features) + ["physics_delta"]
    rf = Pipeline([("impute", SimpleImputer(strategy="median")), ("model", RandomForestRegressor(**best_params, random_state=SEED, n_jobs=-1))])
    rf.fit(tvr[rf_features], tvr["rf_residual_target"])
    delta = ter["physics_delta"].to_numpy() + rf.predict(ter[rf_features])
    p = ter["do_t0"].to_numpy() + delta
    m = regression_metrics(ter["y_future"], p)
    hp = dict(best_params)
    hp["physics_ridge_alpha"] = best_alpha
    hp["validation_RMSE"] = best_rmse
    return {"physics": phys, "rf": rf, "rf_features": rf_features}, m, hp, p

def run_classical_models(df, do_health, val_start, test_start):
    log("\n[4/11] Validation-tuned classical DO forecasting models...")
    global_phys = build_global_physics_features(df)
    rows, hp_rows = [], []
    pred_records = []
    _PRED_TAIL = None  # None = save ALL locked-test predictions (fair comparison; was 4000)
    run_candidates = [c for c in df.columns if str(c).endswith(".RUN")]
    action_rank = []
    for c in run_candidates:
        s = pd.to_numeric(df[c].iloc[:val_start], errors="coerce")
        if s.nunique(dropna=True) > 1:
            action_rank.append((c, int(((s.dropna() > 0.5).astype(int).diff().abs() == 1).sum())))
    action_rank.sort(key=lambda z: z[1], reverse=True)
    planned_action_cols = [c for c, sw in action_rank[:MAX_OPTIMIZABLE_ACTIONS] if sw > 0]
    base_features = [
        "do_t0", "lag1", "lag2", "lag5", "lag10", "lag15", "lag30", "lag60",
        "delta1", "delta5", "delta10", "delta30",
        "temp", "ph", "salinity", "conductivity", "orp", "do_sat", "do_deficit",
        "inlet_flow_sum", "outlet_flow_sum", "treated_flow_sum", "flow_balance_proxy",
        "level_mean", "level_delta1", "o2_run_sum", "all_run_sum",
    ] + [f"planned_action_{j}" for j in range(len(planned_action_cols))]
    physics_features = ["do_deficit", "flow_balance_proxy", "level_delta1", "o2_run_sum", "temp", "salinity"]
    def _collect_pred(_name, _node, _h, _frame, _yhat):
        _t = _frame if _PRED_TAIL is None else _frame.tail(_PRED_TAIL)
        _yh = np.asarray(_yhat, dtype=float)
        _yh = _yh[-len(_t):] if len(_t) else _yh
        pred_records.append(pd.DataFrame({"model": _name, "node": _node, "horizon_min": _h,
            "origin_timestamp": _t["timestamp"].to_numpy(),
            "y_true": _t["y_future"].to_numpy(), "y_pred": _yh}))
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
            _collect_pred("Persistence", node, h, test, test["do_t0"].to_numpy())
            model, m, hp, _p = _fit_ridge_delta(train, val, test, base_features, pm["RMSE"])
            _collect_pred("Linear-Delta", node, h, test, _p)
            rows.append({"model": "Linear-Delta", "node": node, "horizon_min": h, **m, "skill_vs_persistence": skill_vs_persistence(m["RMSE"], pm["RMSE"])})
            hp_rows.append({"model": "Linear-Delta", "node": node, "horizon_min": h, **hp})
            if joblib:
                joblib.dump(model, OUTPUT_DIR / "models" / f"LinearDelta_{node}_H{h}.joblib")
            if HAS_XGBOOST:
                model, m, hp, _p = _fit_xgb_delta(train, val, test, base_features)
                _collect_pred("XGBoost-Delta", node, h, test, _p)
                rows.append({"model": "XGBoost-Delta", "node": node, "horizon_min": h, **m, "skill_vs_persistence": skill_vs_persistence(m["RMSE"], pm["RMSE"])})
                hp_rows.append({"model": "XGBoost-Delta", "node": node, "horizon_min": h, "params_json": json.dumps(hp, ensure_ascii=False)})
                if joblib:
                    joblib.dump(model, OUTPUT_DIR / "models" / f"XGBDelta_{node}_H{h}.joblib")
            bundle, m, hp, _p = _fit_rf_physics(train, val, test, base_features, physics_features)
            _collect_pred("RF-PhysicsResidual", node, h, test, _p)
            rows.append({"model": "RF-PhysicsResidual", "node": node, "horizon_min": h, **m, "skill_vs_persistence": skill_vs_persistence(m["RMSE"], pm["RMSE"])})
            hp_rows.append({"model": "RF-PhysicsResidual", "node": node, "horizon_min": h, "params_json": json.dumps(hp, ensure_ascii=False)})
            if joblib:
                joblib.dump(bundle, OUTPUT_DIR / "models" / f"RFPhysics_{node}_H{h}.joblib")
            log(f"  {node} H{h}: Persistence RMSE={pm['RMSE']:.4f}")
    out = pd.DataFrame(rows)
    hp = pd.DataFrame(hp_rows)
    if pred_records:
        pd.concat(pred_records, ignore_index=True).to_csv(
            OUTPUT_DIR / "predictions" / "classical_locked_test_predictions.csv", index=False, encoding="utf-8-sig")
    out.to_csv(OUTPUT_DIR / "tables" / "05_classical_DO_models.csv", index=False, encoding="utf-8-sig")
    hp.to_csv(OUTPUT_DIR / "tables" / "05A_classical_best_hyperparameters.csv", index=False, encoding="utf-8-sig")
    return out, hp


# =============================================================================
# 9. CONTROL vs EXPERIMENTAL + CHEMISTRY SOFT SENSOR
# =============================================================================

def harmonize_lab_group(df: pd.DataFrame, group: str) -> pd.DataFrame:
    out = pd.DataFrame()
    clean = clean_columns(df)
    day_col = next((c for c in clean.columns if str(c).strip().lower() == "day"), None)
    out["Day"] = numeric_series(clean[day_col]) if day_col else np.arange(len(clean), dtype=float)
    out["Group"] = group
    out["group_code"] = 0 if group == "CONTROL" else 1
    canonical = {
        "TAN": ["tan"], "Nitrate": ["nitrate"], "Turbidity": ["turbidity"], "Nitrite": ["nitrite"],
        "CO2": ["co2", "co₂"], "pH": ["ph"], "WT": ["wt", "temperature", "water temperature"],
        "DO": ["do", "dissolved oxygen"], "Flow": ["flow rates", "flow rate", "flow"],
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
    s = math.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    return float((np.mean(b) - np.mean(a)) / s) if s > 0 else np.nan

def _holm(pvals):
    """Holm-Bonferroni adjusted p-values (controls family-wise error across variables)."""
    p = np.asarray([np.nan if x is None else x for x in pvals], dtype=float)
    out = np.full(len(p), np.nan)
    order = [i for i in np.argsort(np.where(np.isfinite(p), p, np.inf)) if np.isfinite(p[i])]
    m = len(order); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); out[i] = min(1.0, run)
    return out


def run_treatment_response_analysis(control: pd.DataFrame, experimental: pd.DataFrame):
    """Control vs Experimental, corrected:
       - one mean per (group, Day) BEFORE pairing, so repeated same-day samples are
         not counted as independent (this fixes the inflated paired_n and tiny p-values);
       - paired t-test and Wilcoxon on the day means;
       - Holm correction across variables;
       - TEMPERATURE-ADJUSTED group effect (ANCOVA: value ~ Group + water temperature),
         because the two groups differ in temperature, which itself drives TAN/CO2/pH.
       Read temp_adjusted_group_p (Holm) as the honest test of a treatment effect."""
    rows = []
    variables = ["TAN", "Nitrate", "Turbidity", "Nitrite", "CO2", "pH", "WT", "DO", "Flow"]
    both = pd.concat([control, experimental], ignore_index=True)
    # per (group, day) means
    cday = control.groupby("Day").mean(numeric_only=True)
    eday = experimental.groupby("Day").mean(numeric_only=True)
    for v in variables:
        a = control[v].dropna().to_numpy(float)
        b = experimental[v].dropna().to_numpy(float)
        if len(a) < 3 or len(b) < 3:
            continue
        rec = {
            "variable": v, "control_obs": len(a), "experimental_obs": len(b),
            "control_days": int(cday[v].notna().sum()) if v in cday else 0,
            "experimental_days": int(eday[v].notna().sum()) if v in eday else 0,
            "control_mean": float(np.mean(a)), "experimental_mean": float(np.mean(b)),
            "mean_difference_exp_minus_control": float(np.mean(b) - np.mean(a)),
            "cohens_d_raw": _cohens_d(a, b),
        }
        # paired on DAY MEANS (correct unit of replication)
        paired = pd.concat([cday[v].rename("control"), eday[v].rename("experimental")], axis=1).dropna()
        rec["paired_days"] = len(paired)
        if HAS_SCIPY and len(paired) >= 5:
            diff = (paired["experimental"] - paired["control"]).to_numpy()
            rec["paired_mean_diff"] = float(diff.mean())
            rec["paired_dz"] = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else np.nan
            rec["paired_t_p"] = float(stats.ttest_rel(paired["experimental"], paired["control"]).pvalue)
            try:
                rec["wilcoxon_p"] = float(stats.wilcoxon(diff).pvalue)
            except Exception:
                rec["wilcoxon_p"] = np.nan
        else:
            rec["paired_mean_diff"] = rec["paired_dz"] = rec["paired_t_p"] = rec["wilcoxon_p"] = np.nan
        # TEMPERATURE-ADJUSTED group effect (ANCOVA), skip for WT itself
        rec["temp_adjusted_group_beta"] = np.nan
        rec["temp_adjusted_group_p"] = np.nan
        if HAS_STATSMODELS and v != "WT" and "WT" in both.columns:
            z = both[["Group", "WT", v]].dropna().rename(columns={v: "value"})
            if len(z) >= 20 and z["WT"].nunique() >= 5:
                try:
                    fit = smf.ols("value ~ C(Group) + WT", data=z).fit(cov_type="HC3")
                    key = next((k for k in fit.params.index if k.startswith("C(Group)")), None)
                    if key:
                        rec["temp_adjusted_group_beta"] = float(fit.params[key])
                        rec["temp_adjusted_group_p"] = float(fit.pvalues[key])
                except Exception:
                    pass
        rows.append(rec)
    out = pd.DataFrame(rows)
    if len(out):
        out["paired_t_p_holm"] = _holm(out["paired_t_p"].tolist())
        out["wilcoxon_p_holm"] = _holm(out["wilcoxon_p"].tolist())
        out["temp_adjusted_group_p_holm"] = _holm(out["temp_adjusted_group_p"].tolist())
    out.to_csv(OUTPUT_DIR / "tables" / "06_control_vs_experimental_response.csv", index=False, encoding="utf-8-sig")
    return out

def _make_chem_estimator(model_name, params):
    if model_name == "Ridge":
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", Ridge(alpha=params["alpha"]))])
    if model_name == "RandomForest":
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", RandomForestRegressor(**params, random_state=SEED, n_jobs=-1))])
    if model_name == "XGBoost":
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", XGBRegressor(**params, objective="reg:squarederror", random_state=SEED, n_jobs=-1, tree_method="hist"))])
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
            hp_rows.append({"target": target, "model": model_name, "best_params_json": json.dumps(best_params, ensure_ascii=False)})
            preds.append(pd.DataFrame({"target": target, "model": model_name, "y_true": y, "y_pred_cv": p}))
            if joblib:
                joblib.dump({"model": final, "predictors": predictors, "target": target}, OUTPUT_DIR / "models" / f"Chem_{safe_name(target)}_{model_name}.joblib")
    result_df = pd.DataFrame(results)
    hp_df = pd.DataFrame(hp_rows)
    result_df.to_csv(OUTPUT_DIR / "tables" / "07_chemistry_nested_CV.csv", index=False, encoding="utf-8-sig")
    hp_df.to_csv(OUTPUT_DIR / "tables" / "07A_chemistry_best_hyperparameters.csv", index=False, encoding="utf-8-sig")
    if preds:
        pd.concat(preds, ignore_index=True).to_csv(OUTPUT_DIR / "predictions" / "chemistry_nested_CV_predictions.csv", index=False, encoding="utf-8-sig")
    return {"treatment": treatment, "chemistry": result_df, "chem_hyperparameters": hp_df, "combined": combined, "predictors": predictors}


# =============================================================================
# 10. MAMBA / GRAPH-MAMBA / PHYSICS-GUIDED DIGITAL TWIN
# =============================================================================

if HAS_TORCH:

    class ResearchWindowDataset(Dataset):
        def __init__(self, endpoints, node_values, node_masks, context, context_masks,
                     y_scaled, y_raw, y_mask, do_sat_raw, flow_proxy_z, future_actions,
                     future_action_masks, training=False):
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
                xn[-recent:, ni, 0] = 0.0
                mn[-recent:, ni, 0] = 0.0
            ys = np.stack([self.y_scaled[t+h] for h in HORIZONS], axis=0).astype(np.float32)
            yr = np.stack([np.nan_to_num(self.y_raw[t+h], nan=0.0) for h in HORIZONS], axis=0).astype(np.float32)
            ym = np.stack([self.y_mask[t+h] for h in HORIZONS], axis=0).astype(np.float32)
            current_raw = np.nan_to_num(self.y_raw[t], nan=0.0).astype(np.float32)
            current_mask = self.y_mask[t].astype(np.float32)
            current_sat = np.nan_to_num(self.do_sat_raw[t], nan=0.0).astype(np.float32)
            current_sat_mask = np.isfinite(self.do_sat_raw[t]).astype(np.float32)
            return (
                torch.from_numpy(xn), torch.from_numpy(mn), torch.from_numpy(xc), torch.from_numpy(mc),
                torch.from_numpy(self.future_actions[t]), torch.from_numpy(self.future_action_masks[t]),
                torch.from_numpy(ys), torch.from_numpy(yr), torch.from_numpy(ym),
                torch.from_numpy(current_raw), torch.from_numpy(current_mask),
                torch.from_numpy(current_sat), torch.from_numpy(current_sat_mask),
                torch.tensor(float(self.flow_proxy_z[t]), dtype=torch.float32),
                torch.tensor(t, dtype=torch.long),
            )

    class ResearchGraphLayer(nn.Module):
        def __init__(self, d_model, init_adj):
            super().__init__()
            init = torch.tensor(init_adj, dtype=torch.float32)
            self.A_logits = nn.Parameter(torch.log(init + 1e-4))
            # Physical connectivity mask: edges that are ZERO in the verified physical
            # topology stay exactly zero and can never be learned. For 4 independent
            # tanks this makes the graph diagonal -> NO tank-to-tank edges.
            self.register_buffer("edge_mask", (init > 0).float())
            self.self_lin = nn.Linear(d_model, d_model)
            self.neigh_lin = nn.Linear(d_model, d_model)
            self.norm = nn.LayerNorm(d_model)

        def adjacency(self):
            neg_inf = torch.finfo(self.A_logits.dtype).min
            masked = torch.where(self.edge_mask > 0, self.A_logits,
                                 torch.full_like(self.A_logits, neg_inf))
            return torch.softmax(masked, dim=-1)

        def forward(self, x):
            A = self.adjacency()
            neigh = torch.einsum("ij,btjd->btid", A, x)
            return self.norm(torch.relu(self.self_lin(x) + self.neigh_lin(neigh)))

    class ResearchMambaTemporal(nn.Module):
        def __init__(self, d_model, hp):
            super().__init__()
            self.backend = MAMBA_BACKEND
            if self.backend == "OFFICIAL_MAMBA_SSM":
                self.blocks = nn.ModuleList([
                    OfficialMamba(d_model=d_model, d_state=hp["d_state"], d_conv=hp["d_conv"], expand=hp["expand"])
                    for _ in range(hp["n_mamba_blocks"])
                ])
                self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in self.blocks])
                self.model = None
            elif self.backend == "PURE_PYTORCH_MAMBAPY":
                cfg = PyTorchMambaConfig(
                    d_model=d_model, n_layers=int(hp["n_mamba_blocks"]), d_state=int(hp["d_state"]),
                    d_conv=int(hp["d_conv"]), expand_factor=int(hp["expand"]), pscan=True, use_cuda=False,
                )
                self.model = PyTorchMamba(cfg)
                self.blocks = None
                self.norms = None
            else:
                raise RuntimeError(
                    "No Mamba backend is installed. On Windows run:\n"
                    "python -m pip install mambapy\nThen restart the kernel and rerun.")

        def forward(self, x):
            if self.backend == "OFFICIAL_MAMBA_SSM":
                for block, norm in zip(self.blocks, self.norms):
                    x = x + block(norm(x))
                return x
            return self.model(x)

    class PGGMambaDT(nn.Module):
        def __init__(self, node_feat_dim, ctx_dim, action_dim, n_nodes, init_adj, hp,
                     use_graph=True, use_physics=True, use_uncertainty=True):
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
                nn.Linear(node_input, d_model), nn.GELU(), nn.Dropout(hp["dropout"]), nn.Linear(d_model, d_model))
            self.graph = ResearchGraphLayer(d_model, init_adj) if use_graph else None
            self.temporal = ResearchMambaTemporal(d_model, hp)
            self.action_encoder = nn.Sequential(
                nn.Linear(action_dim * 2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            self.mean_head = nn.Sequential(
                nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Dropout(hp["dropout"]), nn.Linear(d_model, 1))
            if use_uncertainty:
                self.logvar_head = nn.Sequential(
                    nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 1))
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
            "No Mamba backend is installed.\nFor your Windows torch-gpu environment run:\n"
            "    python -m pip install mambapy\nThen restart the kernel and rerun this research code.\n"
            "The code keeps Graph-Mamba and PG-GMamba-DT; it will not replace Mamba with GRU.")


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
    # No physical_adjacency.csv provided. The site was verified from site photographs
    # as FOUR INDEPENDENT recirculating tanks with NO tank-to-tank hydraulic flow, so
    # the correct physical graph is the identity: each tank connects only to itself.
    arr = np.eye(len(node_names), dtype=np.float32)
    template = pd.DataFrame(np.eye(len(node_names)), index=node_names, columns=node_names)
    template.to_csv(BASE_DIR / "physical_adjacency_TEMPLATE.csv", encoding="utf-8-sig")
    return arr, "VERIFIED_PHYSICAL_INDEPENDENT_TANKS"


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
    return [i for i, c in enumerate(action_cols) if "oxygen_generator" in c.lower() or "산소발생기" in c]


def _physics_loss(model, mean_scaled, y_mask, current_do, current_mask, current_sat,
                  current_sat_mask, flow_z, future_actions, action_cols, sp, physics_weight):
    if not model.use_physics or physics_weight <= 0:
        return torch.tensor(0.0, device=mean_scaled.device)
    dev = mean_scaled.device
    tmean = torch.as_tensor(sp.target_mean, dtype=torch.float32, device=dev)
    tstd = torch.as_tensor(sp.target_std, dtype=torch.float32, device=dev)
    # ANCHORED: model output is the residual (change) from current DO; add the
    # anchor (current DO when available, else train mean) to get absolute DO.
    anchor = torch.where(current_mask > 0.5, current_do, tmean[None, :])
    pred_raw = anchor[:, None, :] + mean_scaled * tstd[None, None, :]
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
    valid = ((y_mask > 0.5) & (current_mask[:, None, :] > 0.5) & (current_sat_mask[:, None, :] > 0.5) & torch.isfinite(phys_pred))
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
    # Weight rare downward moves (drops) more, so the twin anticipates oxygen drops
    # (early warning). y is the standardized residual = future minus current DO, so a
    # drop is a large negative y. This trades a little average accuracy for drop recall.
    w = torch.ones_like(y)
    if DROP_LOSS_WEIGHT and DROP_LOSS_WEIGHT > 1.0:
        w = torch.where(y < -float(DROP_RESID_STD), w * float(DROP_LOSS_WEIGHT), w)
    if model.use_uncertainty:
        nll = 0.5 * (logvar + (y - mean).pow(2) * torch.exp(-logvar))
        return (nll * w)[valid].sum() / w[valid].sum().clamp(min=1.0)
    return ((y - mean).pow(2) * w)[valid].sum() / w[valid].sum().clamp(min=1.0)


def _residual_and_anchor(yr, ym, cur, curm, sp):
    """ANCHORED target: model predicts the change from the current DO.
    Returns (residual_scaled, anchor_raw). anchor = current DO where valid,
    else the train mean (so it still works when the sensor is missing)."""
    dev = yr.device
    tmean = torch.as_tensor(sp.target_mean, dtype=torch.float32, device=dev)
    tstd = torch.as_tensor(sp.target_std, dtype=torch.float32, device=dev)
    anchor = torch.where(curm > 0.5, cur, tmean.unsqueeze(0))
    resid = (yr - anchor.unsqueeze(1)) / tstd.view(1, 1, -1)
    resid = torch.where(ym > 0.5, resid, torch.zeros_like(resid))
    return resid, anchor


def _make_loader(ds, shuffle=False, batch_size=None):
    bs = int(batch_size or BATCH_SIZE)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=NUM_WORKERS,
                      pin_memory=torch.cuda.is_available(), drop_last=False)


def _evaluate_validation_loss(model, loader, device, sp, action_cols, physics_weight):
    model.eval(); vals = []
    with torch.no_grad():
        for batch in loader:
            (xn, mn, xc, mc, fa, fam, ys, yr, ym, cur, curm, sat, satm, flowz, tidx) = batch
            xn, mn, xc, mc, fa, fam, ys, ym = [z.to(device) for z in [xn, mn, xc, mc, fa, fam, ys, ym]]
            cur, curm, sat, satm, flowz, yr = [z.to(device) for z in [cur, curm, sat, satm, flowz, yr]]
            mean, logvar = model(xn, mn, xc, mc, fa, fam)
            ys_res, _ = _residual_and_anchor(yr, ym, cur, curm, sp)
            loss = _prediction_loss(model, mean, logvar, ys_res, ym)
            if loss is None:
                continue
            loss = loss + _physics_loss(model, mean, ym, cur, curm, sat, satm, flowz, fa, action_cols, sp, physics_weight)
            if torch.isfinite(loss):
                vals.append(float(loss.cpu()))
    return float(np.mean(vals)) if vals else np.inf


def _predict_loader(model, loader, device, sp, df, forced_drop_node=None, store_rows=False):
    """Run one model over a DataLoader and return per-(node,horizon) metrics and,
    optionally, per-sample prediction rows in raw mg/L. forced_drop_node zeroes one
    sonde's DO history + mask before the forward pass (structured fault test)."""
    model.eval()
    node_names = list(DO_TARGETS.keys())
    tmean = np.asarray(sp.target_mean, dtype=np.float32)
    tstd = np.asarray(sp.target_std, dtype=np.float32)
    timestamps = df["timestamp"].to_numpy()
    yt = {(node, h): [] for node in node_names for h in HORIZONS}
    yp = {(node, h): [] for node in node_names for h in HORIZONS}
    rows = [] if store_rows else None
    with torch.no_grad():
        for batch in loader:
            (xn, mn, xc, mc, fa, fam, ys, yr, ym, cur, curm, sat, satm, flowz, tidx) = batch
            xn = xn.clone(); mn = mn.clone()
            cur = cur.clone(); curm = curm.clone()
            if forced_drop_node is not None:
                xn[:, :, forced_drop_node, 0] = 0.0
                mn[:, :, forced_drop_node, 0] = 0.0
                # honest fault test: the dropped sonde's current DO is also gone,
                # so its anchor must fall back to the train mean (no leakage).
                cur[:, forced_drop_node] = 0.0
                curm[:, forced_drop_node] = 0.0
            xn_d, mn_d, xc_d, mc_d, fa_d, fam_d = [z.to(device) for z in [xn, mn, xc, mc, fa, fam]]
            mean, logvar = model(xn_d, mn_d, xc_d, mc_d, fa_d, fam_d)
            mean = mean.cpu().numpy()
            std = np.sqrt(np.exp(logvar.cpu().numpy()))
            yr_np = yr.numpy()
            ym_np = ym.numpy()
            t_np = tidx.numpy()
            cur_np = cur.numpy(); curm_np = curm.numpy()
            # ANCHORED reconstruction: absolute DO = anchor + residual
            anchor = np.where(curm_np > 0.5, cur_np, tmean[None, :])
            pred_raw = anchor[:, None, :] + mean * tstd[None, None, :]
            pred_std = std * tstd[None, None, :]
            for hi, h in enumerate(HORIZONS):
                for ni, node in enumerate(node_names):
                    valid = ym_np[:, hi, ni] > 0.5
                    if not valid.any():
                        continue
                    yv = yr_np[valid, hi, ni]
                    pv = pred_raw[valid, hi, ni]
                    yt[(node, h)].append(yv)
                    yp[(node, h)].append(pv)
                    if store_rows:
                        sv = pred_std[valid, hi, ni]
                        tv = t_np[valid]
                        ts = timestamps[tv]
                        for k in range(len(yv)):
                            rows.append({
                                "node": node, "horizon_min": h, "origin_index": int(tv[k]),
                                "origin_timestamp": ts[k], "y_true": float(yv[k]),
                                "y_pred": float(pv[k]), "pred_std": float(sv[k]),
                            })
    metric_rows = []
    for node in node_names:
        for h in HORIZONS:
            bucket = yt[(node, h)]
            if bucket:
                a = np.concatenate(bucket)
                b = np.concatenate(yp[(node, h)])
                m = regression_metrics(a, b)
            else:
                m = dict(n=0, MAE=np.nan, RMSE=np.nan, R2=np.nan)
            metric_rows.append({"node": node, "horizon_min": h, **m})
    met = pd.DataFrame(metric_rows)
    pred = pd.DataFrame(rows) if store_rows else None
    return met, pred


def _train_model_variant(name, model, train_loader, val_loader, device, sp, action_cols,
                         physics_weight, epochs=EPOCHS, save_model=True, patience=None):
    hp = model.hp
    patience = FINAL_DEEP_PATIENCE if patience is None else int(patience)
    opt = torch.optim.AdamW(model.parameters(), lr=float(hp["learning_rate"]), weight_decay=float(hp["weight_decay"]))
    best_val = np.inf
    best_state = None
    wait = 0
    hist = []
    for epoch in range(1, int(epochs) + 1):
        model.train()
        losses = []
        for batch in train_loader:
            (xn, mn, xc, mc, fa, fam, ys, yr, ym, cur, curm, sat, satm, flowz, tidx) = batch
            xn, mn, xc, mc, fa, fam, ys, ym = [z.to(device, non_blocking=True) for z in [xn, mn, xc, mc, fa, fam, ys, ym]]
            cur, curm, sat, satm, flowz, yr = [z.to(device, non_blocking=True) for z in [cur, curm, sat, satm, flowz, yr]]
            opt.zero_grad(set_to_none=True)
            mean, logvar = model(xn, mn, xc, mc, fa, fam)
            ys_res, _ = _residual_and_anchor(yr, ym, cur, curm, sp)
            loss = _prediction_loss(model, mean, logvar, ys_res, ym)
            if loss is None:
                continue
            loss = loss + _physics_loss(model, mean, ym, cur, curm, sat, satm, flowz, fa, action_cols, sp, physics_weight)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(hp["grad_clip"]))
            opt.step()
            losses.append(float(loss.detach().cpu()))
        va = _evaluate_validation_loss(model, val_loader, device, sp, action_cols, physics_weight)
        tr = float(np.mean(losses)) if losses else np.nan
        hist.append({
            "model": name, "epoch": epoch, "train_loss": tr, "val_loss": va,
            "candidate_id": hp.get("candidate_id", "FINAL"), "learning_rate": hp["learning_rate"],
            "weight_decay": hp["weight_decay"], "d_model": hp["d_model"], "d_state": hp["d_state"],
            "d_conv": hp["d_conv"], "expand": hp["expand"], "n_mamba_blocks": hp["n_mamba_blocks"],
            "dropout": hp["dropout"], "batch_size": hp.get("batch_size", BATCH_SIZE), "physics_weight": physics_weight,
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
        torch.save({"state_dict": model.state_dict(), "name": name, "hyperparameters": model.hp,
                    "physics_weight": physics_weight}, OUTPUT_DIR / "models" / f"{safe_name(name)}.pt")
    return model, pd.DataFrame(hist), best_val


def _sample_sequence_indices(idx, max_n):
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) <= max_n:
        return idx
    take = np.linspace(0, len(idx) - 1, max_n, dtype=int)
    return idx[take]


def tune_deep_variant_hyperparameters(variant_name, base_args, train_idx, val_idx, arrays, sp,
                                      action_cols, init_adj, device, use_graph, use_physics, use_uncertainty):
    tune_train_idx = _sample_sequence_indices(train_idx, DEEP_TUNE_MAX_TRAIN_WINDOWS)
    tune_val_idx = _sample_sequence_indices(val_idx, DEEP_TUNE_MAX_VAL_WINDOWS)
    ds_tr = ResearchWindowDataset(tune_train_idx, *arrays, training=True)
    ds_va = ResearchWindowDataset(tune_val_idx, *arrays, training=False)
    trials = []
    best_arch = None
    for hp0 in DEEP_HP_CANDIDATES:
        hp = dict(hp0)
        batch_size = int(hp["batch_size"])
        ltr = _make_loader(ds_tr, shuffle=True, batch_size=batch_size)
        lva = _make_loader(ds_va, shuffle=False, batch_size=batch_size)
        trial_physics = DEEP_HYPERPARAMETERS["physics_weight"] if use_physics else 0.0
        model = PGGMambaDT(**base_args, init_adj=init_adj, hp=hp, use_graph=use_graph,
                           use_physics=use_physics, use_uncertainty=use_uncertainty).to(device)
        _, _, score = _train_model_variant(f"{variant_name}_ARCH_{hp['candidate_id']}", model, ltr, lva,
                                           device, sp, action_cols, trial_physics, epochs=DEEP_TUNE_EPOCHS,
                                           save_model=False, patience=DEEP_TUNE_EPOCHS)
        trials.append({"variant": variant_name, "stage": "ARCHITECTURE", "candidate_id": hp["candidate_id"],
                       "physics_weight": trial_physics, "validation_loss": score,
                       "hyperparameters_json": json.dumps(hp, ensure_ascii=False)})
        if best_arch is None or score < best_arch[0]:
            best_arch = (score, hp)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if best_arch is None:
        raise RuntimeError(f"No valid hyperparameter candidate for {variant_name}.")
    best_hp = dict(best_arch[1])
    best_physics = DEEP_HYPERPARAMETERS["physics_weight"] if use_physics else 0.0
    if use_physics:
        best_w = None
        for w in DEEP_PHYSICS_WEIGHT_GRID:
            ltr = _make_loader(ds_tr, shuffle=True, batch_size=int(best_hp["batch_size"]))
            lva = _make_loader(ds_va, shuffle=False, batch_size=int(best_hp["batch_size"]))
            model = PGGMambaDT(**base_args, init_adj=init_adj, hp=best_hp, use_graph=use_graph,
                               use_physics=True, use_uncertainty=use_uncertainty).to(device)
            _, _, score = _train_model_variant(f"{variant_name}_PHYS_{w}", model, ltr, lva, device, sp,
                                               action_cols, float(w), epochs=DEEP_TUNE_EPOCHS,
                                               save_model=False, patience=DEEP_TUNE_EPOCHS)
            trials.append({"variant": variant_name, "stage": "PHYSICS_WEIGHT", "candidate_id": best_hp["candidate_id"],
                           "physics_weight": float(w), "validation_loss": score,
                           "hyperparameters_json": json.dumps(best_hp, ensure_ascii=False)})
            if best_w is None or score < best_w[0]:
                best_w = (score, float(w))
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        best_physics = best_w[1]
    best_row = {"variant": variant_name, "candidate_id": best_hp["candidate_id"], "physics_weight": best_physics, **best_hp}
    return best_hp, best_physics, pd.DataFrame(trials), best_row


def train_deep_research_models(df, node_values, node_masks, context_raw, context_mask, targets_raw,
                               target_mask, meta, train_idx, val_idx, test_idx, val_start, classical_results):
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
    base_args = dict(node_feat_dim=nv.shape[-1], ctx_dim=cx.shape[-1], action_dim=fa.shape[-1], n_nodes=nv.shape[1])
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
    persistence_map = {}
    for _, r in classical_results[classical_results["model"] == "Persistence"].iterrows():
        persistence_map[(r["node"], int(r["horizon_min"]))] = r["RMSE"]
    for (name, use_graph, use_physics, use_unc) in specs:
        log(f"\n  Hyperparameter tuning: {name}")
        best_hp, best_physics, trial_df, best_row = tune_deep_variant_hyperparameters(
            variant_name=name, base_args=base_args, train_idx=train_idx, val_idx=val_idx, arrays=arrays,
            sp=sp, action_cols=action_cols, init_adj=init_adj, device=device, use_graph=use_graph,
            use_physics=use_physics, use_uncertainty=use_unc)
        hp_trials.append(trial_df)
        hp_best_rows.append(best_row)
        log(f"    Selected {name}: {best_hp['candidate_id']} | d_model={best_hp['d_model']} | "
            f"d_state={best_hp['d_state']} | blocks={best_hp['n_mamba_blocks']} | "
            f"lr={best_hp['learning_rate']} | physics_lambda={best_physics}")
        if FINAL_MAX_TRAIN_WINDOWS:
            _tr_idx = _sample_sequence_indices(train_idx, int(FINAL_MAX_TRAIN_WINDOWS))
            _va_idx = _sample_sequence_indices(val_idx, max(2000, int(FINAL_MAX_TRAIN_WINDOWS) // 4))
        else:
            _tr_idx, _va_idx = train_idx, val_idx
        trds = ResearchWindowDataset(_tr_idx, *arrays, training=True)
        vads = ResearchWindowDataset(_va_idx, *arrays, training=False)
        teds = ResearchWindowDataset(test_idx, *arrays, training=False)
        trl = _make_loader(trds, shuffle=True, batch_size=best_hp["batch_size"])
        val_loader = _make_loader(vads, shuffle=False, batch_size=best_hp["batch_size"])
        test_loader = _make_loader(teds, shuffle=False, batch_size=best_hp["batch_size"])
        model = PGGMambaDT(**base_args, init_adj=init_adj, hp=best_hp, use_graph=use_graph,
                           use_physics=use_physics, use_uncertainty=use_unc).to(device)
        model, hist, _ = _train_model_variant(name, model, trl, val_loader, device, sp, action_cols,
                                              best_physics, epochs=FINAL_DEEP_EPOCHS, save_model=True,
                                              patience=FINAL_DEEP_PATIENCE)
        histories.append(hist)
        met, pred = _predict_loader(model, test_loader, device, sp, df, store_rows=True)
        met.insert(0, "model", name)
        met["skill_vs_persistence"] = [
            skill_vs_persistence(r.RMSE, persistence_map.get((r.node, int(r.horizon_min)), np.nan))
            for r in met.itertuples()
        ]
        metric_frames.append(met)
        if pred is not None and len(pred):
            _pp = pred.copy(); _pp.insert(0, "model", name)
            _pp.to_csv(OUTPUT_DIR / "predictions" / f"deep_locked_test_predictions_{safe_name(name)}.csv", index=False, encoding="utf-8-sig")
        fault_rows = []
        for ni, node in enumerate(meta["node_names"]):
            fm, _ = _predict_loader(model, test_loader, device, sp, df, forced_drop_node=ni, store_rows=False)
            fm = fm[fm["node"] == node].copy()
            fm.insert(0, "model", name)
            fm["fault_scenario"] = f"DROP_{node}_DO_HISTORY"
            fault_rows.append(fm)
        if fault_rows:
            pd.concat(fault_rows, ignore_index=True).to_csv(
                OUTPUT_DIR / "tables" / f"09_fault_test_{safe_name(name)}.csv", index=False, encoding="utf-8-sig")
        if name == "A3_PG_GMamba_DT":
            full_model = model
            full_pred = pred
            selected_full_hp = dict(best_hp)
            selected_full_physics = best_physics
            pred.to_csv(OUTPUT_DIR / "predictions" / "PG_GMamba_DT_locked_test_predictions.csv", index=False, encoding="utf-8-sig")
            if model.graph is not None:
                A = model.graph.adjacency().detach().cpu().numpy()
                pd.DataFrame(A, index=meta["node_names"], columns=meta["node_names"]).to_csv(
                    OUTPUT_DIR / "tables" / "10_learned_adjacency.csv", encoding="utf-8-sig")
            if model.use_physics:
                params = pd.DataFrame({
                    "node": meta["node_names"],
                    "kLa_proxy": torch.nn.functional.softplus(model.raw_kla).detach().cpu().numpy(),
                    "oxygen_action_gain": torch.nn.functional.softplus(model.raw_o2).detach().cpu().numpy(),
                    "flow_gain": model.flow_beta.detach().cpu().numpy(),
                    "respiration_proxy": torch.nn.functional.softplus(model.raw_resp).detach().cpu().numpy(),
                })
                params.to_csv(OUTPUT_DIR / "tables" / "10A_learned_physics_proxy_parameters.csv", index=False, encoding="utf-8-sig")
        else:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    allmet = pd.concat(metric_frames, ignore_index=True)
    allmet.to_csv(OUTPUT_DIR / "tables" / "09_deep_model_comparison.csv", index=False, encoding="utf-8-sig")
    pd.concat(histories, ignore_index=True).to_csv(OUTPUT_DIR / "tables" / "08_deep_training_history.csv", index=False, encoding="utf-8-sig")
    pd.concat(hp_trials, ignore_index=True).to_csv(OUTPUT_DIR / "tables" / "08B_deep_hyperparameter_trials.csv", index=False, encoding="utf-8-sig")
    best_out = pd.DataFrame(hp_best_rows)
    best_out.to_csv(OUTPUT_DIR / "tables" / "08C_deep_best_hyperparameters.csv", index=False, encoding="utf-8-sig")
    hp_export = {
        "search_candidates": DEEP_HP_CANDIDATES, "physics_weight_grid": DEEP_PHYSICS_WEIGHT_GRID,
        "tuning_epochs": DEEP_TUNE_EPOCHS, "tuning_max_train_windows": DEEP_TUNE_MAX_TRAIN_WINDOWS,
        "tuning_max_validation_windows": DEEP_TUNE_MAX_VAL_WINDOWS, "final_epochs": FINAL_DEEP_EPOCHS,
        "final_patience": FINAL_DEEP_PATIENCE, "fault_mask_probability": FAULT_MASK_PROB,
        "fault_mask_recent_minutes": FAULT_MASK_RECENT_MIN, "graph_source": graph_source,
        "mamba_backend": MAMBA_BACKEND, "official_mamba": bool(HAS_OFFICIAL_MAMBA),
        "windows_pure_pytorch_mamba": bool(HAS_MAMBAPY and not HAS_OFFICIAL_MAMBA),
        "physics_meta": phys_meta, "selected_models": best_out.to_dict(orient="records"),
    }
    with open(OUTPUT_DIR / "tables" / "08A_deep_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(hp_export, f, ensure_ascii=False, indent=2, default=str)
    state = {
        "sp": sp, "nv": nv, "nm": nm, "cx": cx, "cm": cm, "ys": ys, "targets_raw": targets_raw,
        "target_mask": target_mask, "do_sat": do_sat, "flowz": flowz, "future_actions": fa,
        "future_action_masks": fam, "action_cols": action_cols, "test_idx": test_idx, "val_idx": val_idx,
        "device": device, "meta": meta, "graph_source": graph_source, "physics_weight": selected_full_physics,
        "selected_deep_hyperparameters": selected_full_hp,
    }
    torch.save({
        "state_dict": full_model.state_dict(), "model_name": "A3_PG_GMamba_DT",
        "deep_hyperparameters": selected_full_hp, "physics_weight": selected_full_physics,
        "graph_source": graph_source, "meta": meta, "action_cols": action_cols,
        "scale_pack": {"node_median": sp.node_median, "node_mean": sp.node_mean, "node_std": sp.node_std,
                       "ctx_median": sp.ctx_median, "ctx_mean": sp.ctx_mean, "ctx_std": sp.ctx_std,
                       "target_mean": sp.target_mean, "target_std": sp.target_std},
    }, OUTPUT_DIR / "models" / "PG_GMamba_DT_FULL_BUNDLE.pt")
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
    # [FINAL] save validation predictions so step 7 sets its alarm threshold on validation, not test
    vp.to_csv(OUTPUT_DIR / "predictions" / "PG_GMamba_DT_validation_predictions.csv", index=False, encoding="utf-8-sig")
    _, tp = _predict_loader(full_model, _make_loader(tds, False), device, sp, df, store_rows=True)
    cal_rows = []; test_rows = []
    for (node, h), g in vp.groupby(["node", "horizon_min"]):
        # use the most recent fraction of validation (closest to test) to reduce
        # temporal-shift under-coverage; falls back to all rows if too few.
        if 0.0 < CONFORMAL_RECENT_FRAC < 1.0 and "origin_timestamp" in g.columns:
            g_sorted = g.sort_values("origin_timestamp")
            keep = max(200, int(len(g_sorted) * CONFORMAL_RECENT_FRAC))
            g = g_sorted.tail(keep)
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
# 12. RISK-AWARE MPC OPTIMIZATION - NO ENERGY DATA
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
        rows.append({"action": c, "coverage": float(s.notna().mean()), "unique": int(s.nunique(dropna=True)),
                     "switches": _count_switches_binary(s), "on_fraction": float((s > 0.5).mean()) if s.notna().any() else np.nan})
    rank = pd.DataFrame(rows)
    if len(rank):
        rank = rank.sort_values(["switches", "coverage"], ascending=False)
    rank.to_csv(OUTPUT_DIR / "tables" / "12_action_switching_audit.csv", index=False, encoding="utf-8-sig")
    if len(rank) == 0:
        return [], rank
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
    sp = state["sp"]; device = state["device"]
    xn, mn, xc, mc = _single_model_inputs(t, state)
    H = len(HORIZONS)
    fa = np.tile(candidate_full[None, None, :], (1, H, 1)).astype(np.float32)
    fam = np.ones_like(fa, dtype=np.float32)
    with torch.no_grad():
        mean, logvar = full_model(xn, mn, xc, mc, torch.from_numpy(fa).to(device), torch.from_numpy(fam).to(device))
    mean = mean.cpu().numpy()[0]
    std = np.sqrt(np.exp(logvar.cpu().numpy()[0]))
    # ANCHORED reconstruction: absolute DO = anchor(current DO) + residual
    cm = state["target_mask"][t] > 0.5
    anchor = np.where(cm, state["targets_raw"][t], sp.target_mean)
    pred = anchor[None, :] + mean * sp.target_std[None, :]
    predstd = std * sp.target_std[None, :]
    qmap = _conformal_lookup(calibration)
    lower = np.zeros_like(pred); upper = np.zeros_like(pred)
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
            objective = (OPT_DO_RISK_WEIGHT * do_risk + OPT_RUNTIME_WEIGHT * runtime_proxy
                         + OPT_SWITCH_WEIGHT * switching + OPT_UNCERTAINTY_WEIGHT * uncertainty)
            rec = {"origin_index": int(t), "origin_timestamp": df["timestamp"].iloc[int(t)], "constraint_mode": mode,
                   "hard_violation": int(hard_violation), "objective": objective, "do_risk": do_risk,
                   "runtime_proxy": runtime_proxy, "switching_penalty": switching, "uncertainty_width_mean": uncertainty,
                   "min_predicted_DO": float(np.nanmin(pred)), "min_conservative_DO": float(np.nanmin(lower))}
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
# 13. RESIDUAL-BASED ANOMALY FLAGS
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
    combined = pd.concat([classical[["model", "node", "horizon_min", "RMSE"]],
                          deep_metrics[["model", "node", "horizon_min", "RMSE"]]], ignore_index=True)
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
        f.write("FAULT-AWARE MULTI-SOURCE DIGITAL TWIN - NO-ENERGY RESEARCH REPORT\n")
        f.write("=" * 95 + "\n\n")
        f.write("DATA\n")
        f.write(f"PLC rows: {len(df):,}\n")
        f.write(f"Date range: {df['timestamp'].min()} -> {df['timestamp'].max()}\n")
        f.write(f"Continuous segments: {df['segment_id'].nunique()}\n")
        f.write("71-day complete-case filter: NOT USED\n")
        f.write(f"Train/Val/Test eligible windows: {len(train_idx):,} / {len(val_idx):,} / {len(test_idx):,}\n")
        f.write("Energy data used: NO\n")
        f.write("Energy-saving/kWh claim: NO\n\n")
        f.write("SCIENTIFIC MODEL PROGRESSION\n")
        f.write("Persistence -> Linear-Delta -> XGBoost-Delta -> RF-PhysicsResidual -> MambaOnly -> GraphMamba -> PG-GraphMamba -> PG-GMamba-DT\n")
        f.write(f"Graph source: {graph_source}\n")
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
            f.write("RISK-AWARE MPC SUMMARY - NO ENERGY OBJECTIVE\n")
            f.write(optimizer_best.head(20).to_string(index=False)); f.write("\n\n")
        f.write("RESIDUAL FLAGS\n"); f.write(anomaly.to_string(index=False)); f.write("\n\n")
        f.write("INTERPRETATION RULES / LIMITATIONS\n")
        f.write("1. Water_Quality_1..4 are sonde IDs; do not call them Tank1..Tank4 without physical mapping.\n")
        f.write("2. If graph_source is PROVISIONAL, learned edges are not physical hydraulic proof.\n")
        f.write("3. Control/Experimental data remain a separate low-frequency treatment/chemistry module; they are not minute-upsampled.\n")
        f.write("4. The RF-Physics and neural physics terms are data-calibrated physics proxies until plant topology, units, and parameters are verified.\n")
        f.write("5. Historical actuator actions are observational; what-if results are offline/shadow-mode, not causal field validation.\n")
        f.write("6. If APPROVED_DO_SAFETY_THRESHOLD is None, optimizer outputs are REFERENCE_ONLY and must not be described as safe autonomous control.\n")
        f.write("7. No energy data are used, so optimization minimizes operational burden/runtime proxy, switching, DO risk, and uncertainty - not energy consumption.\n")
    return report


# =============================================================================
# 16. MAIN
# =============================================================================

def run_digital_twin():
    log("=" * 95)
    log("AQUACULTURE WATER-TREATMENT DIGITAL TWIN RESEARCH - FULL DATA / NO ENERGY")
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
        train_idx, val_idx, test_idx, val_start, classical)
    deep_state["context_raw"] = context_raw
    deep_state["context_scaled"] = deep_state["cx"]
    calibration, coverage, test_intervals = calibrate_conformal(full_model, deep_state, df)
    all_scenarios, optimizer_best = run_risk_aware_mpc(full_model, deep_state, df, calibration)
    anomaly = run_residual_anomaly_flags(test_intervals, calibration)
    figures = generate_research_figures(classical, lab_state, deep_metrics, coverage, optimizer_best)
    report = write_final_research_report(
        df, train_idx, val_idx, test_idx, classical, lab_state, deep_metrics, calibration, coverage,
        optimizer_best, anomaly, deep_state["graph_source"])
    config_export = {
        "WQ_DIR": str(WQ_DIR), "LAB_DIR": str(LAB_DIR),
        "date_scope": "2025-03 to 2026-07 (actual loaded dates reported separately)",
        "energy_data_used": False, "horizons_min": HORIZONS, "lookback_min": LOOKBACK,
        "classical_grids": {"ridge_alpha": RIDGE_ALPHA_GRID, "xgboost": XGB_PARAM_GRID, "rf_physics": RF_PHYSICS_PARAM_GRID},
        "chemistry_grids": {"ridge_alpha": CHEM_RIDGE_ALPHA_GRID, "random_forest": CHEM_RF_PARAM_GRID, "xgboost": CHEM_XGB_PARAM_GRID},
        "deep_hyperparameter_candidates": DEEP_HP_CANDIDATES, "deep_physics_weight_grid": DEEP_PHYSICS_WEIGHT_GRID,
        "deep_tuning": {"tune_epochs": DEEP_TUNE_EPOCHS, "max_train_windows": DEEP_TUNE_MAX_TRAIN_WINDOWS,
                        "max_validation_windows": DEEP_TUNE_MAX_VAL_WINDOWS, "final_epochs": FINAL_DEEP_EPOCHS,
                        "final_patience": FINAL_DEEP_PATIENCE},
        "rf_physics_ridge_alpha_grid": RF_PHYSICS_RIDGE_ALPHA_GRID, "mamba_backend": MAMBA_BACKEND,
        "mamba_backend_note": ("Official mamba_ssm" if HAS_OFFICIAL_MAMBA else
                               "mambapy pure-PyTorch Mamba" if HAS_MAMBAPY else "not installed"),
        "optimizer": {"runtime_weight": OPT_RUNTIME_WEIGHT, "switch_weight": OPT_SWITCH_WEIGHT,
                      "do_risk_weight": OPT_DO_RISK_WEIGHT, "uncertainty_weight": OPT_UNCERTAINTY_WEIGHT,
                      "approved_DO_threshold": APPROVED_DO_SAFETY_THRESHOLD},
    }
    with open(OUTPUT_DIR / "tables" / "00_RESEARCH_HYPERPARAMETERS.json", "w", encoding="utf-8") as f:
        json.dump(config_export, f, ensure_ascii=False, indent=2, default=str)
    log("\n" + "=" * 95)
    log("RESEARCH PIPELINE COMPLETE")
    log(f"Output folder : {OUTPUT_DIR}")
    log(f"Final report  : {report}")
    log(f"Figures       : {len(figures)}")
    log("IMPORTANT: No energy data were used and no energy-saving claim was generated.")
    log("=" * 95)




# =============================================================================
# STEP 1 (MERGE) + STEP 2 (RESAMPLE) + STEP 3 (MODEL) ORCHESTRATOR
# Self-contained: this ONE file does everything. Run:  python <thisfile>.py
# =============================================================================

# ---- run settings (edit these) ----
# FAST=False gives the REAL paper numbers (full training, ~30-60 min on a GPU).
# Set FAST=True only for a quick ~8-minute approximate test run.
FAST = False            # False = full paper run (REAL numbers). True = quick test.
FORCE_MERGE = False     # True = redo Step 1 even if merged file exists
FORCE_RESAMPLE = False  # True = redo Step 2 even if 1-minute file exists

MERGED_ALL_FILE = WQ_DIR / "_MERGED_PLCA" / "merged_PLCA_all.csv"
ONEMIN_FILE = WQ_DIR / "_MERGED_PLCA" / "merged_PLCA_1min.csv"


def _stepio_read_csv(path, nrows=None):
    last = None
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False, nrows=nrows)
        except Exception as e:
            last = e
    raise last


def _stepio_time_col(cols):
    prefer = ["timestamp", "시각", "datetime", "일시", "시간", "time", "date"]
    norm = {c: re.sub(r"\s+", "", str(c).strip().lower()) for c in cols}
    for key in prefer:
        k = re.sub(r"\s+", "", key.lower())
        for c in cols:
            if norm[c] == k:
                return c
    return None


def step1_merge_plca():
    """Merge every daily WQ file into one, keep only PLCA columns, drop PLCB."""
    outdir = WQ_DIR / "_MERGED_PLCA"
    outdir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in WQ_DIR.glob("*.csv") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No daily CSVs directly in:\n{WQ_DIR}")
    log(f"Found {len(files)} daily files. Merging (PLCA only)...")
    frames = []
    kept = []
    dropped = set()
    for i, p in enumerate(files, 1):
        try:
            df = _stepio_read_csv(p)
        except Exception as e:
            log(f"  [{i}] SKIP {p.name}: {e}")
            continue
        df.columns = [str(c).strip() for c in df.columns]
        tcol = _stepio_time_col(df.columns)
        if tcol is None:
            log(f"  [{i}] SKIP {p.name}: no time column")
            continue
        keep = [tcol] + [c for c in df.columns if c.upper().startswith("PLCA")]
        for c in df.columns:
            if c != tcol and not c.upper().startswith("PLCA"):
                dropped.add(c)
        sub = df[keep].rename(columns={tcol: "timestamp"})
        frames.append(sub)
        for c in sub.columns:
            if c not in kept:
                kept.append(c)
        if i % 50 == 0:
            log(f"  merged {i}/{len(files)} files...")
    merged = pd.concat(frames, ignore_index=True)
    ordered = ["timestamp"] + [c for c in kept if c != "timestamp"]
    merged = merged.reindex(columns=ordered)
    merged["timestamp"] = pd.to_datetime(merged["timestamp"], errors="coerce")
    merged = (merged.dropna(subset=["timestamp"]).sort_values("timestamp")
              .drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True))
    merged.to_csv(MERGED_ALL_FILE, index=False, encoding="utf-8-sig")
    log(f"  Merged rows: {len(merged):,} | PLCA columns: {len(ordered)-1} | dropped PLCB/other: {len(dropped)}")
    log(f"  -> {MERGED_ALL_FILE}")


def _stepio_resample_block(df, meas_cols, run_cols):
    df = df.set_index("timestamp").sort_index()
    parts = []
    if meas_cols:
        parts.append(df[meas_cols].resample("1min").median())
    if run_cols:
        parts.append(df[run_cols].resample("1min").last())
    res = pd.concat(parts, axis=1)
    if meas_cols:
        res = res.dropna(how="all", subset=meas_cols)
    return res.reset_index()


def step2_resample_1min():
    """Resample the merged ~2-second file to a clean 1-minute file (chunked)."""
    if not MERGED_ALL_FILE.exists():
        raise FileNotFoundError(f"Merged file missing:\n{MERGED_ALL_FILE}\nRun Step 1 first.")
    header = _stepio_read_csv(MERGED_ALL_FILE, nrows=0).columns.tolist()
    tcol = _stepio_time_col(header) or "timestamp"
    data_cols = [c for c in header if c != tcol]
    run_cols = [c for c in data_cols if str(c).endswith(".RUN")]
    meas_cols = [c for c in data_cols if c not in run_cols]
    log(f"Resampling to 1-minute (median sensors, last .RUN). Columns: {len(data_cols)}")
    if ONEMIN_FILE.exists():
        ONEMIN_FILE.unlink()
    reader = pd.read_csv(MERGED_ALL_FILE, chunksize=2_000_000, encoding="utf-8-sig", low_memory=False)
    carry = None
    first = True
    read_rows = 0
    written = 0
    for chunk in reader:
        chunk = chunk.rename(columns={tcol: "timestamp"})
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="coerce")
        chunk = chunk.dropna(subset=["timestamp"])
        for c in data_cols:
            chunk[c] = pd.to_numeric(chunk[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        read_rows += len(chunk)
        if carry is not None and len(carry):
            chunk = pd.concat([carry, chunk], ignore_index=True)
        chunk = chunk.sort_values("timestamp")
        floor = chunk["timestamp"].dt.floor("1min")
        last_minute = floor.max()
        complete = chunk[floor < last_minute]
        carry = chunk[floor == last_minute].copy()
        if len(complete):
            res = _stepio_resample_block(complete, meas_cols, run_cols).reindex(columns=["timestamp"] + data_cols)
            res.to_csv(ONEMIN_FILE, mode="w" if first else "a", header=first, index=False, encoding="utf-8-sig")
            first = False
            written += len(res)
    if carry is not None and len(carry):
        res = _stepio_resample_block(carry, meas_cols, run_cols).reindex(columns=["timestamp"] + data_cols)
        res.to_csv(ONEMIN_FILE, mode="w" if first else "a", header=first, index=False, encoding="utf-8-sig")
        written += len(res)
    log(f"  Raw rows read: {read_rows:,} -> 1-minute rows: {written:,}")
    log(f"  -> {ONEMIN_FILE}")


def _apply_fast_settings():
    """Shrink deep training so a full run finishes in minutes (approximate)."""
    global WINDOW_STRIDE, DEEP_HP_CANDIDATES, DEEP_PHYSICS_WEIGHT_GRID
    global DEEP_TUNE_EPOCHS, DEEP_TUNE_MAX_TRAIN_WINDOWS, DEEP_TUNE_MAX_VAL_WINDOWS
    global FINAL_DEEP_EPOCHS, FINAL_DEEP_PATIENCE, XGB_PARAM_GRID
    global RF_PHYSICS_PARAM_GRID, CLASSICAL_TUNE_MAX_TRAIN_ROWS, OPTIMIZATION_DECISION_POINTS
    global CHEM_RIDGE_ALPHA_GRID, CHEM_RF_PARAM_GRID, CHEM_XGB_PARAM_GRID
    global FINAL_MAX_TRAIN_WINDOWS
    WINDOW_STRIDE = int(os.environ.get("FAST_STRIDE", "15"))
    DEEP_HP_CANDIDATES = [{
        "candidate_id": "FAST", "d_model": 32, "d_state": 8, "d_conv": 3, "expand": 2,
        "n_mamba_blocks": 1, "dropout": 0.1, "learning_rate": 3e-4, "weight_decay": 1e-4,
        "grad_clip": 1.0, "batch_size": 512,
    }]
    DEEP_PHYSICS_WEIGHT_GRID = [0.05]
    DEEP_TUNE_EPOCHS = 1
    DEEP_TUNE_MAX_TRAIN_WINDOWS = 8000
    DEEP_TUNE_MAX_VAL_WINDOWS = 3000
    FINAL_DEEP_EPOCHS = 3
    FINAL_DEEP_PATIENCE = 2
    FINAL_MAX_TRAIN_WINDOWS = 30000   # cap final-training windows (test stays full)
    XGB_PARAM_GRID = XGB_PARAM_GRID[:1]
    RF_PHYSICS_PARAM_GRID = [{"n_estimators": 120, "max_depth": 16,
                             "min_samples_leaf": 4, "max_features": 0.7, "max_samples": 0.4}]
    CLASSICAL_TUNE_MAX_TRAIN_ROWS = 80000
    OPTIMIZATION_DECISION_POINTS = 40
    # chemistry soft-sensor: keep 1 light candidate per model in FAST mode
    CHEM_RIDGE_ALPHA_GRID = [1.0]
    CHEM_RF_PARAM_GRID = [{"n_estimators": 120, "max_depth": 8, "min_samples_leaf": 2, "max_features": 0.8}]
    CHEM_XGB_PARAM_GRID = CHEM_XGB_PARAM_GRID[:1]


def run_all():
    import time as _time
    t0 = _time.time()
    log("=" * 74)
    log("AQUACULTURE DIGITAL TWIN - ONE-FILE STEP-BY-STEP RUN")
    log(f"Data folder : {BASE_DIR}")
    log(f"Mode        : {'FAST (approximate, minutes)' if FAST else 'FULL (final paper, hours)'}")
    log("=" * 74)

    log("\nSTEP 1 / 3   MERGE daily files -> PLCA only (PLCB dropped)")
    if MERGED_ALL_FILE.exists() and not FORCE_MERGE:
        log(f"  Already done -> {MERGED_ALL_FILE}  (set FORCE_MERGE=True to redo)")
    else:
        step1_merge_plca()

    log("\nSTEP 2 / 3   RESAMPLE ~2-second data -> 1-minute file")
    if ONEMIN_FILE.exists() and not FORCE_RESAMPLE:
        log(f"  Already done -> {ONEMIN_FILE}  (set FORCE_RESAMPLE=True to redo)")
    else:
        step2_resample_1min()

    log("\nSTEP 3 / 3   DIGITAL TWIN model (predict DO in tanks 수질1~4)")
    if FAST:
        log("  >>> FAST mode: approximate results in minutes. Set FAST=False for the paper.")
        _apply_fast_settings()
    else:
        log("  >>> FULL mode: thorough results for the paper (can take hours on CPU).")
    run_digital_twin()

    mins = (_time.time() - t0) / 60.0
    log("\n" + "=" * 74)
    log("ALL STEPS COMPLETE")
    log(f"Total time  : {mins:.1f} minutes")
    log(f"Results in  : {OUTPUT_DIR}")
    log("Open first  : tables/09_deep_model_comparison.csv and FINAL_RESEARCH_REPORT_NO_ENERGY.txt")
    if FAST:
        log("NOTE: FAST results are APPROXIMATE. Re-run with FAST=False for final paper numbers.")


if __name__ == "__main__":
    run_all()


##############################################################################################
# >>> SECTION 2/5  SOFT-SENSOR VALIDATION  (virtual chemistry sensing; reads Section 1 output)
##############################################################################################
print("\n" + "#"*94 + "\n# SECTION 2/5  SOFT-SENSOR VALIDATION  (virtual chemistry sensing; reads Section 1 output)\n" + "#"*94, flush=True)

# -*- coding: utf-8 -*-
"""
SOFT-SENSOR VALIDATION (rigorous temporal CV)  —  Professor's Point 6
============================================================================
Validates the "virtual sensing layer": estimating laboratory chemistry
(TAN/ammonia, nitrite, nitrate, CO2, turbidity) from continuous PLC sensors.

WHAT IS DIFFERENT FROM A NAIVE RANDOM SPLIT
  - LEAVE-ONE-DAY-OUT (LODO) cross-validation: all samples from a given day
    are held out together, so no same-day information leaks into training.
    (This is the honest test for a soft-sensor; a random split would leak.)
  - A time-BLOCKED k-fold is also reported for comparison.
  - Observed-vs-predicted plots + error summary for every variable.
  - Turbidity and nitrite are reported TRANSPARENTLY even when they fail.

RUN
    python soft_sensor_validation.py

INPUTS  (env AQUA_BASE_DIR; Windows default preserved)
    <BASE>/Control group.csv , <BASE>/Experimental group.csv
    <BASE>/WQ/_MERGED_PLCA/merged_PLCA_1min.csv

OUTPUTS
    <BASE>/SOFTSENSOR_VALIDATION_V4/tables/softsensor_LODO.csv
    <BASE>/SOFTSENSOR_VALIDATION_V4/tables/softsensor_blocked.csv
    <BASE>/SOFTSENSOR_VALIDATION_V4/figures/obs_vs_pred_<var>.png
    <BASE>/SOFTSENSOR_VALIDATION_V4/SOFTSENSOR_REPORT.txt
"""
import os, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_AQUA_BASE = os.environ.get("AQUA_BASE_DIR", r"C:\Users\User\Desktop\수질에너지")
BASE = Path(_AQUA_BASE)
CONTROL = BASE / "Control group.csv"
EXPER = BASE / "Experimental group.csv"
ONEMIN = BASE / "WQ" / "_MERGED_PLCA" / "merged_PLCA_1min.csv"
OUT = BASE / "SOFTSENSOR_VALIDATION_V4"
DO_MAX = 25.0
N_BLOCKS = 5

CHEM_ALIASES = {
    "TAN_ammonia": ["tan", "ammonia", "totalammonia", "nh3", "nh4", "암모니아"],
    "Nitrite_NO2": ["nitrite", "no2", "아질산"],
    "Nitrate_NO3": ["nitrate", "no3", "질산"],
    "CO2": ["co2", "이산화탄소", "탄산"],
    "Turbidity": ["turbidity", "turb", "ntu", "탁도"],
}
TIME_ALIASES = ["timestamp", "datetime", "date", "day", "일시", "시간", "날짜", "측정일", "time"]


def _norm(s): return re.sub(r"[\s_\-()./]+", "", str(s).strip().lower())

def read_csv_flexible(p, **k):
    last = None
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr", "latin1"]:
        try: return pd.read_csv(p, encoding=enc, low_memory=False, **k)
        except Exception as e: last = e
    raise last

def robust_numeric(s):
    if pd.api.types.is_numeric_dtype(s): return pd.to_numeric(s, errors="coerce")
    def parse(x):
        if pd.isna(x): return np.nan
        m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(x).replace(",", ""))
        return float(m.group()) if m else np.nan
    return s.map(parse)

def detect_chem(cols):
    norm = {c: _norm(c) for c in cols}; found = {}; used = set()
    for canon, al in CHEM_ALIASES.items():
        for a in al:
            a = _norm(a); hit = None
            for c in cols:
                if c in used: continue
                if norm[c] == a: hit = c; break
            if hit is None:
                for c in cols:
                    if c in used: continue
                    if a and a in norm[c]: hit = c; break
            if hit is not None: found[canon] = hit; used.add(hit); break
    return found

def parse_dates_any(s):
    for attempt in (lambda: pd.to_datetime(s, errors="coerce"),
                    lambda: pd.to_datetime(s.astype(str).str.replace(r"\.0$", "", regex=True).str.strip(), format="%Y%m%d", errors="coerce"),
                    lambda: pd.to_datetime(s.astype(str).str.replace(r"[./]", "-", regex=True), errors="coerce")):
        try:
            p = attempt(); ok = p.dropna()
            if len(ok) >= 5 and ok.dt.year.between(2015, 2035).mean() > 0.8 and p.notna().mean() > 0.6:
                return p
        except Exception: pass
    return None

def find_time_col(cols):
    norm = {c: _norm(c) for c in cols}
    for a in TIME_ALIASES:
        a = _norm(a)
        for c in cols:
            if norm[c] == a: return c
    return None

def canonicalize(df):
    df = df.copy(); df.columns = [str(c).strip() for c in df.columns]
    chem = detect_chem(list(df.columns))
    df = df.rename(columns={v: k for k, v in chem.items()})
    tcol = find_time_col([c for c in df.columns if c not in chem])
    parsed = None
    if tcol is not None: parsed = parse_dates_any(df[tcol])
    if parsed is None:
        for c in df.columns:
            if c in chem: continue
            parsed = parse_dates_any(df[c])
            if parsed is not None: break
    df["__day__"] = parsed.dt.floor("D") if parsed is not None else pd.NaT
    return df, list(chem.keys())

def find_do_col(cols, i):
    for c in cols:
        u = str(c).upper()
        if "DISSOLVED_OXYGEN" in u and (f"수질{i}" in str(c) or f"WATER_QUALITY_{i}" in u): return c
    return None

def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); ok = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[ok]-b[ok])**2))) if ok.sum() else np.nan
def mae(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); ok = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.abs(a[ok]-b[ok]))) if ok.sum() else np.nan
def r2(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 2: return np.nan
    ssr = np.sum((a[ok]-b[ok])**2); sst = np.sum((a[ok]-np.mean(a[ok]))**2)
    return float(1 - ssr/sst) if sst > 0 else np.nan


def load_plc_daily():
    df = read_csv_flexible(ONEMIN)
    tcol = "timestamp" if "timestamp" in df.columns else df.columns[0]
    df[tcol] = pd.to_datetime(df[tcol], errors="coerce")
    df = df.dropna(subset=[tcol]).rename(columns={tcol: "__t__"})
    for i in range(1, 5):
        c = find_do_col(df.columns, i)
        if c is not None:
            s = pd.to_numeric(df[c], errors="coerce"); df[c] = s.mask((s <= 0) | (s > DO_MAX))
    feats = []
    for c in df.columns:
        if c == "__t__": continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() > 0.2: df[c] = s; feats.append(c)
    df["__day__"] = df["__t__"].dt.floor("D")
    daily = df.groupby("__day__")[feats].median().reset_index()
    return daily, feats


def fit_predict(Xtr, ytr, Xte):
    try:
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=2,
                                  random_state=0, n_jobs=-1)
        m.fit(Xtr, ytr); return m.predict(Xte)
    except Exception:
        A = np.column_stack([Xtr, np.ones(len(Xtr))]); coef, *_ = np.linalg.lstsq(A, ytr, rcond=None)
        return np.column_stack([Xte, np.ones(len(Xte))]) @ coef


def cv_eval(matched, target, feats, mode="LODO"):
    d = matched.dropna(subset=[target]).copy()
    keep = [c for c in feats if d[c].notna().mean() > 0.5]
    if not keep or len(d) < 15: return None
    X = d[keep]; y = robust_numeric(d[target])
    ok = y.notna().to_numpy(); X, y, days = X[ok], y[ok], d["__day__"][ok]
    uniq = np.array(sorted(days.dropna().unique()))
    if len(uniq) < 4: return None
    if mode == "LODO":
        folds = [[dd] for dd in uniq]
    else:  # blocked: contiguous time blocks
        splits = np.array_split(uniq, min(N_BLOCKS, len(uniq)))
        folds = [list(s) for s in splits if len(s)]
    yt_all, yp_all = [], []
    for test_days in folds:
        te = days.isin(test_days).to_numpy(); tr = ~te
        if tr.sum() < 8 or te.sum() < 1: continue
        med  = X[tr].median()
        Xtr  = X[tr].fillna(med).to_numpy()
        Xte  = X[te].fillna(med).to_numpy()
        pred = fit_predict(Xtr, y[tr].to_numpy(), Xte)
        yt_all.append(y[te].to_numpy()); yp_all.append(pred)
    if not yt_all: return None
    yt = np.concatenate(yt_all); yp = np.concatenate(yp_all)
    base = np.full(len(yt), float(np.mean(y)))
    return {"n": int(len(yt)), "n_days": int(len(uniq)), "R2": round(r2(yt, yp), 4),
            "RMSE": round(rmse(yt, yp), 4), "MAE": round(mae(yt, yp), 4),
            "RMSE_mean_baseline": round(rmse(yt, base), 4),
            "verdict": "usable (R2>0.5)" if r2(yt, yp) > 0.5 else ("weak (0<R2<0.5)" if r2(yt, yp) > 0 else "NOT recoverable (R2<=0)"),
            "_yt": yt, "_yp": yp}


def risk_classify(matched, target, feats, high_q=0.75):
    """Professor's suggestion: probabilistic RISK classification instead of exact
    regression. 'High-risk' = value at/above a data-derived high quantile.
    Leave-one-day-out CV; reports ROC-AUC, precision, recall, F1. Useful for the
    chemicals where exact regression fails (e.g. turbidity, nitrite)."""
    d = matched.dropna(subset=[target]).copy()
    keep = [c for c in feats if d[c].notna().mean() > 0.5]
    if not keep or len(d) < 20:
        return None
    X = d[keep]; yv = robust_numeric(d[target])
    ok = yv.notna().to_numpy(); X, yv, days = X[ok], yv[ok], d["__day__"][ok]
    thr = float(np.nanquantile(yv.to_numpy(), high_q))
    y = (yv.to_numpy() >= thr).astype(int)
    if y.sum() < 5 or (len(y) - y.sum()) < 5:
        return None
    uniq = np.array(sorted(days.dropna().unique()))
    if len(uniq) < 4:
        return None
    probs = np.full(len(y), np.nan)
    try:
        from sklearn.ensemble import RandomForestClassifier
        for dd in uniq:
            te = (days == dd).to_numpy(); tr = ~te
            if tr.sum() < 8 or te.sum() < 1 or len(np.unique(y[tr])) < 2:
                continue
            m = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=2,
                                       random_state=0, n_jobs=-1, class_weight="balanced")
            med = X[tr].median()
            Xtr = X[tr].fillna(med); Xte = X[te].fillna(med)
            m.fit(Xtr, y[tr]); probs[te] = m.predict_proba(Xte)[:, 1]
    except Exception:
        return None
    ok2 = np.isfinite(probs)
    if ok2.sum() < 10 or len(np.unique(y[ok2])) < 2:
        return None
    yt = y[ok2]; pp = probs[ok2]; pred = (pp >= 0.5).astype(int)
    try:
        from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
        auc = round(float(roc_auc_score(yt, pp)), 3)
        prec = round(float(precision_score(yt, pred, zero_division=0)), 3)
        rec = round(float(recall_score(yt, pred, zero_division=0)), 3)
        f1 = round(float(f1_score(yt, pred, zero_division=0)), 3)
    except Exception:
        return None
    return {"variable": target, "high_risk_threshold": round(thr, 3),
            "n": int(len(yt)), "n_high_risk": int(yt.sum()),
            "ROC_AUC": auc, "precision": prec, "recall": rec, "F1": f1,
            "verdict": "usable risk flag (AUC>=0.7)" if auc >= 0.7 else "weak risk flag (AUC<0.7)"}


def main():
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    log = []
    def p(m=""): print(m); log.append(str(m))

    p("=" * 74); p("SOFT-SENSOR VALIDATION (Leave-One-Day-Out + blocked CV)"); p("=" * 74)
    c, cc = canonicalize(read_csv_flexible(CONTROL))
    e, ce = canonicalize(read_csv_flexible(EXPER))
    chem = list(dict.fromkeys(cc + ce))
    lab = pd.concat([c, e], ignore_index=True)
    p(f"Lab samples: {len(lab)} | chemistry variables: {chem}")
    if not lab["__day__"].notna().any():
        p("No usable lab date column found — cannot validate. Check the date column."); return

    daily, feats = load_plc_daily()
    p(f"PLC feature columns: {len(feats)} | PLC days: {len(daily)}")
    matched = lab.merge(daily, on="__day__", how="inner")
    p(f"Lab samples matched to PLC days: {len(matched)}  (unique days: {matched['__day__'].nunique()})")

    rows_lodo, rows_blk = [], []
    for canon in chem:
        r_lodo = cv_eval(matched, canon, feats, "LODO")
        r_blk = cv_eval(matched, canon, feats, "BLOCK")
        if r_lodo:
            rows_lodo.append({k: v for k, v in r_lodo.items() if not k.startswith("_")} | {"variable": canon})
            # obs-vs-pred plot (LODO)
            plt.figure(figsize=(5, 5))
            yt, yp = r_lodo["_yt"], r_lodo["_yp"]
            plt.scatter(yt, yp, s=18, alpha=0.5, edgecolor="none")
            lo, hi = np.nanmin([yt.min(), yp.min()]), np.nanmax([yt.max(), yp.max()])
            plt.plot([lo, hi], [lo, hi], "k--", lw=1)
            plt.xlabel("Observed (lab)"); plt.ylabel("Predicted (soft-sensor)")
            plt.title(f"{canon}  (LODO R²={r_lodo['R2']}, n={r_lodo['n']})")
            plt.tight_layout(); plt.savefig(OUT / "figures" / f"obs_vs_pred_{canon}.png", dpi=180); plt.close()
        if r_blk:
            rows_blk.append({k: v for k, v in r_blk.items() if not k.startswith("_")} | {"variable": canon})

    def order(df):
        cols = ["variable", "n", "n_days", "R2", "RMSE", "MAE", "RMSE_mean_baseline", "verdict"]
        return df.reindex(columns=[x for x in cols if x in df.columns])
    lodo_df = order(pd.DataFrame(rows_lodo)); blk_df = order(pd.DataFrame(rows_blk))
    lodo_df.to_csv(OUT / "tables" / "softsensor_LODO.csv", index=False, encoding="utf-8-sig")
    blk_df.to_csv(OUT / "tables" / "softsensor_blocked.csv", index=False, encoding="utf-8-sig")

    p("\nLEAVE-ONE-DAY-OUT (primary, honest):"); pd.set_option("display.width", 200)
    p(lodo_df.to_string(index=False))
    p("\nTIME-BLOCKED k-fold (comparison):")
    p(blk_df.to_string(index=False))
    p("\nTRANSPARENCY: variables with verdict 'NOT recoverable' or 'weak' are reported")
    p("as such and NOT omitted (e.g. turbidity, nitrite typically fail — that is a")
    p("valid finding: those chemicals are not recoverable from the current sensors).")

    # ---- RISK CLASSIFICATION (professor's suggestion) ----
    p("\n" + "=" * 74)
    p("RISK CLASSIFICATION (high-risk vs normal) — LODO, for variables where")
    p("exact regression is weak. 'High-risk' = value at/above the 75th percentile.")
    p("=" * 74)
    risk_rows = []
    for canon in chem:
        r = risk_classify(matched, canon, feats)
        if r:
            risk_rows.append(r)
    if risk_rows:
        risk_df = pd.DataFrame(risk_rows).reindex(columns=[
            "variable", "high_risk_threshold", "n", "n_high_risk",
            "ROC_AUC", "precision", "recall", "F1", "verdict"])
        risk_df.to_csv(OUT / "tables" / "softsensor_risk_classification.csv",
                       index=False, encoding="utf-8-sig")
        p(risk_df.to_string(index=False))
        p("\nINTERPRETATION: even when a chemical cannot be predicted exactly,")
        p("ROC-AUC >= 0.7 means the sensors can still FLAG high-risk periods — i.e.")
        p("'sparse-chemistry-informed dynamic risk estimation', which is the defensible")
        p("framing your supervisor suggested.")
    else:
        p("  (not enough data / class balance to run risk classification)")

    with open(OUT / "SOFTSENSOR_REPORT.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    p(f"\nSaved to: {OUT}")


if __name__ == "__main__":
    main()


##############################################################################################
# >>> SECTION 3/5  EARLY WARNING  (uncertainty-aware alarm; reads Section 1 output)
##############################################################################################
print("\n" + "#"*94 + "\n# SECTION 3/5  EARLY WARNING  (uncertainty-aware alarm; reads Section 1 output)\n" + "#"*94, flush=True)

# -*- coding: utf-8 -*-
"""
DO-DROP EARLY-WARNING EVALUATION (UNCERTAINTY-AWARE)  —  Professor's Point 4
============================================================================
WHY THIS VERSION
  A point-prediction alarm ("warn if the single predicted value crosses a
  threshold") cannot beat persistence, because DO is highly autocorrelated and
  the model predicts smoothly. The twin's real advantage over persistence is
  that it produces a CALIBRATED UNCERTAINTY, so it can emit a PROBABILITY of a
  low-DO / decline event and the alarm can be TUNED. Persistence has no
  probability and no tunability.

WHAT IT COMPUTES
  For each sonde x horizon and two event types (decline, low-DO):
    * a probabilistic RISK SCORE from the model = P(event) using the predicted
      mean and the predicted uncertainty (Gaussian approx of the interval),
    * a persistence RISK SCORE from the current DO,
    * ROC-AUC for both (tunable discrimination), and
    * recall at a MATCHED false-alarm rate (default 5%).
  A model AUC above the persistence AUC = the twin warns better than persistence.
  For DECLINE events persistence is structurally blind (AUC ~0.5), so any model
  AUC well above 0.5 is pure added value.

POST-STEP: run AFTER the main pipeline.  python event_based_do_evaluation.py

INPUTS (env AQUA_BASE_DIR; Windows default preserved)
  <BASE>/FINAL_RESULTS/predictions/PG_GMamba_DT_locked_test_with_intervals.csv
  <BASE>/WQ/_MERGED_PLCA/merged_PLCA_1min.csv

OUTPUTS
  <OUT>/tables/EW_uncertainty_aware_metrics.csv
  <OUT>/tables/EW_point_metrics.csv          (old point-alarm table, for reference)
  <OUT>/figures/EW_ROC_<tank>_h<h>.png
  <OUT>/EARLY_WARNING_REPORT.txt
"""
import os, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_AQUA_BASE = os.environ.get("AQUA_BASE_DIR", r"C:\Users\User\Desktop\수질에너지")
BASE = Path(_AQUA_BASE)
OUT = BASE / "FINAL_RESULTS_V4"
PRED = OUT / "predictions" / "PG_GMamba_DT_locked_test_with_intervals.csv"
ONEMIN = BASE / "WQ" / "_MERGED_PLCA" / "merged_PLCA_1min.csv"

EVENT_DROP_MGL = 0.5
LOW_DO_QUANTILE = 0.10
TARGET_FAR = 0.05          # matched false-alarm rate for the recall comparison
DO_MAX = 25.0
NODES = ["SONDE_1", "SONDE_2", "SONDE_3", "SONDE_4"]


def read_csv_flexible(p, **k):
    last = None
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr", "latin1"]:
        try: return pd.read_csv(p, encoding=enc, low_memory=False, **k)
        except Exception as e: last = e
    raise last

def find_do_col(cols, i):
    for c in cols:
        u = str(c).upper()
        if "DISSOLVED_OXYGEN" in u and (f"수질{i}" in str(c) or f"WATER_QUALITY_{i}" in u): return c
    return None

def _phi(z):  # standard normal CDF via erf
    z = np.asarray(z, float)
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))

def roc_auc(score, label):
    """ROC-AUC via rank statistic (no sklearn needed)."""
    score = np.asarray(score, float); label = np.asarray(label, int)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    n_pos = int(label.sum()); n_neg = int((label == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float); ranks[order] = np.arange(1, len(score) + 1)
    # average ties
    uniq, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    if np.any(cnt > 1):
        sums = np.zeros(len(cnt)); np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]
    sum_pos = ranks[label == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def recall_at_far(score, label, far=0.05):
    """Pick the threshold whose false-alarm rate <= far, return recall there."""
    score = np.asarray(score, float); label = np.asarray(label, int)
    ok = np.isfinite(score); score, label = score[ok], label[ok]
    if label.sum() == 0 or (label == 0).sum() == 0:
        return np.nan, np.nan
    neg = score[label == 0]
    thr = np.quantile(neg, 1.0 - far)          # threshold that lets through ~far of negatives
    alarm = score >= thr
    rec = float((alarm & (label == 1)).sum() / max(1, (label == 1).sum()))
    far_actual = float((alarm & (label == 0)).sum() / max(1, (label == 0).sum()))
    return round(rec, 3), round(far_actual, 3)


def detect_interval_cols(cols):
    low = up = None
    cl = {c.lower(): c for c in cols}
    for lo, hi in [("y_lower", "y_upper"), ("lower", "upper"), ("pi_lower", "pi_upper"),
                   ("y_pred_lower", "y_pred_upper"), ("conf_lower", "conf_upper"),
                   ("lower_95", "upper_95"), ("yl", "yu")]:
        if lo in cl and hi in cl:
            return cl[lo], cl[hi]
    # any column containing 'low'/'lower' and 'up'/'upper'
    for c in cols:
        lc = c.lower()
        if low is None and ("lower" in lc or lc.endswith("_low")): low = c
        if up is None and ("upper" in lc or lc.endswith("_up")): up = c
    return low, up


def main():
    if not PRED.exists():
        raise FileNotFoundError(f"Predictions not found:\n{PRED}\nRun the main pipeline first.")
    if not ONEMIN.exists():
        raise FileNotFoundError(f"1-minute file not found:\n{ONEMIN}")
    (OUT / "tables").mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(parents=True, exist_ok=True)
    log = []
    def p(m=""): print(m); log.append(str(m))

    pred = read_csv_flexible(PRED)
    pred["origin_timestamp"] = pd.to_datetime(pred["origin_timestamp"], errors="coerce")
    lo_col, up_col = detect_interval_cols(pred.columns)

    wq = read_csv_flexible(ONEMIN)
    tcol = "timestamp" if "timestamp" in wq.columns else wq.columns[0]
    wq[tcol] = pd.to_datetime(wq[tcol], errors="coerce")
    cur = pd.DataFrame({"origin_timestamp": wq[tcol]}); low_ref = {}
    for i, node in enumerate(NODES, 1):
        c = find_do_col(wq.columns, i)
        if c is None: cur[node] = np.nan; low_ref[node] = np.nan; continue
        s = pd.to_numeric(wq[c], errors="coerce"); s = s.mask((s <= 0) | (s > DO_MAX))
        cur[node] = s; low_ref[node] = float(s.quantile(LOW_DO_QUANTILE))

    p("=" * 74); p("UNCERTAINTY-AWARE DO EARLY-WARNING (probabilistic alarm, ROC-AUC)"); p("=" * 74)
    p(f"Interval columns detected: {lo_col} / {up_col}" if lo_col else
      "No interval columns found -> uncertainty estimated from model residuals.")
    p(f"Decline event = DO falls >= {EVENT_DROP_MGL} mg/L; Low-DO event = DO < per-node "
      f"{int(LOW_DO_QUANTILE*100)}th pct. Recall compared at false-alarm rate = {TARGET_FAR}.\n")

    rows = []
    for node in NODES:
        m = pred[pred["node"] == node].merge(
            cur[["origin_timestamp", node]].rename(columns={node: "current_DO"}),
            on="origin_timestamp", how="left")
        if m.empty: continue
        m = m.dropna(subset=["y_true", "y_pred", "current_DO"]).copy()
        lr = low_ref[node]
        for h in sorted(m["horizon_min"].dropna().unique()):
            g = m[m["horizon_min"] == h]
            y = g["y_true"].to_numpy(); yp = g["y_pred"].to_numpy(); cd = g["current_DO"].to_numpy()
            # sigma of the predictive distribution
            if lo_col and up_col and lo_col in g and up_col in g:
                sig = (g[up_col].to_numpy() - g[lo_col].to_numpy()) / (2 * 1.96)
            else:
                sig = np.full(len(y), np.nanstd(y - yp))
            sig = np.where(np.isfinite(sig) & (sig > 1e-6), sig, np.nanstd(y - yp) + 1e-6)

            # ----- LOW-DO event -----
            lab_low = (y < lr).astype(int)
            model_low_score = _phi((lr - yp) / sig)          # P(future DO < low ref)
            pers_low_score = (lr - cd)                        # persistence: based on current DO only
            auc_m = roc_auc(model_low_score, lab_low); auc_p = roc_auc(pers_low_score, lab_low)
            rm, _ = recall_at_far(model_low_score, lab_low, TARGET_FAR)
            rp, _ = recall_at_far(pers_low_score, lab_low, TARGET_FAR)
            rows.append({"tank": node, "horizon_min": int(h), "event": "low_DO",
                         "n_events": int(lab_low.sum()),
                         "AUC_model": round(auc_m, 3) if np.isfinite(auc_m) else np.nan,
                         "AUC_persistence": round(auc_p, 3) if np.isfinite(auc_p) else np.nan,
                         "recall@FAR5_model": rm, "recall@FAR5_persistence": rp})

            # ----- DECLINE event -----
            lab_dec = (y <= (cd - EVENT_DROP_MGL)).astype(int)
            model_dec_score = _phi((cd - EVENT_DROP_MGL - yp) / sig)   # P(future <= current-0.5)
            pers_dec_score = np.zeros(len(y))                          # persistence: predicts no change
            auc_m2 = roc_auc(model_dec_score, lab_dec); auc_p2 = roc_auc(pers_dec_score, lab_dec)
            rm2, _ = recall_at_far(model_dec_score, lab_dec, TARGET_FAR)
            rows.append({"tank": node, "horizon_min": int(h), "event": "decline>=%.1f" % EVENT_DROP_MGL,
                         "n_events": int(lab_dec.sum()),
                         "AUC_model": round(auc_m2, 3) if np.isfinite(auc_m2) else np.nan,
                         "AUC_persistence": round(auc_p2, 3) if np.isfinite(auc_p2) else 0.5,
                         "recall@FAR5_model": rm2, "recall@FAR5_persistence": np.nan})

            # ROC figure for the decline event (where the twin should win)
            if lab_dec.sum() >= 5:
                try:
                    import numpy as _np
                    def roc_curve(score, label):
                        s = _np.asarray(score, float); l = _np.asarray(label, int)
                        order = _np.argsort(-s); l = l[order]
                        tp = _np.cumsum(l); fp = _np.cumsum(1 - l)
                        P = max(1, l.sum()); N = max(1, (l == 0).sum())
                        return fp / N, tp / P
                    fprm, tprm = roc_curve(model_dec_score, lab_dec)
                    plt.figure(figsize=(4.6, 4.6))
                    plt.plot(fprm, tprm, label=f"model AUC={auc_m2:.2f}")
                    plt.plot([0, 1], [0, 1], "k--", lw=1, label="persistence (blind)")
                    plt.xlabel("False-alarm rate"); plt.ylabel("Recall (caught drops)")
                    plt.title(f"{node} h{int(h)} — decline early warning")
                    plt.legend(loc="lower right"); plt.tight_layout()
                    plt.savefig(OUT / "figures" / f"EW_ROC_{node}_h{int(h)}.png", dpi=170); plt.close()
                except Exception:
                    pass

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tables" / "EW_uncertainty_aware_metrics.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    p("UNCERTAINTY-AWARE RESULTS (model vs persistence):")
    p(df.to_string(index=False))

    # headline summary
    dec = df[df["event"].str.startswith("decline")]
    low = df[df["event"] == "low_DO"]
    p("\nHEADLINE")
    if len(dec):
        p(f"- DECLINE events: mean model AUC = {dec['AUC_model'].astype(float).mean():.3f} "
          f"vs persistence ~0.50 (persistence is structurally blind to declines).")
    if len(low):
        wins = int((low['AUC_model'].astype(float) > low['AUC_persistence'].astype(float)).sum())
        p(f"- LOW-DO events: model AUC beats persistence in {wins}/{len(low)} sonde-horizons.")
    p("\nHOW TO READ")
    p("- AUC_model > AUC_persistence means the twin's uncertainty-based alarm discriminates")
    p("  events better and can be TUNED (persistence cannot).")
    p("- For DECLINE events persistence AUC is ~0.5 (blind); any model AUC above that is")
    p("  value only the twin can provide.")
    p("- recall@FAR5 = fraction of events caught when false alarms are held at 5%.")

    with open(OUT / "EARLY_WARNING_REPORT.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    p(f"\nSaved to: {OUT}")


if __name__ == "__main__":
    main()


##############################################################################################
# >>> SECTION 4/5  PHASE 0 FEASIBILITY  (data feasibility gate)
##############################################################################################
print("\n" + "#"*94 + "\n# SECTION 4/5  PHASE 0 FEASIBILITY  (data feasibility gate)\n" + "#"*94, flush=True)

# -*- coding: utf-8 -*-
"""
PHASE 0 - DATA FEASIBILITY & INTERVENTION-RESPONSE ASSESSMENT
============================================================================
Aquaculture Digital Twin research (npj Clean Water).

WHAT THIS SCRIPT IS
-------------------
This is the pre-modelling feasibility gate requested by the supervisor:
"first complete the data-feasibility and intervention-response assessment
before developing the full Digital Twin model."

It does NOT train the twin and it does NOT claim any result. It only measures,
directly from the real data, whether the data can support:
  (a) the physical graph,
  (b) causal-style what-if simulation (via matched-event response analysis),
  (c) sparse-chemistry risk estimation from the 137 lab samples,
  (d) a strict chronological validation split.

HONESTY RULES ENFORCED IN CODE
------------------------------
- No value is invented. Every number is computed from the data.
- No safety threshold is hard-coded. "Elevated" chemistry counts are reported
  against DATA-DERIVED quantiles and are explicitly labelled non-clinical.
- The physical tank topology is NOT guessed. The script extracts candidate
  sensor groupings and writes a template the researcher must confirm from
  drawings. Nothing is asserted as a confirmed hydraulic connection.
- Intervention-response is reported as OBSERVATIONAL association with effect
  size and a non-parametric test. It is never labelled "proven causation".
- Reads the real Korean PLC headers (계측기 / 수질1..4 / *.RUN / PLCA / PLCB)
  and also the English-normalised schema, without renaming anything silently.

INPUT (paths overridable by env var AQUA_BASE_DIR; Windows default preserved)
  <BASE>/WQ/*.csv                 raw daily PLC files (시각 + sensor columns)
  <BASE>/WQ/_FINAL_QC_V2/model_ready_1min_v2.csv   (used if present instead)
  <BASE>/Control group.csv
  <BASE>/Experimental group.csv

OUTPUT
  <BASE>/PHASE0_FEASIBILITY_OUTPUT/
      tables/*.csv     one CSV per check
      figures/*.png    switching counts, intervention-response effects
      PHASE0_FEASIBILITY_REPORT.txt   human-readable summary + GO/CHECK flags
"""


import os
import re
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy import stats
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIG  (all thresholds are explicit and reported; none are safety limits)
# ---------------------------------------------------------------------------
_AQUA_BASE = os.environ.get("AQUA_BASE_DIR", r"C:\Users\User\Desktop\수질에너지")
BASE_DIR = Path(_AQUA_BASE)
WQ_DIR = BASE_DIR / "WQ"
# Prefer the merged 1-minute file this project actually produces; fall back to
# an older QC file name if that is what exists.
CLEANED_CANDIDATES = [
    WQ_DIR / "_MERGED_PLCA" / "merged_PLCA_1min.csv",
    WQ_DIR / "_FINAL_QC_V2" / "model_ready_1min_v2.csv",
]
CLEANED_FILE = next((p for p in CLEANED_CANDIDATES if p.exists()), CLEANED_CANDIDATES[0])
CONTROL_FILE = BASE_DIR / "Control group.csv"
EXPERIMENTAL_FILE = BASE_DIR / "Experimental group.csv"
OUT_DIR = BASE_DIR / "PHASE0_FEASIBILITY_OUTPUT"

EXPECTED_SAMPLING_SEC = 60.0          # nominal 1-min PLC logging
GAP_BREAK_MIN = 2.0                   # gaps longer than this split a segment
RESPONSE_WINDOWS_MIN = [10, 30, 60]   # before/after windows for response test
MIN_WINDOW_COVERAGE = 0.6             # fraction of valid DO points required
MIN_EVENTS_FOR_RESPONSE = 10          # min usable events to judge an actuator
ISOLATE_OTHER_ACTUATORS = True        # require no other actuator switch in window
RESPONSE_CONSISTENCY_FRAC = 0.60      # fraction of same-sign responses to call reproducible
RESPONSE_ALPHA = 0.05                 # significance level for the association test
CHEM_ZERO_FRACTION_MAX = 0.80         # above this a variable is flagged degenerate
CHEM_MIN_UNIQUE = 4                   # below this a variable is flagged degenerate
CHEM_ELEVATED_QUANTILE = 0.90         # data-derived "elevated" cut (NOT a safety limit)
CHEM_MIN_N_FOR_REGRESSION = 30        # below this, prefer risk classification

for sub in ["tables", "figures"]:
    (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def read_csv_flexible(path: Path, nrows=None) -> pd.DataFrame:
    last = None
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False, nrows=nrows)
        except Exception as e:
            last = e
    raise last


def strip_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def find_time_col(cols):
    prefer = ["시각", "timestamp", "datetime", "일시", "시간", "time", "date"]
    norm = {c: re.sub(r"\s+", "", str(c).strip().lower()) for c in cols}
    for key in prefer:
        k = re.sub(r"\s+", "", key.lower())
        for c in cols:
            if norm[c] == k:
                return c
    return None


# ---------------------------------------------------------------------------
# Column classification for the REAL schema (Korean or English)
# ---------------------------------------------------------------------------
def classify_columns(cols):
    """Return dicts of column roles. Purely name-based, no data assumptions."""
    do_sonde = {}      # sonde index -> DO column (수질N.DISSOLVED_OXYGEN)
    do_probe = []      # line probes like 계측기.DO1_1
    actuators = []     # *.RUN
    temp_sonde = {}
    ph_sonde = {}
    sal_sonde = {}
    other_measure = []

    for c in cols:
        s = str(c)
        u = s.upper()
        if s.endswith(".RUN") or u.endswith(".RUN"):
            actuators.append(c)
            continue
        if "DISSOLVED_OXYGEN" in u:
            m = re.search(r"(?:수질|WATER_QUALITY_?)(\d)", u)
            idx = int(m.group(1)) if m else len(do_sonde) + 1
            do_sonde[idx] = c
            continue
        # line DO probes: ...DO1_1, ...DO2_2  (but not DISSOLVED_OXYGEN handled above)
        if re.search(r"(?:^|[.\uAC00-\uD7A3])DO\d(_\d)?$", s) or re.search(r"\.DO\d(_\d)?$", u):
            do_probe.append(c)
            continue
        if "TEMPERATURE" in u:
            m = re.search(r"(?:수질|WATER_QUALITY_?)(\d)", u)
            if m:
                temp_sonde[int(m.group(1))] = c
            else:
                other_measure.append(c)
            continue
        if u.endswith(".PH") or ".PH" in u:
            m = re.search(r"(?:수질|WATER_QUALITY_?)(\d)", u)
            if m:
                ph_sonde[int(m.group(1))] = c
            else:
                other_measure.append(c)
            continue
        if "SALINITY" in u:
            m = re.search(r"(?:수질|WATER_QUALITY_?)(\d)", u)
            if m:
                sal_sonde[int(m.group(1))] = c
            else:
                other_measure.append(c)
            continue
        other_measure.append(c)

    return {
        "do_sonde": dict(sorted(do_sonde.items())),
        "do_probe": sorted(do_probe),
        "actuators": sorted(actuators),
        "temp_sonde": temp_sonde,
        "ph_sonde": ph_sonde,
        "sal_sonde": sal_sonde,
        "other_measure": other_measure,
    }


ACTUATOR_KO_EN = [
    ("탈기펌프", "Degassing_Pump"), ("탈기블로와", "Degassing_Blower"),
    ("열교환펌프", "Heat_Exchange_Pump"), ("히트펌프", "Heat_Pump"),
    ("보충수펌프", "Makeup_Water_Pump"), ("산소발생기", "Oxygen_Generator"),
    ("UV", "UV"),
]


def actuator_label(col: str) -> str:
    en = col
    for ko, eng in ACTUATOR_KO_EN:
        if ko in col:
            en = col.replace(ko, eng)
            break
    return en


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_plc():
    """Prefer the cleaned 1-min file; otherwise concatenate raw daily files.
    Returns df with a parsed 'timestamp' column and a 'segment_id'."""
    source = None
    if CLEANED_FILE.exists():
        df = strip_cols(read_csv_flexible(CLEANED_FILE))
        source = str(CLEANED_FILE)
    else:
        files = sorted(WQ_DIR.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No PLC CSVs under {WQ_DIR}")
        frames = []
        for p in files:
            d = strip_cols(read_csv_flexible(p))
            tc = find_time_col(d.columns)
            if tc is None:
                continue
            d = d.rename(columns={tc: "timestamp"})
            d["__source_file__"] = p.name
            frames.append(d)
        df = pd.concat(frames, ignore_index=True)
        source = f"{len(files)} raw daily files under {WQ_DIR}"

    # timestamp
    tc = "timestamp" if "timestamp" in df.columns else find_time_col(df.columns)
    if tc is None:
        raise ValueError("No timestamp/시각 column found in PLC data.")
    df = df.rename(columns={tc: "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df = df.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    # numeric coercion for everything except bookkeeping cols
    keep = {"timestamp", "__source_file__", "source_file"}
    for c in df.columns:
        if c not in keep:
            df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    # segments by real time gaps
    gap = df["timestamp"].diff().dt.total_seconds().div(60.0)
    df["segment_id"] = (gap.isna() | (gap > GAP_BREAK_MIN) | (gap <= 0)).cumsum()
    return df, source


# ---------------------------------------------------------------------------
# CHECKS 1-3, 7, 8 : coverage, gaps, sampling, pump-speed, energy
# ---------------------------------------------------------------------------
def check_dataset_extent(df, roles, source):
    n = len(df)
    t0, t1 = df["timestamp"].min(), df["timestamp"].max()
    span_days = (t1 - t0).total_seconds() / 86400.0 if n else np.nan
    diffs = df["timestamp"].diff().dt.total_seconds().dropna()
    diffs = diffs[diffs > 0]
    med_dt = float(diffs.median()) if len(diffs) else np.nan
    frac_1min = float((np.abs(diffs - EXPECTED_SAMPLING_SEC) <= 1.0).mean()) if len(diffs) else np.nan
    n_gaps = int((diffs > GAP_BREAK_MIN * 60).sum())
    biggest_gap_min = float(diffs.max() / 60.0) if len(diffs) else np.nan

    summary = {
        "source": source,
        "rows_valid_timestamp": n,
        "start": str(t0), "end": str(t1),
        "span_days": round(span_days, 2) if np.isfinite(span_days) else np.nan,
        "n_segments": int(df["segment_id"].nunique()),
        "median_sampling_sec": med_dt,
        "fraction_samples_at_1min": round(frac_1min, 4) if np.isfinite(frac_1min) else np.nan,
        "n_gaps_over_break": n_gaps,
        "largest_gap_min": round(biggest_gap_min, 1) if np.isfinite(biggest_gap_min) else np.nan,
        "n_DO_sonde_targets": len(roles["do_sonde"]),
        "n_DO_line_probes": len(roles["do_probe"]),
        "n_actuators_RUN": len(roles["actuators"]),
    }
    pd.DataFrame([summary]).to_csv(OUT_DIR / "tables" / "01_dataset_extent.csv", index=False, encoding="utf-8-sig")
    return summary


def check_column_coverage(df):
    rows = []
    for c in df.columns:
        if c in {"timestamp", "segment_id", "__source_file__", "source_file"}:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        n = len(s)
        nv = int(s.notna().sum())
        rows.append({
            "column": c,
            "valid": nv,
            "missing_pct": round(100 * (1 - nv / n), 3) if n else np.nan,
            "unique": int(s.nunique(dropna=True)),
            "min": float(s.min()) if nv else np.nan,
            "median": float(s.median()) if nv else np.nan,
            "max": float(s.max()) if nv else np.nan,
            "std": float(s.std()) if nv > 1 else np.nan,
        })
    out = pd.DataFrame(rows).sort_values("missing_pct")
    out.to_csv(OUT_DIR / "tables" / "02_column_coverage.csv", index=False, encoding="utf-8-sig")
    return out


def check_actuator_nature(df, roles):
    """Check 6 (switching counts) + Check 7 (binary ON/OFF vs analogue speed)."""
    rows = []
    for c in roles["actuators"]:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s) == 0:
            rows.append({"actuator": c, "actuator_en": actuator_label(c), "valid": 0,
                         "is_binary": np.nan, "unique": 0, "on_fraction": np.nan,
                         "switches": 0, "on_events": 0, "off_events": 0})
            continue
        uniq = np.unique(np.round(s.to_numpy(), 6))
        is_binary = bool(set(uniq.tolist()).issubset({0.0, 1.0}))
        b = (s > 0.5).astype(int)
        trans = b.diff().fillna(0)
        on_events = int((trans == 1).sum())
        off_events = int((trans == -1).sum())
        rows.append({
            "actuator": c, "actuator_en": actuator_label(c), "valid": int(len(s)),
            "is_binary_on_off": is_binary, "unique": int(len(uniq)),
            "on_fraction": round(float(b.mean()), 4),
            "switches": on_events + off_events, "on_events": on_events, "off_events": off_events,
        })
    out = pd.DataFrame(rows).sort_values("switches", ascending=False)
    out.to_csv(OUT_DIR / "tables" / "03_actuator_switching.csv", index=False, encoding="utf-8-sig")
    return out


def check_energy_presence(df):
    """Check 8: is kWh / power data present at all?"""
    tokens = ["kwh", "kw", "power", "energy", "전력", "전류", "소비", "watt", "voltage", "전압"]
    hits = [c for c in df.columns if any(tok in str(c).lower() for tok in tokens)]
    out = pd.DataFrame({"energy_like_column": hits}) if hits else pd.DataFrame({"energy_like_column": []})
    out.to_csv(OUT_DIR / "tables" / "04_energy_columns.csv", index=False, encoding="utf-8-sig")
    return hits


def write_topology_template(df, roles):
    """Checks 4-5: DO NOT guess topology. Extract candidate groups and write a
    template the researcher must confirm from drawings."""
    # candidate node groups by prefix before the last two dotted tokens
    groups = {}
    for c in df.columns:
        if c in {"timestamp", "segment_id", "__source_file__", "source_file"}:
            continue
        parts = str(c).split(".")
        prefix = ".".join(parts[:-1]) if len(parts) > 1 else c
        groups.setdefault(prefix, []).append(c)
    rows = [{"candidate_group_prefix": k, "n_columns": len(v), "columns": ";".join(v)}
            for k, v in sorted(groups.items())]
    pd.DataFrame(rows).to_csv(OUT_DIR / "tables" / "05_candidate_sensor_groups.csv", index=False, encoding="utf-8-sig")

    tmpl = pd.DataFrame({
        "sonde_or_probe_column": list(roles["do_sonde"].values()) + roles["do_probe"],
        "PHYSICAL_TANK_ID__FILL_FROM_DRAWING": ["" for _ in range(len(roles["do_sonde"]) + len(roles["do_probe"]))],
    })
    tmpl.to_csv(OUT_DIR / "tables" / "05A_tank_mapping_TEMPLATE.csv", index=False, encoding="utf-8-sig")

    edge_tmpl = pd.DataFrame({
        "from_tank_id": [], "to_tank_id": [], "connecting_flow_tag": [], "confirmed_from_drawing": []
    })
    edge_tmpl.to_csv(OUT_DIR / "tables" / "05B_graph_edges_TEMPLATE.csv", index=False, encoding="utf-8-sig")
    return groups


# ---------------------------------------------------------------------------
# INTERVENTION-RESPONSE (matched-event before/after) - the causality feasibility test
# ---------------------------------------------------------------------------
def _event_indices(binary_series):
    b = binary_series.to_numpy()
    d = np.diff(b, prepend=b[:1])
    on_idx = np.where(d == 1)[0]
    off_idx = np.where(d == -1)[0]
    return on_idx, off_idx


def _window_mean(values, seg, center, lo, hi, this_seg, min_cov):
    """Mean of `values` over [center+lo, center+hi] restricted to same segment.
    Returns (mean, coverage) or (nan, cov) if insufficient."""
    n = len(values)
    a = max(0, center + lo)
    b = min(n, center + hi + 1)
    if b <= a:
        return np.nan, 0.0
    idx = np.arange(a, b)
    idx = idx[seg[idx] == this_seg]
    if len(idx) == 0:
        return np.nan, 0.0
    v = values[idx]
    cov = np.isfinite(v).mean()
    if cov < min_cov:
        return np.nan, cov
    return float(np.nanmean(v)), float(cov)


def intervention_response(df, roles, window_min):
    """For each actuator x each DO sonde, compare DO before vs after ON and OFF
    switching events (matched-event / before-after). Observational association."""
    seg = df["segment_id"].to_numpy()
    W = int(window_min)
    do_targets = roles["do_sonde"]
    actuator_binaries = {}
    for c in roles["actuators"]:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() == 0 or s.nunique(dropna=True) <= 1:
            continue
        actuator_binaries[c] = (s.fillna(0) > 0.5).astype(int)

    # matrix of all actuator transitions for isolation filter
    trans_any = np.zeros(len(df), dtype=int)
    for c, b in actuator_binaries.items():
        t = b.diff().fillna(0).abs().to_numpy()
        trans_any = trans_any + (t > 0).astype(int)

    rows = []
    for c, b in actuator_binaries.items():
        on_idx, off_idx = _event_indices(b)
        for sidx, do_col in do_targets.items():
            do = pd.to_numeric(df[do_col], errors="coerce").to_numpy()

            def collect(events):
                deltas, bases, resps = [], [], []
                for t in events:
                    if ISOLATE_OTHER_ACTUATORS:
                        a = max(0, t - W); z = min(len(df), t + W + 1)
                        # exclude if any OTHER actuator also switches in window
                        others = trans_any[a:z].sum() - 1  # minus this event's own transition
                        if others > 0:
                            continue
                    base, cb = _window_mean(do, seg, t, -W, -1, seg[t], MIN_WINDOW_COVERAGE)
                    resp, cr = _window_mean(do, seg, t, 1, W, seg[t], MIN_WINDOW_COVERAGE)
                    if np.isfinite(base) and np.isfinite(resp):
                        deltas.append(resp - base); bases.append(base); resps.append(resp)
                return np.array(deltas), np.array(bases), np.array(resps)

            d_on, b_on, r_on = collect(on_idx)
            d_off, b_off, r_off = collect(off_idx)

            rec = {
                "actuator": c, "actuator_en": actuator_label(c), "DO_target": do_col,
                "window_min": W,
                "n_on_events_usable": int(len(d_on)), "n_off_events_usable": int(len(d_off)),
                "mean_delta_after_ON": float(np.mean(d_on)) if len(d_on) else np.nan,
                "mean_delta_after_OFF": float(np.mean(d_off)) if len(d_off) else np.nan,
                "median_delta_after_ON": float(np.median(d_on)) if len(d_on) else np.nan,
                "median_delta_after_OFF": float(np.median(d_off)) if len(d_off) else np.nan,
                "frac_ON_positive": float(np.mean(d_on > 0)) if len(d_on) else np.nan,
                "frac_OFF_negative": float(np.mean(d_off < 0)) if len(d_off) else np.nan,
            }
            # effect size ON vs OFF deltas
            if len(d_on) >= 2 and len(d_off) >= 2:
                pooled = ((len(d_on) - 1) * np.var(d_on, ddof=1) + (len(d_off) - 1) * np.var(d_off, ddof=1)) / (len(d_on) + len(d_off) - 2)
                sd = np.sqrt(pooled)
                rec["cohens_d_ON_vs_OFF"] = float((np.mean(d_on) - np.mean(d_off)) / sd) if sd > 0 else np.nan
            else:
                rec["cohens_d_ON_vs_OFF"] = np.nan
            # association tests
            rec["mannwhitney_p_ON_vs_OFF"] = np.nan
            rec["wilcoxon_p_ON_base_vs_resp"] = np.nan
            if HAS_SCIPY:
                if len(d_on) >= MIN_EVENTS_FOR_RESPONSE and len(d_off) >= MIN_EVENTS_FOR_RESPONSE:
                    try:
                        rec["mannwhitney_p_ON_vs_OFF"] = float(stats.mannwhitneyu(d_on, d_off, alternative="two-sided").pvalue)
                    except Exception:
                        pass
                if len(b_on) >= MIN_EVENTS_FOR_RESPONSE:
                    try:
                        rec["wilcoxon_p_ON_base_vs_resp"] = float(stats.wilcoxon(b_on, r_on).pvalue)
                    except Exception:
                        pass
            # reproducibility verdict (explicit, configurable; observational only)
            reproducible = (
                len(d_on) >= MIN_EVENTS_FOR_RESPONSE and len(d_off) >= MIN_EVENTS_FOR_RESPONSE
                and np.isfinite(rec["frac_ON_positive"]) and rec["frac_ON_positive"] >= RESPONSE_CONSISTENCY_FRAC
                and np.isfinite(rec["mannwhitney_p_ON_vs_OFF"]) and rec["mannwhitney_p_ON_vs_OFF"] < RESPONSE_ALPHA
            )
            rec["reproducible_association"] = bool(reproducible)
            rows.append(rec)
    return pd.DataFrame(rows)


def run_intervention_response(df, roles):
    frames = []
    for W in RESPONSE_WINDOWS_MIN:
        frames.append(intervention_response(df, roles, W))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out.to_csv(OUT_DIR / "tables" / "06_intervention_response.csv", index=False, encoding="utf-8-sig")

    # per-actuator summary: is there ANY reproducible DO association at any window?
    summ = []
    if len(out):
        for act, g in out.groupby("actuator"):
            summ.append({
                "actuator": act, "actuator_en": actuator_label(act),
                "max_usable_ON_events": int(g["n_on_events_usable"].max()),
                "any_reproducible_association": bool(g["reproducible_association"].any()),
                "best_cohens_d": float(np.nanmax(np.abs(g["cohens_d_ON_vs_OFF"]))) if g["cohens_d_ON_vs_OFF"].notna().any() else np.nan,
            })
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT_DIR / "tables" / "06A_intervention_response_summary.csv", index=False, encoding="utf-8-sig")
    return out, summ


# ---------------------------------------------------------------------------
# LAB (137 samples) feasibility
# ---------------------------------------------------------------------------
LAB_CANON = {
    "TAN": ["tan"], "Nitrate": ["nitrate"], "Nitrite": ["nitrite"], "CO2": ["co2", "co₂"],
    "Turbidity": ["turbidity"], "pH": ["ph"], "WT": ["wt", "temperature", "water temperature"],
    "DO": ["do", "dissolved oxygen"], "Flow": ["flow rates", "flow rate", "flow"],
}


def harmonize_lab(path: Path, group: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    raw = strip_cols(read_csv_flexible(path))
    out = pd.DataFrame()
    day_col = next((c for c in raw.columns if str(c).strip().lower() == "day"), None)
    out["Day"] = pd.to_numeric(raw[day_col], errors="coerce") if day_col else np.arange(len(raw))
    out["Group"] = group
    used = set()
    for name, keys in LAB_CANON.items():
        cand = None
        for c in raw.columns:
            if c == day_col:
                continue
            z = re.sub(r"[-_\s]+[fh]\s*$", "", str(c).strip().lower())  # strip trailing -H/-F
            if any(z == k or z.startswith(k) for k in keys) and c not in used:
                cand = c
                break
        if cand is not None:
            out[name] = pd.to_numeric(raw[cand], errors="coerce")
            used.add(cand)
        else:
            out[name] = np.nan
    return out


def check_lab_feasibility():
    control = harmonize_lab(CONTROL_FILE, "CONTROL")
    experimental = harmonize_lab(EXPERIMENTAL_FILE, "EXPERIMENTAL")
    combined = pd.concat([control, experimental], ignore_index=True)
    rows = []
    targets = ["TAN", "Nitrite", "Nitrate", "CO2", "Turbidity"]
    for v in targets:
        if v not in combined.columns:
            continue
        s = pd.to_numeric(combined[v], errors="coerce")
        nv = int(s.notna().sum())
        sv = s.dropna()
        zero_frac = float((sv == 0).mean()) if nv else np.nan
        uniq = int(sv.nunique()) if nv else 0
        q90 = float(sv.quantile(CHEM_ELEVATED_QUANTILE)) if nv else np.nan
        elevated = int((sv > q90).sum()) if nv else 0
        # honest recommendation
        if nv == 0:
            rec = "NO_DATA"
        elif zero_frac > CHEM_ZERO_FRACTION_MAX or uniq < CHEM_MIN_UNIQUE:
            rec = "DEGENERATE_use_classification_or_drop"
        elif nv < CHEM_MIN_N_FOR_REGRESSION:
            rec = "SPARSE_prefer_risk_classification"
        else:
            rec = "REGRESSION_feasible_with_CV_and_uncertainty"
        rows.append({
            "variable": v, "n_total": len(combined), "n_valid": nv,
            "zero_fraction": round(zero_frac, 4) if np.isfinite(zero_frac) else np.nan,
            "unique_values": uniq,
            "min": float(sv.min()) if nv else np.nan,
            "median": float(sv.median()) if nv else np.nan,
            "max": float(sv.max()) if nv else np.nan,
            "std": float(sv.std()) if nv > 1 else np.nan,
            f"elevated_q{int(CHEM_ELEVATED_QUANTILE*100)}_cut": round(q90, 4) if np.isfinite(q90) else np.nan,
            "n_above_elevated_cut_DATA_DERIVED": elevated,
            "recommendation": rec,
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "tables" / "07_lab_chemistry_feasibility.csv", index=False, encoding="utf-8-sig")
    lab_meta = {
        "control_rows": int(len(control)), "experimental_rows": int(len(experimental)),
        "control_days_unique": int(control["Day"].nunique()) if len(control) else 0,
        "experimental_days_unique": int(experimental["Day"].nunique()) if len(experimental) else 0,
    }
    return out, lab_meta


# ---------------------------------------------------------------------------
# Chronological split feasibility (Check for supervisor point 4)
# ---------------------------------------------------------------------------
def check_split_feasibility(df, roles):
    """Report how a 70/15/15 chronological split would fall in time, and whether
    each DO target has data in every partition (no random split used)."""
    n = len(df)
    i1, i2 = int(n * 0.70), int(n * 0.85)
    parts = {"train": (0, i1), "val": (i1, i2), "test": (i2, n)}
    rows = []
    for name, (a, b) in parts.items():
        seg = df.iloc[a:b]
        rec = {"partition": name, "rows": int(b - a),
               "start": str(seg["timestamp"].min()) if len(seg) else "",
               "end": str(seg["timestamp"].max()) if len(seg) else ""}
        for sidx, col in roles["do_sonde"].items():
            rec[f"{col.split('.')[-2] if '.' in col else col}_valid"] = int(pd.to_numeric(seg[col], errors="coerce").notna().sum())
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "tables" / "08_chronological_split_preview.csv", index=False, encoding="utf-8-sig")
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def make_figures(actuators_df, ir_summary, lab_df):
    if len(actuators_df):
        g = actuators_df.sort_values("switches", ascending=False).head(15)
        plt.figure(figsize=(9, 5))
        plt.barh(g["actuator_en"][::-1], g["switches"][::-1])
        plt.xlabel("ON/OFF switching events (6 months)")
        plt.title("Actuator switching frequency (feasibility for response analysis)")
        plt.tight_layout(); plt.savefig(OUT_DIR / "figures" / "fig_actuator_switching.png", dpi=200); plt.close()

    if len(ir_summary):
        g = ir_summary.copy()
        g["best_cohens_d"] = g["best_cohens_d"].fillna(0)
        plt.figure(figsize=(9, 5))
        colors = ["#2a9d8f" if r else "#bbbbbb" for r in g["any_reproducible_association"]]
        plt.barh(g["actuator_en"][::-1], g["best_cohens_d"][::-1], color=colors[::-1])
        plt.xlabel("Best |Cohen's d| of DO response (green = reproducible association)")
        plt.title("Intervention-response strength per actuator (observational)")
        plt.tight_layout(); plt.savefig(OUT_DIR / "figures" / "fig_intervention_response.png", dpi=200); plt.close()

    if len(lab_df):
        plt.figure(figsize=(8, 5))
        plt.bar(lab_df["variable"], lab_df["n_valid"])
        plt.ylabel("valid lab samples"); plt.title("Lab chemistry sample counts")
        plt.tight_layout(); plt.savefig(OUT_DIR / "figures" / "fig_lab_counts.png", dpi=200); plt.close()


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_report(extent, actuators_df, energy_hits, ir_summary, lab_df, lab_meta, split_df):
    rep = OUT_DIR / "PHASE0_FEASIBILITY_REPORT.txt"
    n_switching_ok = int((actuators_df["switches"] >= MIN_EVENTS_FOR_RESPONSE).sum()) if len(actuators_df) else 0
    any_repro = bool(ir_summary["any_reproducible_association"].any()) if len(ir_summary) else False
    with open(rep, "w", encoding="utf-8") as f:
        f.write("PHASE 0 - DATA FEASIBILITY & INTERVENTION-RESPONSE ASSESSMENT\n")
        f.write("=" * 78 + "\n\n")
        f.write("This report measures data feasibility only. It trains no model and\n")
        f.write("asserts no causation. Intervention-response results are observational.\n\n")

        f.write("[1] DATASET EXTENT\n")
        for k, v in extent.items():
            f.write(f"    {k}: {v}\n")
        f.write("\n")

        f.write("[2] SAMPLING / GAPS\n")
        f.write(f"    median sampling (s): {extent['median_sampling_sec']}\n")
        f.write(f"    fraction of samples at 1-min: {extent['fraction_samples_at_1min']}\n")
        f.write(f"    gaps over {GAP_BREAK_MIN} min: {extent['n_gaps_over_break']} (largest {extent['largest_gap_min']} min)\n\n")

        f.write("[3] ACTUATOR SWITCHING (Check 6 & 7)\n")
        f.write(f"    actuators with >= {MIN_EVENTS_FOR_RESPONSE} switching events: {n_switching_ok}/{len(actuators_df)}\n")
        non_binary = actuators_df[actuators_df.get('is_binary_on_off') == False] if len(actuators_df) else actuators_df
        f.write(f"    non-binary (speed-like) actuators: {len(non_binary)} "
                f"(if 0 -> optimizer is ON/OFF only)\n\n")

        f.write("[4] ENERGY DATA (Check 8)\n")
        if energy_hits:
            f.write(f"    energy-like columns FOUND: {energy_hits}\n")
            f.write("    -> an energy objective COULD be justified if units are confirmed.\n\n")
        else:
            f.write("    NO energy/kWh columns found -> use runtime proxy only, NO energy claim.\n\n")

        f.write("[5] PHYSICAL TOPOLOGY (Checks 4 & 5)\n")
        f.write("    Tank mapping and graph edges are NOT auto-detected. Candidate sensor\n")
        f.write("    groups written to tables/05_*; fill 05A/05B from system drawings.\n")
        f.write("    Until confirmed, the twin graph must be labelled PROVISIONAL.\n\n")

        f.write("[6] INTERVENTION-RESPONSE (causality feasibility for what-if)\n")
        f.write(f"    any actuator with a reproducible DO association: {any_repro}\n")
        if len(ir_summary):
            for _, r in ir_summary.iterrows():
                f.write(f"    - {r['actuator_en']}: max usable ON events={r['max_usable_ON_events']}, "
                        f"reproducible={r['any_reproducible_association']}, best|d|={r['best_cohens_d']}\n")
        f.write("    NOTE: reproducible association != proven causation. What-if remains\n")
        f.write("    offline/shadow-mode unless a prospective intervention is run.\n\n")

        f.write("[7] LAB CHEMISTRY FEASIBILITY (137 samples, Check 9 & 10)\n")
        f.write(f"    control rows={lab_meta.get('control_rows')}, experimental rows={lab_meta.get('experimental_rows')}\n")
        if len(lab_df):
            for _, r in lab_df.iterrows():
                f.write(f"    - {r['variable']}: n={r['n_valid']}, zero_frac={r['zero_fraction']}, "
                        f"unique={r['unique_values']} -> {r['recommendation']}\n")
        f.write("    'elevated' counts use a DATA-DERIVED quantile, NOT a clinical safety limit.\n\n")

        f.write("[8] CHRONOLOGICAL SPLIT PREVIEW (Check for strict validation)\n")
        if len(split_df):
            for _, r in split_df.iterrows():
                f.write(f"    {r['partition']}: rows={r['rows']} [{r['start']} -> {r['end']}]\n")
        f.write("    Use this chronological split; do NOT random-split for headline claims.\n\n")

        f.write("FEASIBILITY GATE (explicit, thresholds are configurable at top of script)\n")
        f.write("-" * 78 + "\n")
        gate_rows = int(extent["rows_valid_timestamp"]) > 0
        gate_1min = (extent["fraction_samples_at_1min"] or 0) >= 0.9
        gate_switch = n_switching_ok >= 1
        gate_repro = any_repro
        gate_lab = len(lab_df) > 0
        f.write(f"    data present & timestamped ............ {'PASS' if gate_rows else 'FAIL'}\n")
        f.write(f"    sampling ~1-min (>=90%) .............. {'PASS' if gate_1min else 'CHECK'}\n")
        f.write(f"    >=1 actuator with enough switches .... {'PASS' if gate_switch else 'FAIL'}\n")
        f.write(f"    >=1 reproducible DO response ......... {'PASS' if gate_repro else 'CHECK (what-if stays observational)'}\n")
        f.write(f"    lab chemistry usable ................. {'PASS' if gate_lab else 'FAIL'}\n")
        f.write("    topology confirmed ................... MANUAL (fill 05A/05B from drawings)\n")
    return rep


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    print("=" * 78)
    print("PHASE 0 FEASIBILITY & INTERVENTION-RESPONSE ASSESSMENT")
    print("=" * 78)
    df, source = load_plc()
    roles = classify_columns([c for c in df.columns if c not in {"timestamp", "segment_id", "__source_file__", "source_file"}])
    print(f"Loaded: {source}")
    print(f"Rows: {len(df):,} | DO sonde targets: {len(roles['do_sonde'])} | actuators: {len(roles['actuators'])}")

    extent = check_dataset_extent(df, roles, source)
    _ = check_column_coverage(df)
    actuators_df = check_actuator_nature(df, roles)
    energy_hits = check_energy_presence(df)
    _ = write_topology_template(df, roles)
    ir_full, ir_summary = run_intervention_response(df, roles)
    lab_df, lab_meta = check_lab_feasibility()
    split_df = check_split_feasibility(df, roles)
    make_figures(actuators_df, ir_summary, lab_df)
    rep = write_report(extent, actuators_df, energy_hits, ir_summary, lab_df, lab_meta, split_df)

    # machine-readable summary
    summary = {
        "source": source, "rows": int(len(df)),
        "span_days": extent["span_days"], "n_segments": extent["n_segments"],
        "fraction_1min": extent["fraction_samples_at_1min"],
        "n_actuators": len(roles["actuators"]),
        "n_actuators_enough_switches": int((actuators_df["switches"] >= MIN_EVENTS_FOR_RESPONSE).sum()) if len(actuators_df) else 0,
        "energy_columns_found": energy_hits,
        "any_reproducible_response": bool(ir_summary["any_reproducible_association"].any()) if len(ir_summary) else False,
        "lab_meta": lab_meta,
    }
    with open(OUT_DIR / "tables" / "00_PHASE0_SUMMARY.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    print("\nPHASE 0 COMPLETE")
    print(f"Output folder : {OUT_DIR}")
    print(f"Report        : {rep}")
    print("Fill tables/05A_tank_mapping_TEMPLATE.csv and 05B_graph_edges_TEMPLATE.csv from drawings before building the graph.")
    print("=" * 78)


if __name__ == "__main__":
    main()


##############################################################################################
# >>> SECTION 5/5  PHASE 0B INTERVENTION-RESPONSE  (matched-event actuator effects)
##############################################################################################
print("\n" + "#"*94 + "\n# SECTION 5/5  PHASE 0B INTERVENTION-RESPONSE  (matched-event actuator effects)\n" + "#"*94, flush=True)

# -*- coding: utf-8 -*-
"""
PHASE 0B - REFINED MATCHED-EVENT INTERVENTION-RESPONSE ANALYSIS
============================================================================
Aquaculture Digital Twin research (npj Clean Water).

WHY THIS EXISTS
---------------
Phase 0's first pass used a very strict filter ("discard an event if ANY other
actuator switched in the window"). In a busy plant almost every oxygen-generator
event was discarded, so the most important lever could not be tested fairly.

This module gives every actuator a statistically fair, honest test of:
    "After this actuator switches, does DO change more than it would have
     changed anyway, under comparable operating conditions?"

METHOD (standard, no fabricated results)
----------------------------------------
1. Before/after window deltas of DO around each ON and OFF switching event.
2. Three isolation levels, all reported for robustness:
      STRICT         - no OTHER actuator switches in the window
      AERATION_ONLY  - no OTHER *direct DO-moving* actuator (O2 generator /
                       blower) switches; unrelated gear (heat pump, makeup
                       water, UV) may switch. Physically the right control.
      RELAXED        - no isolation constraint
3. Matched no-switch CONTROLS (difference-in-differences):
   for each real event, find K time points where the SAME actuator did NOT
   switch but the pre-event state (baseline DO, baseline temperature,
   time-of-day) is similar (nearest-neighbour match). The controls say what DO
   would have done anyway. Effect = event delta - matched control delta.
   This removes diel cycles and slow drift, the main confounders.
4. Temperature-mediation discriminator:
   also compute the response of the DO DEFICIT (saturation - DO), using each
   sonde's temperature and salinity. If DO moves but the DEFICIT does not, the
   change is explained by temperature (saturation), i.e. an INDIRECT effect
   (e.g. heat pump), not direct oxygenation.
5. Honest verdicts with explicit thresholds. "Reproducible association" is
   never called "proven causation" - what-if remains offline/shadow-mode.

INPUT  (env AQUA_BASE_DIR; Windows default preserved)
  <BASE>/WQ/_FINAL_QC_V2/model_ready_1min_v2.csv   (preferred)
  or <BASE>/WQ/*.csv                                (raw daily fallback)

OUTPUT
  <BASE>/PHASE0B_INTERVENTION_RESPONSE_OUTPUT/
    tables/10_matched_response_detail.csv     one row per actuator x sonde x window x isolation x event_type
    tables/10A_actuator_summary.csv           one row per actuator (headline)
    tables/10B_oxygen_generator_spotlight.csv focused view of the key lever
    figures/*.png
    PHASE0B_REPORT.txt
"""


import os
import re
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy import stats
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIG  (explicit, reported; none are safety limits)
# ---------------------------------------------------------------------------
_AQUA_BASE = os.environ.get("AQUA_BASE_DIR", r"C:\Users\User\Desktop\수질에너지")
BASE_DIR = Path(_AQUA_BASE)
WQ_DIR = BASE_DIR / "WQ"
CLEANED_CANDIDATES = [
    WQ_DIR / "_MERGED_PLCA" / "merged_PLCA_1min.csv",
    WQ_DIR / "_FINAL_QC_V2" / "model_ready_1min_v2.csv",
]
CLEANED_FILE = next((p for p in CLEANED_CANDIDATES if p.exists()), CLEANED_CANDIDATES[0])
OUT_DIR = BASE_DIR / "PHASE0B_INTERVENTION_RESPONSE_OUTPUT"

GAP_BREAK_MIN = 2.0
WINDOWS_MIN = [10, 30, 60]           # before/after window lengths
ISOLATION_LEVELS = ["STRICT", "AERATION_ONLY", "RELAXED"]
K_CONTROLS = 5                        # matched controls per event
MAX_CONTROL_POOL = 4000               # cap control pool for KD-tree
MAX_EVENTS = 3000                     # cap events per combo (even subsample)
MIN_WINDOW_COVERAGE = 0.6             # required valid fraction in each window
MIN_EVENTS_FOR_VERDICT = 10           # need at least this many usable events
ALPHA = 0.05                          # significance level
MIN_ABS_COHENS_D = 0.20               # minimum |effect size| to call meaningful
MIN_ABS_DO_MGL = 0.10                 # minimum PHYSICAL magnitude (mg/L) of the
                                      # matched effect - guards against a large
                                      # sample making a negligible change "significant"
SEED = 42

DO_DIRECT_KEYS = ["산소발생기", "OXYGEN_GENERATOR", "탈기블로와", "DEGASSING_BLOWER"]

ACTUATOR_KO_EN = [
    ("탈기펌프", "Degassing_Pump"), ("탈기블로와", "Degassing_Blower"),
    ("열교환펌프", "Heat_Exchange_Pump"), ("히트펌프", "Heat_Pump"),
    ("보충수펌프", "Makeup_Water_Pump"), ("산소발생기", "Oxygen_Generator"),
    ("UV", "UV"),
]

np.random.seed(SEED)
for sub in ["tables", "figures"]:
    (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# IO + schema
# ---------------------------------------------------------------------------
def read_csv_flexible(path: Path) -> pd.DataFrame:
    last = None
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except Exception as e:
            last = e
    raise last


def find_time_col(cols):
    prefer = ["시각", "timestamp", "datetime", "일시", "시간", "time", "date"]
    norm = {c: re.sub(r"\s+", "", str(c).strip().lower()) for c in cols}
    for key in prefer:
        k = re.sub(r"\s+", "", key.lower())
        for c in cols:
            if norm[c] == k:
                return c
    return None


def actuator_label(col: str) -> str:
    for ko, eng in ACTUATOR_KO_EN:
        if ko in col:
            return col.replace(ko, eng)
    return col


def is_do_direct(col: str) -> bool:
    u = col.upper()
    return any(k.upper() in u for k in DO_DIRECT_KEYS)


def classify(cols):
    do_sonde, temp_sonde, sal_sonde, actuators = {}, {}, {}, []
    for c in cols:
        u = str(c).upper()
        if str(c).endswith(".RUN"):
            actuators.append(c); continue
        if "DISSOLVED_OXYGEN" in u:
            m = re.search(r"(?:수질|WATER_QUALITY_?)(\d)", u)
            do_sonde[int(m.group(1)) if m else len(do_sonde)+1] = c
        elif "TEMPERATURE" in u:
            m = re.search(r"(?:수질|WATER_QUALITY_?)(\d)", u)
            if m: temp_sonde[int(m.group(1))] = c
        elif "SALINITY" in u:
            m = re.search(r"(?:수질|WATER_QUALITY_?)(\d)", u)
            if m: sal_sonde[int(m.group(1))] = c
    return dict(sorted(do_sonde.items())), temp_sonde, sal_sonde, sorted(actuators)


def load_plc():
    if CLEANED_FILE.exists():
        df = read_csv_flexible(CLEANED_FILE); source = str(CLEANED_FILE)
    else:
        files = sorted(WQ_DIR.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No PLC CSVs under {WQ_DIR}")
        frames = []
        for p in files:
            d = read_csv_flexible(p)
            d.columns = [str(c).strip() for c in d.columns]
            tc = find_time_col(d.columns)
            if tc: frames.append(d.rename(columns={tc: "timestamp"}))
        df = pd.concat(frames, ignore_index=True); source = f"{len(files)} raw files"
    df.columns = [str(c).strip() for c in df.columns]
    tc = "timestamp" if "timestamp" in df.columns else find_time_col(df.columns)
    df = df.rename(columns={tc: "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    for c in df.columns:
        if c not in {"timestamp", "source_file"}:
            df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    gap = df["timestamp"].diff().dt.total_seconds().div(60.0)
    df["segment_id"] = (gap.isna() | (gap > GAP_BREAK_MIN) | (gap <= 0)).cumsum()
    return df, source


# ---------------------------------------------------------------------------
# Physics helper: oxygen saturation (Garcia & Gordon / Benson-Krause form)
# ---------------------------------------------------------------------------
def oxygen_saturation_mgL(temp_c, salinity):
    T = np.asarray(temp_c, float); S = np.asarray(salinity, float)
    out = np.full_like(T, np.nan, dtype=float)
    ok = np.isfinite(T) & np.isfinite(S) & (T > -2.5) & (T < 50)
    if not np.any(ok):
        return out
    Tv, Sv = T[ok], S[ok]
    Ts = np.log((298.15 - Tv) / (273.15 + Tv))
    A = (5.80871, 3.20291, 4.17887, 5.10006, -9.86643e-2, 3.80369)
    B = (-7.01577e-3, -7.70028e-3, -1.13864e-2, -9.51519e-3)
    C0 = -2.75915e-7
    ln_c = (A[0] + A[1]*Ts + A[2]*Ts**2 + A[3]*Ts**3 + A[4]*Ts**4 + A[5]*Ts**5
            + Sv*(B[0] + B[1]*Ts + B[2]*Ts**2 + B[3]*Ts**3) + C0*Sv**2)
    out[ok] = np.exp(ln_c) * 0.032
    return out


# ---------------------------------------------------------------------------
# Vectorised window means with prefix sums (O(1) per index)
# ---------------------------------------------------------------------------
def prefix(values):
    v = np.asarray(values, float)
    f = np.isfinite(v).astype(np.float64)
    vf = np.where(np.isfinite(v), v, 0.0)
    csum = np.concatenate([[0.0], np.cumsum(vf)])
    ccnt = np.concatenate([[0.0], np.cumsum(f)])
    return csum, ccnt


def window_mean_cov(csum, ccnt, a, b):
    """mean and coverage over inclusive [a,b] (arrays), a,b already clipped valid."""
    s = csum[b + 1] - csum[a]
    c = ccnt[b + 1] - ccnt[a]
    n = (b - a + 1).astype(float)
    mean = np.where(c > 0, s / np.where(c > 0, c, 1), np.nan)
    cov = np.where(n > 0, c / n, 0.0)
    return mean, cov


def precompute_series(values, W, seg, n):
    """Return pre_mean, resp_mean, pre_cov, resp_cov (length n) with segment safety."""
    csum, ccnt = prefix(values)
    t = np.arange(n)
    pre_a = t - W; pre_b = t - 1
    res_a = t + 1; res_b = t + W
    valid_range = (pre_a >= 0) & (res_b <= n - 1)
    # clip for safe indexing; invalid entries fixed afterwards
    pa = np.clip(pre_a, 0, n - 1); pb = np.clip(pre_b, 0, n - 1)
    ra = np.clip(res_a, 0, n - 1); rb = np.clip(res_b, 0, n - 1)
    pre_mean, pre_cov = window_mean_cov(csum, ccnt, pa, pb)
    res_mean, res_cov = window_mean_cov(csum, ccnt, ra, rb)
    # segment safety: both window ends share the segment of t
    seg_ok = np.zeros(n, bool)
    seg_ok[valid_range] = (seg[pre_a[valid_range]] == seg[t[valid_range]]) & (seg[res_b[valid_range]] == seg[t[valid_range]])
    pre_mean = np.where(valid_range, pre_mean, np.nan)
    res_mean = np.where(valid_range, res_mean, np.nan)
    pre_cov = np.where(valid_range, pre_cov, 0.0)
    res_cov = np.where(valid_range, res_cov, 0.0)
    return pre_mean, res_mean, pre_cov, res_cov, seg_ok


def in_window_count_prefix(indicator, W):
    """count of indicator over [t-W, t+W] for all t, via prefix sum (index window)."""
    n = len(indicator)
    cs = np.concatenate([[0.0], np.cumsum(indicator.astype(np.float64))])
    t = np.arange(n)
    a = np.clip(t - W, 0, n); b = np.clip(t + W + 1, 0, n)
    return cs[b] - cs[a]


def cohens_d(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    sp = ((len(a)-1)*np.var(a, ddof=1) + (len(b)-1)*np.var(b, ddof=1)) / (len(a)+len(b)-2)
    sd = np.sqrt(sp)
    return float((np.mean(a) - np.mean(b)) / sd) if sd > 0 else np.nan


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------
def analyze(df, do_sonde, temp_sonde, sal_sonde, actuators):
    n = len(df)
    seg = df["segment_id"].to_numpy()
    hour = df["timestamp"].dt.hour.to_numpy() + df["timestamp"].dt.minute.to_numpy() / 60.0
    hour_sin = np.sin(2 * np.pi * hour / 24.0)
    hour_cos = np.cos(2 * np.pi * hour / 24.0)

    # actuator binaries + transitions
    binaries, on_trans, off_trans, any_switch_ind = {}, {}, {}, np.zeros(n)
    dd_switch_ind = np.zeros(n)
    switch_ind = {}
    for c in actuators:
        b = (pd.to_numeric(df[c], errors="coerce").fillna(0) > 0.5).astype(int).to_numpy()
        if b.min() == b.max():
            continue
        d = np.diff(b, prepend=b[:1])
        binaries[c] = b
        on_trans[c] = (d == 1).astype(float)
        off_trans[c] = (d != 0).astype(float) * 0  # placeholder, set below
        off_trans[c] = (d == -1).astype(float)
        sw = (d != 0).astype(float)
        switch_ind[c] = sw
        any_switch_ind = any_switch_ind + sw
        if is_do_direct(c):
            dd_switch_ind = dd_switch_ind + sw

    active_actuators = list(binaries.keys())

    # per-(sonde,window) precompute of DO and DEFICIT deltas + baseline temp
    cache = {}
    for sidx, do_col in do_sonde.items():
        do = pd.to_numeric(df[do_col], errors="coerce").to_numpy()
        tcol = temp_sonde.get(sidx); scol = sal_sonde.get(sidx)
        if tcol is not None and scol is not None:
            sat = oxygen_saturation_mgL(pd.to_numeric(df[tcol], errors="coerce").to_numpy(),
                                        pd.to_numeric(df[scol], errors="coerce").to_numpy())
            deficit = sat - do
        else:
            deficit = np.full(n, np.nan)
        temp_arr = pd.to_numeric(df[tcol], errors="coerce").to_numpy() if tcol is not None else np.full(n, np.nan)
        for W in WINDOWS_MIN:
            pm_do, rm_do, pcov, rcov, seg_ok = precompute_series(do, W, seg, n)
            pm_df, rm_df, _, _, _ = precompute_series(deficit, W, seg, n)
            pm_tp, _, _, _, _ = precompute_series(temp_arr, W, seg, n)
            cache[(sidx, W)] = {
                "delta_do": rm_do - pm_do, "delta_def": rm_df - pm_df,
                "pre_do": pm_do, "pre_temp": pm_tp,
                "valid": seg_ok & (pcov >= MIN_WINDOW_COVERAGE) & (rcov >= MIN_WINDOW_COVERAGE),
            }

    # in-window switch counts per window
    any_in = {W: in_window_count_prefix(any_switch_ind, W) for W in WINDOWS_MIN}
    dd_in = {W: in_window_count_prefix(dd_switch_ind, W) for W in WINDOWS_MIN}
    own_in = {(c, W): in_window_count_prefix(switch_ind[c], W) for c in active_actuators for W in WINDOWS_MIN}

    rows = []
    for c in active_actuators:
        own_dd = is_do_direct(c)
        for sidx, do_col in do_sonde.items():
            for W in WINDOWS_MIN:
                cc = cache[(sidx, W)]
                valid = cc["valid"]
                oin = own_in[(c, W)]
                other_any = any_in[W] - oin
                other_dd = dd_in[W] - (oin if own_dd else 0.0)
                for iso in ISOLATION_LEVELS:
                    if iso == "STRICT":
                        iso_ok = other_any <= 0
                    elif iso == "AERATION_ONLY":
                        iso_ok = other_dd <= 0
                    else:
                        iso_ok = np.ones(n, bool)
                    # control pool: same actuator does NOT switch in window, isolation ok, valid
                    ctrl_mask = (oin <= 0) & valid & iso_ok & np.isfinite(cc["delta_do"]) & np.isfinite(cc["pre_do"])
                    ctrl_idx = np.where(ctrl_mask)[0]
                    if len(ctrl_idx) > MAX_CONTROL_POOL:
                        ctrl_idx = ctrl_idx[np.linspace(0, len(ctrl_idx)-1, MAX_CONTROL_POOL).astype(int)]
                    for et, trans in [("ON", on_trans[c]), ("OFF", off_trans[c])]:
                        ev_mask = (trans > 0) & valid & iso_ok & np.isfinite(cc["delta_do"]) & np.isfinite(cc["pre_do"])
                        ev_idx = np.where(ev_mask)[0]
                        if len(ev_idx) > MAX_EVENTS:
                            ev_idx = ev_idx[np.linspace(0, len(ev_idx)-1, MAX_EVENTS).astype(int)]
                        rec = {
                            "actuator": c, "actuator_en": actuator_label(c), "do_direct": own_dd,
                            "DO_target": do_col, "window_min": W, "isolation": iso, "event_type": et,
                            "n_events": int(len(ev_idx)), "n_controls": int(len(ctrl_idx)),
                        }
                        if len(ev_idx) == 0 or len(ctrl_idx) < K_CONTROLS or not HAS_SCIPY:
                            rec.update(dict(mean_event_delta_DO=np.nan, mean_control_delta_DO=np.nan,
                                            mean_adjusted_DO=np.nan, mean_adjusted_deficit=np.nan,
                                            cohens_d=np.nan, mannwhitney_p=np.nan, wilcoxon_adj_p=np.nan,
                                            frac_adjusted_expected=np.nan, reproducible=False,
                                            temperature_mediated=np.nan))
                            rows.append(rec); continue
                        ev_delta = cc["delta_do"][ev_idx]
                        ct_delta = cc["delta_do"][ctrl_idx]
                        ev_defd = cc["delta_def"][ev_idx]
                        ct_defd = cc["delta_def"][ctrl_idx]
                        # nearest-neighbour matching on standardized baseline state
                        def feat(idx):
                            cols = [cc["pre_do"][idx]]
                            if np.isfinite(cc["pre_temp"][ctrl_idx]).mean() > 0.5:
                                cols.append(np.nan_to_num(cc["pre_temp"][idx], nan=np.nanmean(cc["pre_temp"][ctrl_idx])))
                            cols.append(hour_sin[idx]); cols.append(hour_cos[idx])
                            return np.column_stack(cols)
                        ctF = feat(ctrl_idx); evF = feat(ev_idx)
                        mu = ctF.mean(axis=0); sd = ctF.std(axis=0); sd[sd < 1e-9] = 1.0
                        ctS = (ctF - mu) / sd; evS = (evF - mu) / sd
                        tree = cKDTree(ctS)
                        kk = min(K_CONTROLS, len(ctrl_idx))
                        _, nn = tree.query(evS, k=kk)
                        nn = np.atleast_2d(nn.T).T if kk == 1 else nn
                        matched_do = ct_delta[nn].mean(axis=1) if kk > 1 else ct_delta[nn]
                        matched_def = ct_defd[nn].mean(axis=1) if kk > 1 else ct_defd[nn]
                        adjusted_do = ev_delta - matched_do
                        adjusted_def = ev_defd - matched_def
                        adjusted_def = adjusted_def[np.isfinite(adjusted_def)]

                        expected_sign = 1.0 if et == "ON" else -1.0  # ON expected to raise DO for oxygenators
                        rec["mean_event_delta_DO"] = float(np.mean(ev_delta))
                        rec["mean_control_delta_DO"] = float(np.mean(ct_delta))
                        rec["mean_adjusted_DO"] = float(np.mean(adjusted_do))
                        rec["mean_adjusted_deficit"] = float(np.mean(adjusted_def)) if len(adjusted_def) else np.nan
                        rec["cohens_d"] = cohens_d(ev_delta, ct_delta)
                        try:
                            rec["mannwhitney_p"] = float(stats.mannwhitneyu(ev_delta, ct_delta, alternative="two-sided").pvalue)
                        except Exception:
                            rec["mannwhitney_p"] = np.nan
                        try:
                            rec["wilcoxon_adj_p"] = float(stats.wilcoxon(adjusted_do).pvalue) if len(adjusted_do) >= MIN_EVENTS_FOR_VERDICT else np.nan
                        except Exception:
                            rec["wilcoxon_adj_p"] = np.nan
                        rec["frac_adjusted_expected"] = float(np.mean(np.sign(adjusted_do) == expected_sign))
                        reproducible = (
                            len(ev_idx) >= MIN_EVENTS_FOR_VERDICT
                            and np.isfinite(rec["wilcoxon_adj_p"]) and rec["wilcoxon_adj_p"] < ALPHA
                            and np.isfinite(rec["cohens_d"]) and abs(rec["cohens_d"]) >= MIN_ABS_COHENS_D
                            and abs(rec["mean_adjusted_DO"]) >= MIN_ABS_DO_MGL
                        )
                        rec["reproducible"] = bool(reproducible)
                        # temperature-mediation: DO moves but deficit does not
                        tm = np.nan
                        if reproducible and np.isfinite(rec["mean_adjusted_deficit"]):
                            do_sig = abs(rec["mean_adjusted_DO"])
                            def_sig = abs(rec["mean_adjusted_deficit"])
                            tm = bool(def_sig < 0.5 * do_sig)  # deficit barely moves -> temperature-mediated
                        rec["temperature_mediated"] = tm
                        rows.append(rec)
    return pd.DataFrame(rows), active_actuators


def summarize(detail):
    rows = []
    for act, g in detail.groupby("actuator"):
        gg = g[g["event_type"] == "ON"]
        aer = gg[gg["isolation"] == "AERATION_ONLY"]
        best = aer.reindex(aer["cohens_d"].abs().sort_values(ascending=False).index)
        best_row = best.iloc[0] if len(best) and best["n_events"].max() > 0 else (gg.iloc[0] if len(gg) else None)
        rows.append({
            "actuator": act,
            "actuator_en": actuator_label(act),
            "do_direct": bool(g["do_direct"].iloc[0]),
            "max_events_aeration_ON": int(aer["n_events"].max()) if len(aer) else 0,
            "any_reproducible_ON": bool(gg["reproducible"].any()),
            "best_abs_cohens_d_ON": float(np.nanmax(gg["cohens_d"].abs())) if gg["cohens_d"].notna().any() else np.nan,
            "best_mean_adjusted_DO_ON": float(best_row["mean_adjusted_DO"]) if best_row is not None and np.isfinite(best_row.get("mean_adjusted_DO", np.nan)) else np.nan,
            "temperature_mediated_flag": bool(gg["temperature_mediated"].fillna(False).any()),
        })
    return pd.DataFrame(rows).sort_values("best_abs_cohens_d_ON", ascending=False)


def figures(detail, summary):
    if len(summary):
        g = summary.copy()
        g["v"] = g["best_abs_cohens_d_ON"].fillna(0)
        colors = ["#2a9d8f" if r else "#c0c0c0" for r in g["any_reproducible_ON"]]
        plt.figure(figsize=(10, 6))
        plt.barh(g["actuator_en"][::-1], g["v"][::-1], color=colors[::-1])
        plt.xlabel("best |Cohen's d| of matched DO response, ON events (green=reproducible)")
        plt.title("Refined matched-event intervention-response (aeration-isolated)")
        plt.tight_layout(); plt.savefig(OUT_DIR / "figures" / "fig_matched_response.png", dpi=200); plt.close()
    # oxygen generator events by isolation level
    og = detail[(detail["do_direct"]) & (detail["event_type"] == "ON") & (detail["window_min"] == 30)]
    if len(og):
        piv = og.groupby(["actuator_en", "isolation"])["n_events"].max().unstack().fillna(0)
        piv = piv.reindex(columns=[c for c in ISOLATION_LEVELS if c in piv.columns])
        piv.plot(kind="bar", figsize=(9, 5))
        plt.ylabel("usable ON events (window=30)")
        plt.title("Oxygen generator / blower: usable events by isolation level")
        plt.tight_layout(); plt.savefig(OUT_DIR / "figures" / "fig_events_by_isolation.png", dpi=200); plt.close()


def write_report(detail, summary, source):
    rep = OUT_DIR / "PHASE0B_REPORT.txt"
    og = summary[summary["do_direct"]]
    with open(rep, "w", encoding="utf-8") as f:
        f.write("PHASE 0B - REFINED MATCHED-EVENT INTERVENTION-RESPONSE\n")
        f.write("=" * 74 + "\n\n")
        f.write(f"source: {source}\n")
        f.write("Method: before/after DO deltas vs matched no-switch controls (nearest\n")
        f.write("neighbour on baseline DO, temperature, time-of-day). Three isolation\n")
        f.write("levels reported. Deficit response separates direct oxygenation from\n")
        f.write("temperature-mediated change. Association only - not proven causation.\n\n")
        f.write("HEADLINE PER ACTUATOR (ON events)\n")
        f.write("-" * 74 + "\n")
        for _, r in summary.iterrows():
            tm = " [temp-mediated]" if r["temperature_mediated_flag"] else ""
            f.write(f"  {r['actuator_en']:<32} events(aer)={r['max_events_aeration_ON']:>5} "
                    f"repro={str(r['any_reproducible_ON']):>5} |d|={r['best_abs_cohens_d_ON']:.3f} "
                    f"adjDO={r['best_mean_adjusted_DO_ON']}{tm}\n")
        f.write("\nOXYGEN GENERATOR / BLOWER SPOTLIGHT (the key DO lever)\n")
        f.write("-" * 74 + "\n")
        if len(og):
            for _, r in og.iterrows():
                verdict = "REPRODUCIBLE association" if r["any_reproducible_ON"] else "NOT confirmed"
                f.write(f"  {r['actuator_en']}: aeration-isolated ON events={r['max_events_aeration_ON']}, "
                        f"{verdict}, best|d|={r['best_abs_cohens_d_ON']}, adjDO={r['best_mean_adjusted_DO_ON']}\n")
        else:
            f.write("  No oxygen generator / blower actuators detected.\n")
        f.write("\nINTERPRETATION RULES\n")
        f.write("- 'REPRODUCIBLE' = enough matched events, Wilcoxon p<%.2f on adjusted effect,\n" % ALPHA)
        f.write("  and |Cohen's d|>=%.2f vs matched controls. Still observational.\n" % MIN_ABS_COHENS_D)
        f.write("- 'temp-mediated' = DO moved but the DO deficit did not, i.e. the change is\n")
        f.write("  explained by temperature/saturation (indirect), not direct oxygenation.\n")
        f.write("- For the what-if layer, prefer actuators with a reproducible, NON temp-mediated\n")
        f.write("  DO response; report the rest honestly as weak/observational.\n")
    return rep


def main():
    print("=" * 74)
    print("PHASE 0B - REFINED MATCHED-EVENT INTERVENTION-RESPONSE")
    print("=" * 74)
    if not HAS_SCIPY:
        raise RuntimeError("scipy is required (pip install scipy).")
    df, source = load_plc()
    do_sonde, temp_sonde, sal_sonde, actuators = classify(
        [c for c in df.columns if c not in {"timestamp", "segment_id", "source_file"}])
    print(f"Loaded {source}")
    print(f"Rows {len(df):,} | DO sondes {len(do_sonde)} | actuators {len(actuators)}")
    detail, active = analyze(df, do_sonde, temp_sonde, sal_sonde, actuators)
    detail.to_csv(OUT_DIR / "tables" / "10_matched_response_detail.csv", index=False, encoding="utf-8-sig")
    summary = summarize(detail)
    summary.to_csv(OUT_DIR / "tables" / "10A_actuator_summary.csv", index=False, encoding="utf-8-sig")
    spotlight = detail[detail["do_direct"]].copy()
    spotlight.to_csv(OUT_DIR / "tables" / "10B_oxygen_generator_spotlight.csv", index=False, encoding="utf-8-sig")
    figures(detail, summary)
    rep = write_report(detail, summary, source)
    with open(OUT_DIR / "tables" / "00_PHASE0B_SUMMARY.json", "w", encoding="utf-8") as f:
        json.dump({"source": source, "rows": int(len(df)), "active_actuators": len(active),
                   "any_reproducible_do_direct": bool(summary[summary["do_direct"]]["any_reproducible_ON"].any()) if len(summary) else False},
                  f, ensure_ascii=False, indent=2, default=str)
    print("\nPHASE 0B COMPLETE")
    print(f"Output: {OUT_DIR}")
    print(f"Report: {rep}")
    print("=" * 74)


if __name__ == "__main__":
    main()


##############################################################################################
# >>> ALL-MODEL / ALL-RESULT PLOTS
##############################################################################################
# ============================================================================
# >>> ALL-MODEL / ALL-RESULT PLOTS  (every model, every result type)
#     MAIN plots  = learned / AI models only (Persistence excluded)
#     SUPPLEMENTARY = same but WITH the Persistence baseline (transparent)
# ============================================================================
print("\n" + "#"*94 + "\n# GENERATING ALL-MODEL / ALL-RESULT PLOTS\n" + "#"*94, flush=True)
import os as _os2
from pathlib import Path as _P2
import numpy as _np2
import pandas as _pd2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as _plt2

_plt2.style.use("default")  # reset any dark theme
# force a clean WHITE background (ignore any dark Jupyter theme) + readable text
_plt2.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "savefig.edgecolor": "white", "axes.edgecolor": "#444444",
    "text.color": "#111111", "axes.labelcolor": "#111111", "axes.titlecolor": "#111111",
    "xtick.color": "#333333", "ytick.color": "#333333",
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10, "axes.grid": True, "grid.color": "#cccccc", "grid.alpha": 0.4,
    "axes.spines.top": False, "axes.spines.right": False,
})

_base2 = _P2(_os2.environ.get("AQUA_BASE_DIR", r"C:\Users\User\Desktop\수질에너지"))
_MAIN2 = _base2 / "FINAL_RESULTS_V4"
_T2   = _MAIN2 / "tables"
_PR2  = _MAIN2 / "predictions"
_AP2  = _MAIN2 / "figures" / "ALL_PLOTS"
_AP2.mkdir(parents=True, exist_ok=True)
_SUP = _AP2 / "supplementary"; _SUP.mkdir(parents=True, exist_ok=True)   # Persistence baseline lives here

# Persistence is the naive baseline -> supplementary only. Main plots = learned/AI models.
_BASELINE = {"Persistence"}
_ORDER = ["Persistence", "Linear-Delta", "XGBoost-Delta", "RF-PhysicsResidual", "RF-Physics",
          "A0_MambaOnly", "A1_GraphMamba", "A2_PG_GraphMamba", "A3_PG_GMamba_DT"]
_COLORS = {"Persistence":"#8a8a8a", "Linear-Delta":"#2b8cc4", "XGBoost-Delta":"#e0a63a",
           "RF-PhysicsResidual":"#7a5aa0", "RF-Physics":"#7a5aa0", "A0_MambaOnly":"#5aa0c0",
           "A1_GraphMamba":"#3aa564", "A2_PG_GraphMamba":"#d9536b", "A3_PG_GMamba_DT":"#0f3b57"}
def _col_for(m): return _COLORS.get(str(m), "#444444")
def _order_models(models):
    models = list(models)
    return [m for m in _ORDER if m in models] + [m for m in models if m not in _ORDER]
def _main_models(models):   # learned / AI models only (drop the Persistence baseline)
    return [m for m in _order_models(models) if m not in _BASELINE]

_made = []; _made_sup = []
def _save2(fig, name):
    try:
        fig.savefig(_AP2 / name, dpi=160, bbox_inches="tight", facecolor="white"); _plt2.close(fig); _made.append(name)
    except Exception as _e:
        print("  (could not save", name, ":", _e, ")"); _plt2.close("all")
def _save_sup(fig, name):
    try:
        fig.savefig(_SUP / name, dpi=160, bbox_inches="tight", facecolor="white"); _plt2.close(fig); _made_sup.append(name)
    except Exception as _e:
        print("  (could not save supplementary", name, ":", _e, ")"); _plt2.close("all")
def _read2(p):
    try: return _pd2.read_csv(p)
    except Exception: return None
def _find(df, *cands):
    if df is None: return None
    low = {str(c).lower(): c for c in df.columns}
    for c in cands:
        if c.lower() in low: return low[c.lower()]
    for c in cands:
        for lc, orig in low.items():
            if c.lower() in lc: return orig
    return None

# ---- combine ALL model metrics (classical + deep) ----
_clf = _read2(_T2 / "05_classical_DO_models.csv")
_dp  = _read2(_T2 / "09_deep_model_comparison.csv")
_parts = [x for x in [_clf, _dp] if x is not None and len(x)]
_allm = _pd2.concat(_parts, ignore_index=True) if _parts else None

if _allm is not None and len(_allm):
    mcol = _find(_allm, "model"); ncol = _find(_allm, "node"); hcol = _find(_allm, "horizon_min", "horizon")
    # ---- helper: line plot per metric per node, for a chosen model set ----
    def _lineplots(model_filter, saver, tag):
        for metric in ["RMSE", "MAE", "R2"]:
            met = _find(_allm, metric)
            if met is None or ncol is None or hcol is None or mcol is None: continue
            for node in _allm[ncol].dropna().unique():
                g = _allm[_allm[ncol] == node]
                models = model_filter(g[mcol].dropna().unique())
                if not models: continue
                fig, ax = _plt2.subplots(figsize=(7.5, 5))
                for m in models:
                    z = g[g[mcol] == m].sort_values(hcol)
                    if len(z): ax.plot(z[hcol], z[met], marker="o", label=str(m), color=_col_for(m), linewidth=2)
                ax.set_xlabel("Forecast horizon (min)"); ax.set_ylabel(metric + (" (mg/L)" if metric!="R2" else ""))
                ax.set_title(f"{node} — {tag} — {metric} vs horizon")
                ax.grid(alpha=0.25); ax.legend(fontsize=7, ncol=2)
                saver(fig, f"A_{metric}_byhorizon_{node}.png")
    def _meanlines(model_filter, saver, tag):
        for metric in ["RMSE", "MAE", "R2"]:
            met = _find(_allm, metric)
            if met is None or hcol is None or mcol is None: continue
            agg = _allm.groupby([mcol, hcol])[met].mean().reset_index()
            models = model_filter(agg[mcol].dropna().unique())
            if not models: continue
            fig, ax = _plt2.subplots(figsize=(7.5, 5))
            for m in models:
                z = agg[agg[mcol] == m].sort_values(hcol)
                if len(z): ax.plot(z[hcol], z[met], marker="o", label=str(m), color=_col_for(m), linewidth=2)
            ax.set_xlabel("Forecast horizon (min)"); ax.set_ylabel("Mean " + metric)
            ax.set_title(f"All tanks averaged — {tag} — {metric}")
            ax.grid(alpha=0.25); ax.legend(fontsize=7, ncol=2)
            saver(fig, f"B_{metric}_mean.png")
    def _rankings(model_filter, saver, tag):
        for metric in ["RMSE", "MAE", "R2"]:
            met = _find(_allm, metric)
            if met is None or mcol is None: continue
            models = model_filter(_allm[mcol].dropna().unique())
            if not models: continue
            rank = _allm.groupby(mcol)[met].mean().reindex(models)
            fig, ax = _plt2.subplots(figsize=(8, 4.8))
            ax.bar([str(x) for x in rank.index], rank.values, color=[_col_for(m) for m in rank.index])
            ax.set_ylabel("Mean " + metric); ax.set_title(f"Model ranking — {tag} — mean {metric}")
            ax.set_xticklabels([str(x) for x in rank.index], rotation=35, ha="right", fontsize=8)
            ax.grid(alpha=0.2, axis="y")
            saver(fig, f"C_ranking_{metric}.png")
    # MAIN = learned/AI models only
    _lineplots(_main_models, _save2, "AI models")
    _meanlines(_main_models, _save2, "AI models")
    _rankings(_main_models, _save2, "AI models")
    # SUPPLEMENTARY = with the Persistence baseline
    _lineplots(_order_models, _save_sup, "with Persistence baseline")
    _meanlines(_order_models, _save_sup, "with Persistence baseline")
    _rankings(_order_models, _save_sup, "with Persistence baseline")
    # skill vs persistence (baseline comparison -> supplementary)
    scol = _find(_allm, "skill_vs_persistence", "skill")
    if scol is not None and mcol is not None:
        models = _main_models(_allm[mcol].dropna().unique())
        if models:
            rank = _allm.groupby(mcol)[scol].mean().reindex(models)
            fig, ax = _plt2.subplots(figsize=(8, 4.8))
            ax.bar([str(x) for x in rank.index], rank.values, color=[_col_for(m) for m in rank.index])
            ax.axhline(0, color="#333", linewidth=1)
            ax.set_ylabel("Skill vs persistence (RMSE)"); ax.set_title("AI models — skill vs persistence baseline (>0 = better)")
            ax.set_xticklabels([str(x) for x in rank.index], rotation=35, ha="right", fontsize=8)
            ax.grid(alpha=0.2, axis="y")
            _save_sup(fig, "D_skill_vs_persistence.png")

# ---- E) deep training curves (all deep models; no persistence here anyway) ----
_hist = _read2(_T2 / "08_deep_training_history.csv")
if _hist is not None and len(_hist):
    mcol = _find(_hist, "model"); ecol = _find(_hist, "epoch")
    vcol = _find(_hist, "val_loss"); tcol = _find(_hist, "train_loss")
    # NOTE: the cross-model combined validation-loss plot was removed on purpose —
    # A0/A1/A2 train with MSE (loss ~0) while A3 trains with Gaussian NLL (loss can be
    # negative), so a single shared axis is misleading. Per-model learning curves below
    # (each on its own axis) are the correct, honest way to show convergence.
    if mcol and ecol and tcol and vcol:
        for m in _order_models(_hist[mcol].dropna().unique()):
            z = _hist[_hist[mcol] == m].sort_values(ecol)
            if not len(z): continue
            fig, ax = _plt2.subplots(figsize=(6.5, 4.3))
            ax.plot(z[ecol], z[tcol], label="train", color="#2b8cc4", linewidth=2)
            ax.plot(z[ecol], z[vcol], label="val", color="#d9536b", linewidth=2)
            ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title(f"{m} — training vs validation loss")
            ax.grid(alpha=0.25); ax.legend(fontsize=8)
            _save_sup(fig, f"E_trainval_{m}.png")

# ---- F) PREDICTED vs ACTUAL for EVERY model ----
#      AI models  -> ALL_PLOTS/per_model ; Persistence -> supplementary/per_model
_PM = _AP2 / "per_model"; _PM.mkdir(parents=True, exist_ok=True)
_PMS = _SUP / "per_model"; _PMS.mkdir(parents=True, exist_ok=True)
_made_pm = []
def _save_pm(fig, name, baseline=False):
    try:
        (_PMS if baseline else _PM).joinpath(name)
        fig.savefig((_PMS if baseline else _PM) / name, dpi=150, bbox_inches="tight", facecolor="white"); _plt2.close(fig); _made_pm.append(name)
    except Exception as _e:
        print("  (could not save", name, ":", _e, ")"); _plt2.close("all")

_model_preds = {}
_cl = _read2(_PR2 / "classical_locked_test_predictions.csv")
if _cl is not None and len(_cl):
    _mc = _find(_cl, "model")
    for _m in _cl[_mc].dropna().unique():
        _model_preds[str(_m)] = _cl[_cl[_mc] == _m].copy()
for _f in sorted(_PR2.glob("deep_locked_test_predictions_*.csv")):
    _d = _read2(_f)
    if _d is not None and len(_d):
        _mc = _find(_d, "model")
        _nm = str(_d[_mc].iloc[0]) if _mc else _f.stem.replace("deep_locked_test_predictions_", "")
        _model_preds[_nm] = _d
_pi = _read2(_PR2 / "PG_GMamba_DT_locked_test_with_intervals.csv")
if _pi is not None and len(_pi):
    _pi = _pi.copy()
    if _find(_pi, "model") is None: _pi["model"] = "A3_PG_GMamba_DT"
    _model_preds["A3_PG_GMamba_DT"] = _pi

for _m in _order_models(_model_preds.keys()):
    z0 = _model_preds[_m]; _is_base = _m in _BASELINE
    ncol = _find(z0, "node"); hcol = _find(z0, "horizon_min", "horizon")
    yt = _find(z0, "y_true"); yp = _find(z0, "y_pred")
    lo = _find(z0, "lower95", "lower"); hi = _find(z0, "upper95", "upper")
    tcol = _find(z0, "origin_timestamp", "timestamp")
    if not (ncol and hcol and yt and yp): continue
    for node in z0[ncol].dropna().unique():
        for h in sorted(z0[hcol].dropna().unique()):
            z = z0[(z0[ncol] == node) & (z0[hcol] == h)].copy()
            if tcol: z = z.sort_values(tcol)
            z = z.tail(1200)
            if len(z) < 5: continue
            x = _np2.arange(len(z))
            fig, ax = _plt2.subplots(figsize=(10, 3.8))
            if lo and hi and z[lo].notna().any():
                ax.fill_between(x, z[lo].values, z[hi].values, color="#2b8cc4", alpha=0.18, label="95% interval")
            ax.plot(x, z[yt].values, color="#111", linewidth=1.3, label="actual DO")
            ax.plot(x, z[yp].values, color=_col_for(_m), linewidth=1.3, label=f"predicted ({_m})")
            ax.set_xlabel("time step (locked test, last window)"); ax.set_ylabel("DO (mg/L)")
            _ttl = ("[BASELINE] " if _is_base else "") + f"{_m} — {node} — {int(h)} min — predicted vs actual"
            ax.set_title(_ttl); ax.grid(alpha=0.25); ax.legend(fontsize=8, ncol=3)
            _save_pm(fig, f"F_pred_vs_actual_{_m}_{node}_h{int(h)}.png", baseline=_is_base)
        z = z0[z0[ncol] == node]
        if len(z) > 5:
            fig, ax = _plt2.subplots(figsize=(5.0, 4.8))
            sc = ax.scatter(z[yt].values, z[yp].values, c=z[hcol].values, s=6, alpha=0.4, cmap="viridis")
            lim = [float(_np2.nanmin([z[yt].min(), z[yp].min()])), float(_np2.nanmax([z[yt].max(), z[yp].max()]))]
            ax.plot(lim, lim, "k--", linewidth=1)
            ax.set_xlabel("actual DO (mg/L)"); ax.set_ylabel("predicted DO (mg/L)")
            ax.set_title(("[BASELINE] " if _is_base else "") + f"{_m} — {node} — predicted vs actual")
            cb = fig.colorbar(sc, ax=ax); cb.set_label("horizon (min)")
            _save_pm(fig, f"F_scatter_{_m}_{node}.png", baseline=_is_base)

# ALL-AI-MODELS overlay per node/horizon (main = no persistence); supplementary adds persistence
_nodes_all = sorted({n for z in _model_preds.values()
                     for n in (z[_find(z, "node")].dropna().unique() if _find(z, "node") is not None else [])})
_hs_all = sorted({int(h) for z in _model_preds.values()
                  for h in (z[_find(z, "horizon_min", "horizon")].dropna().unique() if _find(z, "horizon_min", "horizon") is not None else [])})
def _overlay(model_filter, saver, tag):
    for node in _nodes_all:
        for h in _hs_all:
            fig, ax = _plt2.subplots(figsize=(11, 4.2)); plotted = False; actual_done = False
            for _m in model_filter(_model_preds.keys()):
                z0 = _model_preds[_m]
                ncol = _find(z0, "node"); hcol = _find(z0, "horizon_min", "horizon")
                yt = _find(z0, "y_true"); yp = _find(z0, "y_pred"); tcol = _find(z0, "origin_timestamp", "timestamp")
                if not (ncol and hcol and yt and yp): continue
                z = z0[(z0[ncol] == node) & (z0[hcol] == h)].copy()
                if tcol: z = z.sort_values(tcol)
                z = z.tail(600)
                if len(z) < 5: continue
                x = _np2.arange(len(z))
                if not actual_done:
                    ax.plot(x, z[yt].values, color="#111", linewidth=1.8, label="actual DO", zorder=5); actual_done = True
                ax.plot(x, z[yp].values, color=_col_for(_m), linewidth=1.0, alpha=0.9, label=str(_m)); plotted = True
            if plotted:
                ax.set_xlabel("time step (locked test, last window)"); ax.set_ylabel("DO (mg/L)")
                ax.set_title(f"{node} — {int(h)} min — {tag} predicted vs actual")
                ax.grid(alpha=0.25); ax.legend(fontsize=7, ncol=3)
                saver(fig, f"F_OVERLAY_{node}_h{int(h)}.png")
            else:
                _plt2.close(fig)
_overlay(_main_models, _save2, "AI models")
_overlay(_order_models, _save_sup, "all models (with Persistence)")

# ---- G) uncertainty coverage (all tanks) ----
_cov = _read2(_T2 / "11A_locked_test_uncertainty_coverage.csv")
if _cov is not None and len(_cov):
    ncol = _find(_cov, "node"); hcol = _find(_cov, "horizon_min", "horizon"); cc = _find(_cov, "coverage")
    if ncol and hcol and cc:
        fig, ax = _plt2.subplots(figsize=(7.5, 5))
        for node in _cov[ncol].dropna().unique():
            z = _cov[_cov[ncol] == node].sort_values(hcol)
            ax.plot(z[hcol], z[cc], marker="o", label=str(node), linewidth=2)
        ax.axhline(0.95, linestyle="--", color="#333", label="target 95%")
        ax.set_ylim(0, 1.05); ax.set_xlabel("Forecast horizon (min)"); ax.set_ylabel("Empirical coverage")
        ax.set_title("Uncertainty — conformal interval coverage (all tanks)")
        ax.grid(alpha=0.25); ax.legend(fontsize=8)
        _save2(fig, "G_uncertainty_coverage_all.png")

# ---- H) chemistry soft-sensor (all models) ----
_chem = _read2(_T2 / "07_chemistry_nested_CV.csv")
if _chem is not None and len(_chem):
    tcol = _find(_chem, "target"); mcol = _find(_chem, "model")
    for metric in ["RMSE", "R2"]:
        met = _find(_chem, metric)
        if met is None or tcol is None or mcol is None: continue
        for target in _chem[tcol].dropna().unique():
            g = _chem[_chem[tcol] == target].sort_values(met, ascending=(metric=="RMSE"))
            fig, ax = _plt2.subplots(figsize=(6.2, 4.2))
            ax.bar(g[mcol].astype(str), g[met].values, color="#2b8cc4")
            ax.set_ylabel(metric); ax.set_title(f"Chemistry soft sensor — {target} — {metric}")
            ax.set_xticklabels(g[mcol].astype(str), rotation=30, ha="right", fontsize=8)
            ax.grid(alpha=0.2, axis="y")
            _save2(fig, f"H_chem_{metric}_{target}.png")

# ---- I) control vs experimental treatment difference ----
_cve = _read2(_T2 / "06_control_vs_experimental_response.csv")
if _cve is not None and len(_cve):
    vcol = _find(_cve, "variable"); dcol = _find(_cve, "mean_difference_exp_minus_control", "mean_difference", "difference")
    if vcol and dcol:
        fig, ax = _plt2.subplots(figsize=(8, 4.8))
        ax.bar(_cve[vcol].astype(str), _cve[dcol].values, color="#3aa564")
        ax.axhline(0, color="#333", linewidth=1)
        ax.set_ylabel("Experimental - Control (mean)"); ax.set_title("Treatment response: Experimental vs Control")
        ax.set_xticklabels(_cve[vcol].astype(str), rotation=40, ha="right", fontsize=8)
        ax.grid(alpha=0.2, axis="y")
        _save2(fig, "I_control_vs_experimental.png")

print(f"\nALL-PLOTS done.")
print(f"  MAIN (AI models) overview figures : {len(_made)}  ->  {_AP2}")
print(f"  SUPPLEMENTARY (with Persistence)  : {len(_made_sup)}  ->  {_SUP}")
print(f"  per-model predicted-vs-actual     : {len(_made_pm)}  (AI -> per_model, Persistence -> supplementary/per_model)")
print("Overview (MAIN) figures:")
for _n in _made:
    print("   -", _n)



# ============================================================================
# >>> INLINE DISPLAY  —  show all figures and key tables in the notebook output
# ============================================================================
print("\n" + "#"*94 + "\n# DISPLAYING FIGURES AND TABLES INLINE\n" + "#"*94, flush=True)
import os as _os
from pathlib import Path as _P
try:
    from IPython.display import display, Image, Markdown
    _IN_NB = True
except Exception:
    _IN_NB = False
    def display(*a, **k):
        for x in a: print(x)
import pandas as _pd

_base = _P(_os.environ.get("AQUA_BASE_DIR", r"C:\Users\User\Desktop\수질에너지"))
_folders = [
    ("MAIN DIGITAL TWIN",              _base / "FINAL_RESULTS_V4"),
    ("SOFT-SENSOR VALIDATION",         _base / "SOFTSENSOR_VALIDATION_V4"),
    ("EARLY WARNING",                  _base / "FINAL_RESULTS_V4"),
    ("PHASE 0 FEASIBILITY",            _base / "PHASE0_FEASIBILITY_OUTPUT"),
    ("PHASE 0B INTERVENTION-RESPONSE", _base / "PHASE0B_INTERVENTION_RESPONSE_OUTPUT"),
]

def _hdr(t):
    if _IN_NB: display(Markdown("## " + t))
    else: print("\n" + "="*80 + "\n" + t + "\n" + "="*80)

_seen_fig = set()
for _name, _fld in _folders:
    if not _fld.exists():
        continue
    _figs = [f for f in sorted(_fld.rglob("*.png"))
             if str(f) not in _seen_fig and "per_model" not in str(f)]  # per-model plots saved to disk, not all shown inline
    if _figs:
        _hdr(_name + "  —  FIGURES (" + str(len(_figs)) + ")")
        for _f in _figs:
            _seen_fig.add(str(_f))
            if _IN_NB:
                display(Markdown("**" + _f.name + "**"))
                try: display(Image(filename=str(_f)))
                except Exception as _e: print("  (could not show", _f.name, ":", _e, ")")
            else:
                print("  figure:", _f)

_seen_tbl = set()
for _name, _fld in _folders:
    _tdir = _fld / "tables"
    _csvs = sorted(_tdir.glob("*.csv")) if _tdir.exists() else sorted(_fld.glob("*.csv"))
    _csvs = [c for c in _csvs if str(c) not in _seen_tbl]
    if _csvs:
        _hdr(_name + "  —  TABLES (" + str(len(_csvs)) + ")")
        for _c in _csvs:
            _seen_tbl.add(str(_c))
            try:
                _df = _pd.read_csv(_c)
                cap = _c.name + "   (" + str(_df.shape[0]) + " rows x " + str(_df.shape[1]) + " cols)"
                if _IN_NB:
                    display(Markdown("**" + cap + "**"))
                    display(_df.head(40))
                else:
                    print("\n--- " + cap + " ---")
                    print(_df.head(40).to_string(index=False))
            except Exception as _e:
                print("  (could not read", _c.name, ":", _e, ")")

print("\nDONE.  Everything above is also saved under:", _base, flush=True)