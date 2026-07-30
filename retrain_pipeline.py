"""
retrain_pipeline.py
====================
This is a direct port of the real, executed methodology from
`Breaker_Trip_Prediction_v10_Roster_Integrated_MAPPING_FIXED.ipynb` — not a
re-derived approximation. The panel construction, feature formulas, and model
choice below were copied from (and verified against) that notebook's own
output when it was actually run against the real uploaded data files.

KEY FACT THIS MODULE ENCODES: the model predicts at GRID/SUBSTATION level, one
row per (GRID_NORM, WEEK_START) — not per individual breaker. Breaker-name
matching only succeeds for ~23% of historical trips (the roster lists every
*installed* breaker; the trip logs only contain breakers that have actually
tripped), so breaker-level prediction would be statistically unfounded.
Substation-level matching succeeds for ~88%, which is what this model uses.

------------------------------------------------------------------------------
MINIMUM REQUIRED COLUMNS IN AN UPLOADED FILE (.xlsx or .csv)
------------------------------------------------------------------------------
Mandatory: GRID, EQUIPMENT, DATE (accepted alt headers below).
Optional: Outage Type / TYPE (keeps only genuine BD rows if present), and a
fault-category column (Fault sub category preferred, then Fault Main
Category, then Fault Category) for the fault-category breakdown only.
"""

import os
import re
import shutil
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score, recall_score, confusion_matrix,
)

try:
    from imblearn.ensemble import BalancedRandomForestClassifier
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False

# =====================================================================================
# Column-name matching for uploads
# =====================================================================================
COLUMN_ALIASES = {
    "GRID": ["GRID", "GRID/LINE NAME", "GRID NAME", "SUBSTATION"],
    "EQUIPMENT": ["EQUIPMENT", "FEEDER", "BREAKER", "EQUIPMENT NAME"],
    "DATE": ["DATE", "FROM DT", "TRIP DATE", "FROM DATE"],
    "OUTAGE_TYPE": ["OUTAGE TYPE", "TYPE"],
    "FAULT_CATEGORY": ["FAULT SUB CATEGORY", "FAULT MAIN CATEGORY", "FAULT CATEGORY",
                        "FAULT CATEGORY (TRANSIENT / OVERLOAD/ PROT RELATED /OTHERS)"],
}


def _norm_header(h):
    return re.sub(r"\s+", " ", str(h).strip().upper())


def _find_column(df, canonical_name):
    aliases = {_norm_header(a) for a in COLUMN_ALIASES[canonical_name]}
    for col in df.columns:
        if _norm_header(col) in aliases:
            return col
    return None


# =====================================================================================
# canonical_key — copied verbatim from the real notebook (Section 3.2). This is the
# SAME normalization used for every GRID/SUBSTATION_NAME in the original pipeline, so
# new uploads land on the same GRID_NORM keys as the historical data.
# =====================================================================================
ROMAN_MAP = {'VIII': '8', 'VII': '7', 'VI': '6', 'V': '5', 'IV': '4', 'III': '3', 'II': '2', 'I': '1'}
GENERIC_SUFFIX_WORDS = {'GRID', 'STATION', 'SWITCHING', 'SUBSTATION', 'SUB', 'FACILITY',
                         'CENTER', 'CENTRE', 'BUILDING', 'DEPOT'}
TYPE_TOKENS = {'GIS', 'AIS'}
ALIAS_MAP = {'DU': 'DELHI UNIVERSITY', 'FC': 'FACILITY CENTER'}


def canonical_key(s, keep_type=False):
    if pd.isna(s):
        return None
    s = str(s).upper()
    s = re.sub(r'[()]', ' ', s)
    s = re.sub(r'[\-/]', ' ', s)
    s = re.sub(r'\b\d+\s*K\.?\s*V\.?\b', ' ', s)
    s = re.sub(r'\bK\.?V\.?\b', ' ', s)
    s = re.sub(r'[^A-Z0-9 ]+', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    out = []
    for t in s.split(' '):
        if t in ALIAS_MAP:
            out.extend(ALIAS_MAP[t].split(' '))
        elif t in GENERIC_SUFFIX_WORDS:
            continue
        elif t in TYPE_TOKENS and not keep_type:
            continue
        elif t in ROMAN_MAP:
            out.append(ROMAN_MAP[t])
        else:
            out.append(t)
    return ' '.join(out).strip()


def normalize_fault_category(s):
    if pd.isna(s):
        return "Other"
    s = str(s).strip()
    if s == "" or s.lower() in ("nan", "none", "-"):
        return "Other"
    return re.sub(r"\s+", " ", s).title()


# =====================================================================================
# Real IMD monthly climate normals for Delhi (1991-2020) + documented monsoon dates —
# copied verbatim from the notebook's Section 8. Used to extend weather beyond the
# data the notebook was actually anchored to.
# =====================================================================================
MONTHLY_NORMALS = {
    1: dict(temp_max=20.0, temp_min=7.5, rainfall_mm=20.0, humidity=72),
    2: dict(temp_max=23.0, temp_min=11.0, rainfall_mm=20.0, humidity=65),
    3: dict(temp_max=29.0, temp_min=16.0, rainfall_mm=15.0, humidity=50),
    4: dict(temp_max=36.0, temp_min=22.0, rainfall_mm=10.0, humidity=35),
    5: dict(temp_max=40.0, temp_min=27.0, rainfall_mm=20.0, humidity=35),
    6: dict(temp_max=39.0, temp_min=28.0, rainfall_mm=74.1, humidity=50),
    7: dict(temp_max=35.0, temp_min=27.0, rainfall_mm=237.0, humidity=75),
    8: dict(temp_max=34.0, temp_min=26.0, rainfall_mm=253.0, humidity=78),
    9: dict(temp_max=34.0, temp_min=25.0, rainfall_mm=123.0, humidity=70),
    10: dict(temp_max=34.0, temp_min=19.0, rainfall_mm=10.0, humidity=55),
    11: dict(temp_max=28.0, temp_min=12.0, rainfall_mm=5.6, humidity=55),
    12: dict(temp_max=21.0, temp_min=8.0, rainfall_mm=10.0, humidity=65),
}
# Known monsoon onset/withdrawal by year; falls back to a generic Jun27-Sep27 window
# for any year not listed here (same fallback rule the notebook used for 2026).
MONSOON_DATES = {
    2023: (pd.Timestamp('2023-06-25'), pd.Timestamp('2023-09-30')),
    2024: (pd.Timestamp('2024-06-28'), pd.Timestamp('2024-09-30')),
    2025: (pd.Timestamp('2025-06-29'), pd.Timestamp('2025-09-24')),
}
SEASON_MAP = {12: 'WINTER', 1: 'WINTER', 2: 'WINTER', 3: 'SPRING', 4: 'SPRING', 5: 'SUMMER',
              6: 'MONSOON', 7: 'MONSOON', 8: 'MONSOON', 9: 'MONSOON', 10: 'AUTUMN', 11: 'AUTUMN'}


def weather_for_week(week_start):
    month = week_start.month
    year = week_start.year
    n = MONTHLY_NORMALS[month]
    onset, withdrawal = MONSOON_DATES.get(year, (pd.Timestamp(f'{year}-06-27'), pd.Timestamp(f'{year}-09-27')))
    is_monsoon_active = int(onset <= week_start <= withdrawal)
    monsoon_active_days = 7 if is_monsoon_active else 0
    return {
        "TEMP_MAX_AVG": n["temp_max"], "TEMP_MIN_AVG": n["temp_min"],
        "RAINFALL_TOTAL": n["rainfall_mm"] / 4.3,  # monthly total -> weekly share
        "HUMIDITY_AVG": n["humidity"], "MONSOON_ACTIVE_DAYS": monsoon_active_days,
    }


# =====================================================================================
# Step 1 — validate an uploaded file
# =====================================================================================
def validate_upload(raw_df):
    messages = []
    col_grid = _find_column(raw_df, "GRID")
    col_equip = _find_column(raw_df, "EQUIPMENT")
    col_date = _find_column(raw_df, "DATE")

    missing = [name for name, col in [("GRID", col_grid), ("EQUIPMENT", col_equip), ("DATE", col_date)] if col is None]
    if missing:
        messages.append(f"❌ Missing mandatory column(s): {', '.join(missing)}. "
                         f"Accepted header names: " + "; ".join(f"{k}={COLUMN_ALIASES[k]}" for k in missing))
        return False, messages, None

    col_outage = _find_column(raw_df, "OUTAGE_TYPE")
    col_fault = _find_column(raw_df, "FAULT_CATEGORY")

    out = pd.DataFrame({
        "GRID": raw_df[col_grid],
        "EQUIPMENT": raw_df[col_equip],
        "DATE": pd.to_datetime(raw_df[col_date], errors="coerce"),
    })
    out["FAULT_CATEGORY"] = raw_df[col_fault].apply(normalize_fault_category) if col_fault else np.nan

    n_total = len(out)
    out = out.dropna(subset=["GRID", "EQUIPMENT", "DATE"])
    n_dropped = n_total - len(out)
    if n_dropped:
        messages.append(f"⚠️ Dropped {n_dropped} row(s) with a blank/unparseable GRID, EQUIPMENT, or DATE.")

    if col_outage:
        keep = raw_df.loc[out.index, col_outage].astype(str).str.upper().str.strip().isin(["BREAK DOWN", "BD", "BREAKDOWN"])
        n_non_bd = (~keep).sum()
        out = out[keep]
        messages.append(f"ℹ️ Outage-type column found — kept {keep.sum()} genuine breakdown row(s), "
                         f"excluded {n_non_bd} non-breakdown row(s).")
    else:
        messages.append("⚠️ No Outage Type / TYPE column found — every row is assumed to already be a genuine breakdown trip.")

    if col_fault is None:
        messages.append("ℹ️ No fault-category column found — these rows count toward the model but won't feed the fault-category chart.")

    if out.empty:
        messages.append("❌ No usable rows remain after cleaning.")
        return False, messages, None

    out["GRID_NORM"] = out["GRID"].apply(canonical_key)
    messages.append(f"✅ {len(out)} usable row(s) after validation and cleaning.")
    return True, messages, out.reset_index(drop=True)


# =====================================================================================
# Step 2 — map to the known grid roster (exact canonical-key match only; no fuzzy
# library dependency — new data for an existing grid should already spell it the
# same way as its own historical records)
# =====================================================================================
def map_to_known_grids(cleaned_df, known_grid_norms):
    known = set(known_grid_norms)
    matched = cleaned_df["GRID_NORM"].isin(known)
    stats = {
        "n_rows": len(cleaned_df),
        "matched": int(matched.sum()),
        "match_rate": float(matched.mean()) if len(cleaned_df) else 0.0,
        "new_grids": sorted(set(cleaned_df.loc[~matched, "GRID_NORM"].dropna().unique())),
    }
    return cleaned_df, stats


# =====================================================================================
# Step 3 — keep only genuinely new weeks
# =====================================================================================
def week_start(dt):
    return pd.Timestamp(dt).to_period('W-SUN').start_time


def filter_to_new_weeks(mapped_df, current_max_week):
    mapped_df = mapped_df.copy()
    mapped_df["WEEK_START"] = mapped_df["DATE"].apply(week_start)
    is_new = mapped_df["WEEK_START"] > pd.Timestamp(current_max_week)
    n_skipped = int((~is_new).sum())
    return mapped_df[is_new].copy(), n_skipped


# =====================================================================================
# Step 4 — extend the grid x week panel, recompute every feature exactly as the
# notebook does (all shift(1)-based, no leakage)
# =====================================================================================
def add_hist_features(g):
    g = g.sort_values('WEEK_START').copy()
    s = g['TRIPS_THIS_WEEK']
    shifted = s.shift(1)
    g['LAG_1W'], g['LAG_2W'], g['LAG_4W'] = shifted, s.shift(2), s.shift(4)
    g['TRIPS_LAST_4W'] = shifted.rolling(4, min_periods=1).sum()
    g['TRIPS_LAST_8W'] = shifted.rolling(8, min_periods=1).sum()
    g['HIST_TRIP_RATE'] = shifted.expanding(min_periods=1).mean()
    rec, last_idx = np.full(len(s), np.nan), None
    for i in range(len(s)):
        if last_idx is not None:
            rec[i] = i - last_idx
        if s.values[i] > 0:
            last_idx = i
    g['WEEKS_SINCE_LAST_TRIP'] = rec
    g['GRID_TRIP_COUNT_TO_DATE'] = shifted.expanding(min_periods=1).sum()
    g['LAG_3W'] = shifted.shift(2)
    g['LAG_6W'] = shifted.shift(5)
    trips_last_4w = shifted.rolling(4, min_periods=1).sum()
    trips_prior_4w = shifted.shift(4).rolling(4, min_periods=1).sum()
    g['TREND_4W'] = trips_last_4w - trips_prior_4w
    g['GRID_AGE_WEEKS'] = np.arange(len(g))
    return g


def add_target(g):
    g = g.sort_values('WEEK_START').copy()
    vals = g['TRIPS_THIS_WEEK'].values
    n = len(g)
    tgt = np.full(n, np.nan)
    for i in range(n):
        window = vals[i + 1:i + 5]
        tgt[i] = np.nan if len(window) < 4 else float(window.sum() > 0)
    g['TARGET_TRIP_4W'] = tgt
    return g


def extend_panel(full_panel, grid_to_roster, mapped_new_df):
    full_panel = full_panel.copy()
    current_max_week = full_panel["WEEK_START"].max()
    new_weeks = sorted(w for w in mapped_new_df["WEEK_START"].unique() if w > current_max_week)
    all_new_weeks = (pd.date_range(current_max_week + pd.Timedelta(days=7), max(new_weeks), freq="7D")
                      if new_weeks else pd.DatetimeIndex([]))

    grids = sorted(full_panel["GRID_NORM"].unique())
    grid_kv_lookup = full_panel.drop_duplicates(subset=["GRID_NORM"]).set_index("GRID_NORM")["GRID_KV"].to_dict() \
        if "GRID_KV" in full_panel.columns else {}

    new_rows = []
    for wk in all_new_weeks:
        for g in grids:
            new_rows.append({"GRID_NORM": g, "WEEK_START": wk, "TRIPS_THIS_WEEK": 0,
                              "GRID_KV": grid_kv_lookup.get(g)})
    if new_rows:
        keep_cols = ["GRID_NORM", "WEEK_START", "TRIPS_THIS_WEEK"] + (["GRID_KV"] if grid_kv_lookup else [])
        panel_v2 = pd.concat([full_panel[keep_cols], pd.DataFrame(new_rows)[keep_cols]], ignore_index=True)
    else:
        keep_cols = ["GRID_NORM", "WEEK_START", "TRIPS_THIS_WEEK"] + (["GRID_KV"] if grid_kv_lookup else [])
        panel_v2 = full_panel[keep_cols].copy()

    inc = mapped_new_df[mapped_new_df["GRID_NORM"].isin(grids)].groupby(["GRID_NORM", "WEEK_START"]).size() \
        .reset_index(name="INC")
    panel_v2 = panel_v2.merge(inc, on=["GRID_NORM", "WEEK_START"], how="left")
    panel_v2["INC"] = panel_v2["INC"].fillna(0)
    panel_v2["TRIPS_THIS_WEEK"] = panel_v2["TRIPS_THIS_WEEK"] + panel_v2["INC"]
    panel_v2 = panel_v2.drop(columns=["INC"]).sort_values(["GRID_NORM", "WEEK_START"]).reset_index(drop=True)

    n_trips_added = int(inc["INC"].sum()) if len(inc) else 0
    return panel_v2, len(all_new_weeks), n_trips_added


def compute_features(panel_v2, grid_to_roster):
    panel_v2 = panel_v2.groupby('GRID_NORM', group_keys=True).apply(add_hist_features, include_groups=False)
    panel_v2 = panel_v2.reset_index(level=0).reset_index(drop=True)
    panel_v2 = panel_v2.groupby('GRID_NORM', group_keys=True).apply(add_target, include_groups=False)
    panel_v2 = panel_v2.reset_index(level=0).reset_index(drop=True)

    sys_series = panel_v2.groupby('WEEK_START')['TRIPS_THIS_WEEK'].sum().rename('SYS_TRIPS_THIS_WEEK').reset_index()
    sys_series = sys_series.sort_values('WEEK_START')
    sys_series['SYS_TRIPS_LAST_4W'] = sys_series['SYS_TRIPS_THIS_WEEK'].shift(1).rolling(4, min_periods=1).sum()
    panel_v2 = panel_v2.merge(sys_series[['WEEK_START', 'SYS_TRIPS_LAST_4W']], on='WEEK_START', how='left')

    panel_v2['MONTH'] = panel_v2['WEEK_START'].dt.month
    panel_v2['SEASON'] = panel_v2['MONTH'].map(SEASON_MAP)
    panel_v2['IS_MONSOON'] = (panel_v2['SEASON'] == 'MONSOON').astype(int)
    panel_v2['IS_SUMMER'] = (panel_v2['SEASON'] == 'SUMMER').astype(int)

    panel_v2 = panel_v2.merge(grid_to_roster, on='GRID_NORM', how='left')

    panel_v2['GRID_RISK_PERCENTILE'] = panel_v2.groupby('WEEK_START')['HIST_TRIP_RATE'].rank(pct=True)
    panel_v2['MONSOON_X_HIST_RATE'] = panel_v2['IS_MONSOON'] * panel_v2['HIST_TRIP_RATE']

    weather_rows = panel_v2['WEEK_START'].drop_duplicates().apply(weather_for_week).apply(pd.Series)
    weather_rows['WEEK_START'] = panel_v2['WEEK_START'].drop_duplicates().values
    panel_v2 = panel_v2.merge(weather_rows, on='WEEK_START', how='left')

    for col in ['SEASON_AUTUMN', 'SEASON_SPRING']:
        flag_season = col.replace('SEASON_', '')
        panel_v2[col] = (panel_v2['SEASON'] == flag_season).astype(int)

    roster_feature_cols = ['BREAKER_COUNT', 'FEEDER_COUNT', 'PCT_66KV', 'N_COMPONENT_TYPES']
    for col in roster_feature_cols:
        if col in panel_v2.columns:
            panel_v2[col] = panel_v2[col].fillna(panel_v2[col].median())
    if 'GRID_KV' in panel_v2.columns:
        panel_v2['GRID_KV'] = panel_v2['GRID_KV'].fillna(-1)

    panel_v2 = panel_v2.sort_values(['GRID_NORM', 'WEEK_START']).reset_index(drop=True)
    return panel_v2


# =====================================================================================
# Step 5 — refit: CalibratedClassifierCV(BalancedRandomForestClassifier), the model
# the real notebook's own 7-model benchmark + tuning found best. Uses the notebook's
# own discovered hyperparameters rather than re-running the full search every time.
# =====================================================================================
def train_model(model_df, feature_cols, val_frac=0.15, test_frac=0.15):
    trainable = model_df.dropna(subset=["TARGET_TRIP_4W"] + list(feature_cols)).copy()
    trainable = trainable.sort_values("WEEK_START").reset_index(drop=True)
    c1 = trainable["WEEK_START"].quantile(1 - val_frac - test_frac)
    c2 = trainable["WEEK_START"].quantile(1 - test_frac)

    train = trainable[trainable["WEEK_START"] <= c1]
    val = trainable[(trainable["WEEK_START"] > c1) & (trainable["WEEK_START"] <= c2)]
    test = trainable[trainable["WEEK_START"] > c2]

    X_train, y_train = train[feature_cols], train["TARGET_TRIP_4W"].astype(int)
    X_val, y_val = val[feature_cols], val["TARGET_TRIP_4W"].astype(int)
    X_test, y_test = test[feature_cols], test["TARGET_TRIP_4W"].astype(int)

    if HAS_IMBLEARN:
        base = BalancedRandomForestClassifier(
            n_estimators=200, max_depth=4, min_samples_leaf=8, max_features='log2',
            sampling_strategy=0.75, random_state=42, n_jobs=-1)
    else:
        base = RandomForestClassifier(
            n_estimators=200, max_depth=4, min_samples_leaf=8, max_features='log2',
            class_weight='balanced_subsample', random_state=42, n_jobs=-1)

    model = CalibratedClassifierCV(base, method='isotonic', cv=3)
    model.fit(X_train, y_train)

    val_proba = model.predict_proba(X_val)[:, 1]
    from sklearn.metrics import precision_recall_curve
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_proba)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-12)
    best_idx = int(np.nanargmax(f1s[:-1])) if len(thresholds) else 0
    best_threshold = float(thresholds[best_idx]) if len(thresholds) else 0.5

    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= best_threshold).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, test_proba)) if y_test.nunique() > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_test, test_proba)) if y_test.nunique() > 1 else float("nan"),
        "precision_at_best_f1": float(precision_score(y_test, test_pred)) if test_pred.sum() else 0.0,
        "recall_at_best_f1": float(recall_score(y_test, test_pred)) if y_test.sum() else 0.0,
        "confusion_matrix": confusion_matrix(y_test, test_pred).tolist(),
        "train_cutoff": str(c1.date()), "val_cutoff": str(c2.date()),
        "data_min_week": str(trainable["WEEK_START"].min().date()),
        "data_max_week": str(trainable["WEEK_START"].max().date()),
        "train_shape": list(train.shape), "val_shape": list(val.shape), "test_shape": list(test.shape),
        "train_positive_rate": float(y_train.mean()), "val_positive_rate": float(y_val.mean()),
        "test_positive_rate": float(y_test.mean()),
        "model_name": "CalibratedClassifierCV(BalancedRandomForestClassifier) — isotonic calibration"
                      if HAS_IMBLEARN else "CalibratedClassifierCV(RandomForestClassifier, balanced) — imbalanced-learn not installed, fallback used",
        "n_grids": int(model_df["GRID_NORM"].nunique()),
        "threshold": best_threshold,
    }

    order = np.argsort(-test_proba)
    y_sorted = y_test.values[order]
    n_test = len(y_sorted)
    rows = []
    for pct in [1, 2, 5, 10, 20]:
        k = max(1, int(round(n_test * pct / 100)))
        captured = int(y_sorted[:k].sum())
        total_pos = int(y_sorted.sum())
        precision = captured / k if k else 0.0
        recall = captured / total_pos if total_pos else 0.0
        lift = (recall * n_test / k) if k and recall else 0.0
        rows.append({"top_%": pct, "breaker_weeks_flagged": k, "trips_captured": captured,
                      "precision": precision, "recall": recall, "lift_vs_random": lift})
    topk_table = pd.DataFrame(rows)

    return model, metrics, topk_table, best_threshold


# =====================================================================================
# Step 6 — save
# =====================================================================================
def save_bundle(bundle_path, model, feature_cols, threshold, metrics, panel_v2,
                 grid_to_roster, substation_mapping, breaker_mapping, roster_breakers,
                 fault_events, topk_table):
    import joblib
    if os.path.exists(bundle_path):
        backup_path = bundle_path.replace(".joblib", f"_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.joblib")
        shutil.copy2(bundle_path, backup_path)

    bundle = {
        "model": model, "feature_cols": feature_cols, "threshold": threshold, "metrics": metrics,
        "full_panel": panel_v2, "model_df": panel_v2.dropna(subset=["TARGET_TRIP_4W"] + list(feature_cols)),
        "grid_to_roster": grid_to_roster, "substation_mapping": substation_mapping,
        "breaker_mapping": breaker_mapping, "roster_breakers": roster_breakers,
        "fault_events": fault_events, "topk_table": topk_table,
    }
    tmp_path = bundle_path + ".tmp"
    joblib.dump(bundle, tmp_path, compress=3)
    os.replace(tmp_path, bundle_path)
    return bundle


# =====================================================================================
# Fault-category lookup rebuild
# =====================================================================================
def rebuild_fault_events(existing_fault_events, new_mapped_df, substation_mapping):
    if new_mapped_df is None or new_mapped_df.empty:
        return existing_fault_events
    add = new_mapped_df[new_mapped_df["FAULT_CATEGORY"].notna()].copy()
    if add.empty:
        return existing_fault_events
    sm_mapped = substation_mapping[substation_mapping["MAPPED"]][["SUBSTATION_NAME", "MATCHED_GRID_NORM"]]
    add = add.merge(sm_mapped, left_on="GRID_NORM", right_on="MATCHED_GRID_NORM", how="left")
    add = add.rename(columns={"DATE": "FROM DT", "FAULT_CATEGORY": "FAULT_CAT_FINAL"})
    add = add[["SUBSTATION_NAME", "EQUIPMENT", "FROM DT", "FAULT_CAT_FINAL"]]
    return pd.concat([existing_fault_events, add], ignore_index=True)


def fault_breakdown(substation_name, fault_events, min_events=3):
    """Historical fault-category mix for a substation, falling back to system-wide
    if this substation has too little history. Returns (level_label, dataframe)."""
    if fault_events is None or fault_events.empty:
        return None, pd.DataFrame(columns=["FAULT_CAT_FINAL", "COUNT"])
    sub = fault_events[fault_events["SUBSTATION_NAME"] == substation_name]
    counts = sub["FAULT_CAT_FINAL"].value_counts().reset_index()
    counts.columns = ["FAULT_CAT_FINAL", "COUNT"]
    if counts["COUNT"].sum() >= min_events:
        return "this substation", counts
    sys_counts = fault_events["FAULT_CAT_FINAL"].value_counts().reset_index()
    sys_counts.columns = ["FAULT_CAT_FINAL", "COUNT"]
    if not sys_counts.empty:
        return "system-wide (not enough history at this substation)", sys_counts
    return None, pd.DataFrame(columns=["FAULT_CAT_FINAL", "COUNT"])
