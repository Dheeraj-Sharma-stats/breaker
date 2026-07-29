"""
retrain_pipeline.py
====================
Reusable functions that let the Streamlit app absorb new trip-history data and
retrain the SAME model (same WeightedEnsemble class from model_def.py, same
feature set, same panel-construction logic) without ever opening the notebook.

This module is imported by app.py — it is not a standalone script the user runs
separately. Everything happens through the "Update Data & Retrain" tab.

------------------------------------------------------------------------------
MINIMUM REQUIRED COLUMNS IN AN UPLOADED FILE (.xlsx or .csv)
------------------------------------------------------------------------------
Mandatory (retraining is refused without these — a real breaker/date needs
all three to be placed anywhere in the model):
    GRID        - substation / grid name as free text (any of these header
                  names are accepted: GRID, GRID/LINE NAME, SUBSTATION)
    EQUIPMENT   - breaker / feeder name as free text (accepted headers:
                  EQUIPMENT, FEEDER, BREAKER)
    DATE        - date of the trip (accepted headers: DATE, FROM DT, TRIP DATE)

Optional (safe to omit — retraining still works, just with a documented
fallback):
    OUTAGE TYPE / TYPE   - if present, only rows tagged as a genuine
                            breakdown (BREAK DOWN / BD) are kept; supply-
                            failure and other non-equipment events are
                            dropped, exactly like the original model.
                            If ABSENT, every uploaded row is assumed to
                            already be a genuine breakdown trip.
    KV                   - cross-check only; voltage always comes from the
                            roster, so this is never required.
    FAULT CATEGORY /
    FAULT MAIN CATEGORY  - enriches the "likely fault-category reasons"
                            pie chart. If absent, new trips still count
                            toward the model, they just don't add anything
                            to that chart.

Planned-maintenance (PTW) data is NOT accepted through this uploader yet —
newly added weeks get maint_events = 0 (no maintenance recorded). This is a
known, documented limitation, not a bug.
"""

import os
import re
import shutil
import difflib
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, f1_score, accuracy_score

try:
    from imblearn.ensemble import BalancedRandomForestClassifier
except ImportError:  # pragma: no cover
    BalancedRandomForestClassifier = None

from model_def import WeightedEnsemble

WEEKS_SINCE_SENTINEL = 104  # matches the cap already baked into the shipped model

# ------------------------------------------------------------------------
# Column-name matching helpers
# ------------------------------------------------------------------------
COLUMN_ALIASES = {
    "GRID": ["GRID", "GRID/LINE NAME", "GRID NAME", "SUBSTATION"],
    "EQUIPMENT": ["EQUIPMENT", "FEEDER", "BREAKER", "EQUIPMENT NAME"],
    "DATE": ["DATE", "FROM DT", "TRIP DATE", "FROM DATE"],
    "OUTAGE_TYPE": ["OUTAGE TYPE", "TYPE"],
    "KV": ["KV"],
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


def normalize_text(s):
    """Same normalization style used for the roster's SUB_NORM/FEEDER_NORM columns."""
    s = str(s).upper()
    s = re.sub(r"\d+\s*KV", " ", s)
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = re.sub(r"\bGRID\b|\bGIS\b|\bNC\b|\bNEW\b|\bSEC[- ]?\d+\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_fault_category(s):
    """
    Collapses whitespace/casing variants ('External object' vs 'EXTERNAL OBJECT')
    into one label, and only falls back to the generic 'Other' bucket when the
    cell is genuinely blank — never as a side-effect of case or spacing noise.
    This is the fix for the "too much Other" issue: it was previously caused by
    reading a coarse 4-bucket column instead of the granular sub-category field
    (see FAULT_CATEGORY alias order above), not by this normalization step.
    """
    if pd.isna(s):
        return "Other"
    s = str(s).strip()
    if s == "" or s.lower() in ("nan", "none", "-"):
        return "Other"
    s = re.sub(r"\s+", " ", s)
    return s.title()


def week_start(dt):
    """Bucket any date to its Monday (matches the panel's WEEK granularity)."""
    dt = pd.Timestamp(dt).normalize()
    return dt - pd.Timedelta(days=dt.dayofweek)


# ------------------------------------------------------------------------
# Step 1 — validate
# ------------------------------------------------------------------------
def validate_upload(raw_df):
    """
    Returns (ok, messages, cleaned_df).
    cleaned_df has canonical columns: GRID, EQUIPMENT, DATE, OUTAGE_TYPE (may be
    NaN), FAULT_CATEGORY (may be NaN).
    """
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
    out["OUTAGE_TYPE"] = raw_df[col_outage] if col_outage else np.nan
    out["FAULT_CATEGORY"] = raw_df[col_fault].apply(normalize_fault_category) if col_fault else np.nan

    n_total = len(out)
    out = out.dropna(subset=["GRID", "EQUIPMENT", "DATE"])
    n_dropped_bad_rows = n_total - len(out)
    if n_dropped_bad_rows:
        messages.append(f"⚠️ Dropped {n_dropped_bad_rows} row(s) with a blank/unparseable GRID, EQUIPMENT, or DATE.")

    if col_outage:
        keep = out["OUTAGE_TYPE"].astype(str).str.upper().str.strip().isin(["BREAK DOWN", "BD", "BREAKDOWN"])
        n_non_bd = (~keep).sum()
        out = out[keep]
        messages.append(f"ℹ️ Outage-type column found — kept {keep.sum()} genuine breakdown row(s), "
                         f"excluded {n_non_bd} non-breakdown row(s) (supply failure / planned / other).")
    else:
        messages.append("⚠️ No Outage Type / TYPE column found — every row is being assumed to already be "
                         "a genuine breakdown trip. If this file includes supply-failure or planned outages, "
                         "please remove them before uploading.")

    if col_fault is None:
        messages.append("ℹ️ No Fault Category column found — these rows will count toward the model but won't "
                         "add anything to the fault-category pie chart.")

    if out.empty:
        messages.append("❌ No usable rows remain after cleaning.")
        return False, messages, None

    messages.append(f"✅ {len(out)} usable row(s) after validation and cleaning.")
    return True, messages, out.reset_index(drop=True)


# ------------------------------------------------------------------------
# Step 2 — map to roster (same fuzzy-matching approach as the fault-category lookup)
# ------------------------------------------------------------------------
def map_to_roster(clean_df, roster):
    sub_norms = sorted(roster["SUB_NORM"].unique())
    grid_norm_series = clean_df["GRID"].apply(normalize_text)

    def match_sub(g):
        m = difflib.get_close_matches(g, sub_norms, n=1, cutoff=0.6)
        return m[0] if m else None

    clean_df = clean_df.copy()
    clean_df["SUB_NORM_MATCHED"] = grid_norm_series.apply(match_sub)

    sub_lookup = roster[["SUBSTATION_DISPLAY", "SUB_NORM"]].drop_duplicates()
    clean_df = clean_df.merge(sub_lookup, left_on="SUB_NORM_MATCHED", right_on="SUB_NORM", how="left")

    breaker_ids = []
    for _, r in clean_df.iterrows():
        if pd.isna(r["SUB_NORM_MATCHED"]):
            breaker_ids.append(None)
            continue
        sub_rows = roster[roster["SUB_NORM"] == r["SUB_NORM_MATCHED"]]
        fdr_norms = [normalize_text(x) for x in sub_rows["FEEDER"].unique()]
        fdr_map = dict(zip(fdr_norms, sub_rows["FEEDER"].unique()))
        eqn = normalize_text(r["EQUIPMENT"])
        m = difflib.get_close_matches(eqn, fdr_norms, n=1, cutoff=0.75)
        if m:
            feeder = fdr_map[m[0]]
            bid = sub_rows.set_index("FEEDER")["BREAKER_ID"].get(feeder)
            breaker_ids.append(bid)
        else:
            breaker_ids.append(None)
    clean_df["BREAKER_ID"] = breaker_ids

    n = len(clean_df)
    n_sub = clean_df["SUBSTATION_DISPLAY"].notna().sum()
    n_brk = clean_df["BREAKER_ID"].notna().sum()
    stats = {
        "n_rows": n,
        "substation_matched": int(n_sub),
        "substation_match_rate": n_sub / n if n else 0.0,
        "breaker_matched": int(n_brk),
        "breaker_match_rate": n_brk / n if n else 0.0,
    }
    return clean_df, stats


# ------------------------------------------------------------------------
# Step 3 — keep only genuinely new weeks (avoid double-counting)
# ------------------------------------------------------------------------
def filter_to_new_weeks(mapped_df, current_max_week):
    mapped_df = mapped_df.copy()
    mapped_df["WEEK"] = mapped_df["DATE"].apply(week_start)
    is_new = mapped_df["WEEK"] > pd.Timestamp(current_max_week)
    n_skipped = (~is_new).sum()
    new_df = mapped_df[is_new].copy()
    return new_df, int(n_skipped)


# ------------------------------------------------------------------------
# Step 4 — extend the weekly panel with new weeks + merge in new trip counts
# ------------------------------------------------------------------------
def build_month_climatology(full_panel):
    weather_cols = ["tmax", "tmin", "rain_month_avg", "rh", "wind"]
    flag_cols = ["is_monsoon", "is_heatwave_season", "is_fog_coldwave_season", "is_kite_season", "is_dust_storm_season"]
    by_month = full_panel.drop_duplicates(subset=["WEEK"]).copy()
    by_month["month"] = by_month["WEEK"].dt.month
    clim_weather = by_month.groupby("month")[weather_cols].mean()
    clim_flags = by_month.groupby("month")[flag_cols].agg(lambda s: s.mode().iloc[0])
    return clim_weather, clim_flags


def extend_panel(full_panel, roster, mapped_new_df):
    """
    Returns (panel_v2, n_new_weeks, n_trip_rows_added). panel_v2 has the same
    columns as full_panel, covering the original weeks plus any new weeks
    implied by the uploaded data, for every roster breaker.
    """
    full_panel = full_panel.copy()
    current_max_week = full_panel["WEEK"].max()
    new_weeks = sorted(mapped_new_df["WEEK"].unique())
    new_weeks = [w for w in new_weeks if w > current_max_week]

    # fill any gap weeks between the old max and the new data too, so the
    # weekly grid stays contiguous (no missing weeks = no broken rolling windows)
    if new_weeks:
        all_new_weeks = pd.date_range(current_max_week + pd.Timedelta(days=7), max(new_weeks), freq="7D")
    else:
        all_new_weeks = pd.DatetimeIndex([])

    breaker_attrs = full_panel.drop_duplicates(subset=["BREAKER_ID"])[
        ["BREAKER_ID", "SUBSTATION_DISPLAY", "FEEDER", "VOLTAGE", "equip_cat"]
    ]

    clim_weather, clim_flags = build_month_climatology(full_panel)

    new_rows = []
    for wk in all_new_weeks:
        month = wk.month
        w_row = clim_weather.loc[month]
        f_row = clim_flags.loc[month]
        for _, b in breaker_attrs.iterrows():
            new_rows.append({
                "BREAKER_ID": b["BREAKER_ID"],
                "SUBSTATION_DISPLAY": b["SUBSTATION_DISPLAY"],
                "FEEDER": b["FEEDER"],
                "VOLTAGE": b["VOLTAGE"],
                "WEEK": wk,
                "TRIP_COUNT": 0,
                "maint_events": 0,
                "tmax": w_row["tmax"], "tmin": w_row["tmin"], "rain_month_avg": w_row["rain_month_avg"],
                "rh": w_row["rh"], "wind": w_row["wind"],
                "is_monsoon": f_row["is_monsoon"], "is_heatwave_season": f_row["is_heatwave_season"],
                "is_fog_coldwave_season": f_row["is_fog_coldwave_season"], "is_kite_season": f_row["is_kite_season"],
                "is_dust_storm_season": f_row["is_dust_storm_season"],
                "equip_cat": b["equip_cat"],
            })

    if new_rows:
        new_panel_rows = pd.DataFrame(new_rows)
        panel_v2 = pd.concat([full_panel, new_panel_rows], ignore_index=True, sort=False)
    else:
        panel_v2 = full_panel.copy()

    # merge in the actual new trip counts
    inc = mapped_new_df.dropna(subset=["BREAKER_ID"]).groupby(["BREAKER_ID", "WEEK"]).size().reset_index(name="INC")
    panel_v2 = panel_v2.merge(inc, on=["BREAKER_ID", "WEEK"], how="left")
    panel_v2["INC"] = panel_v2["INC"].fillna(0)
    panel_v2["TRIP_COUNT"] = panel_v2["TRIP_COUNT"] + panel_v2["INC"]
    panel_v2 = panel_v2.drop(columns=["INC"])

    n_trip_rows_added = int(inc["INC"].sum()) if len(inc) else 0
    return panel_v2, len(all_new_weeks), n_trip_rows_added


# ------------------------------------------------------------------------
# Step 5 — recompute every engineered feature (formulas verified against the
# originally shipped bundle so retrained numbers stay apples-to-apples)
# ------------------------------------------------------------------------
def _trailing(series, window):
    return series.shift(1).rolling(window, min_periods=1).sum()


def _weeks_since(flag_series, sentinel=WEEKS_SINCE_SENTINEL):
    out = np.full(len(flag_series), sentinel, dtype=float)
    last_idx = None
    for i, v in enumerate(flag_series.values):
        if last_idx is not None:
            out[i] = min(i - last_idx, sentinel)
        if v > 0:
            last_idx = i
    return out


def compute_features(panel_v2):
    panel_v2 = panel_v2.sort_values(["BREAKER_ID", "WEEK"]).reset_index(drop=True)

    out_parts = []
    for bid, g in panel_v2.groupby("BREAKER_ID", sort=False):
        g = g.sort_values("WEEK").reset_index(drop=True)
        g["brk_trips_4wk"] = _trailing(g["TRIP_COUNT"], 4)
        g["brk_trips_12wk"] = _trailing(g["TRIP_COUNT"], 12)
        g["brk_trips_52wk"] = _trailing(g["TRIP_COUNT"], 52)
        g["brk_weeks_since_trip"] = _weeks_since(g["TRIP_COUNT"])
        g["brk_cum_trips_before"] = g["TRIP_COUNT"].shift(1).cumsum().fillna(0)
        g["brk_week_idx"] = np.arange(len(g))
        g["brk_hist_trip_rate"] = np.where(g["brk_week_idx"] > 0,
                                            g["brk_cum_trips_before"] / g["brk_week_idx"].replace(0, np.nan), 0.0)
        g["brk_hist_trip_rate"] = g["brk_hist_trip_rate"].fillna(0.0)
        g["brk_maint_12wk"] = _trailing(g["maint_events"], 12)
        g["brk_weeks_since_maint"] = _weeks_since(g["maint_events"])
        # forward-looking target
        future_sum = []
        n = len(g)
        for i in range(n):
            window = g["TRIP_COUNT"].iloc[i + 1:i + 5]
            future_sum.append(window.sum() if len(window) == 4 else np.nan)
        g["future_trips_4wk"] = future_sum
        g["target"] = (g["future_trips_4wk"].fillna(0) >= 1).astype(int)
        out_parts.append(g)
    panel_v2 = pd.concat(out_parts, ignore_index=True)

    # substation-level trailing features
    sub_week = panel_v2.groupby(["SUBSTATION_DISPLAY", "WEEK"])["TRIP_COUNT"].sum().reset_index()
    sub_parts = []
    for sub, g in sub_week.groupby("SUBSTATION_DISPLAY", sort=False):
        g = g.sort_values("WEEK").reset_index(drop=True)
        g["sub_trips_4wk"] = _trailing(g["TRIP_COUNT"], 4)
        g["sub_trips_12wk"] = _trailing(g["TRIP_COUNT"], 12)
        sub_parts.append(g[["SUBSTATION_DISPLAY", "WEEK", "sub_trips_4wk", "sub_trips_12wk"]])
    sub_feats = pd.concat(sub_parts, ignore_index=True)

    panel_v2 = panel_v2.drop(columns=[c for c in ["sub_trips_4wk", "sub_trips_12wk"] if c in panel_v2.columns])
    panel_v2 = panel_v2.merge(sub_feats, on=["SUBSTATION_DISPLAY", "WEEK"], how="left")

    panel_v2["month"] = panel_v2["WEEK"].dt.month
    panel_v2["week_of_year"] = panel_v2["WEEK"].dt.isocalendar().week.astype(int)
    panel_v2["year"] = panel_v2["WEEK"].dt.year

    return panel_v2


# ------------------------------------------------------------------------
# Step 6 — refit the model (same class, same weights, same feature set)
# ------------------------------------------------------------------------
def train_model(panel_v2, feature_cols, feature_cols_num, feature_cols_cat, test_weeks=24, val_weeks=26):
    trainable = panel_v2.dropna(subset=["future_trips_4wk"] + list(feature_cols)).copy()
    weeks_sorted = sorted(trainable["WEEK"].unique())
    test_start = weeks_sorted[-test_weeks]
    val_start = weeks_sorted[-(test_weeks + val_weeks)]

    train = trainable[trainable["WEEK"] < val_start]
    val = trainable[(trainable["WEEK"] >= val_start) & (trainable["WEEK"] < test_start)]
    test = trainable[trainable["WEEK"] >= test_start]

    X_train, y_train = train[feature_cols], train["target"]
    X_val, y_val = val[feature_cols], val["target"]
    X_test, y_test = test[feature_cols], test["target"]

    pre = ColumnTransformer([
        ("num", StandardScaler(), feature_cols_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cols_cat),
    ])

    if BalancedRandomForestClassifier is not None:
        brf = Pipeline([("pre", pre), ("clf", BalancedRandomForestClassifier(
            n_estimators=400, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1))])
    else:
        brf = Pipeline([("pre", pre), ("clf", RandomForestClassifier(
            n_estimators=400, max_depth=8, min_samples_leaf=5, class_weight="balanced_subsample",
            random_state=42, n_jobs=-1))])
    gb = Pipeline([("pre", pre), ("clf", GradientBoostingClassifier(random_state=42))])
    rf = Pipeline([("pre", pre), ("clf", RandomForestClassifier(
        n_estimators=400, max_depth=8, min_samples_leaf=5, class_weight="balanced_subsample",
        random_state=42, n_jobs=-1))])

    model = WeightedEnsemble(estimators=[("brf", brf), ("gb", gb), ("rf", rf)], weights=[0.5, 0.3, 0.2])
    model.fit(X_train, y_train)

    val_proba = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_proba)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-12)
    best_idx = np.nanargmax(f1s[:-1]) if len(thresholds) else 0
    best_threshold = float(thresholds[best_idx]) if len(thresholds) else 0.5

    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= best_threshold).astype(int)

    precision_at_thr = float(precisions[best_idx]) if len(thresholds) else 0.0
    recall_at_thr = float(recalls[best_idx]) if len(thresholds) else 0.0

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, test_proba)) if y_test.nunique() > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_test, test_proba)) if y_test.nunique() > 1 else float("nan"),
        "precision_at_best_f1": precision_at_thr,
        "recall_at_best_f1": recall_at_thr,
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "f1": float(f1_score(y_test, test_pred)) if y_test.sum() > 0 else 0.0,
        "n_breakers": int(panel_v2["BREAKER_ID"].nunique()),
        "n_substations": int(panel_v2["SUBSTATION_DISPLAY"].nunique()),
        "model_name": "Weighted ensemble (Balanced-RF 50% + GradientBoosting 30% + RandomForest 20%)",
        "train_weeks": f"{train['WEEK'].min().date()} - {train['WEEK'].max().date()}",
        "test_weeks": f"{test['WEEK'].min().date()} - {test['WEEK'].max().date()}",
        "test_n": int(len(test)),
        "test_positives": int(y_test.sum()),
        "test_positive_rate": float(y_test.mean()),
        "data_cutoff": str(panel_v2["WEEK"].max().date()),
        "threshold": best_threshold,
    }
    metrics["substation_mapping_rate"] = None  # filled in by the caller from the previous bundle
    metrics["breaker_mapping_rate"] = None

    # top-K capture table on the test set
    order = np.argsort(-test_proba)
    test_sorted_target = y_test.values[order]
    n_test = len(test_sorted_target)
    base_rate = y_test.mean() if len(y_test) else 0.0
    rows = []
    for pct in [1, 2, 5, 10, 20]:
        k = max(1, int(round(n_test * pct / 100)))
        captured = int(test_sorted_target[:k].sum())
        total_pos = int(test_sorted_target.sum())
        precision = captured / k if k else 0.0
        recall = captured / total_pos if total_pos else 0.0
        lift = (recall * n_test / k) if k and recall else 0.0
        rows.append({"top_%": pct, "breaker_weeks_flagged": k, "trips_captured": captured,
                      "precision": precision, "recall": recall, "lift_vs_random": lift})
    topk_table = pd.DataFrame(rows)

    return model, metrics, topk_table, best_threshold


# ------------------------------------------------------------------------
# Step 7 — save the new bundle (with an automatic backup of the previous one)
# ------------------------------------------------------------------------
def save_bundle(bundle_path, model, feature_cols, feature_cols_num, feature_cols_cat,
                 threshold, metrics, panel_v2, roster, topk_table):
    import joblib

    if os.path.exists(bundle_path):
        backup_path = bundle_path.replace(".joblib", f"_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.joblib")
        shutil.copy2(bundle_path, backup_path)

    latest_week = panel_v2["WEEK"].max()
    panel_latest = panel_v2[panel_v2["WEEK"] == latest_week].copy()

    bundle = {
        "model": model,
        "feature_cols": feature_cols,
        "feature_cols_num": feature_cols_num,
        "feature_cols_cat": feature_cols_cat,
        "threshold": threshold,
        "metrics": metrics,
        "panel_latest": panel_latest,
        "full_panel": panel_v2,
        "panel_roster": roster,
        "topk_table": topk_table,
    }

    tmp_path = bundle_path + ".tmp"
    joblib.dump(bundle, tmp_path, compress=3)
    os.replace(tmp_path, bundle_path)  # atomic swap — never leaves a half-written bundle on disk
    return bundle


# ------------------------------------------------------------------------
# Fault-category lookup rebuild (mirrors the tiering used by the app)
# ------------------------------------------------------------------------
def rebuild_fault_lookup(historical_events_path, roster, new_mapped_df=None):
    if os.path.exists(historical_events_path):
        hist = pd.read_csv(historical_events_path)
    else:
        hist = pd.DataFrame(columns=["SUBSTATION_DISPLAY", "BREAKER_ID", "FAULT_CATEGORY"])

    if new_mapped_df is not None and not new_mapped_df.empty:
        add = new_mapped_df.dropna(subset=["SUBSTATION_DISPLAY"]).copy()
        add = add[add["FAULT_CATEGORY"].notna()]
        if not add.empty:
            add = add.rename(columns={})[["SUBSTATION_DISPLAY", "BREAKER_ID", "FAULT_CATEGORY"]]
            hist = pd.concat([hist, add], ignore_index=True)
        hist.to_csv(historical_events_path, index=False)

    hist["FAULT_CATEGORY"] = hist["FAULT_CATEGORY"].astype(str).str.strip()
    hist = hist[hist["FAULT_CATEGORY"].notna() & (hist["FAULT_CATEGORY"] != "nan")]

    brk = hist.dropna(subset=["BREAKER_ID"]).groupby(["BREAKER_ID", "FAULT_CATEGORY"]).size().reset_index(name="COUNT")
    brk.insert(0, "LEVEL", "breaker")
    brk = brk.rename(columns={"BREAKER_ID": "KEY"})

    sub = hist.groupby(["SUBSTATION_DISPLAY", "FAULT_CATEGORY"]).size().reset_index(name="COUNT")
    sub.insert(0, "LEVEL", "substation")
    sub = sub.rename(columns={"SUBSTATION_DISPLAY": "KEY"})

    sysw = hist.groupby(["FAULT_CATEGORY"]).size().reset_index(name="COUNT")
    sysw.insert(0, "LEVEL", "system")
    sysw.insert(1, "KEY", "SYSTEM")

    out = pd.concat([brk[["LEVEL", "KEY", "FAULT_CATEGORY", "COUNT"]],
                      sub[["LEVEL", "KEY", "FAULT_CATEGORY", "COUNT"]],
                      sysw[["LEVEL", "KEY", "FAULT_CATEGORY", "COUNT"]]], ignore_index=True)
    return out


# ------------------------------------------------------------------------
# Orchestrator — the single function the app's button calls
# ------------------------------------------------------------------------
def run_retrain(raw_df, bundle, base_dir, bundle_path, fault_lookup_path, historical_events_path):
    """
    Returns a dict:
      ok: bool
      messages: list[str]  (validation / mapping / progress log)
      new_bundle: dict or None
      new_fault_lookup: DataFrame or None
    """
    log = []

    ok, msgs, cleaned = validate_upload(raw_df)
    log += msgs
    if not ok:
        return {"ok": False, "messages": log, "new_bundle": None, "new_fault_lookup": None}

    roster = bundle["panel_roster"]
    mapped, map_stats = map_to_roster(cleaned, roster)
    log.append(f"📍 Mapped {map_stats['substation_matched']}/{map_stats['n_rows']} rows to a substation "
               f"({map_stats['substation_match_rate']:.1%}), {map_stats['breaker_matched']}/{map_stats['n_rows']} "
               f"to a specific breaker ({map_stats['breaker_match_rate']:.1%}).")

    current_max_week = bundle["full_panel"]["WEEK"].max()
    new_only, n_skipped = filter_to_new_weeks(mapped, current_max_week)
    if n_skipped:
        log.append(f"⚠️ Skipped {n_skipped} row(s) that fall within weeks already in the model "
                    f"(on or before {current_max_week.date()}) — to avoid double-counting, this uploader only "
                    f"accepts data for weeks AFTER the current data cutoff.")

    if new_only.empty or new_only["BREAKER_ID"].notna().sum() == 0:
        log.append("❌ No new, breaker-matched rows beyond the current data cutoff — nothing to retrain on.")
        return {"ok": False, "messages": log, "new_bundle": None, "new_fault_lookup": None}

    panel_v2, n_new_weeks, n_trips_added = extend_panel(bundle["full_panel"], roster, new_only)
    log.append(f"🗓️ Extended the panel by {n_new_weeks} new week(s), adding {n_trips_added} new trip event(s) "
               f"across the roster's {roster['BREAKER_ID'].nunique()} breakers.")

    panel_v2 = compute_features(panel_v2)
    log.append("🧮 Recomputed all trailing-window and seasonal features for the full merged panel.")

    model, metrics, topk_table, threshold = train_model(
        panel_v2, bundle["feature_cols"], bundle["feature_cols_num"], bundle["feature_cols_cat"]
    )
    metrics["substation_mapping_rate"] = bundle["metrics"].get("substation_mapping_rate")
    metrics["breaker_mapping_rate"] = bundle["metrics"].get("breaker_mapping_rate")
    log.append(f"🤖 Retrained the model. New test ROC-AUC: {metrics['roc_auc']:.3f} "
               f"(previous: {bundle['metrics']['roc_auc']:.3f}), PR-AUC: {metrics['pr_auc']:.3f} "
               f"(previous: {bundle['metrics']['pr_auc']:.3f}).")

    new_bundle = save_bundle(bundle_path, model, bundle["feature_cols"], bundle["feature_cols_num"],
                              bundle["feature_cols_cat"], threshold, metrics, panel_v2, roster, topk_table)
    log.append(f"💾 Saved the updated model bundle to {os.path.basename(bundle_path)} "
               f"(previous version backed up automatically).")

    new_lookup = rebuild_fault_lookup(historical_events_path, roster, new_mapped_df=mapped)
    new_lookup.to_csv(fault_lookup_path, index=False)
    log.append("📊 Refreshed the fault-category lookup used by the pie chart.")

    log.append("✅ Retrain complete — the app will now reload with the updated model, panel, and charts.")
    return {"ok": True, "messages": log, "new_bundle": new_bundle, "new_fault_lookup": new_lookup}
