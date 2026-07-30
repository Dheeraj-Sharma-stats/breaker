"""
inspect_bundle.py
==================
Standalone, READ-ONLY inspection tool for `model_bundle_breaker.joblib`.

It never retrains, refits, or writes back to the bundle. It only loads it,
inspects its contents, and writes plain-text/JSON/CSV reports to an output
folder so they can be shared and compared against the notebook without
uploading the (large) .joblib file itself.

Usage:
    python inspect_bundle.py [path/to/model_bundle_breaker.joblib] [output_dir]

Defaults:
    bundle path -> ./model_bundle_breaker.joblib
    output dir  -> ./bundle_inspection_report

Outputs (all inside output_dir):
    bundle_report.txt      human-readable summary of everything below
    bundle_keys.json        top-level keys in the bundle + their Python types
    metrics.json             the bundle's "metrics" dict, if present
    metadata.json            any other metadata-like keys found (thresholds,
                              feature cols, calibration info, etc.)
    feature_list.csv         feature_cols / feature_cols_num / feature_cols_cat,
                              in the exact order stored in the bundle
    <dataframe_name>_preview.csv   first/last 20 rows of every DataFrame found
    <dataframe_name>_summary.txt   shape, dtypes, date-range, key value counts
"""

import sys
import os
import json
import traceback
from datetime import datetime

import joblib
import numpy as np
import pandas as pd


def jsonable(obj):
    """Best-effort conversion of arbitrary objects into something json.dumps can handle."""
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, np.ndarray)):
        return [jsonable(v) for v in list(obj)]
    if isinstance(obj, (pd.Series,)):
        return jsonable(obj.to_dict())
    # sklearn estimators / anything else with get_params
    if hasattr(obj, "get_params"):
        try:
            return {"__class__": type(obj).__name__, "params": jsonable(obj.get_params())}
        except Exception:
            return f"<{type(obj).__name__} (unserializable)>"
    return f"<{type(obj).__name__} (unserializable)>"


def describe_model(model, report_lines):
    report_lines.append(f"Model Python class : {type(model).__module__}.{type(model).__name__}")
    if hasattr(model, "get_params"):
        try:
            params = model.get_params()
            report_lines.append("Model hyperparameters (get_params()):")
            for k, v in sorted(params.items()):
                report_lines.append(f"    {k} = {v!r}")
        except Exception as e:
            report_lines.append(f"  (could not call get_params(): {e})")

    # WeightedEnsemble-style custom model (estimators + weights attrs)
    if hasattr(model, "estimators") and hasattr(model, "weights"):
        report_lines.append("This looks like an ENSEMBLE wrapper (has .estimators and .weights):")
        try:
            for (name, est), w in zip(model.estimators, model.weights):
                report_lines.append(f"    - {name}: weight={w}, class={type(est).__name__}")
        except Exception as e:
            report_lines.append(f"  (could not enumerate estimators: {e})")

    # sklearn Pipeline
    if hasattr(model, "steps"):
        report_lines.append("This is an sklearn Pipeline with steps:")
        for name, step in model.steps:
            report_lines.append(f"    - {name}: {type(step).__name__}")

    # CalibratedClassifierCV
    if type(model).__name__ == "CalibratedClassifierCV":
        report_lines.append("This is a CalibratedClassifierCV (calibration WAS applied in this bundle).")
        try:
            report_lines.append(f"    method = {getattr(model, 'method', '?')}")
        except Exception:
            pass

    if hasattr(model, "classes_"):
        report_lines.append(f"classes_ : {list(model.classes_)}")
    if hasattr(model, "n_features_in_"):
        report_lines.append(f"n_features_in_ : {model.n_features_in_}")
    if hasattr(model, "feature_importances_"):
        try:
            report_lines.append("feature_importances_ available: yes (see feature_list.csv if feature_cols also present)")
        except Exception:
            pass


def describe_dataframe(name, df, out_dir, report_lines):
    report_lines.append(f"\n--- DataFrame: {name} ---")
    report_lines.append(f"shape: {df.shape}")
    report_lines.append(f"columns ({len(df.columns)}): {list(df.columns)}")
    report_lines.append("dtypes:")
    for col, dt in df.dtypes.items():
        report_lines.append(f"    {col}: {dt}")

    # date-range detection
    for col in df.columns:
        if "WEEK" in col.upper() or "DATE" in col.upper():
            try:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().any():
                    report_lines.append(f"date range in '{col}': {parsed.min()} -> {parsed.max()}  "
                                         f"({parsed.notna().sum()} non-null / {len(parsed)} rows)")
            except Exception:
                pass

    # grain / cardinality hints
    for id_col in ["BREAKER_ID", "GRID_NORM", "SUBSTATION_DISPLAY", "SUBSTATION_NAME", "FEEDER"]:
        if id_col in df.columns:
            report_lines.append(f"unique '{id_col}': {df[id_col].nunique()}")

    if "target" in df.columns:
        report_lines.append(f"'target' positive rate: {df['target'].mean():.4f} (n={df['target'].notna().sum()})")
    if "TARGET_TRIP_4W" in df.columns:
        report_lines.append(f"'TARGET_TRIP_4W' positive rate: {df['TARGET_TRIP_4W'].mean():.4f} (n={df['TARGET_TRIP_4W'].notna().sum()})")

    # write summary txt
    summary_path = os.path.join(out_dir, f"{name}_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"shape: {df.shape}\n\n")
        f.write("dtypes:\n")
        f.write(df.dtypes.to_string())
        f.write("\n\nnull counts:\n")
        f.write(df.isna().sum().to_string())
        f.write("\n\ndescribe (numeric):\n")
        try:
            f.write(df.describe().to_string())
        except Exception as e:
            f.write(f"(describe failed: {e})")

    # write preview csv (head + tail, capped)
    try:
        preview_path = os.path.join(out_dir, f"{name}_preview.csv")
        n = len(df)
        if n <= 40:
            df.to_csv(preview_path, index=False)
        else:
            pd.concat([df.head(20), df.tail(20)]).to_csv(preview_path, index=False)
        report_lines.append(f"  -> preview written to {os.path.basename(preview_path)}")
        report_lines.append(f"  -> full summary written to {os.path.basename(summary_path)}")
    except Exception as e:
        report_lines.append(f"  (could not write preview CSV: {e})")


def main():
    bundle_path = sys.argv[1] if len(sys.argv) > 1 else "model_bundle_breaker.joblib"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "bundle_inspection_report"

    os.makedirs(out_dir, exist_ok=True)
    report_lines = []
    report_lines.append("=" * 90)
    report_lines.append("MODEL BUNDLE INSPECTION REPORT (read-only)")
    report_lines.append(f"Bundle file : {os.path.abspath(bundle_path)}")
    report_lines.append(f"Generated   : {datetime.now().isoformat()}")
    report_lines.append("=" * 90)

    if not os.path.exists(bundle_path):
        print(f"ERROR: bundle file not found at {bundle_path}")
        sys.exit(1)

    file_size_mb = os.path.getsize(bundle_path) / (1024 * 1024)
    report_lines.append(f"File size: {file_size_mb:.2f} MB")

    try:
        bundle = joblib.load(bundle_path)
    except Exception as e:
        print("ERROR: failed to load bundle (this script never writes to it, so the file is unmodified).")
        print(traceback.format_exc())
        sys.exit(1)

    # ---- top-level keys ----
    report_lines.append("\n" + "=" * 90)
    report_lines.append("TOP-LEVEL KEYS")
    report_lines.append("=" * 90)
    bundle_keys = {}
    if isinstance(bundle, dict):
        for k, v in bundle.items():
            bundle_keys[k] = type(v).__name__
            report_lines.append(f"  {k!r}: {type(v).__name__}")
    else:
        report_lines.append(f"  (bundle is not a dict -- top-level type is {type(bundle).__name__})")

    with open(os.path.join(out_dir, "bundle_keys.json"), "w") as f:
        json.dump(bundle_keys, f, indent=2)

    if not isinstance(bundle, dict):
        report_lines.append("\nCannot proceed with key-by-key inspection: bundle is not a dict.")
        with open(os.path.join(out_dir, "bundle_report.txt"), "w") as f:
            f.write("\n".join(report_lines))
        print(f"Done (partial). See {out_dir}/bundle_report.txt")
        return

    # ---- model ----
    report_lines.append("\n" + "=" * 90)
    report_lines.append("MODEL")
    report_lines.append("=" * 90)
    if "model" in bundle:
        describe_model(bundle["model"], report_lines)
    else:
        report_lines.append("  No 'model' key found in bundle.")

    # ---- metrics ----
    report_lines.append("\n" + "=" * 90)
    report_lines.append("METRICS")
    report_lines.append("=" * 90)
    metrics = bundle.get("metrics", {})
    for k, v in (metrics.items() if isinstance(metrics, dict) else []):
        report_lines.append(f"  {k}: {v}")
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(jsonable(metrics), f, indent=2)

    # ---- threshold ----
    report_lines.append("\n" + "=" * 90)
    report_lines.append("THRESHOLD")
    report_lines.append("=" * 90)
    if "threshold" in bundle:
        report_lines.append(f"  threshold: {bundle['threshold']}")
    else:
        report_lines.append("  No top-level 'threshold' key found.")

    # ---- feature cols ----
    report_lines.append("\n" + "=" * 90)
    report_lines.append("FEATURE COLUMNS")
    report_lines.append("=" * 90)
    feat_rows = []
    for key in ["feature_cols", "feature_cols_num", "feature_cols_cat"]:
        cols = bundle.get(key)
        if cols is not None:
            report_lines.append(f"  {key} ({len(cols)}): {list(cols)}")
            for i, c in enumerate(cols):
                feat_rows.append({"source_key": key, "order_index": i, "feature_name": c})
        else:
            report_lines.append(f"  {key}: not found")
    if feat_rows:
        pd.DataFrame(feat_rows).to_csv(os.path.join(out_dir, "feature_list.csv"), index=False)

    # ---- everything else (metadata-ish keys: not a DataFrame, not the model) ----
    report_lines.append("\n" + "=" * 90)
    report_lines.append("OTHER METADATA KEYS")
    report_lines.append("=" * 90)
    other_meta = {}
    known_handled = {"model", "metrics", "threshold", "feature_cols", "feature_cols_num", "feature_cols_cat"}
    for k, v in bundle.items():
        if k in known_handled:
            continue
        if isinstance(v, pd.DataFrame):
            continue  # handled separately below
        report_lines.append(f"  {k}: {v!r}"[:2000])
        other_meta[k] = jsonable(v)
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(other_meta, f, indent=2)

    # ---- dataframes ----
    report_lines.append("\n" + "=" * 90)
    report_lines.append("DATAFRAMES")
    report_lines.append("=" * 90)
    for k, v in bundle.items():
        if isinstance(v, pd.DataFrame):
            describe_dataframe(k, v, out_dir, report_lines)

    # ---- calibration hints ----
    report_lines.append("\n" + "=" * 90)
    report_lines.append("CALIBRATION CHECK")
    report_lines.append("=" * 90)
    model = bundle.get("model")
    if model is not None and type(model).__name__ == "CalibratedClassifierCV":
        report_lines.append("  Bundle's model IS a CalibratedClassifierCV -> calibration was applied.")
    else:
        report_lines.append("  Bundle's model does NOT appear to be a CalibratedClassifierCV "
                             "-> calibration likely NOT applied (matches notebook's own finding "
                             "that calibration was rejected for costing too much PR-AUC).")

    # ---- grain check (grid/substation-level vs legacy breaker-level) ----
    report_lines.append("\n" + "=" * 90)
    report_lines.append("PANEL GRAIN CHECK (grid/substation-level vs legacy breaker-level)")
    report_lines.append("=" * 90)
    stated_grain = None
    if isinstance(bundle.get("metrics"), dict):
        stated_grain = bundle["metrics"].get("panel_grain")
    stated_grain = stated_grain or bundle.get("panel_grain")
    report_lines.append(f"  Stated panel_grain (bundle/metrics metadata): {stated_grain!r}")
    fp = bundle.get("full_panel")
    if isinstance(fp, pd.DataFrame):
        has_grid = "GRID_NORM" in fp.columns
        has_breaker = "BREAKER_ID" in fp.columns
        report_lines.append(f"  full_panel has GRID_NORM column: {has_grid}")
        report_lines.append(f"  full_panel has BREAKER_ID column: {has_breaker}")
        if has_grid and not has_breaker:
            report_lines.append(f"  -> Looks GRID-LEVEL. Unique GRID_NORM: {fp['GRID_NORM'].nunique()}")
        elif has_breaker and not has_grid:
            report_lines.append("  -> Looks LEGACY BREAKER-LEVEL. This bundle predates the grid-level fix "
                                 "and will NOT work with the current app.py/retrain_pipeline.py -- it needs "
                                 "to be retrained through the new pipeline.")
        elif has_grid and has_breaker:
            report_lines.append("  -> Has BOTH columns -- unusual, inspect full_panel_summary.txt closely.")
        else:
            report_lines.append("  -> Has NEITHER column -- cannot determine grain automatically.")

    # ---- write final report ----
    with open(os.path.join(out_dir, "bundle_report.txt"), "w") as f:
        f.write("\n".join(report_lines))

    print(f"Inspection complete. Reports written to: {os.path.abspath(out_dir)}")
    print("Files created:")
    for fn in sorted(os.listdir(out_dir)):
        print(f"  - {fn}")


if __name__ == "__main__":
    main()
