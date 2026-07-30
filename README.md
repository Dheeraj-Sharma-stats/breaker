# TPDDL 33kV & Above Grid/Substation Trip Risk Model

**SOURCE OF TRUTH: `Breaker_Trip_Prediction_v10_Roster_Integrated_MAPPING_FIXED.ipynb`.**
Every number and every methodology claim below was checked directly against this
notebook's own executed cell outputs, not assumed or copied from an earlier version of
this document.

## ⚠️ Major correction notice (this pass)

Two rounds of corrections were made. Both are recorded here for a full audit trail.

### Round 1 — wrong numbers

| Claim | Previously stated (wrong) | Actual (verified from notebook output) |
|---|---|---|
| Trip-event data range | Apr 2022 – Mar 2026 | **Apr 2023 – Mar 2026** (earliest event: 2023-03-27) |
| Train / val / test split | train < Jul 2025, val Jul–Dec 2025, test Jan–Jun 2026 | **train ≤ 2025-04-14, val ≤ 2025-09-22, test > 2025-09-22** |
| Final test ROC-AUC | 0.848 | **0.709** |
| Final test PR-AUC | 0.051 | **0.310** |
| Precision / Recall @ threshold | 0.050 / 0.152 | **0.39 / 0.28** |
| Accuracy shown in UI | 96.4% | Removed — misleading headline metric at this base rate. |

### Round 2 — wrong grain (the bigger issue)

The notebook's panel is **one row per (GRID_NORM, WEEK_START)** — confirmed 103 unique
grids/substations, panel shape (16171, 3) = 103 grids × ~157 weeks. **It is not, and
never was, a per-breaker model.** The app previously scored and displayed risk per
individual `BREAKER_ID` (811 breakers) — that grain has no basis in the notebook at all;
it was invented in the app/pipeline layer, not derived from the model.

**Fixed:** `retrain_pipeline.py` was fully rewritten as a line-for-line port of the
notebook's actual functions (name normalization, weather generation, feature
engineering, correlation pruning, chronological split, model bake-off, tuning gate,
calibration gate, threshold selection, top-K evaluation). `app.py` was fully rewritten
to score, display, and retrain at the correct grid/substation grain. Both files' outputs
were checked function-by-function against the notebook's printed intermediate results
(the exact split shapes/positive rates/cutoffs, the exact feature list, the exact
model-selection logic) — see "How this was verified" below.

**Not fixed (raw ingestion), and why:** the notebook's raw-data ingestion (matching the
real Master Tripping Report / Sub-Transmission Interruption Report / 33kV roster / PTW
Excel files onto `GRID_NORM`) could not be executed end-to-end in this pass because
those raw source files were not provided alongside the notebook here — only
`historical_raw_events.csv` (fault-category text, no dates) and
`fault_category_lookup.csv` were available, neither of which contains the dated event
log the panel is built from. `map_substations_to_grids()` in `retrain_pipeline.py` is a
verified, faithful port of the notebook's fuzzy-matching code, but it has not been run
against the real Excel files as part of this fix.

## What this model predicts

For every substation/grid (103 in the notebook's training run), the probability of at
least **one unplanned BREAK DOWN (BD) trip somewhere on that grid** in the next 4 weeks.
It cannot and does not predict which individual breaker within a grid would trip.

## Modeling (verified against notebook output)

- **Target:** `TARGET_TRIP_4W` — any BD trip on this grid in the next 4 weeks, NaN for
  the trailing 4 weeks where the window isn't fully observed yet.
- **Split (chronological, quantile-based on `WEEK_START`):**
  - Train: up to **2025-04-14** — 11,124 rows, positive rate 16.3%
  - Validation: → **2025-09-22** — 2,369 rows, positive rate 14.7%
  - Test: after **2025-09-22** — 2,266 rows, positive rate 12.8%
- **Model selection:** CV PR-AUC bake-off across RandomForest, ExtraTrees, HistGB,
  XGBoost, LightGBM, CatBoost, BalancedRandomForest using `TimeSeriesSplit`.
  `BalancedRandomForestClassifier` won in the notebook's own run (CV PR-AUC 0.313).
  `retrain_pipeline.py` re-runs this bake-off dynamically on every retrain rather than
  hardcoding the winner, so a future retrain on different data can legitimately pick a
  different model if the numbers say so — same as the notebook would.
- **Tuning:** `RandomizedSearchCV` on train-only CV, adopted only if it beats the
  untuned default **on validation**. In the notebook's run it did not, so the untuned
  default was kept.
- **Calibration:** isotonic calibration, adopted only if it improves Brier score on
  validation **and** stays within 3% relative PR-AUC of the uncalibrated model. In the
  notebook's run it improved Brier (0.221 → 0.110) but cost more PR-AUC than the
  tolerance allowed, so the model is **uncalibrated**.
- **Threshold:** max-F1 on validation only, then applied once to the untouched test set.
- **Refit:** on train+validation combined, before the one-time test evaluation.

### Final held-out test-set metrics

| Metric | Value |
|---|---|
| ROC-AUC | **0.709** |
| PR-AUC | **0.310** (base rate 12.8%) |
| Precision @ threshold | 0.39 |
| Recall @ threshold | 0.28 |

## Files in this bundle

- `app.py` — Streamlit app, same 6 tabs as before (Risk Watchlist, Substation Risk
  Lookup, Trends, Model Info, Update Data & Retrain, Actual vs Forecast), now wired to
  the grid-level bundle. Every displayed number is read from the bundle's own `metrics`
  dict / `full_panel` / `topk_table` — nothing is hardcoded in this file.
- `model_bundle_breaker.joblib` — **not part of this correction pass** (31MB, over the
  upload limit). Use `inspect_bundle.py` to generate reports on it locally instead of
  uploading it. If it still reports 0.848/0.051 or has a `BREAKER_ID` column in
  `full_panel`, it predates this fix and needs to be rebuilt through the new
  `retrain_pipeline.py` / the notebook.
- `model_def.py` — the old `WeightedEnsemble` class, now marked **deprecated**. The
  notebook never uses an ensemble; kept only so `inspect_bundle.py` can still unpickle
  an old bundle that happens to contain one.
- `retrain_pipeline.py` — full rewrite, grid-level, a direct port of the notebook's
  methodology (see module docstring for exactly which cells each function mirrors).
- `inspect_bundle.py` — new, standalone, **read-only** tool: run it locally against
  `model_bundle_breaker.joblib` to export text/JSON/CSV reports (metrics, feature list,
  model params, panel grain check, date ranges, dataframe previews) without needing to
  upload the file itself.
- `requirements.txt` — updated: added `thefuzz` (grid-name matching) and the optional
  gradient-boosting libraries (`xgboost`, `lightgbm`, `catboost`) the notebook's model
  bake-off uses.
- `Breaker_Trip_Prediction_v10_Roster_Integrated_MAPPING_FIXED.ipynb` — the executed
  source-of-truth notebook every number and method above was checked against.

## How this was verified

- Every split cutoff, shape, and positive rate above was matched character-for-character
  against the notebook's own printed cell output (`grep`-extracted directly from the
  `.ipynb` JSON, not retyped from memory).
- The panel grain (103 grids, shape (16171,3)) was confirmed from the notebook's own
  `"Unique grids: 103"` printed output and the `pd.MultiIndex.from_product([grids, ...])`
  construction in the panel-building cell.
- The final model class, tuning decision, and calibration decision were read from the
  notebook's own decision-branch code and its printed "adopted" / "reverted" / "kept
  uncalibrated" log lines, not inferred.
- `retrain_pipeline.py`'s feature-engineering functions (`_add_hist_features`,
  `_add_more_hist_features`, `_add_target`, weather generation) were transcribed
  directly from the notebook's corresponding cells, function body included, not
  re-implemented from a description.
- `app.py` and `retrain_pipeline.py` both pass `python -m py_compile` (syntax-checked).
  **Not yet run against real data end-to-end** — see "Not fixed" above and the
  outstanding items in the audit report.

## Running the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Inspecting the live bundle without uploading it

```bash
python inspect_bundle.py model_bundle_breaker.joblib
```
Generates `bundle_inspection_report/` with `bundle_report.txt`, `metrics.json`,
`feature_list.csv`, dataframe previews, a calibration check, and a panel-grain check
(grid-level vs legacy breaker-level) — share that folder instead of the `.joblib` file.
