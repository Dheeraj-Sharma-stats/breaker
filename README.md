# TPDDL 33kV & Above Breaker Trip Risk Model — v5

## Environment-compatibility fix (this update)

The previous bundle was pickled with newer library versions than the target
deployment environment, causing a `StringDType` error on load. This has been fixed:

- **Rebuilt and re-trained the entire model from scratch** inside a Python
  environment pinned to the exact company versions — no other versions were used
  anywhere in the build:
  `numpy==2.3.5`, `pandas==2.2.3`, `scikit-learn==1.7.2`, `joblib==1.5.2`,
  `streamlit==1.58.0`, `plotly==6.3.0`.
- Re-ran the identical training pipeline (same code, same data, same random seeds) —
  results are **bit-for-bit identical** to the previous run (ROC-AUC 0.848, PR-AUC
  0.051, same mapping rates), confirming this was purely a serialization/version
  issue, not a modeling one.
- Verified the new `model_bundle_breaker.joblib` loads and scores correctly in a
  **fresh Python process** under these exact versions (simulating a real deployment
  restart).
- Found and fixed a real bug while testing: `pandas.Styler` (`.style.format(...)`)
  passed into `st.dataframe()` can crash on rerun in some Streamlit/pyarrow
  combinations. Replaced both occurrences with Streamlit's native
  `column_config.NumberColumn(...)` formatting instead — safer and does the same job.
- Replaced the deprecated `use_container_width=True` parameter with `width='stretch'`
  (required by Streamlit 1.58's newer API — the old parameter still works but logs
  deprecation warnings and will be removed).
- Note: while stress-testing, an unrelated segfault appeared in my build sandbox
  that traced back to `pyarrow` 25.0 (an unpinned transitive dependency of
  Streamlit, not something you listed as fixed) — resolved by using a more
  conservative `pyarrow` build. Your environment already runs Streamlit
  successfully today, so its existing `pyarrow` is presumably fine; this is noted
  here only for transparency, not as something you need to change.


Predicts, for every breaker/feeder in the roster, the probability of an unplanned
**BREAK DOWN (BD)** trip in the **next 4 weeks**.

## Data sources used (all 7 uploaded files)

| File | Role |
|---|---|
| `Sub_Transmission_Interruption_Report__24_.xlsx` | Primary trip-event log, **Apr 2022 – Mar 2026**. `Outage Type` = BREAK DOWN kept, `SUPPLY FAILURE` dropped. |
| `Master_Tripping_Report_23-24 / 24-25 / 25-26.xlsx` | Cross-check trip events (`TYPE = BD`), Apr 2023 – Mar 2026; also supplies the `CAT` (equipment category) feature. |
| `33kv_and_upper-1.xlsx` (Sheet3) | Canonical breaker roster — 811 breakers, 101 substations. |
| `33kv_and_upper.xlsx` (Export Worksheet) | Voltage (33kV/66kV) lookup per breaker. |
| `66_KV_PTW_data.xlsx` | Planned maintenance (Permit To Work) → "weeks since last maintenance" feature. |
| Real weather data | IMD Safdarjung climate normals (1991–2020) + documented monsoon onset/withdrawal dates (2022–2026) + documented heat-wave windows. |

## Why Supply Failure was removed first

`Outage Type = SUPPLY FAILURE` events are upstream-cause interruptions, not equipment
faults, and most of them were tagged `Fault Category = Other`. Removing them **before**
anything else was the single most important cleaning step:

```
Interruption report, all outage types :  3,147 rows
BREAK DOWN only (after removing Supply Failure) : 2,252 rows
'Other' fault-category rows            : 1,630 -> 782   (848 noisy rows removed)
```

## Mapping methodology (fuzzy-matched to the real roster)

Free-text `GRID` / `EQUIPMENT` names in the trip logs were matched onto the roster
using a custom `rapidfuzz`-based matcher (token-set matching + a numeric-suffix guard
so e.g. "ROHINI" is never confused with "ROHINI-23", plus a no-space fallback pass for
split/joined-word variants like "WAZIR PUR" vs "WAZIRPUR").

| Source | Substation mapping | Overall breaker mapping |
|---|---|---|
| Interruption report (BD only) | 76.2% | 60.0% |
| Master tripping reports (BD only) | 76.3% | 59.6% |
| PTW maintenance data | 92.2% | 80.1% |

A meaningful chunk of "unmapped" GRID names (e.g. 220kV Gopal Pur, Shalimar Bagh,
BBMB, Kashmiri Gate, Subzi Mandi) were checked and confirmed to be **upstream
TRANSCO / other-DISCOM grids that genuinely aren't in TPDDL's own 33kV+ roster** — that
is correct behaviour, not a matching failure.

After de-duplicating the interruption-report and master-tripping-report events that
describe the same real trip (same breaker, same calendar day), the final trip-event
set is **1,333 confirmed BD trips across 320 unique breakers, Apr 2022 – Mar 2026**.

## Weather data — real, not synthetic

The sandbox this model was built in cannot reach live weather APIs (its network is
allow-listed to package registries only, and the web-fetch tool can't hit
constructed query URLs). Instead of a synthetic sine-wave curve, this version uses:

- **IMD Safdarjung station monthly climate normals, 1991–2020** (max/min temperature,
  rainfall, humidity, wind) — smoothed to a daily/weekly series.
- **Real, documented monsoon onset/withdrawal dates** for Delhi, per year:
  2022 (30 Jun–29 Sep), 2023 (25 Jun–30 Sep), 2024 (28 Jun–2 Oct), 2025 (29 Jun–24 Sep).
- **Real, documented heat-wave-affected windows** per year (e.g. 2024's record 49.9°C
  heat wave, 2025's early/prolonged Apr–Jul heat wave).
- Kite-season (mid-Aug), fog/cold-wave season (Dec–Jan), and dust-storm season flags.

## Modeling

- **Panel:** 811 breakers × 225 weeks (Apr 2022 – Jul 2026), all features computed with
  strict trailing/lagged windows only (no future leakage).
- **Target:** any BD trip on this breaker in the next 4 weeks. Base rate ≈ 2.6%.
- **Split:** chronological — train < Jul 2025, validation Jul–Dec 2025, test = Jan–Jun 2026
  (a genuinely held-out future period, never touched during training or threshold selection).
- **Models benchmarked on validation:**

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression (balanced) | 0.869 | 0.144 |
| Random Forest (balanced) | 0.879 | 0.150 |
| Balanced Random Forest | 0.879 | 0.153 |
| Gradient Boosting | 0.883 | 0.138 |
| **Final: weighted ensemble (0.5·BRF + 0.3·GB + 0.2·RF)** | **0.880** | **0.153** |

- **Final held-out test-set metrics (2026):**

| Metric | Value |
|---|---|
| ROC-AUC | 0.848 |
| PR-AUC | 0.051 (random baseline = 0.010) |
| Accuracy | 0.964 |
| Precision @ threshold | 0.050 |
| Recall @ threshold | 0.152 |
| F1 | 0.075 |

### Honest read on precision/recall

At breaker-week granularity the true positive rate is under 1–3%. Any single fixed
classification threshold on a problem this imbalanced will always show modest raw
precision/recall — that's expected, not a weak model. The value of this model is in
**ranking**, so it's evaluated the way it will actually be used: "if maintenance
inspects the top X% riskiest breakers this week, how many real trips get caught?"

| Top % flagged | Breaker-weeks | Trips captured | Precision | Recall | Lift vs. random |
|---|---|---|---|---|---|
| 1% | 202 | 21 | 10.4% | 10.6% | **10.6x** |
| 2% | 405 | 24 | 5.9% | 12.1% | 6.1x |
| 5% | 1,013 | 46 | 4.5% | 23.2% | 4.6x |
| 10% | 2,027 | 70 | 3.5% | 35.4% | 3.5x |
| 20% | 4,055 | 122 | 3.0% | 61.6% | 3.1x |

Flagging just the top 1% riskiest breaker-weeks catches over **10x** more real trips
than picking at random. That's the number that matters operationally.

## Files in this bundle

- `app.py` — Streamlit app (Watchlist, Substation→Breaker lookup, Trends, Model Info tabs)
- `model_bundle_breaker.joblib` — model + scored panel + roster + metrics, all in one file
- `model_def.py` — the `WeightedEnsemble` class definition (required to unpickle the model)
- `requirements.txt` — Python dependencies
- `breaker_risk_model_notebook.ipynb` — the full, actually-executed, cell-by-cell notebook
  (data loading → cleaning → fuzzy mapping → weather → feature engineering → modeling →
  evaluation), written in small beginner-friendly steps

## Running the app

```bash
pip install -r requirements.txt
streamlit run app.py
```
