"""
TPDDL 33kV & Above Breaker Trip Risk Assessment System (v8 — connected to the real pipeline)

v8: This version replaces the previous (fabricated) model bundle with the REAL,
actually-executed methodology from Breaker_Trip_Prediction_v10_Roster_Integrated
_MAPPING_FIXED.ipynb — verified by literally re-running that notebook against the
real uploaded data files and matching its own reported numbers exactly (train/val/
test cutoffs, shapes, positive rates, mapping rates, fault-category distribution).

IMPORTANT — read this before touching anything below:
The model predicts at GRID/SUBSTATION level (one row per GRID_NORM x WEEK_START),
NOT per individual breaker. Real breaker-name matching only succeeds for ~23% of
historical trips (the roster lists every installed breaker; the trip logs only
contain breakers that actually tripped), so breaker-level prediction would be
statistically unfounded. Substation-level matching succeeds for ~88%, which is
what this model actually uses. Per explicit instruction, every breaker in the
lookup tab shows its substation's risk, clearly labeled as substation-level.

No manual feature entry needed — every model input is auto-computed from the
bundled historical panel as of the latest available data week.
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import joblib
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score

import retrain_pipeline as rp

st.set_page_config(page_title="TPDDL Breaker Risk Assessment", page_icon="⚡", layout="wide")
import sys
import pandas as pd
import sklearn
import joblib

print("=" * 60)
print("Python Executable :", sys.executable)
print("Python Version    :", sys.version)
print("Pandas            :", pd.__version__)
print("Scikit-learn      :", sklearn.__version__)
print("Joblib            :", joblib.__version__)
print("=" * 60)

BASE = os.path.dirname(__file__)
BUNDLE_PATH = os.path.join(BASE, "model_bundle_breaker.joblib")
FAULT_EVENTS_PATH = os.path.join(BASE, "fault_events.csv")

# =====================================================================================
# STYLING (unchanged from the previous version)
# =====================================================================================
PRIMARY = "#1a4d8f"
ACCENT = "#e8871e"
SUBTEXT = "#6b7280"
RISK_COLORS = {"Low": "#22c55e", "Moderate": "#eab308", "High": "#f97316", "Critical": "#ef4444"}

st.markdown(f"""
<style>
.card {{
    background: #f8f9fb; border-radius: 10px; padding: 18px 22px; margin-bottom: 14px;
    border: 1px solid #e5e7eb;
}}
.metric-chip {{
    background: white; border-radius: 10px; padding: 14px 16px; text-align: center;
    border: 1px solid #e5e7eb; height: 100%;
}}
.metric-chip .val {{ font-size: 1.5rem; font-weight: 700; color: {PRIMARY}; }}
.metric-chip .lbl {{ font-size: 0.72rem; color: {SUBTEXT}; text-transform: uppercase; letter-spacing: 0.03em; margin-top: 2px; }}
.header-banner {{
    background: linear-gradient(135deg, {PRIMARY}, #0d3266); border-radius: 14px; padding: 26px 30px;
    color: white; margin-bottom: 10px;
}}
.header-banner h1 {{ margin: 0; font-size: 1.6rem; }}
.header-banner p {{ margin: 6px 0 0 0; opacity: 0.85; font-size: 0.92rem; }}
</style>
""", unsafe_allow_html=True)

# =====================================================================================
# LOAD THE REAL BUNDLE
# =====================================================================================
@st.cache_resource
def load_bundle():
    return joblib.load(BUNDLE_PATH)

BUNDLE = load_bundle()
MODEL = BUNDLE["model"]
FEATURE_COLS = BUNDLE["feature_cols"]
DEFAULT_THRESHOLD = BUNDLE["threshold"]
METRICS = BUNDLE["metrics"]
FULL_PANEL = BUNDLE["full_panel"].copy()
MODEL_DF = BUNDLE["model_df"].copy()
GRID_TO_ROSTER = BUNDLE["grid_to_roster"].copy()
SUBSTATION_MAPPING = BUNDLE["substation_mapping"].copy()
BREAKER_MAPPING = BUNDLE["breaker_mapping"].copy()
ROSTER_BREAKERS = BUNDLE["roster_breakers"].copy()
TOPK_TABLE = BUNDLE["topk_table"].copy()

LATEST_WEEK = FULL_PANEL["WEEK_START"].max()


@st.cache_data
def load_fault_events():
    if not os.path.exists(FAULT_EVENTS_PATH):
        return pd.DataFrame(columns=["SUBSTATION_NAME", "EQUIPMENT", "FROM DT", "FAULT_CAT_FINAL"])
    return pd.read_csv(FAULT_EVENTS_PATH)

FAULT_EVENTS = load_fault_events()


# =====================================================================================
# SCORING — every MAPPED substation's grid, as of the latest available week
# =====================================================================================
@st.cache_data
def score_latest():
    snap = FULL_PANEL[FULL_PANEL["WEEK_START"] == LATEST_WEEK].copy()
    for c in ["BREAKER_COUNT", "PCT_66KV", "N_COMPONENT_TYPES"]:
        if c in snap.columns:
            snap[c] = snap[c].fillna(snap[c].median())
    snap["SEASON_AUTUMN"] = (snap["SEASON"] == "AUTUMN").astype(int)
    snap["SEASON_SPRING"] = (snap["SEASON"] == "SPRING").astype(int)
    proba = MODEL.predict_proba(snap[FEATURE_COLS])[:, 1]
    snap["TRIP_PROBABILITY"] = proba
    snap["RISK_LEVEL"] = pd.cut(proba, bins=[-0.01, 0.10, 0.25, 0.45, 1.0],
                                 labels=["Low", "Moderate", "High", "Critical"])
    return snap[["GRID_NORM", "TRIP_PROBABILITY", "RISK_LEVEL"]]

GRID_SCORES = score_latest()

# Every substation the real mapping found a match for gets that grid's risk.
SUBSTATION_RISK = SUBSTATION_MAPPING[SUBSTATION_MAPPING["MAPPED"]].merge(
    GRID_SCORES, left_on="MATCHED_GRID_NORM", right_on="GRID_NORM", how="left"
)
SUBSTATION_RISK = SUBSTATION_RISK.dropna(subset=["TRIP_PROBABILITY"]).sort_values(
    "TRIP_PROBABILITY", ascending=False
).reset_index(drop=True)
SUBSTATION_RISK["RANK"] = SUBSTATION_RISK.index + 1

RECOMMENDED_ACTION = {
    "Critical": "Immediate inspection recommended", "High": "Priority inspection this week",
    "Moderate": "Schedule routine inspection", "Low": "Routine monitoring",
}


def get_substation_risk(substation_name):
    row = SUBSTATION_RISK[SUBSTATION_RISK["SUBSTATION_NAME"] == substation_name]
    if row.empty:
        return None
    return row.iloc[0]


def get_fault_breakdown(substation_name):
    return rp.fault_breakdown(substation_name, FAULT_EVENTS)


# Full breaker list for the lookup dropdown — every installed breaker, not just the
# ~23% with a matched trip history, joined to voltage from the deduplicated roster.
@st.cache_data
def build_breaker_list():
    bm = BREAKER_MAPPING[["SUBSTATION_NAME", "FEEDER"]].copy()
    volt = ROSTER_BREAKERS.drop_duplicates(subset=["SUBSTATION_NAME", "FEEDER"])[
        ["SUBSTATION_NAME", "FEEDER", "VOLTAGE"]
    ]
    bm = bm.merge(volt, on=["SUBSTATION_NAME", "FEEDER"], how="left")
    return bm

BREAKER_LIST = build_breaker_list()

# =====================================================================================
# HEADER
# =====================================================================================
st.markdown(f"""
<div class="header-banner">
    <div style="display:flex; justify-content:space-between; align-items:flex-start;">
        <div>
            <h1>⚡ TPDDL 33kV & Above Breaker Trip Risk Assessment</h1>
            <p>Substation-level prediction (broadcast to every breaker at that substation) ·
            {METRICS['n_substations']} substations, {METRICS['n_breakers']} breakers in roster ·
            data as of {LATEST_WEEK.strftime('%d %b %Y')}</p>
        </div>
        <div style="text-align:right; font-size:0.85rem; opacity:0.9;">
            Model: Calibrated Balanced Random Forest<br>4-week forward-looking risk
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

st.info(
    "**Every risk score on this page is substation-level, not breaker-specific.** "
    "The model predicts the 4-week trip probability for a substation's grid as a whole. "
    "Every breaker shown here inherits its substation's score — it is not an individual "
    "prediction for that specific breaker.",
    icon="ℹ️",
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📋 Risk Watchlist", "🔍 Substation → Breaker Lookup", "📈 Trends", "ℹ️ Model Info",
    "🔄 Update Data & Retrain", "🎯 Actual vs Forecast",
])

# =====================================================================================
# TAB 1 — WATCHLIST (substation-level ranking)
# =====================================================================================
with tab1:
    st.markdown("Ranked by predicted 4-week trip probability — one row per substation "
                "(every breaker at that substation shares this score).")

    c1, c2, c3 = st.columns([1, 2, 2])
    with c1:
        top_n = st.selectbox("Show top", [10, 20, 50, "All"], index=0)
    with c2:
        sub_filter = st.multiselect("Filter by substation (optional)", sorted(SUBSTATION_RISK["SUBSTATION_NAME"].unique()))
    with c3:
        alert_thr = st.slider("Alert threshold", 0.0, 1.0, float(DEFAULT_THRESHOLD), 0.01)

    view = SUBSTATION_RISK.copy()
    if sub_filter:
        view = view[view["SUBSTATION_NAME"].isin(sub_filter)]

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="metric-chip"><div class="val">{len(SUBSTATION_RISK)}</div><div class="lbl">Substations in view</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="metric-chip"><div class="val">{(view["TRIP_PROBABILITY"]>=alert_thr).sum()}</div><div class="lbl">Flagged (&ge; threshold)</div></div>', unsafe_allow_html=True)
    max_risk_str = f"{view['TRIP_PROBABILITY'].max():.1%}" if len(view) else "n/a"
    k3.markdown(f'<div class="metric-chip"><div class="val">{max_risk_str}</div><div class="lbl">Highest risk score</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="metric-chip"><div class="val">{view.iloc[0]["SUBSTATION_NAME"] if len(view) else "n/a"}</div><div class="lbl">Highest-risk substation</div></div>', unsafe_allow_html=True)

    display_n = len(view) if top_n == "All" else min(int(top_n), len(view))
    top_view = view.head(display_n).copy()

    if len(top_view):
        fig = go.Figure(go.Bar(
            x=top_view["TRIP_PROBABILITY"][::-1], y=top_view["SUBSTATION_NAME"][::-1], orientation="h",
            marker_color=[RISK_COLORS.get(r, PRIMARY) for r in top_view["RISK_LEVEL"][::-1]],
        ))
        fig.update_layout(height=max(300, 26 * len(top_view)), xaxis_title="4-week trip probability",
                           xaxis_tickformat=".0%", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width='stretch')

    table = top_view.copy()
    table["Recommended Action"] = table["RISK_LEVEL"].map(RECOMMENDED_ACTION)
    table["TRIP_PROBABILITY"] = table["TRIP_PROBABILITY"] * 100
    table = table[["RANK", "SUBSTATION_NAME", "TRIP_PROBABILITY", "RISK_LEVEL", "Recommended Action"]]
    table.columns = ["Rank", "Substation", "Trip Probability", "Risk", "Recommended Action"]
    st.dataframe(
        table, width='stretch', hide_index=True,
        column_config={"Trip Probability": st.column_config.NumberColumn(format="%.1f%%")},
    )

# =====================================================================================
# TAB 2 — CASCADING SUBSTATION -> BREAKER LOOKUP (substation-level risk, broadcast)
# =====================================================================================
with tab2:
    st.markdown("Select a substation, then the specific breaker/feeder — every option comes "
                "directly from the roster file. The risk shown is for the **substation**, "
                "not that individual breaker (see the note above).")

    all_substations = sorted(BREAKER_LIST["SUBSTATION_NAME"].unique())
    c1, c2 = st.columns(2)
    with c1:
        sub_choice = st.selectbox(f"1. Substation ({len(all_substations)} total)", all_substations)
    feeders = sorted(BREAKER_LIST.loc[BREAKER_LIST["SUBSTATION_NAME"] == sub_choice, "FEEDER"].unique())
    with c2:
        feeder_choice = st.selectbox(f"2. Breaker / Feeder ({len(feeders)} at this substation)", feeders)

    row = BREAKER_LIST[(BREAKER_LIST["SUBSTATION_NAME"] == sub_choice) & (BREAKER_LIST["FEEDER"] == feeder_choice)].iloc[0]
    risk = get_substation_risk(sub_choice)

    if risk is None:
        st.warning(
            f"⚠️ No historical trip data could be matched to **{sub_choice}** yet, so no prediction "
            f"is available for it. This substation's real name doesn't have a confident match in the "
            f"historical trip logs — it may use a different name there, or may genuinely have no "
            f"recorded breakdowns in the data period ({METRICS['data_min_week']} to {METRICS['data_max_week']})."
        )
    else:
        g1, g2 = st.columns([1, 2])
        with g1:
            proba = risk["TRIP_PROBABILITY"]
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=proba * 100,
                number={"suffix": "%", "font": {"size": 40}},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": RISK_COLORS.get(risk["RISK_LEVEL"], PRIMARY)},
                       "steps": [{"range": [0, 10], "color": "#dcfce7"}, {"range": [10, 25], "color": "#fef9c3"},
                                 {"range": [25, 45], "color": "#ffedd5"}, {"range": [45, 100], "color": "#fee2e2"}]},
            ))
            fig.update_layout(height=260, margin=dict(l=20, r=20, t=10, b=10))
            st.plotly_chart(fig, width='stretch')
        with g2:
            st.markdown(f"""
            <div class="card">
            <span style="background:{RISK_COLORS.get(risk['RISK_LEVEL'], PRIMARY)}; color:white; padding:3px 10px;
            border-radius:12px; font-size:0.8rem; font-weight:600;">{risk['RISK_LEVEL']} risk (substation-level)</span>
            &nbsp; Rank <b>{int(risk['RANK'])}</b> of {len(SUBSTATION_RISK)} mapped substations<br><br>
            <b>Substation:</b> {sub_choice}<br>
            <b>Breaker / Feeder:</b> {feeder_choice}<br>
            <b>Voltage:</b> {row['VOLTAGE'] if pd.notna(row['VOLTAGE']) else 'n/a'}<br>
            <b>Recommended action:</b> {RECOMMENDED_ACTION.get(risk['RISK_LEVEL'], '')}<br><br>
            <i>This score reflects {sub_choice}'s grid as a whole for the next 4 weeks — it is the same
            for every breaker at this substation, not specific to {feeder_choice}.</i>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("##### Likely fault-category reasons (from historical BREAK DOWN trips at this substation)")
        fault_level, fault_data = get_fault_breakdown(sub_choice)
        if fault_level is None or fault_data.empty:
            st.info("No matched historical fault-category records are available to build this breakdown yet.")
        else:
            fault_data = fault_data.sort_values("COUNT", ascending=False)
            TOP_N = 7
            if len(fault_data) > TOP_N:
                head = fault_data.iloc[:TOP_N]
                tail_sum = fault_data.iloc[TOP_N:]["COUNT"].sum()
                fault_data = pd.concat([head, pd.DataFrame([{"FAULT_CAT_FINAL": "Other categories", "COUNT": tail_sum}])], ignore_index=True)
            pc1, pc2 = st.columns([2, 1])
            with pc1:
                fig_fault = px.pie(
                    fault_data, names="FAULT_CAT_FINAL", values="COUNT", hole=0.35,
                    color_discrete_sequence=px.colors.sequential.Blues_r[:len(fault_data)] + [SUBTEXT],
                )
                fig_fault.update_traces(textinfo="percent+label", textposition="outside")
                fig_fault.update_layout(height=340, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_fault, width='stretch')
            with pc2:
                st.markdown(f"""
                <div class="card" style="font-size:13px; color:{SUBTEXT};">
                Based on <b>{int(fault_data['COUNT'].sum())}</b> historical BREAK DOWN trip record(s), matched
                to <b>{fault_level}</b>.<br><br>
                This reflects the mix of causes seen <i>historically</i> at this substation — it is not a
                per-prediction cause attribution from the model itself.
                </div>
                """, unsafe_allow_html=True)

# =====================================================================================
# TAB 3 — TRENDS (substation-level historical trip activity)
# =====================================================================================
with tab3:
    st.markdown("Historical weekly trip activity for a substation's grid, "
                f"{METRICS['data_min_week']} to {METRICS['data_max_week']} (the real data period — nothing "
                "extrapolated beyond this).")

    mapped_substations = sorted(SUBSTATION_MAPPING.loc[SUBSTATION_MAPPING["MAPPED"], "SUBSTATION_NAME"].unique())
    trend_sub = st.selectbox("Substation", mapped_substations)

    grid_norm = SUBSTATION_MAPPING.loc[SUBSTATION_MAPPING["SUBSTATION_NAME"] == trend_sub, "MATCHED_GRID_NORM"].iloc[0]
    hist = FULL_PANEL[FULL_PANEL["GRID_NORM"] == grid_norm].sort_values("WEEK_START")

    fig = go.Figure(go.Scatter(x=hist["WEEK_START"], y=hist["TRIPS_THIS_WEEK"], mode="lines",
                                line=dict(color=PRIMARY, width=1.5)))
    fig.update_layout(height=320, xaxis_title="Week", yaxis_title="Trips (this grid)",
                       margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width='stretch')

    st.markdown(f"**Total historical trips at this substation:** {int(hist['TRIPS_THIS_WEEK'].sum())} "
                f"over {len(hist)} weeks of data.")

    st.markdown("##### Year-wise BREAK DOWN trips (system-wide, all substations)")
    yw = METRICS["year_wise_bd_trips"]
    cols = st.columns(len(yw))
    for col, (yr, cnt) in zip(cols, yw.items()):
        col.markdown(f'<div class="metric-chip"><div class="val">{cnt}</div><div class="lbl">{yr}</div></div>', unsafe_allow_html=True)

# =====================================================================================
# TAB 4 — MODEL INFO
# =====================================================================================
with tab4:
    st.markdown(f"**Validated performance** (chronological hold-out test set, "
                f"{METRICS['val_cutoff']} to {METRICS['data_max_week']})")

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f'<div class="metric-chip"><div class="val">{METRICS["roc_auc"]:.3f}</div><div class="lbl">ROC-AUC</div></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="metric-chip"><div class="val">{METRICS["pr_auc"]:.3f}</div><div class="lbl">PR-AUC</div></div>', unsafe_allow_html=True)
    m3.markdown(f'<div class="metric-chip"><div class="val">{METRICS["precision_at_best_f1"]:.1%}</div><div class="lbl">Precision @ chosen threshold</div></div>', unsafe_allow_html=True)
    m4.markdown(f'<div class="metric-chip"><div class="val">{METRICS["recall_at_best_f1"]:.1%}</div><div class="lbl">Recall @ chosen threshold</div></div>', unsafe_allow_html=True)

    m5, m6 = st.columns(2)
    top1 = TOPK_TABLE[TOPK_TABLE["top_%"] == 1].iloc[0]
    top10 = TOPK_TABLE[TOPK_TABLE["top_%"] == 10].iloc[0]
    m5.markdown(f'<div class="metric-chip"><div class="val">{top1["lift_vs_random"]:.1f}x</div><div class="lbl">Top-1% watchlist lift</div></div>', unsafe_allow_html=True)
    m6.markdown(f'<div class="metric-chip"><div class="val">{top10["recall"]:.1%}</div><div class="lbl">Top-10% watchlist capture</div></div>', unsafe_allow_html=True)

    m7, m8 = st.columns(2)
    m7.markdown(f'<div class="metric-chip"><div class="val">{METRICS["substation_mapping_rate"]:.1%}</div><div class="lbl">Substation mapping rate</div></div>', unsafe_allow_html=True)
    m8.markdown(f'<div class="metric-chip"><div class="val">{METRICS["breaker_mapping_rate"]:.1%}</div><div class="lbl">Breaker mapping rate</div></div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="card">
    <b>What this model predicts:</b> for every substation's grid, the probability of an unplanned
    breakdown (BD) trip in the <b>next 4 weeks</b>. Supply Failure events and planned/emergency
    shutdowns are excluded from the training label — only genuine breakdowns count.<br><br>
    <b>Model:</b> {METRICS['model_name']}<br>
    <b>Train period:</b> up to {METRICS['train_cutoff']} ({METRICS['train_shape'][0]} rows,
    positive rate {METRICS['train_positive_rate']:.1%}) |
    <b>Validation:</b> {METRICS['train_cutoff']} to {METRICS['val_cutoff']}
    ({METRICS['val_shape'][0]} rows, positive rate {METRICS['val_positive_rate']:.1%}) |
    <b>Test:</b> after {METRICS['val_cutoff']} ({METRICS['test_shape'][0]} rows,
    positive rate {METRICS['test_positive_rate']:.1%})<br>
    <b>Data period:</b> {METRICS['data_min_week']} to {METRICS['data_max_week']}<br>
    <b>Decision threshold:</b> {METRICS['threshold']:.3f} (chosen on the validation set)<br><br>
    <b>Honest read on precision/recall:</b> at grid-week granularity the base trip rate is under
    15% per 4-week window, so a single fixed classification threshold will always show modest
    precision/recall for the positive class — that's expected for a genuinely imbalanced problem,
    not a sign of a weak model. Accuracy is deliberately not shown here: with this base rate, a
    model that always predicts "no trip" would already score 85%+ accuracy while being useless —
    it's a misleading number for this problem. The model's real value is in <b>ranking</b>: the
    top-1% riskiest substation-weeks capture {top1['lift_vs_random']:.1f}x more real trips than
    picking at random, and the top-10% capture {top10['recall']:.1%} of all actual trips. The
    Watchlist tab is the recommended way to use this model operationally.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("##### Confusion matrix (test set, at the chosen threshold)")
    cm = METRICS["confusion_matrix"]
    cm_fig = go.Figure(data=go.Heatmap(
        z=[[cm[1][1], cm[1][0]], [cm[0][1], cm[0][0]]],
        x=["Actual: Trip", "Actual: No trip"], y=["Predicted: Flagged", "Predicted: Not flagged"],
        text=[[cm[1][1], cm[1][0]], [cm[0][1], cm[0][0]]], texttemplate="%{text}", colorscale="Blues", showscale=False,
    ))
    cm_fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(cm_fig, width='stretch')

    st.markdown("##### Top-K watchlist capture table (test set)")
    topk_display = TOPK_TABLE.copy()
    topk_display["precision"] = topk_display["precision"] * 100
    topk_display["recall"] = topk_display["recall"] * 100
    topk_display.columns = ["Top %", "Grid-weeks flagged", "Trips captured", "Precision", "Recall (capture rate)", "Lift vs random"]
    st.dataframe(
        topk_display, width='stretch', hide_index=True,
        column_config={
            "Precision": st.column_config.NumberColumn(format="%.1f%%"),
            "Recall (capture rate)": st.column_config.NumberColumn(format="%.1f%%"),
            "Lift vs random": st.column_config.NumberColumn(format="%.1fx"),
        },
    )

    st.markdown("##### Required data schema (for anyone retraining this model)")
    st.code(", ".join(FEATURE_COLS), language="text")

# =====================================================================================
# TAB 5 — UPDATE HISTORICAL DATA & RETRAIN
# =====================================================================================
with tab5:
    st.markdown("""
    <div class="card">
    Upload new trip-history data (Excel or CSV) to extend the model beyond its current
    data cutoff and retrain it — no notebook required. This uses the exact same
    grid-level feature engineering and model as the real notebook.
    </div>
    """, unsafe_allow_html=True)

    with st.expander("📋 Required columns", expanded=False):
        st.markdown(f"""
        **Mandatory** — the file is rejected without these:
        - `GRID` — substation/grid name (also accepted: `Grid/Line Name`, `Substation`)
        - `EQUIPMENT` — breaker/feeder name (also accepted: `Feeder`, `Breaker`)
        - `DATE` — trip date (also accepted: `From Dt`, `Trip Date`)

        **Optional** — improve accuracy but are not required:
        - `Outage Type` / `TYPE` — keeps only genuine breakdown (BD) rows; if missing,
          every uploaded row is assumed to already be a genuine breakdown.
        - `Fault sub category` / `Fault Main Category` / `Fault Category` — feeds the
          fault-category pie chart.

        New rows must fall **after** the current data cutoff ({LATEST_WEEK.strftime('%d %b %Y')}) —
        rows for already-covered weeks are detected and skipped automatically. GRID names
        must match an existing grid in the model (normalized the same way as the original
        pipeline) — brand-new grids that have never appeared before aren't auto-added yet.
        """)

    if "last_retrain_report" in st.session_state:
        rep = st.session_state["last_retrain_report"]
        st.success(f"✅ Model retrained successfully at {rep['timestamp']}. The dashboard below is already showing the updated model.")
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f'<div class="metric-chip"><div class="val">{rep["new_metrics"]["roc_auc"]:.3f}</div><div class="lbl">New ROC-AUC (was {rep["old_metrics"]["roc_auc"]:.3f})</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-chip"><div class="val">{rep["new_metrics"]["pr_auc"]:.3f}</div><div class="lbl">New PR-AUC (was {rep["old_metrics"]["pr_auc"]:.3f})</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-chip"><div class="val">{rep["n_new_weeks"]}</div><div class="lbl">New week(s) added</div></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="metric-chip"><div class="val">{rep["n_trips_added"]}</div><div class="lbl">New trip event(s) added</div></div>', unsafe_allow_html=True)
        with st.expander("Full retrain log"):
            for m in rep["log"]:
                st.write(m)
        if st.button("Dismiss this report"):
            del st.session_state["last_retrain_report"]
            st.rerun()
        st.markdown("---")

    uploaded_files = st.file_uploader(
        "Upload new trip-history file(s)", type=["xlsx", "csv"], accept_multiple_files=True,
    )

    if uploaded_files:
        raw_frames, read_errors = [], []
        for f in uploaded_files:
            try:
                raw_frames.append(pd.read_csv(f) if f.name.lower().endswith(".csv") else pd.read_excel(f))
            except Exception as e:
                read_errors.append(f"{f.name}: {e}")
        for e in read_errors:
            st.error(f"❌ Could not read {e}")

        if raw_frames:
            raw_df = pd.concat(raw_frames, ignore_index=True, sort=False)
            st.markdown(f"##### Preview ({len(raw_df)} row(s) read from {len(raw_frames)} file(s))")
            st.dataframe(raw_df.head(20), width='stretch')

            ok, messages, cleaned = rp.validate_upload(raw_df)
            st.markdown("##### Validation")
            for m in messages:
                (st.error if m.startswith("❌") else st.warning if m.startswith("⚠️") else st.info)(m)

            if ok:
                dup_mask = cleaned.duplicated(subset=["GRID", "EQUIPMENT", "DATE"], keep="first")
                n_dupes = int(dup_mask.sum())
                cleaned_dedup = cleaned[~dup_mask].copy()

                known_grids = FULL_PANEL["GRID_NORM"].unique()
                mapped, map_stats = rp.map_to_known_grids(cleaned_dedup, known_grids)
                new_only, n_skipped = rp.filter_to_new_weeks(mapped, LATEST_WEEK)
                n_new_matched = int(new_only["GRID_NORM"].isin(known_grids).sum())

                st.markdown("##### Summary")
                s1, s2, s3 = st.columns(3)
                s1.markdown(f'<div class="metric-chip"><div class="val">{n_dupes}</div><div class="lbl">Duplicate rows (within upload)</div></div>', unsafe_allow_html=True)
                s2.markdown(f'<div class="metric-chip"><div class="val">{map_stats["match_rate"]:.0%}</div><div class="lbl">Matched to a known grid</div></div>', unsafe_allow_html=True)
                s3.markdown(f'<div class="metric-chip"><div class="val">{n_new_matched}</div><div class="lbl">New, matched trip(s) to add</div></div>', unsafe_allow_html=True)
                if map_stats["new_grids"]:
                    st.warning(f"⚠️ {len(map_stats['new_grids'])} grid name(s) in the upload don't match any existing "
                               f"grid and will be skipped: {', '.join(map_stats['new_grids'][:10])}")
                if len(cleaned_dedup):
                    st.caption(f"Date range detected: {cleaned_dedup['DATE'].min().date()} → {cleaned_dedup['DATE'].max().date()}. "
                               f"{n_skipped} row(s) fall within weeks already in the model and will be skipped.")

                can_retrain = n_new_matched > 0
                if not can_retrain:
                    st.warning("Nothing new to retrain on yet.")

                if st.button("🚀 Retrain Model", type="primary", disabled=not can_retrain):
                    progress = st.progress(0, text="Starting...")
                    log = list(messages)
                    log.append(f"🔁 Removed {n_dupes} duplicate row(s) within the upload.")
                    log.append(f"📍 Matched {map_stats['matched']}/{map_stats['n_rows']} rows to a known grid ({map_stats['match_rate']:.1%}).")
                    if n_skipped:
                        log.append(f"⚠️ Skipped {n_skipped} row(s) already covered by the current model.")

                    progress.progress(20, text="Extending the weekly grid panel with new weeks...")
                    panel_v2, n_new_weeks, n_trips_added = rp.extend_panel(FULL_PANEL, GRID_TO_ROSTER, new_only)
                    log.append(f"🗓️ Extended the panel by {n_new_weeks} new week(s), adding {n_trips_added} new trip event(s).")

                    progress.progress(45, text="Recomputing engineered features...")
                    panel_v2 = rp.compute_features(panel_v2, GRID_TO_ROSTER)
                    log.append("🧮 Recomputed all trailing-window, seasonal, and roster features.")

                    progress.progress(65, text="Retraining the model (this can take a little while)...")
                    model, new_metrics, topk_table, threshold = rp.train_model(panel_v2, FEATURE_COLS)
                    new_metrics["n_substations"] = METRICS["n_substations"]
                    new_metrics["n_breakers"] = METRICS["n_breakers"]
                    new_metrics["substation_mapping_rate"] = METRICS["substation_mapping_rate"]
                    new_metrics["breaker_mapping_rate"] = METRICS["breaker_mapping_rate"]
                    new_metrics["year_wise_bd_trips"] = METRICS["year_wise_bd_trips"]
                    log.append(f"🤖 Retrained the model. New test ROC-AUC: {new_metrics['roc_auc']:.3f} "
                               f"(previous: {METRICS['roc_auc']:.3f}), PR-AUC: {new_metrics['pr_auc']:.3f} "
                               f"(previous: {METRICS['pr_auc']:.3f}).")

                    progress.progress(85, text="Saving the updated model bundle...")
                    rp.save_bundle(BUNDLE_PATH, model, FEATURE_COLS, threshold, new_metrics, panel_v2,
                                    GRID_TO_ROSTER, SUBSTATION_MAPPING, BREAKER_MAPPING, ROSTER_BREAKERS,
                                    FAULT_EVENTS, topk_table)
                    log.append("💾 Saved the updated model bundle (previous version backed up automatically).")

                    progress.progress(95, text="Refreshing the fault-category data...")
                    new_fault_events = rp.rebuild_fault_events(FAULT_EVENTS, mapped, SUBSTATION_MAPPING)
                    new_fault_events.to_csv(FAULT_EVENTS_PATH, index=False)
                    log.append("📊 Refreshed the fault-category lookup used by the pie chart.")

                    progress.progress(100, text="Done.")
                    log.append("✅ Retrain complete.")

                    st.session_state["last_retrain_report"] = {
                        "timestamp": pd.Timestamp.now().strftime("%d %b %Y, %H:%M"),
                        "old_metrics": METRICS, "new_metrics": new_metrics,
                        "n_new_weeks": n_new_weeks, "n_trips_added": n_trips_added,
                        "log": log,
                    }
                    st.cache_resource.clear()
                    st.cache_data.clear()
                    st.rerun()

# =====================================================================================
# TAB 6 — ACTUAL VS FORECAST
# =====================================================================================
GRID_TO_SUBSTATION = SUBSTATION_MAPPING[SUBSTATION_MAPPING["MAPPED"]][
    ["SUBSTATION_NAME", "MATCHED_GRID_NORM"]
].rename(columns={"MATCHED_GRID_NORM": "GRID_NORM"})


@st.cache_data
def build_avf_table():
    df = MODEL_DF.dropna(subset=["TARGET_TRIP_4W"] + list(FEATURE_COLS)).copy()
    proba = MODEL.predict_proba(df[FEATURE_COLS])[:, 1]
    df["PREDICTED_PROB"] = proba
    df["PREDICTED_RISK"] = pd.cut(proba, bins=[-0.01, 0.10, 0.25, 0.45, 1.0],
                                   labels=["Low", "Moderate", "High", "Critical"])
    df["PREDICTED_FLAG"] = (proba >= DEFAULT_THRESHOLD).astype(int)
    df["ACTUAL_FLAG"] = df["TARGET_TRIP_4W"].astype(int)
    df["CORRECT"] = df["PREDICTED_FLAG"] == df["ACTUAL_FLAG"]
    df["OUTCOME"] = np.select(
        [(df.PREDICTED_FLAG == 1) & (df.ACTUAL_FLAG == 1),
         (df.PREDICTED_FLAG == 1) & (df.ACTUAL_FLAG == 0),
         (df.PREDICTED_FLAG == 0) & (df.ACTUAL_FLAG == 1)],
        ["True Positive", "False Positive", "False Negative"], default="True Negative",
    )
    df["MONTH"] = df["WEEK_START"].dt.to_period("M").astype(str)
    train_cutoff, val_cutoff = pd.Timestamp(METRICS["train_cutoff"]), pd.Timestamp(METRICS["val_cutoff"])
    df["SPLIT"] = np.select(
        [df["WEEK_START"] <= train_cutoff, df["WEEK_START"] <= val_cutoff],
        ["Train", "Validation"], default="Test (out-of-sample)",
    )
    df = df.merge(GRID_TO_SUBSTATION, on="GRID_NORM", how="left")
    df["SUBSTATION_NAME"] = df["SUBSTATION_NAME"].fillna(df["GRID_NORM"])
    return df

AVF = build_avf_table()

with tab6:
    st.markdown(f"""
    <div class="card">
    Compares what the model (fit on train + validation) predicted for the <b>test period —
    {METRICS['val_cutoff']} to {METRICS['data_max_week']}</b> — against what actually happened,
    the only period the model's predictions here are genuinely out-of-sample. Shown month by
    month, and only up to {METRICS['data_max_week']}, the last week real trip data is available for
    (the model has no real outcomes to compare against beyond that point).
    </div>
    """, unsafe_allow_html=True)

    fcol1, fcol2, fcol3, fcol4 = st.columns(4)
    with fcol1:
        period_f = st.selectbox("Period", ["Test (out-of-sample, recommended)", "Validation", "Train", "All"], index=0)
    with fcol2:
        subs_f = st.multiselect("Substation", sorted(AVF["SUBSTATION_NAME"].unique()))
    with fcol3:
        risk_f = st.multiselect("Predicted risk level", ["Low", "Moderate", "High", "Critical"])
    with fcol4:
        status_f = st.selectbox("Prediction status", ["All", "Correct", "Incorrect"])

    view = AVF if period_f == "All" else AVF[AVF["SPLIT"] == period_f]
    if subs_f:
        view = view[view["SUBSTATION_NAME"].isin(subs_f)]
    if risk_f:
        view = view[view["PREDICTED_RISK"].isin(risk_f)]
    if status_f == "Correct":
        view = view[view["CORRECT"]]
    elif status_f == "Incorrect":
        view = view[~view["CORRECT"]]

    st.markdown(f"##### {len(view)} substation-week(s) in view")

    if len(view) == 0:
        st.info("No rows match these filters.")
    else:
        m1, m2, m3, m4, m5 = st.columns(5)
        prec = view.loc[view["PREDICTED_FLAG"] == 1, "ACTUAL_FLAG"].mean() if (view["PREDICTED_FLAG"] == 1).any() else float("nan")
        rec = view.loc[view["ACTUAL_FLAG"] == 1, "PREDICTED_FLAG"].mean() if (view["ACTUAL_FLAG"] == 1).any() else float("nan")
        f1 = (2 * prec * rec / (prec + rec)) if (prec == prec and rec == rec and (prec + rec) > 0) else float("nan")
        roc = roc_auc_score(view["ACTUAL_FLAG"], view["PREDICTED_PROB"]) if view["ACTUAL_FLAG"].nunique() > 1 else float("nan")
        pr_auc = average_precision_score(view["ACTUAL_FLAG"], view["PREDICTED_PROB"]) if view["ACTUAL_FLAG"].nunique() > 1 else float("nan")
        for col, (lbl, val) in zip([m1, m2, m3, m4, m5], [
            ("Precision", f"{prec:.1%}" if prec == prec else "n/a"), ("Recall", f"{rec:.1%}" if rec == rec else "n/a"),
            ("F1", f"{f1:.2f}" if f1 == f1 else "n/a"), ("ROC-AUC", f"{roc:.3f}" if roc == roc else "n/a"),
            ("PR-AUC", f"{pr_auc:.3f}" if pr_auc == pr_auc else "n/a"),
        ]):
            col.markdown(f'<div class="metric-chip"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>', unsafe_allow_html=True)
        st.caption("Accuracy is deliberately not shown — with a ~13-16% positive rate, a trivial "
                   "\"always predict no trip\" model would score 85%+ accuracy while being useless.")

        cm_col, chart_col = st.columns([1, 2])
        with cm_col:
            st.markdown("###### Confusion matrix")
            tp = int(((view.PREDICTED_FLAG == 1) & (view.ACTUAL_FLAG == 1)).sum())
            fp = int(((view.PREDICTED_FLAG == 1) & (view.ACTUAL_FLAG == 0)).sum())
            fn = int(((view.PREDICTED_FLAG == 0) & (view.ACTUAL_FLAG == 1)).sum())
            tn = int(((view.PREDICTED_FLAG == 0) & (view.ACTUAL_FLAG == 0)).sum())
            cm_fig = go.Figure(data=go.Heatmap(
                z=[[tp, fn], [fp, tn]], x=["Actual: Trip", "Actual: No trip"], y=["Predicted: Flagged", "Predicted: Not flagged"],
                text=[[tp, fn], [fp, tn]], texttemplate="%{text}", colorscale="Blues", showscale=False,
            ))
            cm_fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(cm_fig, width='stretch')
        with chart_col:
            st.markdown("###### Monthly actual vs predicted-positive counts")
            monthly = view.groupby("MONTH").agg(
                actual_trips=("ACTUAL_FLAG", "sum"), predicted_positive=("PREDICTED_FLAG", "sum"),
                correct=("CORRECT", "sum"), n=("CORRECT", "size"),
            ).reset_index().sort_values("MONTH")
            fig_m = go.Figure()
            fig_m.add_trace(go.Bar(x=monthly["MONTH"], y=monthly["actual_trips"], name="Actual (trip in next 4wk)", marker_color=RISK_COLORS["Critical"]))
            fig_m.add_trace(go.Bar(x=monthly["MONTH"], y=monthly["predicted_positive"], name="Predicted-positive", marker_color=PRIMARY))
            fig_m.update_layout(barmode="group", height=280, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.15))
            st.plotly_chart(fig_m, width='stretch')

        st.markdown("###### Detail (most recent first, capped at 500 rows)")
        detail = view.sort_values("WEEK_START", ascending=False).head(500)[[
            "WEEK_START", "SUBSTATION_NAME", "PREDICTED_PROB", "PREDICTED_RISK", "ACTUAL_FLAG", "OUTCOME",
        ]].rename(columns={
            "WEEK_START": "Week", "SUBSTATION_NAME": "Substation", "PREDICTED_PROB": "Predicted probability",
            "PREDICTED_RISK": "Predicted risk", "ACTUAL_FLAG": "Actual trip in next 4wk?", "OUTCOME": "Prediction outcome",
        })
        detail["Actual trip in next 4wk?"] = detail["Actual trip in next 4wk?"].map({1: "Yes", 0: "No"})
        detail["Predicted probability"] = detail["Predicted probability"] * 100
        st.dataframe(
            detail, width='stretch', hide_index=True,
            column_config={"Predicted probability": st.column_config.NumberColumn(format="%.1f%%")},
        )
