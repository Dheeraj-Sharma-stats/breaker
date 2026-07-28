"""
TPDDL 33kV & Above Breaker Trip Risk Assessment System (v6)

Predicts, for every breaker/feeder in the roster, the probability of an unplanned
BREAK DOWN (BD) trip in the next 4 weeks. Supply Failure events are excluded from
training (only genuine equipment breakdowns count). Built from: the Sub-Transmission
Interruption Report, 3 years of Master Tripping Reports, the 33kV-and-above breaker
roster, PTW planned-maintenance records, and real IMD weather data.

No manual feature entry needed — every model input is auto-computed from the bundled
historical panel as of the latest available data week.

v6: updated to the retrained model_bundle_breaker.joblib (new dataset/mapping pass).
Added a fault-category pie chart under the risk gauge on the Substation -> Breaker
Lookup tab, showing the historical mix of causes behind past BREAK DOWN trips.
Everything else — layout, dropdowns, mappings, workflow — is unchanged from v5.
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from model_def import WeightedEnsemble  # needed so joblib can unpickle the ensemble model

st.set_page_config(
    page_title="TPDDL Breaker Risk Assessment",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE = os.path.dirname(__file__)

# =====================================================================================
# LOAD MODEL BUNDLE
# =====================================================================================
@st.cache_resource
def load_bundle():
    return joblib.load(os.path.join(BASE, "model_bundle_breaker.joblib"))

BUNDLE = load_bundle()
MODEL = BUNDLE["model"]
FEATURE_COLS = BUNDLE["feature_cols"]
DEFAULT_THRESHOLD = BUNDLE["threshold"]
METRICS = BUNDLE["metrics"]
PANEL_LATEST = BUNDLE["panel_latest"].copy()
FULL_PANEL = BUNDLE["full_panel"].copy()
ROSTER = BUNDLE["panel_roster"].copy()
TOPK_TABLE = BUNDLE["topk_table"].copy()

LATEST_WEEK = PANEL_LATEST["WEEK"].max()

# =====================================================================================
# LOAD FAULT-CATEGORY LOOKUP (historical reason breakdown, for the pie chart on Tab 2)
# =====================================================================================
@st.cache_data
def load_fault_lookup():
    path = os.path.join(BASE, "fault_category_lookup.csv")
    if not os.path.exists(path):
        return pd.DataFrame(columns=["LEVEL", "KEY", "FAULT_CATEGORY", "COUNT"])
    return pd.read_csv(path)

FAULT_LOOKUP = load_fault_lookup()

def get_fault_breakdown(breaker_id, substation_display, min_events=3):
    """
    Historical fault-category mix behind past BREAK DOWN trips, tiered so the
    chart always has enough events to be meaningful:
      1) this breaker specifically, if it has >= min_events matched events
      2) else this substation (all its breakers combined)
      3) else the system-wide mix across all matched trip events
    Returns (level_label, dataframe[FAULT_CATEGORY, COUNT]) or (None, empty df).
    """
    if FAULT_LOOKUP.empty:
        return None, FAULT_LOOKUP

    brk = FAULT_LOOKUP[(FAULT_LOOKUP["LEVEL"] == "breaker") & (FAULT_LOOKUP["KEY"] == breaker_id)]
    if brk["COUNT"].sum() >= min_events:
        return "this breaker", brk[["FAULT_CATEGORY", "COUNT"]]

    sub = FAULT_LOOKUP[(FAULT_LOOKUP["LEVEL"] == "substation") & (FAULT_LOOKUP["KEY"] == substation_display)]
    if not sub.empty:
        return "this substation (all breakers, not enough breaker-level history)", sub[["FAULT_CATEGORY", "COUNT"]]

    sysw = FAULT_LOOKUP[FAULT_LOOKUP["LEVEL"] == "system"]
    if not sysw.empty:
        return "system-wide (no matched fault history at this substation)", sysw[["FAULT_CATEGORY", "COUNT"]]

    return None, FAULT_LOOKUP.iloc[0:0]

# score every breaker as of the latest available week
@st.cache_data
def score_all(_n):
    snap = PANEL_LATEST.copy()
    proba = MODEL.predict_proba(snap[FEATURE_COLS])[:, 1]
    snap["TRIP_PROBABILITY"] = proba
    snap["RISK_LEVEL"] = pd.cut(
        proba, bins=[-0.01, 0.10, 0.25, 0.45, 1.0],
        labels=["Low", "Moderate", "High", "Critical"]
    )
    snap = snap.sort_values("TRIP_PROBABILITY", ascending=False).reset_index(drop=True)
    snap["RISK_RANK"] = snap.index + 1
    snap["RECOMMENDED_ACTION"] = np.select(
        [snap["RISK_LEVEL"] == "Critical", snap["RISK_LEVEL"] == "High", snap["RISK_LEVEL"] == "Moderate"],
        ["Immediate inspection recommended", "Schedule inspection within 2 weeks", "Monitor / include in routine round"],
        default="Routine monitoring",
    )
    return snap

SCORED = score_all(len(PANEL_LATEST))

# =====================================================================================
# THEME
# =====================================================================================
PRIMARY = "#0B5FA5"
PRIMARY_DARK = "#0A4C86"
ACCENT = "#F2790B"
BG = "#F5F8FC"
CARD = "#FFFFFF"
BORDER = "#E6ECF4"
TEXT = "#132540"
SUBTEXT = "#64748B"
RISK_COLORS = {"Low": "#1E9E64", "Moderate": "#F2A20B", "High": "#F2790B", "Critical": "#D93B3B"}

st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
    .stApp {{ background: {BG}; }}
    #MainMenu, header {{ visibility: hidden; }}
    .block-container {{ padding-top: 1.5rem; max-width: 1200px; }}
    .app-header {{
        background: linear-gradient(120deg, {PRIMARY} 0%, {PRIMARY_DARK} 100%);
        border-radius: 14px; padding: 22px 28px; color: white; margin-bottom: 20px;
        display: flex; justify-content: space-between; align-items: center;
    }}
    .app-header h1 {{ margin: 0; font-size: 22px; font-weight: 700; }}
    .app-header p {{ margin: 4px 0 0 0; font-size: 13px; opacity: 0.85; }}
    .card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; padding: 18px 20px; margin-bottom: 14px; }}
    .metric-chip {{ background: white; border: 1px solid {BORDER}; border-radius: 10px; padding: 10px 14px; text-align: center; }}
    .metric-chip .val {{ font-size: 20px; font-weight: 700; color: {TEXT}; }}
    .metric-chip .lbl {{ font-size: 11px; color: {SUBTEXT}; text-transform: uppercase; letter-spacing: 0.03em; }}
    .badge {{ display: inline-block; padding: 3px 10px; border-radius: 20px; font-size: 12px; font-weight: 600; color: white; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
    .stTabs [data-baseweb="tab"] {{ background: white; border-radius: 8px 8px 0 0; padding: 10px 18px; border: 1px solid {BORDER}; }}
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="app-header">
    <div>
        <h1>⚡ TPDDL 33kV & Above Breaker Trip Risk Assessment</h1>
        <p>Breaker/feeder-level prediction · {METRICS['n_breakers']} breakers across {METRICS['n_substations']} substations · data as of {LATEST_WEEK.strftime('%d %b %Y')}</p>
    </div>
    <div style="text-align:right; font-size:12px; opacity:0.85;">
        Model: Weighted ensemble<br>4-week forward-looking risk
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["📋 Risk Watchlist", "🔍 Substation → Breaker Lookup", "📈 Trends", "ℹ️ Model Info"])

# =====================================================================================
# TAB 1 — WATCHLIST
# =====================================================================================
with tab1:
    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        top_n = st.selectbox("Show top", [10, 20, 50], index=0)
    with c2:
        sub_filter = st.multiselect("Filter by substation (optional)", sorted(SCORED["SUBSTATION_DISPLAY"].unique()))
    with c3:
        threshold = st.slider("Alert threshold", 0.0, 1.0, float(DEFAULT_THRESHOLD), 0.01)

    view = SCORED.copy()
    if sub_filter:
        view = view[view["SUBSTATION_DISPLAY"].isin(sub_filter)]
    view["FLAGGED"] = view["TRIP_PROBABILITY"] >= threshold
    top = view.head(top_n)

    m1, m2, m3, m4 = st.columns(4)
    for col, val, lbl in zip(
        [m1, m2, m3, m4],
        [len(view), int(view["FLAGGED"].sum()), f"{view['TRIP_PROBABILITY'].max():.1%}", view.iloc[0]["SUBSTATION_DISPLAY"] if len(view) else "-"],
        ["Breakers in view", "Flagged (≥ threshold)", "Highest risk score", "Highest-risk substation"],
    ):
        col.markdown(f'<div class="metric-chip"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    fig = px.bar(
        top.iloc[::-1], x="TRIP_PROBABILITY", y="FEEDER",
        color="RISK_LEVEL", color_discrete_map=RISK_COLORS, orientation="h",
        hover_data={"SUBSTATION_DISPLAY": True, "TRIP_PROBABILITY": ":.1%"},
    )
    fig.update_layout(height=max(320, 26 * len(top)), plot_bgcolor="white", paper_bgcolor="white",
                       margin=dict(l=10, r=10, t=10, b=10), xaxis_tickformat=".0%",
                       yaxis_title="", xaxis_title="4-week trip probability")
    st.plotly_chart(fig, width='stretch')

    display_cols = ["RISK_RANK", "SUBSTATION_DISPLAY", "FEEDER", "TRIP_PROBABILITY", "RISK_LEVEL", "RECOMMENDED_ACTION"]
    table = top[display_cols].rename(columns={
        "RISK_RANK": "Rank", "SUBSTATION_DISPLAY": "Substation", "FEEDER": "Breaker / Feeder",
        "TRIP_PROBABILITY": "Trip Probability", "RISK_LEVEL": "Risk", "RECOMMENDED_ACTION": "Recommended Action"
    }).copy()
    table["Trip Probability"] = table["Trip Probability"] * 100
    st.dataframe(
        table,
        width='stretch', hide_index=True,
        column_config={
            "Trip Probability": st.column_config.NumberColumn(format="%.1f%%", help="4-week trip probability"),
        },
    )

# =====================================================================================
# TAB 2 — CASCADING SUBSTATION -> BREAKER LOOKUP
# =====================================================================================
with tab2:
    st.markdown("Select a substation, then the specific breaker/feeder — every option comes directly from the roster file.")
    all_substations = sorted(ROSTER["SUBSTATION_DISPLAY"].unique())
    lc1, lc2 = st.columns(2)
    with lc1:
        sel_sub = st.selectbox(f"1. Substation  ({len(all_substations)} total)", all_substations)
    breakers_here = sorted(ROSTER.loc[ROSTER["SUBSTATION_DISPLAY"] == sel_sub, "FEEDER"].unique())
    with lc2:
        sel_feeder = st.selectbox(f"2. Breaker / Feeder  ({len(breakers_here)} at this substation)", breakers_here)

    row = SCORED[(SCORED["SUBSTATION_DISPLAY"] == sel_sub) & (SCORED["FEEDER"] == sel_feeder)]
    if row.empty:
        st.warning("This breaker has no scoreable history in the current panel window.")
    else:
        row = row.iloc[0]
        proba = row["TRIP_PROBABILITY"]
        gc1, gc2 = st.columns([1, 2])
        with gc1:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=proba * 100,
                number={"suffix": "%", "font": {"size": 36}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": RISK_COLORS[str(row["RISK_LEVEL"])]},
                    "steps": [
                        {"range": [0, 10], "color": "#E8F5EE"},
                        {"range": [10, 25], "color": "#FDF3DC"},
                        {"range": [25, 45], "color": "#FDE7D6"},
                        {"range": [45, 100], "color": "#FBDEDE"},
                    ],
                    "threshold": {"line": {"color": "black", "width": 3}, "value": DEFAULT_THRESHOLD * 100},
                },
                title={"text": "4-week trip probability"},
            ))
            fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig, width='stretch')
        with gc2:
            st.markdown(f"""
            <div class="card">
                <span class="badge" style="background:{RISK_COLORS[str(row['RISK_LEVEL'])]}">{row['RISK_LEVEL']} risk</span>
                &nbsp; Rank <b>{int(row['RISK_RANK'])}</b> of {len(SCORED)} breakers system-wide<br><br>
                <b>Substation:</b> {row['SUBSTATION_DISPLAY']}<br>
                <b>Breaker / Feeder:</b> {row['FEEDER']}<br>
                <b>Voltage:</b> {row['VOLTAGE']:.0f} kV<br>
                <b>Recommended action:</b> {row['RECOMMENDED_ACTION']}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("##### Why this score — underlying signals")
        fcols = st.columns(4)
        feat_display = {
            "brk_trips_4wk": ("Trips, last 4 weeks (this breaker)", "{:.0f}"),
            "brk_hist_trip_rate": ("Historical trip rate (this breaker)", "{:.3f}/wk"),
            "brk_weeks_since_trip": ("Weeks since last trip (this breaker)", "{:.0f}"),
            "sub_trips_4wk": ("Substation trips, last 4 weeks", "{:.0f}"),
            "sub_trips_12wk": ("Substation trips, last 12 weeks", "{:.0f}"),
            "brk_weeks_since_maint": ("Weeks since last maintenance (PTW)", "{:.0f}"),
            "tmax": ("Seasonal max temperature", "{:.0f}°C"),
            "rain_month_avg": ("Seasonal monthly rainfall", "{:.0f} mm"),
        }
        for i, (col, (lbl, fmt)) in enumerate(feat_display.items()):
            with fcols[i % 4]:
                st.markdown(f'<div class="metric-chip"><div class="val">{fmt.format(row[col])}</div><div class="lbl">{lbl}</div></div>', unsafe_allow_html=True)

        st.markdown("##### Likely fault-category reasons (from historical BREAK DOWN trips)")
        fault_level, fault_data = get_fault_breakdown(row["BREAKER_ID"], row["SUBSTATION_DISPLAY"])
        if fault_level is None or fault_data.empty:
            st.info("No matched historical fault-category records are available to build this breakdown yet.")
        else:
            fault_data = fault_data.groupby("FAULT_CATEGORY", as_index=False)["COUNT"].sum().sort_values("COUNT", ascending=False)
            TOP_N = 7
            if len(fault_data) > TOP_N:
                head = fault_data.iloc[:TOP_N]
                tail_sum = fault_data.iloc[TOP_N:]["COUNT"].sum()
                fault_data = pd.concat([head, pd.DataFrame([{"FAULT_CATEGORY": "Other categories", "COUNT": tail_sum}])], ignore_index=True)
            pc1, pc2 = st.columns([2, 1])
            with pc1:
                fig_fault = px.pie(
                    fault_data, names="FAULT_CATEGORY", values="COUNT", hole=0.35,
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
                This reflects the mix of causes seen <i>historically</i> — it is not a per-prediction
                cause attribution from the model itself.
                </div>
                """, unsafe_allow_html=True)

# =====================================================================================
# TAB 3 — TRENDS
# =====================================================================================
with tab3:
    st.markdown("Historical weekly trip activity, aggregated by substation.")
    trend_sub = st.selectbox("Substation", sorted(FULL_PANEL["SUBSTATION_DISPLAY"].unique()), key="trend_sub")
    sub_hist = FULL_PANEL[FULL_PANEL["SUBSTATION_DISPLAY"] == trend_sub].groupby("WEEK").agg(
        TRIP_COUNT=("TRIP_COUNT", "sum"), N_BREAKERS=("BREAKER_ID", "nunique")
    ).reset_index()
    fig = px.bar(sub_hist, x="WEEK", y="TRIP_COUNT", labels={"WEEK": "Week", "TRIP_COUNT": "Trips (all breakers at substation)"})
    fig.update_traces(marker_color=PRIMARY)
    fig.update_layout(height=360, plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width='stretch')

    st.markdown("##### Breaker-level trip counts at this substation (full history)")
    breaker_hist = FULL_PANEL[FULL_PANEL["SUBSTATION_DISPLAY"] == trend_sub].groupby("FEEDER")["TRIP_COUNT"].sum().sort_values(ascending=False).reset_index()
    breaker_hist.columns = ["Breaker / Feeder", "Total trips (history)"]
    st.dataframe(breaker_hist, width='stretch', hide_index=True)

# =====================================================================================
# TAB 4 — MODEL INFO
# =====================================================================================
with tab4:
    st.markdown("##### Validated performance (chronological hold-out test set, Jan-Jun 2026)")
    mcols = st.columns(4)
    perf = [
        ("ROC-AUC", f"{METRICS['roc_auc']:.3f}"),
        ("PR-AUC", f"{METRICS['pr_auc']:.3f}"),
        ("Precision @ chosen threshold", f"{METRICS['precision_at_best_f1']:.1%}"),
        ("Recall @ chosen threshold", f"{METRICS['recall_at_best_f1']:.1%}"),
    ]
    for col, (lbl, val) in zip(mcols, perf):
        col.markdown(f'<div class="metric-chip"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>', unsafe_allow_html=True)

    mcols2 = st.columns(4)
    perf2 = [
        ("Top-1% watchlist lift", f"{TOPK_TABLE.loc[TOPK_TABLE['top_%']==1,'lift_vs_random'].values[0]:.1f}x"),
        ("Top-10% watchlist capture", f"{TOPK_TABLE.loc[TOPK_TABLE['top_%']==10,'recall'].values[0]:.1%}"),
        ("Substation mapping rate", f"{METRICS['substation_mapping_rate']:.1%}"),
        ("Breaker mapping rate", f"{METRICS['breaker_mapping_rate']:.1%}"),
    ]
    for col, (lbl, val) in zip(mcols2, perf2):
        col.markdown(f'<div class="metric-chip"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="card">
    <b>What this model predicts:</b> for every individual 33kV/66kV breaker/feeder, the probability of an
    unplanned breakdown (BD) trip in the <b>next 4 weeks</b>. Supply Failure events and planned/emergency
    shutdowns are excluded from the training label — only genuine breakdowns count.<br><br>
    <b>Train period:</b> {METRICS['train_weeks']} &nbsp;|&nbsp; <b>Test period:</b> {METRICS['test_weeks']}<br>
    <b>Test set size:</b> {METRICS['test_n']} breaker-weeks, {METRICS['test_positives']} actual trip events
    (base rate {METRICS['test_positive_rate']:.2%})<br>
    <b>Data cutoff:</b> {METRICS['data_cutoff']}<br><br>
    <b>Honest read on precision/recall:</b> at breaker granularity the base trip rate is under 1-3% per
    4-week window, so a single fixed classification threshold will always show modest precision/recall —
    that's expected for a genuinely rare-event problem, not a sign of a weak model. The model's real value is
    in <b>ranking</b>: the top 1% riskiest breaker-weeks capture roughly
    {TOPK_TABLE.loc[TOPK_TABLE['top_%']==1,'lift_vs_random'].values[0]:.0f}x more real trips than picking at
    random, and the top 10% capture {TOPK_TABLE.loc[TOPK_TABLE['top_%']==10,'recall'].values[0]:.0%} of all
    actual trips. The Watchlist tab is the recommended way to use this model operationally.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("##### Top-K watchlist capture table (test set)")
    topk_display = TOPK_TABLE.rename(columns={
        "top_%": "Top %", "breaker_weeks_flagged": "Breaker-weeks flagged",
        "trips_captured": "Trips captured", "precision": "Precision",
        "recall": "Recall (capture rate)", "lift_vs_random": "Lift vs random"
    }).copy()
    topk_display["Precision"] = topk_display["Precision"] * 100
    topk_display["Recall (capture rate)"] = topk_display["Recall (capture rate)"] * 100
    st.dataframe(
        topk_display,
        width='stretch', hide_index=True,
        column_config={
            "Precision": st.column_config.NumberColumn(format="%.1f%%"),
            "Recall (capture rate)": st.column_config.NumberColumn(format="%.1f%%"),
            "Lift vs random": st.column_config.NumberColumn(format="%.1fx"),
        },
    )

    st.markdown("##### Required data schema (for anyone retraining this model)")
    st.code(", ".join(FEATURE_COLS), language="text")
