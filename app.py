"""Engine Shop Visit Forecaster - Streamlit app."""
from __future__ import annotations

import os
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from svf import copilot
from svf.fleet import ENGINE_TYPE, OPERATOR
from svf.forecast import Params, params_dict, spare_coverage
from svf.service import build_snapshot, default_plan_date, default_params, sync_chat_scenario, scenario_id
from svf.rul_model import SENSOR_LABELS
from svf.health import health_source, health_bundle, health_features

st.set_page_config(page_title="Engine Shop Visit Forecaster", page_icon="✈️", layout="wide")

DRIVER_COLORS = {"EGT margin": "#E8833A", "LLP limit": "#3B6FD4", "Health model": "#C8423B"}


@st.cache_resource
def get_bundle(source):
    return health_bundle(source)


@st.cache_data
def get_test_features(source):
    return health_features(source)


def fmt_date(d) -> str:
    return pd.Timestamp(d).strftime("%b %Y") if d is not None and not pd.isna(d) else "-"


# ---------------- Sidebar: planning assumptions ----------------
try:
    defaults = default_params()
    initial_date = default_plan_date()
    widget_prefix = scenario_id(initial_date, defaults)
except (ValueError, TypeError, OSError) as error:
    st.error("The shared scenario configuration is invalid. Check SVF_PLAN_DATE and SVF_SCENARIO_FILE.")
    st.stop()
with st.sidebar:
    st.header("Planning assumptions")
    today = st.date_input("Planning date", value=initial_date, key=widget_prefix + ":date")
    util = st.number_input("Utilisation (% of current)", min_value=0.000001,
                          value=float(defaults.utilisation_factor * 100), step=5.0, key=widget_prefix + ":util",
                     help="What-if: scale every engine's cycles per month.")
    egt_floor = st.number_input("EGT margin floor (°C)", min_value=0.0,
                               value=float(defaults.egt_floor_c), step=0.5, key=widget_prefix + ":egt",
                          help="Plan removal before EGT margin drops below this.")
    stub = st.slider("LLP stub buffer (cycles)", 0, max(2000, defaults.llp_stub_buffer), defaults.llp_stub_buffer, 100,
                     key=widget_prefix + ":stub",
                     help="Remove this many cycles before any LLP reaches its life limit.")
    build_goal = st.number_input("Build goal (cycles)", min_value=1, value=defaults.build_goal_cycles, step=500,
                           key=widget_prefix + ":build",
                           help="At the shop visit, replace any LLP with less life than this.")
    with st.expander("Spares & shop"):
        tat = st.slider("Shop turnaround (days)", 0, max(120, defaults.shop_tat_days), defaults.shop_tat_days, 5,
                        key=widget_prefix + ":tat")
        spares = st.slider("Spare engines", 0, max(4, defaults.spare_engines), defaults.spare_engines,
                           key=widget_prefix + ":spares")
    with st.expander("Health model"):
        scale = st.number_input("Flight cycles per simulated cycle", min_value=0.000001,
                                value=float(defaults.health_scale), step=10.0, key=widget_prefix + ":scale",
                          help="C-MAPSS cycles are simulated. This converts them to flight cycles (assumption).")
        alert = st.number_input("Health alert below RUL (sim cycles)", min_value=0.0,
                                value=float(defaults.health_alert_rul), step=5.0, key=widget_prefix + ":alert")
    st.divider()
    try:
        api_key = st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        api_key = st.text_input("Anthropic API key (for copilot)", type="password")
    st.caption("All fleet data is fictional demo data. Costs and LLP limits are illustrative.")

source = health_source()
bundle = get_bundle(source)
factor = defaults.utilisation_factor if util == defaults.utilisation_factor * 100 else util / 100
p = Params(egt_floor_c=egt_floor, llp_stub_buffer=stub, build_goal_cycles=build_goal, health_scale=scale,
           health_alert_rul=alert, utilisation_factor=factor, shop_tat_days=tat, spare_engines=spares,
           rul_rmse=bundle["rmse"])
snapshot = build_snapshot(today, p)
p = snapshot.params
engines = snapshot.engines
eng_by_esn = {e.esn: e for e in engines}
fc = snapshot.forecast
cov = spare_coverage(fc, p)
gaps = snapshot.shortfalls
sync_chat_scenario(st.session_state, snapshot.scenario_id)

# ---------------- Header & KPIs ----------------
st.title("✈️ Engine Shop Visit Forecaster")
st.info("Portfolio demo: fictional fleet, illustrative costs, and " + ("authored synthetic health scenarios. No trained model is used." if source == "synthetic" else "local NASA research model. Not validated for operational use."))
st.caption(f"Scenario {snapshot.scenario_id} · coverage {cov.date.min():%d %b %Y} to {cov.date.max():%d %b %Y}")
st.sidebar.download_button("Export scenario assumptions", json.dumps(params_dict(p), indent=2), "scenario.json", "application/json")
st.caption(f"{OPERATOR} · {len(engines)} × {ENGINE_TYPE} · forecast as of {today:%d %b %Y}")

sv = pd.to_datetime(fc["sv_date"])
t0 = pd.Timestamp(today)
in12 = fc[sv < t0 + pd.DateOffset(months=12)]
in36 = fc[sv < t0 + pd.DateOffset(months=36)]
first = fc.iloc[0]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Shop visits · next 12 mo", len(in12))
k2.metric("Shop visits · next 36 mo", len(in36))
k3.metric("36-mo budget (USD M)", f"{in36.cost_low_usd_m.sum():.0f}–{in36.cost_high_usd_m.sum():.0f}")
k4.metric("Next removal", fmt_date(first.sv_date))
k4.caption(f"{first.esn} · {first.aircraft} · {first.driver}")

if gaps:
    g = gaps[0]
    st.warning(f"**Spare engine shortfall:** {len(gaps)} window(s). First: {g['start']:%d %b %Y} – {g['end']:%d %b %Y}, "
               f"up to {g['max_aog_risk_engines']} engine(s) short. Consider leasing a spare or moving a shop slot.")

tab_plan, tab_cal, tab_eng, tab_ai, tab_model = st.tabs(["Fleet plan", "Calendar", "Engine detail", "Copilot", "Model & method"])

# ---------------- Fleet plan ----------------
with tab_plan:
    view = fc.assign(
        sv=fc.sv_date.map(fmt_date),
        window=fc.sv_date_early.map(fmt_date) + " – " + fc.sv_date_late.map(fmt_date),
        cost=fc.cost_low_usd_m.map("{:.1f}".format) + "–" + fc.cost_high_usd_m.map("{:.1f}".format),
    )[["esn", "aircraft", "position", "sv", "window", "driver", "workscope", "egt_margin_now", "min_llp_part",
       "min_llp_remaining", "cycles_to_sv", "cost", "llps_to_replace"]]
    view.columns = ["ESN", "Aircraft", "Pos", "Next SV", "Window", "Driver", "Workscope", "EGT margin °C",
                    "Limiting LLP", "LLP cycles left", "Cycles to SV", "Cost USD M", "LLPs to replace"]

    def color_driver(v):
        c = DRIVER_COLORS.get(v)
        return f"color: {c}; font-weight: 600" if c else ""

    styled = view.style.map(color_driver, subset=["Driver"]).format(
        {"EGT margin °C": "{:.1f}", "LLP cycles left": "{:,}", "Cycles to SV": "{:,}"})
    st.dataframe(styled, hide_index=True, width="stretch")
    st.download_button("Download plan (CSV)", fc.to_csv(index=False), "shop_visit_plan.csv", "text/csv")

# ---------------- Calendar ----------------
with tab_cal:
    tl = fc.copy()
    tl["label"] = tl.esn + " · " + tl.aircraft
    tl["start"] = pd.to_datetime(tl.sv_date_early)
    tl["end"] = pd.to_datetime(tl.sv_date_late)
    fig = px.timeline(tl, x_start="start", x_end="end", y="label", color="driver", color_discrete_map=DRIVER_COLORS,
                      category_orders={"label": list(tl.label)},
                      hover_data={"workscope": True, "cost_low_usd_m": True, "cost_high_usd_m": True, "start": False, "end": False})
    fig.add_trace(go.Scatter(x=pd.to_datetime(tl.sv_date), y=tl.label, mode="markers", name="Forecast date",
                             marker=dict(symbol="diamond", size=9, color="#222")))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_layout(height=620, title="Shop visit windows (bar = early–late, ◆ = forecast)", legend_title=None)
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    yr = fc.assign(year=pd.to_datetime(fc.sv_date).dt.year).groupby("year")[["cost_low_usd_m", "cost_high_usd_m"]].sum().reset_index()
    fig2 = go.Figure([go.Bar(x=yr.year, y=yr.cost_low_usd_m, name="Low", marker_color="#9DB4E0"),
                      go.Bar(x=yr.year, y=yr.cost_high_usd_m - yr.cost_low_usd_m, name="Range to high", marker_color="#3B6FD4")])
    fig2.update_layout(barmode="stack", title="Shop visit budget by year (USD M, illustrative)", height=360)
    c1.plotly_chart(fig2, width="stretch")
    fig3 = go.Figure([go.Scatter(x=cov.date, y=cov.engines_in_shop, fill="tozeroy", name="Engines in shop", line_color="#3B6FD4")])
    fig3.add_hline(y=spares, line_dash="dash", line_color="#C8423B", annotation_text=f"{spares} spares")
    fig3.update_layout(title=f"Engines in shop vs spares ({tat}-day TAT)", height=360)
    c2.plotly_chart(fig3, width="stretch")

# ---------------- Engine detail ----------------
with tab_eng:
    esn = st.selectbox("Engine", fc.esn, format_func=lambda s: f"{s} · {eng_by_esn[s].aircraft} pos {eng_by_esn[s].position}")
    e, r = eng_by_esn[esn], fc.set_index("esn").loc[esn]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Next shop visit", fmt_date(r.sv_date))
    m1.caption(f"Window: {fmt_date(r.sv_date_early)} – {fmt_date(r.sv_date_late)}")
    m2.metric("Driver", r.driver)
    m3.metric("CSN / CSLSV", f"{e.csn:,} / {e.cslsv:,}")
    m4.metric("Utilisation", f"{r.cycles_per_month} cyc/mo")
    st.info(f"**Workscope:** {r.workscope} · **LLPs to replace:** {r.llps_to_replace} · "
            f"**Cost band:** USD {r.cost_low_usd_m:.1f}–{r.cost_high_usd_m:.1f} M")

    d = pd.DataFrame({"Driver": ["EGT margin", "LLP limit", "Health model"],
                      "Cycles": [r.cycles_to_egt, r.cycles_to_llp, r.cycles_to_health]})
    d["Cycles"] = d.Cycles.replace(np.inf, np.nan)
    figd = px.bar(d, x="Cycles", y="Driver", orientation="h", color="Driver", color_discrete_map=DRIVER_COLORS,
                  title="Cycles until each driver forces removal (shortest wins; blank = no signal)")
    figd.update_layout(showlegend=False, height=240)
    st.plotly_chart(figd, width="stretch")

    c1, c2 = st.columns(2)
    h = e.egt_history
    fige = go.Figure(go.Scatter(x=h.cslsv, y=h.egt_margin_c, mode="markers+lines", name="EGT margin", line_color="#E8833A"))
    if np.isfinite(r.cycles_to_egt):
        x_end = e.cslsv + r.cycles_to_egt
        fige.add_trace(go.Scatter(x=[e.cslsv, x_end], y=[r.egt_margin_now, egt_floor], mode="lines", name="Projection",
                                  line=dict(dash="dot", color="#E8833A")))
    fige.add_hline(y=egt_floor, line_dash="dash", line_color="#C8423B", annotation_text="Floor")
    fige.update_layout(title=f"EGT margin trend ({r.egt_rate_per_1000} °C / 1000 cyc)", xaxis_title="Cycles since last SV",
                       yaxis_title="°C", height=380)
    c1.plotly_chart(fige, width="stretch")

    l = e.llps.sort_values("remaining")
    figl = go.Figure([go.Bar(y=l.part, x=l.remaining, orientation="h", marker_color=np.where(
        l.remaining - r.cycles_to_sv_exact < build_goal, "#C8423B", "#3B6FD4"), name="Cycles remaining")])
    figl.add_vline(x=build_goal + r.cycles_to_sv_exact, line_dash="dash", annotation_text="Replace if below", annotation_position="bottom right")
    figl.update_layout(title="LLP life remaining (red = replace at this SV)", height=380, xaxis_title="Cycles")
    c2.plotly_chart(figl, width="stretch")

    te = get_test_features(source)
    u = te[te.unit == e.cmapss_unit]
    s = st.selectbox("Health-monitoring parameter", list(SENSOR_LABELS), index=2, format_func=(SENSOR_LABELS.get if source == "cmapss" else lambda k: f"Synthetic channel {k} (arbitrary units)"))
    figh = go.Figure([go.Scatter(x=u.cycle, y=u[s], mode="lines", name="Raw", line=dict(color="#bbb")),
                      go.Scatter(x=u.cycle, y=u[f"{s}_mean"], mode="lines", name="10-cycle mean", line=dict(color="#C8423B"))])
    figh.update_layout(title=f"{source.title()} health feed {e.cmapss_unit} · RUL scenario {r.health_rul_sim:.0f} demo cycles",
                       xaxis_title="Simulated cycle", height=340)
    st.plotly_chart(figh, width="stretch")

# ---------------- Copilot ----------------
with tab_ai:
    st.subheader("Ask the planning copilot")
    st.caption("Answers come only from the forecast above and update with your assumptions.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    suggestions = ["Which engines are due in the next 12 months and what budget should I hold?",
                   "Where are we short of spare engines, and what are my options?",
                   "Why is the first engine coming off, and how confident is that date?",
                   "Which shop visits could be combined or moved to smooth the workload?"]
    cols = st.columns(2)
    clicked = None
    for i, q in enumerate(suggestions):
        if cols[i % 2].button(q, width="stretch"):
            clicked = q
    for m in st.session_state.chat:
        st.chat_message(m["role"]).markdown(m["content"])
    prompt = st.chat_input("Ask about the fleet plan…") or clicked
    if prompt:
        if not api_key:
            st.error("Add an Anthropic API key in the sidebar (or ANTHROPIC_API_KEY secret) to use the copilot.")
        else:
            st.session_state.chat.append({"role": "user", "content": prompt})
            st.chat_message("user").markdown(prompt)
            ctx = copilot.build_context(fc, {e.esn: e.llps for e in engines}, params_dict(p), gaps, today, snapshot.source)
            with st.chat_message("assistant"):
                try:
                    answer = st.write_stream(copilot.stream_answer(st.session_state.chat, ctx, api_key))
                    st.session_state.chat.append({"role": "assistant", "content": answer})
                except Exception as ex:  # surface API errors without crashing the app
                    st.session_state.chat.pop()
                    st.error(copilot.public_error_message(ex))
    if st.session_state.chat and st.button("Clear chat"):
        st.session_state.chat = []
        st.rerun()

# ---------------- Model & method ----------------
with tab_model:
    c1, c2 = st.columns([1, 1])
    with c1:
        if source == "synthetic":
            st.subheader("Synthetic health scenarios")
            st.markdown("The public demo uses authored RUL fixtures: two degrading health feeds and eighteen healthy feeds. Sensor curves are generated mathematically in arbitrary units. No NASA measurements or trained model artifacts are bundled. The ±19-cycle health spread is an illustrative assumption, not measured RMSE.")
            st.markdown("For the optional local NASA research workflow, see **DATA_PROVENANCE.md**. The published project makes no accuracy claim for synthetic health inputs.")
        else:
            st.subheader("Health model (RUL)")
            st.markdown(f"""
Gradient-boosted regressor trained on **NASA C-MAPSS FD001** (100 run-to-failure turbofans,
14 informative sensors, 10-cycle rolling mean and std features, RUL capped at 125).

On the 100 held-out test engines: **RMSE {bundle['rmse']:.1f} cycles · MAE {bundle['mae']:.1f} cycles**.
""")
            ev = bundle["eval"]
            figm = px.scatter(ev, x="true_rul", y="pred_rul", labels={"true_rul": "True RUL", "pred_rul": "Predicted RUL"},
                              title="Predicted vs true RUL (test set)")
            figm.add_trace(go.Scatter(x=[0, 125], y=[0, 125], mode="lines", line=dict(dash="dash", color="#888"), showlegend=False))
            figm.update_layout(height=380)
            st.plotly_chart(figm, width="stretch")
    with c2:
        st.subheader("How a shop visit is forecast")
        st.markdown("""
For every engine, three removal drivers are computed in **flight cycles**:

1. **EGT margin**: linear trend of the last 12 monthly EGT margin readings, projected to the floor.
   Scenario dates use ±2 standard errors of the slope and ±10% utilisation.
2. **LLP limit**: lowest remaining life-limited part minus the stub buffer. Cycle life is fixed; dates use ±10% utilisation scenarios.
3. **Health model**: predicted RUL × conversion factor, active only below the alert threshold.
   Scenario dates use ±1 measured RMSE in NASA mode, or the assumed spread in synthetic mode, and ±10% utilisation.

These are heuristic scenario ranges, not calibrated confidence intervals. Every scenario respects the LLP stub buffer at its assumed utilisation.

The **earliest driver wins**. Cycles become dates using each engine's utilisation.
LLPs that would not survive the build goal are replaced at the same visit, and their cost is added
to the workscope band.

**Spare coverage**: each shop visit takes the engine off-wing for the turnaround time.
Whenever engines in the shop exceed spares, the app flags a shortfall window.

**Honest limits**: the fleet, LLP limits and cost bands are illustrative. C-MAPSS is simulated
data, so the sim-to-flight-cycle factor is an assumption you can tune in the sidebar.
""")
