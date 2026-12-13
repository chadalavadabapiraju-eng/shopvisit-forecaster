"""Engine Shop Visit Forecaster - Streamlit app."""
from __future__ import annotations

import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from svf import copilot
from svf.fleet import ENGINE_TYPE, OPERATOR
from svf.forecast import Params, params_dict, spare_coverage
from svf.service import build_snapshot, default_plan_date, default_params, sync_chat_scenario, scenario_id, analysis_scenario
from svf.rul_model import SENSOR_LABELS
from svf.health import health_source, health_bundle, health_features
from svf import damage, fiveyear, savings, stress, walkforward, support
from svf.history import baseline_stress, build_log_cards, build_visit_history
from svf.predlog import PredictionLog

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
                           key=widget_prefix + ":spares",
                           help="Aggregate interchangeable-engine assumption only. Use Engine support for named assets, contracts and reservations.")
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
st.info("Portfolio demo: fictional fleet, illustrative costs, and " + ("authored synthetic health scenarios. Learned models in the analysis tabs use synthetic history." if source == "synthetic" else "local NASA research model. Not validated for operational use."))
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
    st.warning(f"**Aggregate replacement-engine coverage gap:** {len(gaps)} window(s). First: {g['start']:%d %b %Y} – {g['end']:%d %b %Y}, "
               f"up to {g['max_aog_risk_engines']} engine(s) short under the interchangeable-pool assumption. "
               "Use Engine support to check named assets and contractual eligibility.")

tab_plan, tab_cal, tab_support, tab_eng, tab_spend, tab_risk, tab_stress, tab_wf, tab_log, tab_ai, tab_model = st.tabs(
    ["Fleet plan", "Calendar", "Engine support", "Engine detail", "Spend vs last year", "Structure risk", "Stress scenarios",
     "Walk-forward test", "Prediction log", "Copilot", "Model & method"])

# ---------------- Contract-aware engine support ----------------
with tab_support:
    st.subheader("Ownership, pooling agreements and engine reservations")
    st.caption("Fictional assets and approved-configuration labels. Permission is entered from an agreement; "
               "the app does not interpret legal documents or certify interchangeability. The named pool is separate "
               "from the sidebar's aggregate spare count. This tab uses the baseline fleet forecast, not stress-layer dates.")
    prep_days = st.number_input("Return inspection, transport and preparation (days)", 0, 180, 30, key="support_prep")
    recovery_days = st.number_input("Recovery buffer after customer shop support (days)", 0, 180, 7, key="support_recovery")
    support_path = Path(os.environ.get("SVF_SUPPORT_FILE", "var/engine_support.json"))
    if st.button("Reload saved engine-support records"):
        st.session_state.pop("support_loaded", None)
        st.session_state["support_generation"] = st.session_state.get("support_generation", 0) + 1
    uploaded_support = st.file_uploader("Import engine-support configuration (JSON)", type=["json"], key="support_upload")
    apply_support = st.button("Apply imported support configuration", disabled=uploaded_support is None)
    if st.session_state.get("support_notice"):
        st.success(st.session_state.pop("support_notice"))
    try:
        if "support_loaded" not in st.session_state or st.session_state["support_loaded"]["path"] != str(support_path):
            if support_path.exists():
                loaded_records, revision = support.load_config(support_path)
            else:
                loaded_records, revision = support.demo_config(fc, today), None
            st.session_state["support_loaded"] = {"path": str(support_path), "payload": support.encode_config(loaded_records), "revision": revision}
        loaded = st.session_state["support_loaded"]
        if apply_support:
            imported = support.parse_config(json.loads(uploaded_support.getvalue().decode("utf-8")))
            loaded["payload"] = support.encode_config(imported)
            st.session_state["support_generation"] = st.session_state.get("support_generation", 0) + 1
        source_text = loaded["payload"]
        draft = support.parse_config(json.loads(source_text))
        editor_id = support.inputs_identity(source_text, snapshot.scenario_id, st.session_state.get("support_generation", 0))
        edited = {"version": 1}
        for table, cls in support.TABLES.items():
            with st.expander({"assets": "Engine ownership and technical eligibility", "agreements": "Owner pooling permissions",
                              "contracts": "Customer support obligations", "leases": "Committed leases and return dates",
                              "reservations": "Confirmed reservations (cancel to release capacity)"}[table]):
                st.caption("Use semicolons between configuration labels or permitted customers. Dates are ISO calendar dates. "
                           "Pooling: allowed / prohibited / unverified. Obligation: eligible / specific. Status: confirmed / cancelled.")
                frame = pd.DataFrame([support.asdict(r) for r in draft[table]], columns=[f.name for f in support.fields(cls)])
                column_config = {name: st.column_config.DateColumn(format="YYYY-MM-DD", required=True)
                                 for name in frame.columns if name in support.DATE_FIELDS}
                for name, options in {"pooling": ["allowed", "prohibited", "unverified"],
                                      "obligation": ["eligible", "specific"], "status": ["confirmed", "cancelled"]}.items():
                    if name in frame:
                        column_config[name] = st.column_config.SelectboxColumn(options=options, required=True)
                value = st.data_editor(frame, key=f"support:{editor_id}:{table}", num_rows="dynamic", hide_index=True,
                                       column_config=column_config, width="stretch")
                edited[table] = value.to_dict("records")
        records = support.parse_config(edited)
        support_id, _ = analysis_scenario(snapshot.scenario_id, support=json.loads(support.encode_config(records)),
                                          preparation_days=prep_days, recovery_days=recovery_days)
        allocation = support.plan_support(fc, records, today, tat, prep_days, recovery_days, support_id)
        plan = allocation["plan"][["customer", "supported_esn", "status", "allocated_esn", "reason", "visit_early",
                                   "visit_late", "start", "end", "obligation", "required_spec", "required_pool_esn", "request_id"]]
        st.caption("Reserve from earliest removal minus preparation through latest removal plus shop turnaround and recovery. "
                   "Specific-engine obligations are planned first. This conservative first-fit planner is not a global optimizer.")
        a1, a2, a3 = st.columns(3)
        a1.metric("Proposed allocations", int((plan.status == "proposed").sum()))
        a2.metric("Verified existing reservations", int((plan.status == "confirmed").sum()))
        a3.metric("Uncovered requirements", int((plan.status == "gap").sum()))
        st.dataframe(plan, hide_index=True, width="stretch")
        st.subheader("Specific-engine lease-return deadlines")
        deadlines = allocation["lease_deadlines"]
        if not deadlines.empty:
            deadlines = deadlines[["esn", "latest_return", "scheduled_return", "days_late", "customer", "lease_id", "request_id"]]
        st.dataframe(deadlines, hide_index=True, width="stretch")
        with st.expander("Why an engine is eligible or blocked"):
            st.dataframe(allocation["eligibility"], hide_index=True, width="stretch")
        st.download_button("Download engine-support plan (CSV)", plan.to_csv(index=False), "engine_support_plan.csv", "text/csv")
        st.download_button("Export engine-support records (JSON)", support.encode_config(records), "engine_support.json", "application/json")
        save_records = st.button("Save edited engine-support records")
        confirm = st.button("Confirm proposed engine reservations", disabled=not allocation["proposals"])
        if save_records or confirm:
            if confirm:
                records = {**records, "reservations": records["reservations"] + allocation["proposals"]}
            revision = support.save_config(support_path, records, loaded["revision"])
            st.session_state["support_loaded"] = {"path": str(support_path), "payload": support.encode_config(records), "revision": revision}
            st.session_state["support_generation"] = st.session_state.get("support_generation", 0) + 1
            st.session_state["support_notice"] = "Saved locally. Confirmed reservations now block conflicting allocations."
            st.rerun()
        st.info("Scheduled lease returns and entered serviceability are planning assumptions, not proof of physical readiness. "
                "No lease is issued or customer notified. Local single-user records are stored outside Git; export a copy for handover.")
    except (ValueError, TypeError, OSError) as exc:
        st.error(f"Engine-support records need attention: {exc}")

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

# ---------------- Spend vs last year ----------------
@st.cache_data(show_spinner=False)
def get_history(today_, n_engines):
    visits = build_visit_history(engines, today_)
    return visits, build_log_cards(visits)


visits, cards = get_history(today, len(engines))

with tab_spend:
    st.caption("Synthetic history. Costs are illustrative bands (midpoint). Only each engine's NEXT visit is forecast.")
    cmp_ = savings.spend_comparison(engines, visits, today, p)
    base = cmp_[cmp_.scenario == "Baseline"].set_index("customer")
    st.subheader("Baseline: next 12 months vs last year")
    st.dataframe(base[["last_year_usd_m", "avg_3y_usd_m", "next_12m_usd_m", "reference_basis", "change_vs_reference_pct"]]
                 .rename(columns={"last_year_usd_m": "Last 12 mo (USD M)", "avg_3y_usd_m": "3-yr avg / yr",
                                  "next_12m_usd_m": "Next 12 mo (USD M)", "reference_basis": "Compared with",
                                  "change_vs_reference_pct": "Change %"}), width="stretch")
    st.subheader("Actions that lower spend")
    act = cmp_[cmp_.scenario != "Baseline"]
    st.dataframe(act[["scenario", "customer", "next_12m_usd_m", "saving_vs_baseline_12m_pct_of_reference",
                      "next_36m_usd_m", "saving_vs_baseline_36m_usd_m", "effect", "risk"]]
                 .rename(columns={"saving_vs_baseline_12m_pct_of_reference": "12-mo saving, % of reference",
                                  "saving_vs_baseline_36m_usd_m": "36-mo saving (USD M)"}),
                 hide_index=True, width="stretch")
    st.info("**effect**: 'saves' means 36-month cost falls; 'timing only' means a visit just moves out of the 12-month "
            "window (spend deferred, not removed); 'costs more' means the lever raises 36-month cost. Every lever "
            "trades cost for risk. Review the risk column before acting.")

# ---------------- Structure risk ----------------
with tab_risk:
    st.caption("Synthetic log cards and part master. Flags show where findings are frequent, not why.")
    c1, c2 = st.columns(2)
    thr = c1.slider("Flag threshold (finding rate)", 0.10, 0.60, 0.25, 0.05)
    min_n = c2.slider("Minimum inductions to flag High", 5, 60, 20, 5)
    stats = damage.position_stats(cards, threshold=thr, min_inductions=min_n)
    st.subheader("Positions by finding rate")
    st.dataframe(stats[["position_id", "description", "module", "material", "inductions", "findings", "rate",
                        "rate_lo80", "rate_hi80", "cycle_ratio", "flag", "confidence"]],
                 hide_index=True, width="stretch")
    st.caption("High = enough inductions and the 80% interval's lower bound is at or above the threshold. "
               "Watch = the shrunk rate reaches the threshold but evidence is thin. "
               "Cycle ratio = finding rate at high vs low cycles-since-new.")
    pred_ops = damage.predict_next_inductions(cards, stats, fc, engines)
    st.subheader("Predicted work at the next induction")
    if pred_ops.empty:
        st.write("No flagged positions at this threshold.")
    else:
        pick = st.selectbox("Engine", ["All"] + list(fc.esn))
        shown = pred_ops if pick == "All" else pred_ops[pred_ops.esn == pick]
        st.dataframe(shown, hide_index=True, width="stretch")
    try:
        bt = damage.backtest(cards, threshold=thr, min_inductions=min_n)
        st.subheader("Backtest on held-out inductions (last 3 years)")
        b1, b2, b3 = st.columns(3)
        b1.metric("Skill vs fleet average", f"{bt['skill_vs_fleet_average']:+.0%}")
        b2.metric("Flag precision", "-" if bt["flag_precision"] is None else f"{bt['flag_precision']:.0%}")
        b3.metric("Flag recall", "-" if bt["flag_recall"] is None else f"{bt['flag_recall']:.0%}")
        st.caption(f"Learned on {bt['train_inductions']} inductions, scored on {bt['test_inductions']}. "
                   "Small test sample and synthetic data: indicative only.")
    except ValueError as exc:
        st.caption(f"Backtest unavailable: {exc}")

# ---------------- Stress scenarios (layer 2) ----------------
@st.cache_resource(show_spinner="Fitting stress models...")
def get_stress_models(today_, n_engines):
    return stress.fit_interval_model(visits), stress.fit_structure_model(cards)


imodel, smodel = get_stress_models(today, len(engines))
base_stress = baseline_stress(visits)

with tab_stress:
    st.caption("Layer 1 = the deterministic computation (EGT, LLP, health) already shown in Fleet plan. "
               "Layer 2 = a model learned from history that moves wear-driven dates when the stress rating changes. "
               "LLP life is a cycle count and never moves. Synthetic data: the stress effect was authored, so this shows "
               "the mechanism, not real engine behaviour.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Learned stress sensitivity", f"{imodel.beta:.2f}", help="Change in log interval per change in log stress rating")
    m2.metric("Fit (R²)", f"{imodel.r2:.2f}")
    m3.metric("Evidence", imodel.evidence(), help=f"{imodel.n} complete intervals; rating range seen "
              f"{imodel.stress_min:.2f}-{imodel.stress_max:.2f}")
    fleet_mult = st.slider("Fleet-wide stress change (x each engine's own baseline)", 0.7, 1.5, 1.0, 0.05,
                           help="1.0 = no change. 1.2 = every engine runs 20% harder than its history.")
    aircraft = sorted({e.aircraft for e in engines})
    picked = st.multiselect("Apply an extra multiplier to these aircraft", aircraft)
    ac_mult = st.slider("Extra multiplier for selected aircraft", 0.7, 1.5, 1.0, 0.05) if picked else 1.0
    mod_mult = {}
    with st.expander("Component stress by module (structure risk only)"):
        cols = st.columns(len(stress.MODULES))
        for col, mod in zip(cols, stress.MODULES):
            mod_mult[mod] = col.number_input(mod, 0.5, 2.0, 1.0, 0.1)
    ratings = {e.esn: base_stress[e.esn] * fleet_mult * (ac_mult if e.aircraft in picked else 1.0) for e in engines}
    scen = stress.stress_scenario(fc, ratings, base_stress, imodel, p)
    moved = scen[scen.shift_days != 0]
    st.subheader("Out-of-service dates: layer 1 vs layer 2")
    if moved.empty:
        st.info("No change from the deterministic dates at these ratings. LLP-driven removals never move.")
    view2 = scen.assign(
        layer1=scen.layer1_date.map(fmt_date), layer2=scen.layer2_date.map(fmt_date),
        window=scen.layer2_early.map(fmt_date) + " – " + scen.layer2_late.map(fmt_date),
        back=scen.back_in_service.map(fmt_date),
    )[["esn", "aircraft", "baseline_stress", "rating", "layer1", "layer1_driver", "layer2", "window",
       "layer2_driver", "shift_days", "back", "outside_training_range"]]
    view2.columns = ["ESN", "Aircraft", "Baseline stress", "Rating", "Layer 1 out", "L1 driver", "Layer 2 out",
                     "L2 window (80%)", "L2 driver", "Shift (days)", "Back in service", "Outside training range"]
    st.dataframe(view2, hide_index=True, width="stretch")
    if scen.outside_training_range.any():
        st.warning("Some ratings are outside the range seen in history. The model is extrapolating; treat those dates with caution.")
    st.subheader("Structure positions to prioritise before the planned induction")
    prio = stress.prioritise_positions(cards, smodel, engines, scen, today, mod_mult)
    early = prio[prio.inspect_early]
    st.caption(f"{len(early)} position(s) across {early.esn.nunique()} engine(s) flagged for early inspection "
               "(scenario probability >= 35% or a rise of >= 10 points). 'Inspect by' is a lead time before the "
               "layer-2 induction date; the probability range is an 80% bootstrap interval.")
    pick2 = st.selectbox("Engine", ["Only flagged"] + list(fc.esn), key="stress_engine")
    shown2 = early if pick2 == "Only flagged" else prio[prio.esn == pick2]
    st.dataframe(shown2[["esn", "induction_date", "priority_rank", "position_id", "module", "p_base", "p_scenario",
                         "p_lo80", "p_hi80", "uplift", "expected_extra_hours", "inspect_early", "inspect_by",
                         "confidence"]], hide_index=True, width="stretch")
    st.download_button("Download stress scenario (CSV)", scen.to_csv(index=False), "stress_scenario.csv", "text/csv")
    if st.button("Log layer 1 and layer 2 predictions"):
        a = PredictionLog()
        stress_id, stress_manifest = analysis_scenario(
            snapshot.scenario_id, planning_date=str(today), baseline_parameters=params_dict(p),
            health_source=snapshot.source, ratings=ratings, module_multipliers=mod_mult)
        truth = stress.simulate_true_dates(fc, ratings)
        n1 = a.log_plan(fc, today, "layer1-computation-v1", stress_id, manifest=stress_manifest, truth_dates=truth)
        n2 = a.log_plan(stress.as_forecast(scen), today, "layer2-stress-v1", stress_id,
                        manifest=stress_manifest, truth_dates=truth)
        a.close()
        st.success(f"Logged {n1} layer-1 and {n2} layer-2 prediction(s) (repeats are ignored). "
                   "Open the Prediction log tab to score them.")

# ---------------- Walk-forward test on the frozen five-year workbook ----------------
@st.cache_data(show_spinner="Running walk-forward test...")
def get_walkforward():
    data = fiveyear.load_frozen()  # read-only; raises if the frozen file was altered
    return fiveyear.data_hash(data), walkforward.run(data)


with tab_wf:
    try:
        wf_hash, wf = get_walkforward()
    except Exception as exc:
        st.error(f"Frozen dataset unavailable: {exc}")
    else:
        st.caption("Frozen synthetic 5-year history (data/five_year_history.xlsx, read-only). Predictions start at the "
                   "beginning of Year 3 using Years 1-2 only, then Year 4 using Years 1-3, then Year 5 using Years 1-4. "
                   "Earlier predictions are never changed. Checksum " + wf_hash[:12] + "...")
        summ = wf["summary"]
        mae = summ.pivot(index="year", columns="version", values="mae_days")
        st.subheader("Mean absolute error of removal date (days) by year")
        st.line_chart(mae)
        st.dataframe(summ.rename(columns={"removals_in_year": "Removals in year", "mae_days": "MAE (days)",
                                          "median_abs_days": "Median abs (days)", "bias_days": "Bias (days)",
                                          "window_hit_rate": "In window", "recall": "Recall",
                                          "false_alarms": "False alarms"}), hide_index=True, width="stretch")
        trend = mae["layer2"].diff().dropna()
        st.info("layer1 = historical average; layer2_static = Year-3 model never updated; layer2 = refitted every year. "
                + ("layer2 error fell every year. " if (trend < 0).all() else
                   "layer2 error did NOT fall every year: with ~20-30 removals a year the figures are noisy. ")
                + "Bias is not shifted from past deviations because it depends on how removals are selected. "
                  "Data are synthetic with an authored stress effect: a learned model beating the average is expected here.")
        with st.expander("Model fitted at each checkpoint"):
            st.dataframe(wf["models"], hide_index=True, width="stretch")
        sc = wf["scored"]
        st.subheader("Predictions vs what happened")
        yr = st.selectbox("Checkpoint year", [3, 4, 5], key="wf_year")
        ver = st.selectbox("Version", list(walkforward.VERSIONS), index=2, key="wf_ver")
        sel = sc[(sc.plan_date.dt.year == 2020 + yr) & (sc.version == ver) & sc.in_year]
        st.dataframe(sel[["esn", "predicted", "window_early", "window_late", "actual", "deviation_days", "hit_window"]],
                     hide_index=True, width="stretch")
        st.download_button("Download all predictions and outcomes (CSV)", sc.to_csv(index=False), "walkforward_scored.csv", "text/csv")
        vpath = Path(__file__).resolve().parent / "reports" / "judge" / "verdict.json"
        if vpath.exists():
            vd = json.loads(vpath.read_text(encoding="utf-8"))
            st.subheader("Judge sessions (fresh sessions that only choose among candidate dates)")
            st.info(("Judge ADOPTED. " if vd["adopt"] else "Judge NOT adopted. ")
                    + "; ".join(f"vs {k}: won {v['years_won']} of 3 years, pooled MAE difference {v['mean_abs_diff_days']} days "
                                f"(90% interval {v['ci90'][0]} to {v['ci90'][1]})" for k, v in vd["vs"].items())
                    + f". {vd['n_removals']} removals. Rule: win at least 2 years and a 90% interval wholly below zero, against both fixed rules.")

# ---------------- Prediction log ----------------
with tab_log:
    st.caption("Append-only log: every prediction is stored once; outcomes are added later. Stored in "
               "var/prediction_log.sqlite (not committed).")
    plog = PredictionLog()
    if st.button("Log this plan's predictions"):
        log_id, log_manifest = analysis_scenario(
            snapshot.scenario_id, planning_date=str(today), baseline_parameters=params_dict(p),
            health_source=snapshot.source, finding_threshold=thr, minimum_inductions=min_n)
        added = plog.log_plan(fc, today, "rules-v1", log_id, pred_ops, manifest=log_manifest)
        st.success(f"{added} new prediction(s) logged (repeats are ignored).")
    if st.button("Simulate outcomes (demo only)"):
        n_sim = plog.simulate_outcomes()
        st.warning(f"{n_sim} FABRICATED outcome(s) written, tagged 'simulated'. They show the mechanism, "
                   "not real accuracy.")
    st.caption("Simulation uses each logged scenario's persisted inputs and synthetic truth. "
               "Scenarios are scored separately; outcome corrections retain their prior revisions.")
    st.subheader("Accuracy summary")
    st.dataframe(plog.summary(), hide_index=True, width="stretch")
    st.subheader("Calibration of finding probabilities")
    st.dataframe(plog.calibration(), hide_index=True, width="stretch")
    st.subheader("Largest deviations")
    st.dataframe(plog.deviations(), hide_index=True, width="stretch")
    with st.expander("All predictions"):
        st.dataframe(plog.table(), hide_index=True, width="stretch")
    with st.expander("Scenario inputs and outcome revision history"):
        st.dataframe(plog.scenarios(), hide_index=True, width="stretch")
        st.dataframe(plog.history(), hide_index=True, width="stretch")
    plog.close()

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
