"""
Motor Guardian Pro: Streamlit dashboard
Run:  streamlit run app.py
All motor data is SIMULATED (or whatever CSV you upload). Teaching prototype, not a safety system.
"""
import io
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from guardian import (AgentConfig, CostModel, MotorEnv, SCENARIOS, SENSORS, NAMES, UNITS,
                      run_episode, run_on_dataframe, benchmark, aggregate)

st.set_page_config(page_title="Motor Guardian Pro", page_icon="⚙️", layout="wide")

COLORS = dict(CALIBRATING="#6B7A90", NORMAL="#2E9E6B", WATCH="#D9A404", WARNING="#E8741E", CRITICAL="#D64545")
ACTION_ICON = dict(CONTINUE="▶ CONTINUE", REDUCE_LOAD="⏬ REDUCE LOAD", SHUTDOWN="⏹ SHUTDOWN")
STATE_BADGE = dict(OK="✅ OK", SUSPECT="⚠️ Suspect", DEAD="❌ Dead", FROZEN="🧊 Frozen", CONFIRMED="🔴 Real fault")

st.markdown("""
<style>
.block-container{padding-top:2.2rem;max-width:1400px}
.hero h1{margin:0;font-size:2.0rem;letter-spacing:-.5px}
.hero p{margin:.2rem 0 1rem 0;opacity:.7}
.banner{border-left:8px solid var(--c);background:color-mix(in srgb,var(--c) 12%,transparent);
        border-radius:10px;padding:16px 22px;margin:6px 0 14px 0}
.banner .row{display:flex;gap:14px;align-items:center;flex-wrap:wrap}
.pill{background:var(--c);color:#fff;font-weight:700;padding:3px 14px;border-radius:999px;font-size:.9rem;letter-spacing:.5px}
.pill.ghost{background:transparent;color:inherit;border:1.5px solid var(--c)}
.banner .diag{font-size:1.25rem;font-weight:650}
.banner .why{margin-top:6px;opacity:.85;font-size:.95rem}
.chip{border:1px solid rgba(128,128,128,.25);border-radius:12px;padding:10px 14px}
.chip .n{font-size:.8rem;opacity:.65;text-transform:uppercase;letter-spacing:.6px}
.chip .v{font-size:1.5rem;font-weight:700}
.chip .s{font-size:.82rem;opacity:.8}
.small{font-size:.85rem;opacity:.7}
</style>""", unsafe_allow_html=True)


def show(fig, **kw):
    st.plotly_chart(fig, width="stretch", **kw)


# ------------------------------------------------------------------ cached runs
def make_cfg(calib, prior, limits):
    return AgentConfig(calib_steps=calib, prior_strength=prior, limits=dict(zip(SENSORS, limits)))


@st.cache_data(show_spinner=False)
def cached_sim(agent, scenario, seed, fault_start, calib, prior, limits, cost):
    hist, summ, env = run_episode(agent, scenario, seed, fault_start, config=make_cfg(calib, prior, limits),
                                  cost=CostModel(*cost))
    return hist, summ, dict(nominal_fail=env.nominal_fail, fault_start=fault_start, events=env.events)


@st.cache_data(show_spinner=False)
def cached_bench(seeds, fault_start, calib, prior, limits, cost):
    return benchmark(seeds, config=make_cfg(calib, prior, limits), cost=CostModel(*cost), fault_start=fault_start)


REQUIRED = [*SENSORS, "ambient", "load"]


@st.cache_data(show_spinner=False)
def cached_csv(raw, calib, prior, limits, cost):
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    df = df[REQUIRED].apply(pd.to_numeric, errors="coerce")
    df[["ambient", "load"]] = df[["ambient", "load"]].ffill().bfill()      # context columns must not be blank
    if df[["ambient", "load"]].isna().any().any() or len(df) < 40:
        raise ValueError("need at least 40 rows and numeric ambient and load values")
    return run_on_dataframe(df, make_cfg(calib, prior, limits), CostModel(*cost))      # blank sensor cells count as dead sensors


def sample_csv():
    env = MotorEnv("wear", 11)
    obs, rows = env.reset(), []
    while obs is not None:
        rows.append({k: round(v, 3) for k, v in obs.items() if k != "t"})
        obs, _ = env.step("CONTINUE")
    return pd.DataFrame(rows)[[*SENSORS, "ambient", "load"]].to_csv(index=False).encode()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ⚙️ Motor Guardian Pro")
    source = st.radio("Data source", ["Simulated motor", "Upload CSV"], horizontal=True)
    raw = None
    if source == "Simulated motor":
        scenario = st.selectbox("Scenario", list(SCENARIOS), format_func=lambda k: SCENARIOS[k]["label"], index=1)
        st.caption(SCENARIOS[scenario]["text"])
        seed = st.number_input("Random seed", 0, 9999, 3, help="Different seeds give different noise and load.")
        fault_start = st.slider("Fault starts at minute", 100, 400, 250, 10,
                                disabled=not SCENARIOS[scenario]["fault"])
    else:
        scenario, seed, fault_start = "normal", 0, 250
        up = st.file_uploader("Motor readings (CSV)", type="csv")
        st.download_button("Download sample CSV", sample_csv(), "sample_motor.csv", "text/csv")
        st.caption("Required columns: temp, vib, cur, rpm, ambient, load (one row per minute).")
        raw = up.getvalue() if up else None

    with st.expander("Agent settings"):
        calib = st.slider("Calibration (minutes)", 10, 120, 30, 5,
                          help="Time spent learning what 'healthy' looks like before alerts are raised.")
        learn = st.radio("Healthy-model start", ["Nominal 7.5 kW prior", "Learn from scratch (new motor)"],
                         help="Use 'Learn from scratch' and 120+ calibration minutes for a different motor or real data.")
        prior = 0.05 if learn.startswith("Nominal") else 2.0
        st.markdown("**Hard safety limits** (override economics)")
        c1, c2 = st.columns(2)
        lim = (c1.number_input("Temp °C", 50.0, 200.0, 95.0), c2.number_input("Vib mm/s", 1.0, 30.0, 7.1),
               c1.number_input("Current A", 5.0, 100.0, 18.0), c2.number_input("Min RPM", 100.0, 3000.0, 1250.0))
    with st.expander("Economic model (PKR)"):
        value = st.number_input("Output value per minute", 1.0, 10000.0, 100.0)
        rep_e = st.number_input("Emergency repair", 0.0, 1e7, 60000.0, 1000.0)
        down_e = st.number_input("Emergency downtime (min)", 0.0, 5000.0, 480.0)
        rep_p = st.number_input("Planned repair", 0.0, 1e7, 15000.0, 1000.0)
        down_p = st.number_input("Planned downtime (min)", 0.0, 5000.0, 90.0)
        loss = st.slider("Output lost when load is reduced", 0.05, 0.6, 0.30, 0.05)
    cost_t = (value, rep_e, down_e, rep_p, down_p, 45.0, loss, 60.0, 1.5, 30.0)
    st.caption("All values are simulation assumptions. Edit them to match your case.")

# ------------------------------------------------------------------ run
st.markdown('<div class="hero"><h1>⚙️ Motor Guardian Pro</h1>'
            '<p>A hybrid agent that senses, learns, diagnoses, predicts and decides, protecting a flour-mill motor '
            'before it breaks.</p></div>', unsafe_allow_html=True)

truth = None
if source == "Simulated motor":
    hist, summ, truth = cached_sim("Guardian Pro", scenario, int(seed), int(fault_start), calib, prior, lim, cost_t)
else:
    if raw is None:
        st.info("Upload a CSV in the sidebar, or switch to the simulated motor. A sample file is available to download.")
        st.stop()
    try:
        hist, summ = cached_csv(raw, calib, prior, lim, cost_t), None
    except Exception as e:                                          # bad file: say what is wrong
        st.error(f"Could not use this file: {e}. Expected one row per minute with columns: temp, vib, cur, rpm, ambient, load.")
        st.stop()

n = len(hist)
LIMITS = dict(zip(SENSORS, lim))
sig = f"{source}-{scenario}-{seed}-{fault_start}-{calib}-{prior}-{lim}-{cost_t}-{n}"
cA, cB, cC = st.columns([6, 1.3, 1.3])
minute = cA.slider("Minute of the working day", 0, n - 1, n - 1, key=f"minute-{sig}")
replay = cB.button("▶ Replay run", width="stretch")
show_truth = cC.toggle("Ground truth", value=truth is not None, disabled=truth is None,
                       help="Simulation only: when the fault really started and when it would have failed.")


# ------------------------------------------------------------------ rendering helpers
def banner(r):
    c = COLORS[r.status]
    st.markdown(f'<div class="banner" style="--c:{c}"><div class="row"><span class="pill">{r.status}</span>'
                f'<span class="pill ghost">{ACTION_ICON[r.action]}</span><span class="diag">{r.diagnosis if r.diagnosis != "n/a" else ""}</span></div>'
                f'<div class="why">{r.reason}</div></div>', unsafe_allow_html=True)


def kpis(r, h):
    k = st.columns(5)
    k[0].metric("Health index", f"{r.health:.0f} %", help="100 minus how far the worst sensor has moved from healthy toward its hard limit.", border=True)
    k[1].metric("Drift score", f"{r.severity:.1f}", help="Evidence that something is changing (EWMA + CUSUM). ≥1 watch, ≥2 warning.", border=True)
    k[2].metric("Time to limit", "–" if pd.isna(r.rul) else f"{r.rul:.0f} min", help="Trend extrapolated to the hard limit.", border=True)
    k[3].metric("Failure risk", f"{100 * r.p_fail:.0f} %", help="Probability of failure within the planning horizon.", border=True)
    d = h[h.t <= r.t]
    kept = 100 * (d.load.sum() / (d.load / np.where(d.action == "REDUCE_LOAD", 0.7, 1.0)).sum())
    k[4].metric("Output so far", f"{kept:.0f} %", help="Share of demanded output actually produced (load reduction costs output).", border=True)


def sensor_chips(r):
    cols = st.columns(4)
    for col, s in zip(cols, SENSORS):
        state = getattr(r, f"{s}_state")
        dev = getattr(r, s) - getattr(r, f"{s}_exp")
        col.markdown(f'<div class="chip"><div class="n">{NAMES[s]}</div><div class="v">{getattr(r, s):.1f} <span class="small">{UNITS[s]}</span></div>'
                     f'<div class="s">expected {getattr(r, f"{s}_exp"):.1f} · off by {dev:+.2f}<br>{STATE_BADGE.get(state, state)}</div></div>',
                     unsafe_allow_html=True)


def legend_dummy(fig, name, color, dash=None, symbol=None):
    fig.add_trace(go.Scatter(x=[None], y=[None], name=name, mode="markers" if symbol else "lines",
                             marker=dict(color=color, symbol=symbol, size=9) if symbol else None,
                             line=dict(color=color, dash=dash, width=2) if not symbol else None), row=1, col=1)


def sensor_figure(h, m, total):
    d = h.iloc[:m + 1]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.045,
                        subplot_titles=[f"{NAMES[s]} ({UNITS[s]})" for s in SENSORS])
    bad_shown = False
    for i, s in enumerate(SENSORS, 1):
        fig.add_trace(go.Scatter(x=d.t, y=d[s], mode="lines", name="Sensor reading", legendgroup="r",
                                 showlegend=i == 1, line=dict(color="#4C78A8", width=1.6)), row=i, col=1)
        fig.add_trace(go.Scatter(x=d.t, y=d[f"{s}_exp"], mode="lines", name="Healthy expectation", legendgroup="e",
                                 showlegend=i == 1, line=dict(color="#8A94A3", width=1.4, dash="dash")), row=i, col=1)
        bad = d[d[f"{s}_state"] != "OK"]
        if len(bad):
            fig.add_trace(go.Scatter(x=bad.t, y=bad[s], mode="markers", name="Sensor not trusted", legendgroup="b",
                                     showlegend=not bad_shown, marker=dict(symbol="x", size=7, color="#D64545")), row=i, col=1)
            bad_shown = True
        e0, L = float(d[f"{s}_exp"].mean()), LIMITS[s]            # draw the hard limit only once the data nears it
        near = (d[s].min() < e0 - 0.6 * (e0 - L)) if s == "rpm" else (d[s].max() > e0 + 0.6 * (L - e0))
        if near:
            fig.add_hline(y=L, line=dict(color="#D64545", width=1, dash="dot"), row=i, col=1)
    red = d.action == "REDUCE_LOAD"
    if red.any():
        grp = (red != red.shift()).cumsum()
        for _, seg in d[red].groupby(grp[red]):
            fig.add_vrect(x0=seg.t.min(), x1=seg.t.max() + 1, fillcolor="#E8741E", opacity=0.13, line_width=0, layer="below")
        legend_dummy(fig, "Load reduced", "#E8741E", symbol="square")
    warn = d[d.status.isin(["WARNING", "CRITICAL"])]
    if len(warn):
        fig.add_vline(x=int(warn.t.iloc[0]), line=dict(color="#E8741E", width=1.8, dash="dot"))
        legend_dummy(fig, f"First warning (min {int(warn.t.iloc[0])})", "#E8741E", dash="dot")
    sd = d[d.action == "SHUTDOWN"]
    if len(sd):
        fig.add_vline(x=int(sd.t.iloc[0]), line=dict(color="#D64545", width=2.2))
        legend_dummy(fig, f"Shutdown (min {int(sd.t.iloc[0])})", "#D64545")
    if show_truth and truth and SCENARIOS[scenario]["fault"]:
        if truth["fault_start"] <= m:
            fig.add_vline(x=truth["fault_start"], line=dict(color="#6B7A90", width=1.6, dash="dashdot"))
            legend_dummy(fig, f"Fault really starts (min {truth['fault_start']})", "#6B7A90", dash="dashdot")
    fig.update_xaxes(range=[0, total], title_text="minute of the working day", row=4, col=1)
    fig.update_layout(height=760, margin=dict(l=10, r=10, t=60, b=10), legend=dict(orientation="h", y=1.07, x=0))
    return fig


def risk_figure(h, m, total):
    d = h.iloc[:m + 1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.t, y=d.severity, name="Drift score", line=dict(color="#4C78A8", width=2)))
    fig.add_trace(go.Scatter(x=d.t, y=100 * d.p_fail, name="Failure risk (%)", yaxis="y2", line=dict(color="#D64545", width=2)))
    for y, name in [(1, "watch"), (2, "warning")]:
        fig.add_hline(y=y, line=dict(color="#8A94A3", dash="dot", width=1), annotation_text=name, annotation_position="top left")
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.15),
                      yaxis=dict(title="drift score", range=[0, 12.5]),
                      yaxis2=dict(title="risk %", overlaying="y", side="right", range=[0, 100]),
                      xaxis=dict(range=[0, total], title="minute of the working day"))
    return fig


def live(m):
    r = hist.iloc[m]
    banner(r)
    kpis(r, hist)
    sensor_chips(r)
    st.write("")
    total = n - 1 if truth is None else 599
    show(sensor_figure(hist, m, total))
    st.markdown("**Drift and failure risk**")
    show(risk_figure(hist, m, total))


# ------------------------------------------------------------------ tabs
tab_live, tab_dec, tab_log, tab_bench, tab_how = st.tabs(
    ["📡 Live monitor", "🧠 Decision engine", "📋 Run report", "🏁 Benchmark", "📘 How it works"])

with tab_live:
    holder = st.empty()
    if replay:
        for m in list(range(0, n - 1, max(5, n // 30))) + [n - 1]:
            with holder.container():
                live(m)
            time.sleep(0.05)
    else:
        with holder.container():
            live(minute)

with tab_dec:
    r = hist.iloc[minute]
    st.subheader(f"Decision at minute {minute}")
    banner(r)
    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Expected cost of each action (PKR)**")
        costs = {a: r.get(f"cost_{a}", np.nan) for a in ("CONTINUE", "REDUCE_LOAD", "SHUTDOWN")}
        if not any(pd.isna(v) for v in costs.values()):
            best = min(costs, key=costs.get)
            fig = go.Figure(go.Bar(x=[a.replace("_", " ").title() for a in costs], y=list(costs.values()),
                                   marker_color=["#2E9E6B" if a == best else "#8A94A3" for a in costs],
                                   text=[f"{v:,.0f}" for v in costs.values()], textposition="outside"))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="expected cost")
            show(fig)
            if r.override:
                st.error("Safety override: a hard limit was breached or a fault was confirmed, so economics are bypassed.")
            elif r.status == "CALIBRATING":
                st.info("Calibrating: the agent is still learning the healthy motor, so it will not act on cost yet.")
            else:
                st.caption("The agent picks the cheapest action unless a hard safety limit says otherwise.")
    with right:
        st.markdown("**What each sensor says**")
        rows = []
        for s in SENSORS:
            rows.append({"Sensor": NAMES[s], "Reading": f"{r[s]:.2f} {UNITS[s]}", "Healthy expects": f"{r[f'{s}_exp']:.2f}",
                         "Deviation (σ)": "–" if pd.isna(r[f"{s}_z"]) else f"{r[f'{s}_z']:+.1f}",
                         "Drift": f"{r[f'{s}_drift']:.1f}", "Trust": STATE_BADGE.get(r[f"{s}_state"], r[f"{s}_state"])})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Failure risk", f"{100 * r.p_fail:.0f} %")
        m2.metric("Margin to limit", f"{100 * r.margin:.0f} %")
        m3.metric("Time to limit", "–" if pd.isna(r.rul) else f"{r.rul:.0f} min")
    if "cost_CONTINUE" in hist:
        st.markdown("**How the cost trade-off evolved**")
        f2 = go.Figure()
        for a, col in zip(("CONTINUE", "REDUCE_LOAD", "SHUTDOWN"), ("#4C78A8", "#E8741E", "#D64545")):
            f2.add_trace(go.Scatter(x=hist.t[:minute + 1], y=hist[f"cost_{a}"][:minute + 1], name=a.replace("_", " ").title(),
                                    line=dict(color=col, width=2)))
        f2.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="expected cost (PKR)",
                         xaxis=dict(range=[0, n - 1 if truth is None else 599], title="minute"), legend=dict(orientation="h", y=1.15))
        show(f2)

with tab_log:
    if summ:
        st.subheader("Outcome of this run (scored against ground truth)")
        if summ["failed"]:
            st.error("The motor FAILED before the agent stopped it.")
        elif summ["false_shutdown"]:
            st.warning("The agent stopped a healthy motor (false shutdown).")
        elif summ["shutdown_t"] is not None:
            st.success(f"Fault caught and the motor was stopped safely at minute {summ['shutdown_t']}.")
        elif SCENARIOS[scenario]["fault"]:
            st.success("Fault handled without a failure (the agent kept the motor alive for the shift).")
        else:
            st.success("Healthy motor, no unnecessary action.")
        k = st.columns(5)
        k[0].metric("Lead time", "–" if summ.get("lead_time") is None else f"{summ['lead_time']} min", help="Warning before the fault would have caused failure.", border=True)
        k[1].metric("Detection delay", "–" if summ.get("delay") is None else f"{summ['delay']} min", help="Minutes from fault start to first warning.", border=True)
        k[2].metric("False alarms", summ["false_alarms"], border=True)
        k[3].metric("Output kept", f"{100 * summ['production_kept']:.0f} %", border=True)
        k[4].metric("Total cost (PKR)", f"{summ['cost']:,.0f}", border=True)
        if truth and truth["events"]:
            found = 0
            for ev in truth["events"]:
                w = hist[(hist.t >= ev["start"]) & (hist.t < ev["start"] + ev["dur"] + 3)]
                found += bool((w[f"{ev['sensor']}_state"] != "OK").any())
            st.caption(f"Sensor glitches injected: {len(truth['events'])}, identified by the agent: {found}.")
    st.subheader("Event log")
    sens_cols = [f"{s}_state" for s in SENSORS]
    flag = hist[sens_cols].apply(lambda r_: ", ".join(NAMES[c.split("_")[0]] for c in sens_cols if r_[c] != "OK"), axis=1)
    sig_ = hist.status + "|" + hist.action + "|" + hist.diagnosis + "|" + flag
    ev = hist[sig_ != sig_.shift()].copy()
    ev["Sensors not trusted"] = flag[ev.index]
    ev = ev[["t", "status", "action", "diagnosis", "Sensors not trusted", "reason"]].rename(
        columns={"t": "Minute", "status": "Status", "action": "Action", "diagnosis": "Diagnosis", "reason": "Why"})
    st.dataframe(ev, hide_index=True, height=min(600, 60 + 36 * len(ev)))
    st.download_button("Download full run (CSV)", hist.to_csv(index=False).encode(), "guardian_run.csv", "text/csv")

with tab_bench:
    st.subheader("Guardian Pro vs a fixed-threshold baseline vs no monitoring")
    st.caption("Every scenario is simulated many times with different noise. Uses your economic model and settings from the sidebar.")
    nb = st.slider("Runs per scenario", 5, 40, 10)
    if st.button("Run benchmark", type="primary"):
        with st.spinner(f"Running {3 * len(SCENARIOS) * nb} simulated days..."):
            st.session_state["bench"] = (cached_bench(nb, int(fault_start), calib, prior, lim, cost_t), nb)
    if "bench" in st.session_state:
        df, nb_used = st.session_state["bench"]
        agg = aggregate(df)
        agg["scenario"] = agg.scenario.map(lambda k: SCENARIOS[k]["label"])
        metric = st.segmented_control("Metric", ["Total cost (PKR)", "False alarms per run", "Warning delay (min)", "Motor failures"],
                                      default="Total cost (PKR)")
        col = {"Total cost (PKR)": "cost", "False alarms per run": "false_alarms",
               "Warning delay (min)": "delay", "Motor failures": "failures"}.get(metric, "cost")
        with_none = st.checkbox("Include 'No monitoring' reference", value=False,
                                help="It dominates the cost scale, so it is hidden by default.")
        fig = go.Figure()
        for a, c in zip(("Guardian Pro", "Threshold baseline", "No monitoring"), ("#2E9E6B", "#E8741E", "#8A94A3")):
            if a == "No monitoring" and not with_none:
                continue
            sub = agg[agg.agent == a]
            fig.add_trace(go.Bar(x=sub.scenario, y=sub[col], name=a, marker_color=c))
        fig.update_layout(barmode="group", height=420, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.1))
        show(fig)
        pretty = agg.rename(columns={"scenario": "Scenario", "agent": "Agent", "caught": "Caught in time", "delay": "Warning delay (min)",
                                     "false_alarms": "False alarms/run", "false_shutdown": "False shutdowns",
                                     "failures": "Failures", "production_kept": "Output kept", "cost": "Avg cost (PKR)"}).drop(columns="runs")
        st.dataframe(pretty.round(2), hide_index=True)
        st.caption(f"{nb_used} runs per scenario. 'Caught in time' = warning raised at least 5 minutes before the simulated failure. "
                   "A shutdown with at least 30 minutes of warning counts as planned; otherwise it is an urgent (more expensive) stop.")

with tab_how:
    st.subheader("What the agent is")
    st.markdown("A **hybrid agent**: model-based at its core (it keeps an internal model of a healthy motor and a memory of recent readings), "
                "with a **learning** component (the healthy model recalibrates online) and a **utility-based** decision layer (it weighs costs). "
                "A hard **safety envelope** sits above the economics.")
    st.markdown("#### PEAS")
    st.table(pd.DataFrame({"": ["Performance", "Environment", "Actuators", "Sensors"], "Description": [
        "Faults caught before failure, warning lead time, false alarms, unnecessary shutdowns, total cost of the day",
        "A flour-mill motor: changing load and room heat, gradual and sudden faults, noisy, spiking, frozen or dead sensors. "
        "Partially observable, stochastic, sequential, dynamic, continuous, single agent",
        "Continue, reduce load (to 70 %), shut down; raise status levels and diagnoses for the operator",
        "Temperature, vibration, current, speed; plus ambient temperature and load as context"]}).set_index(""))
    st.markdown("#### Decision pipeline")
    st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#EEF2F7", fontname="Helvetica", fontsize=11];
      S [label="Sensors"]; G [label="1 Sensor guard\\ndead / frozen / spike"]; M [label="2 Healthy model\\nlearns online (RLS)"];
      D [label="3 Detection\\nEWMA + CUSUM"]; X [label="4 Diagnosis"]; P [label="5 Prognosis\\ntime to limit"];
      U [label="6 Utility\\nexpected cost"]; F [label="7 Safety envelope\\nhard limits"]; A [label="Action", fillcolor="#D6EFE2"];
      S->G->D; M->D; D->X->U; D->P->U; U->F->A; A->S [style=dashed, label="changes the motor"]; }""")
    st.markdown("#### Layers and what each one fixes")
    st.table(pd.DataFrame([
        ["Sensor guard", "Dead sensors (reads ≈ 0), frozen sensors (stuck value), spikes (jump that vanishes or lacks corroboration)", "Limitation: false alarms from bad sensors"],
        ["Healthy model + RLS", "Expected reading for the current load and ambient; adapts online using only healthy-looking data", "Hand-tuned thresholds, new motors"],
        ["EWMA + CUSUM", "Smoothed and cumulative deviation, so slow wear shows up long before any fixed limit", "Slow wear missed"],
        ["Diagnosis", "The pattern across sensors names the fault: wear, overload, cooling, sudden", "Alerts without a cause"],
        ["Prognosis", "Fits the recent trend and extrapolates to the hard limit", "No time-to-failure estimate"],
        ["Utility layer", "Picks continue / reduce load / shut down by expected cost, using editable costs", "Only two actions, no trade-offs"],
        ["Safety envelope", "Hard limits and confirmed faults force a shutdown regardless of cost", "Economics must never override safety"]],
        columns=["Layer", "What it does", "Fixes"]).set_index("Layer"))
    st.markdown("#### Honest limitations")
    st.markdown("- **Everything is simulated.** All motor values, fault shapes and costs are assumptions, so results show the design works in the simulation, not on a real motor.\n"
                "- **The simulator and the agent share assumptions** about how a motor behaves, which flatters the results. Real data would be messier.\n"
                "- **Learning is light.** Only the healthy model is learned (linear, from load and ambient). Thresholds and cost weights are hand-set.\n"
                "- **Sensors that fail together** (for example a shared power supply) would fool the corroboration logic.\n"
                "- **It is not a safety system.** Do not use it to protect real equipment without proper engineering validation.")
