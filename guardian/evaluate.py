"""Run agents in the simulator, score them against ground truth, and benchmark them."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .agent import (AgentConfig, CostModel, MotorGuardianPro, ThresholdAgent, NoMonitoring, SENSORS)
from .simulator import MotorEnv, SCENARIOS

AGENTS = {"Guardian Pro": MotorGuardianPro, "Threshold baseline": ThresholdAgent, "No monitoring": NoMonitoring}
BAD = ("WARNING", "CRITICAL")


def flatten(d, obs):
    row = dict(t=d.t, status=d.status, action=d.action, diagnosis=d.diagnosis, reason=d.reason,
               severity=d.severity, margin=d.margin, health=d.health, rul=d.rul, p_fail=d.p_fail, override=d.override,
               ambient=obs["ambient"], load=obs["load"])
    for s in SENSORS:
        row[s] = obs[s]
        row[f"{s}_exp"] = d.expected.get(s, np.nan)
        row[f"{s}_z"] = d.z.get(s, np.nan)
        row[f"{s}_drift"] = d.drift.get(s, np.nan)
        row[f"{s}_state"] = d.sensor_state.get(s, "OK")
    for a, v in d.costs.items():
        row[f"cost_{a}"] = v
    return row


def run_episode(agent_name="Guardian Pro", scenario="wear", seed=0, fault_start=250, steps=600,
                config=None, cost=None):
    """Closed loop: observe -> agent decides -> action changes the motor -> next observation."""
    cost = cost or CostModel()
    agent = AGENTS[agent_name](config or AgentConfig(), cost)
    env = MotorEnv(scenario, seed, steps, fault_start)
    obs, rows = env.reset(), []
    while True:
        d = agent.step(obs)
        row = flatten(d, obs)
        row["fault_active"] = env.fault_active
        row["glitch"] = ",".join(env.glitch_at(env.t))
        rows.append(row)
        obs, done = env.step(d.action)
        if done:
            break
    hist = pd.DataFrame(rows)
    return hist, summarize(hist, env, cost), env


def summarize(hist, env, cost):
    st = hist["status"].to_numpy()
    bad = np.isin(st, BAD)
    healthy = ~hist["fault_active"].to_numpy()
    edges = bad & ~np.r_[False, bad[:-1]]
    out = dict(scenario=env.scenario, steps_run=len(hist), failed=bool(env.failed),
               shutdown_t=env.shutdown_t, false_alarms=int((edges & healthy).sum()))
    out["false_shutdown"] = bool(env.shutdown_t is not None and not env.fault_active_at(env.shutdown_t))
    if env.cfg["fault"]:
        fw = hist.index[bad & hist["fault_active"].to_numpy()]
        first = int(hist.loc[fw[0], "t"]) if len(fw) else None
        out["first_warning"] = first
        out["caught"] = bool(first is not None and first <= env.nominal_fail - 5)
        out["lead_time"] = (env.nominal_fail - first) if out["caught"] else None
        out["delay"] = (first - env.fault_start) if out["caught"] else None
    out["production_kept"] = float(env.actual / env.potential) if env.potential else 1.0
    comp = dict(production=cost.value_per_min * (env.potential - env.actual),
                failure=cost.failure_cost if env.failed else 0.0,
                planned_stop=0.0, false_stop=0.0)
    if env.shutdown_t is not None:
        if env.fault_active_at(env.shutdown_t):
            fw = out.get("first_warning")
            notice = (env.shutdown_t - fw) if fw is not None else 0
            out["planned"] = bool(notice >= cost.notice_min)                  # enough warning to plan the repair?
            comp["planned_stop"] = cost.planned_cost * (1.0 if out["planned"] else cost.urgent_multiplier)
        else:
            comp["false_stop"] = cost.false_stop_min * cost.value_per_min
    out["cost"] = sum(comp.values())
    out["cost_parts"] = comp
    return out


def benchmark(seeds=20, config=None, cost=None, fault_start=250, agents=tuple(AGENTS)):
    rows = []
    for ag in agents:
        for sc in SCENARIOS:
            for seed in range(seeds):
                _, s, _ = run_episode(ag, sc, seed, fault_start, config=config, cost=cost)
                rows.append(dict(agent=ag, seed=seed, **{k: v for k, v in s.items() if k != "cost_parts"}))
    return pd.DataFrame(rows)


def aggregate(df):
    g = df.groupby(["scenario", "agent"], sort=False)
    out = g.agg(runs=("seed", "count"),
                caught=("caught", lambda x: x.dropna().mean() if x.notna().any() else np.nan),
                delay=("delay", "mean"),
                false_alarms=("false_alarms", "mean"),
                false_shutdown=("false_shutdown", "mean"),
                failures=("failed", "mean"),
                production_kept=("production_kept", "mean"),
                cost=("cost", "mean")).reset_index()
    return out


def run_on_dataframe(df, config=None, cost=None):
    """Open-loop: run the agent over recorded data (columns: temp, vib, cur, rpm, ambient, load)."""
    agent = MotorGuardianPro(config or AgentConfig(), cost or CostModel())
    rows = []
    for i, r in enumerate(df.to_dict("records")):
        obs = {k: float(r[k]) for k in (*SENSORS, "ambient", "load")}
        d = agent.step(obs)
        rows.append(flatten(d, obs))
    return pd.DataFrame(rows)
