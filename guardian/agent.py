"""
Motor Guardian Pro: a hybrid intelligent agent for motor health monitoring.

Layers (each one answers a limitation or future-work item of the basic agent):
  1. Sensor guard    : dead / frozen / spiking sensors are detected and not trusted ("virtual sensor").
  2. Learning model  : a model of the HEALTHY motor, calibrated online with recursive least squares.
  3. Detection       : EWMA + CUSUM on residuals, so slow wear is caught long before any fixed limit.
  4. Diagnosis       : the pattern across sensors names the fault (wear, overload, cooling, sudden).
  5. Prognosis       : trend extrapolation estimates the time left before a limit is reached.
  6. Utility layer   : picks CONTINUE / REDUCE_LOAD / SHUTDOWN by expected cost.
  7. Safety envelope : hard limits override economics.

All numeric values are SIMULATION ASSUMPTIONS. This is a teaching prototype, not a safety system.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
import numpy as np

SENSORS = ("temp", "vib", "cur", "rpm")
NAMES = dict(temp="Temperature", vib="Vibration", cur="Current", rpm="Speed")
UNITS = dict(temp="°C", vib="mm/s", cur="A", rpm="RPM")
ADVERSE = dict(temp=1, vib=1, cur=1, rpm=-1)               # +1: higher is worse, -1: lower is worse
SIGMA_FLOOR = dict(temp=1.5, vib=0.15, cur=0.4, rpm=4.0)   # normal wobble per sensor
IMPLAUSIBLE = dict(temp=10.0, vib=0.2, cur=1.0, rpm=800.0)  # at/below this the sensor is dead
STATUSES = ("CALIBRATING", "NORMAL", "WATCH", "WARNING", "CRITICAL")
ACTIONS = ("CONTINUE", "REDUCE_LOAD", "SHUTDOWN")
# how much of the failure risk a load reduction removes, per diagnosis
REDUCE_EFFECT = {"Healthy": 0.0, "Overload / jam": 0.8, "Cooling blocked / overheating": 0.7,
                 "Bearing wear": 0.4, "Sudden mechanical fault": 0.1, "Electrical overload": 0.6,
                 "Unspecified anomaly": 0.3}


@dataclass
class CostModel:
    value_per_min: float = 100.0          # PKR earned per minute at full load
    emergency_repair: float = 60000.0     # unplanned breakdown repair
    emergency_downtime_min: float = 480.0
    planned_repair: float = 15000.0       # planned maintenance stop
    planned_downtime_min: float = 90.0
    false_stop_min: float = 45.0          # lost time after an unnecessary shutdown
    reduce_loss_frac: float = 0.30        # production lost while running at reduced load
    horizon_min: float = 60.0             # planning horizon for failure risk
    urgent_multiplier: float = 1.5        # a stop with little warning costs more (rush repair, spare parts)
    notice_min: float = 30.0              # warning needed before a stop counts as planned

    @property
    def failure_cost(self):
        return self.emergency_repair + self.emergency_downtime_min * self.value_per_min

    @property
    def planned_cost(self):
        return self.planned_repair + self.planned_downtime_min * self.value_per_min


@dataclass
class AgentConfig:
    calib_steps: int = 30                 # minutes spent learning before alerts are raised
    prior_strength: float = 0.05          # RLS initial covariance: small = trust nominal model, large = learn from data
    forgetting: float = 0.9995
    ewma_lambda: float = 0.2
    cusum_k: float = 0.75
    watch_level: float = 1.0
    warning_level: float = 2.0
    critical_risk: float = 0.5            # failure probability at which status becomes CRITICAL
    frozen_window: int = 8
    jump_sigma: float = 6.0               # a sudden jump this large is treated as a possible spike
    limits: dict = field(default_factory=lambda: dict(temp=95.0, vib=7.1, cur=18.0, rpm=1250.0))


@dataclass
class Decision:
    t: int
    status: str
    action: str
    diagnosis: str
    reason: str
    severity: float = 0.0
    health: float = 100.0
    rul: float | None = None
    p_fail: float = 0.0
    margin: float = 0.0
    override: bool = False
    expected: dict = field(default_factory=dict)
    z: dict = field(default_factory=dict)
    drift: dict = field(default_factory=dict)
    cusum: dict = field(default_factory=dict)
    sensor_state: dict = field(default_factory=dict)
    costs: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------- learning
class RLS:
    """Recursive least squares with forgetting: learns a linear model online."""
    def __init__(self, w0, p0, lam):
        self.w, self.P, self.lam = np.array(w0, float), np.eye(len(w0)) * p0, lam

    def predict(self, f):
        return float(self.w @ f)

    def update(self, f, y):
        Pf = self.P @ f
        k = Pf / (self.lam + f @ Pf)
        self.w = self.w + k * (y - self.w @ f)
        self.P = (self.P - np.outer(k, Pf)) / self.lam


class HealthyModel:
    """What a HEALTHY motor reads, given load and ambient. Starts from a nominal prior, then adapts."""
    PRIOR = dict(temp=[10.0, 50.0, 30.0], vib=[1.6, 0.6, 0.0], cur=[6.0, 8.0, 0.0], rpm=[1450.0, 0.0, -25.0])

    def __init__(self, p0, lam, tau=0.1):
        self.rls = {s: RLS(self.PRIOR[s], p0, lam) for s in SENSORS}
        self.tau, self.amb_f, self.load_f, self.f = tau, None, None, {}

    def predict(self, amb, load):
        if self.amb_f is None:
            self.amb_f, self.load_f = amb, load
        self.amb_f += self.tau * (amb - self.amb_f)            # metal heats and cools slowly (thermal lag)
        self.load_f += self.tau * (load - self.load_f)
        self.f = dict(temp=np.array([1.0, self.amb_f / 50.0, self.load_f]),
                      vib=np.array([1.0, load, load ** 2]), cur=np.array([1.0, load, load ** 2]),
                      rpm=np.array([1.0, load, load ** 2]))
        return {s: self.rls[s].predict(self.f[s]) for s in SENSORS}

    def update(self, obs, sensors):
        for s in sensors:
            self.rls[s].update(self.f[s], obs[s])


# ------------------------------------------------------------------------------- the agent
class MotorGuardianPro:
    name = "Guardian Pro"

    def __init__(self, config: AgentConfig | None = None, cost: CostModel | None = None):
        self.cfg, self.cost = config or AgentConfig(), cost or CostModel()
        c = self.cfg
        self.model = HealthyModel(c.prior_strength, c.forgetting)
        self.t = 0
        self.ewma = {s: 0.0 for s in SENSORS}
        self.cusum = {s: 0.0 for s in SENSORS}
        self.rvar = {s: (SIGMA_FLOOR[s] / 1.5) ** 2 for s in SENSORS}
        self.recent = {s: deque(maxlen=c.frozen_window) for s in SENSORS}
        self.resid = {s: deque(maxlen=30) for s in SENSORS}
        self.rsm = {s: 0.0 for s in SENSORS}                   # smoothed residual in physical units
        self.prev = {s: None for s in SENSORS}                 # last trusted reading
        self.q = {s: 0 for s in SENSORS}                       # steps a sensor stayed in a suspected jump
        self.confirmed = {s: False for s in SENSORS}
        self.hard = {s: 0 for s in SENSORS}                    # consecutive hard-limit breaches

    # -------- helpers
    def sigma(self, s):
        return max(SIGMA_FLOOR[s], 1.2 * np.sqrt(self.rvar[s]))

    def _hard_breach(self, s, x):
        L = self.cfg.limits[s]
        return x < L if s == "rpm" else x > L

    # -------- main entry: perceive -> update internal state -> decide
    def step(self, obs: dict) -> Decision:
        c, t = self.cfg, self.t
        self.t += 1
        exp = self.model.predict(obs["ambient"], obs["load"])
        calibrating = t < c.calib_steps
        if t == c.calib_steps:                                  # calibration over: forget warm-up noise
            self.ewma = {s: 0.0 for s in SENSORS}
            self.cusum = {s: 0.0 for s in SENSORS}
            self.rsm = {s: 0.0 for s in SENSORS}

        # 1) sensor guard ------------------------------------------------------------
        state, z = {}, {}
        for s in SENSORS:
            x = obs[s]
            self.recent[s].append(x)
            sig = self.sigma(s)
            if x is None or not np.isfinite(x) or x <= IMPLAUSIBLE[s]:
                state[s] = "DEAD"; self.q[s] = 0; continue
            rec = list(self.recent[s])
            if len(rec) == c.frozen_window and np.ptp(rec) < 1e-9:
                state[s] = "FROZEN"; self.q[s] = 0; continue
            if len(rec) >= 4 and np.ptp(rec[-4:]) < 1e-9:       # stuck for 4 readings: stop trusting early
                state[s] = "SUSPECT"; self.q[s] = 0; continue
            z[s] = (x - exp[s]) / sig
            jump = 0.0 if self.prev[s] is None else abs(x - self.prev[s]) / sig
            if self.q[s] == 0 and jump > c.jump_sigma:
                self.q[s] = 1                                   # sudden jump: spike or real fault? hold judgement
            elif self.q[s] > 0:
                self.q[s] = 0 if abs(z[s]) < 3 else self.q[s] + 1   # spike gone, or the jump persists
            state[s] = "SUSPECT" if self.q[s] > 0 else "OK"
        for s in SENSORS:                                       # persistent jump + another sensor agrees -> real
            if state[s] == "SUSPECT" and not self.confirmed[s]:
                others = any(self.ewma[o] > 1.0 for o in SENSORS if o != s and state[o] == "OK")
                if (self.q[s] >= 3 and others) or self.q[s] >= 6:
                    self.confirmed[s] = True
            if self.confirmed[s] and state[s] in ("SUSPECT", "OK"):
                state[s] = "CONFIRMED"
        trusted = [s for s in SENSORS if state[s] in ("OK", "CONFIRMED")]
        for s in SENSORS:
            if state[s] in ("OK", "CONFIRMED"):
                self.prev[s] = obs[s]

        # 2) detection: EWMA + CUSUM on adverse residuals ------------------------------
        for s in trusted:
            za = float(np.clip(ADVERSE[s] * z[s], -10, 10))
            self.ewma[s] = (1 - c.ewma_lambda) * self.ewma[s] + c.ewma_lambda * za
            self.cusum[s] = max(0.0, self.cusum[s] + za - c.cusum_k)
            self.resid[s].append(obs[s] - exp[s])
            self.rsm[s] = 0.8 * self.rsm[s] + 0.2 * (obs[s] - exp[s])
            self.hard[s] = self.hard[s] + 1 if self._hard_breach(s, obs[s]) else 0
        level = {s: max(self.ewma[s], self.cusum[s] / 3.0) for s in trusted}
        severity = float(min(12.0, max(level.values(), default=0.0)))
        severity = max(severity, 0.0)
        dominant = max(level, key=level.get) if level else None

        # 3) learning: only learn from healthy-looking, trusted data ---------------------
        if calibrating or severity < 0.8:
            self.model.update(obs, [s for s in trusted if state[s] == "OK"])
            for s in trusted:
                if state[s] == "OK" and abs(z[s]) < 3:
                    self.rvar[s] = 0.98 * self.rvar[s] + 0.02 * (obs[s] - exp[s]) ** 2

        # 4) diagnosis ------------------------------------------------------------------
        diagnosis = self._diagnose(level, state)

        # 5) prognosis ------------------------------------------------------------------
        rul = self._time_to_limit(dominant, obs) if (dominant and severity >= c.watch_level) else None

        # 6) decision: safety envelope first, then expected-cost utility ----------------
        safety = any(state[s] == "CONFIRMED" for s in SENSORS) or any(self.hard[s] >= 2 for s in trusted)
        margin = max([1.0 if state[s] == "CONFIRMED" else self._margin(s, exp[s]) for s in trusted], default=0.0)
        costs, p_fail = self._utility(margin, diagnosis, rul, obs["load"])
        override = False
        if safety:
            status, action, override = "CRITICAL", "SHUTDOWN", True
        elif calibrating:
            status, action = "CALIBRATING", "CONTINUE"
        elif p_fail >= c.critical_risk:
            status, action = "CRITICAL", min(costs, key=costs.get)
        elif severity >= c.warning_level:
            status, action = "WARNING", min(costs, key=costs.get)
        elif severity >= c.watch_level:
            status, action = "WATCH", "CONTINUE"
        else:
            status, action = "NORMAL", "CONTINUE"

        health = float(100.0 * (1.0 - margin))
        reason = self._explain(status, action, override, diagnosis, dominant, obs, exp, state, costs, rul, calibrating)
        return Decision(t=t, status=status, action=action, diagnosis=diagnosis, reason=reason,
                        severity=severity, health=health, rul=rul, p_fail=p_fail, margin=margin, override=override,
                        expected=exp, z={s: float(z.get(s, np.nan)) for s in SENSORS},
                        drift=dict(self.ewma), cusum=dict(self.cusum), sensor_state=state, costs=costs)

    # -------- diagnosis
    def _diagnose(self, level, state):
        if any(state[s] == "CONFIRMED" for s in SENSORS):
            return "Sudden mechanical fault"
        sig = {s for s, v in level.items() if v >= 1.5}
        if not sig:
            return "Healthy"
        if "cur" in sig and "rpm" in sig:
            return "Overload / jam"
        if sig == {"temp"}:
            return "Cooling blocked / overheating"
        if "vib" in sig:
            return "Bearing wear"
        if "cur" in sig:
            return "Electrical overload"
        return "Unspecified anomaly"

    # -------- margin: how far the sensor has travelled from healthy toward its hard limit (0 = healthy, 1 = at limit)
    def _margin(self, s, exp_s):
        L = self.cfg.limits[s]
        room = (exp_s - L) if s == "rpm" else (L - exp_s)
        return float(np.clip(ADVERSE[s] * self.rsm[s] / room, 0.0, 1.0)) if room > 0 else 0.0

    # -------- prognosis: when will the dominant sensor reach its limit?
    def _time_to_limit(self, s, obs):
        r = list(self.resid[s])
        if len(r) < 10:
            return None
        n = min(len(r), 30)
        slope = ADVERSE[s] * np.polyfit(np.arange(n), np.array(r[-n:]), 1)[0]     # adverse drift per minute
        if slope < 0.02 * self.sigma(s):
            return None
        L, x = self.cfg.limits[s], obs[s]
        remaining = (x - L) if s == "rpm" else (L - x)
        return float(min(1440.0, max(0.0, remaining / slope)))

    # -------- utility layer
    def _utility(self, margin, diagnosis, rul, load):
        c, H = self.cost, self.cost.horizon_min
        p_m = 1.0 / (1.0 + np.exp(-(margin - 0.6) / 0.12))      # risk grows as the sensor nears its limit
        p_rul = 0.0 if rul is None else float(np.clip((H - rul) / H, 0.0, 1.0))
        p = float(max(p_m, p_rul))
        eff = REDUCE_EFFECT.get(diagnosis, 0.3) * (1.0 - margin)   # load relief fades as damage grows
        costs = {"CONTINUE": p * c.failure_cost,
                 "REDUCE_LOAD": (1 - eff) * p * c.failure_cost + c.reduce_loss_frac * c.value_per_min * load * H,
                 "SHUTDOWN": c.planned_cost}
        return costs, p

    # -------- plain-language explanation
    def _explain(self, status, action, override, diagnosis, dominant, obs, exp, state, costs, rul, calibrating):
        bad = [f"{NAMES[s].lower()} ({state[s].lower()})" for s in SENSORS if state[s] in ("DEAD", "FROZEN", "SUSPECT")]
        sensor_note = f" Not trusting: {', '.join(bad)}." if bad else ""
        if calibrating and not override:
            return "Learning what this motor looks like when healthy." + sensor_note
        if status == "NORMAL":
            return "All trusted sensors match the healthy model for the current load and ambient." + sensor_note
        dev = ""
        if dominant:
            d = obs[dominant] - exp[dominant]
            dev = f" {NAMES[dominant]} is {d:+.2f} {UNITS[dominant]} from the healthy expectation."
        eta = f" Estimated time to limit: {rul:.0f} min." if rul is not None else ""
        if override:
            return f"Safety limit breached or fault confirmed: {diagnosis.lower()}. Shutting down regardless of cost." + dev + sensor_note
        if status == "WATCH":
            return f"Slight drift detected ({diagnosis.lower()}); keep watching." + dev + eta + sensor_note
        best = costs[action]
        others = ", ".join(f"{a.replace('_', ' ').lower()} PKR {v:,.0f}" for a, v in costs.items() if a != action)
        return (f"{diagnosis}. Lowest expected cost: {action.replace('_', ' ').lower()} (PKR {best:,.0f}) vs {others}."
                + dev + eta + sensor_note)


# ------------------------------------------------------------------------------- reference agents
class ThresholdAgent:
    """Simple reflex baseline: fixed limits, no memory."""
    name = "Threshold baseline"

    def __init__(self, *a, **k):
        self.t = 0

    def step(self, obs):
        t, self.t = self.t, self.t + 1
        danger = obs["temp"] > 90 or obs["vib"] > 7.1 or obs["cur"] > 17 or obs["rpm"] < 1300
        warn = obs["temp"] > 80 or obs["vib"] > 4.5 or obs["cur"] > 15.5 or obs["rpm"] < 1410
        status, action = ("CRITICAL", "SHUTDOWN") if danger else (("WARNING", "CONTINUE") if warn else ("NORMAL", "CONTINUE"))
        return Decision(t=t, status=status, action=action, diagnosis="n/a",
                        reason="Fixed limit exceeded." if status != "NORMAL" else "Inside fixed limits.",
                        sensor_state={s: "OK" for s in SENSORS})


class NoMonitoring:
    """Reference: nobody watches the motor."""
    name = "No monitoring"

    def __init__(self, *a, **k):
        self.t = 0

    def step(self, obs):
        t, self.t = self.t, self.t + 1
        return Decision(t=t, status="NORMAL", action="CONTINUE", diagnosis="n/a", reason="No monitoring.",
                        sensor_state={s: "OK" for s in SENSORS})
