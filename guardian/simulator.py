"""
Closed-loop simulator of a 7.5 kW flour-mill induction motor.

The agent's actions change the environment: REDUCE_LOAD lowers the applied load and slows
progressive faults, SHUTDOWN stops the motor. All numbers are SIMULATION ASSUMPTIONS,
not measurements from a real machine.
"""
from __future__ import annotations
import numpy as np

SENSORS = ("temp", "vib", "cur", "rpm")

SCENARIOS = {
    "normal":   dict(label="1. Normal day",                 fault=False, duration=0,
                     text="Load and weather vary normally. The agent must stay quiet."),
    "wear":     dict(label="2. Gradual bearing wear",       fault=True,  duration=250,
                     text="Vibration and temperature creep up slowly over about four hours."),
    "overload": dict(label="3. Overload / jam",             fault=True,  duration=60,
                     text="Current rises, speed drops and the motor heats up within an hour."),
    "cooling":  dict(label="4. Cooling blocked (dust)",     fault=True,  duration=200,
                     text="Only temperature climbs. Current and vibration look normal."),
    "sudden":   dict(label="5. Sudden mechanical fault",    fault=True,  duration=40,
                     text="Vibration jumps instantly; the motor fails within 40 minutes."),
    "glitch":   dict(label="6. Sensor glitches (no fault)", fault=False, duration=0,
                     text="Spikes, frozen readings and dropouts on a healthy motor."),
    "heatwave": dict(label="7. Heatwave + heavy load",      fault=False, duration=0,
                     text="Very hot room and heavy load. Looks alarming but the motor is healthy."),
}


class MotorEnv:
    REDUCED_LOAD_FACTOR = 0.7        # REDUCE_LOAD runs the mill at 70 % of demand
    SLOWDOWN = 0.4                   # progressive faults advance at 40 % speed under reduced load
    NOISE = dict(temp=1.0, vib=0.1, cur=0.3, rpm=3.0)

    def __init__(self, scenario="normal", seed=0, steps=600, fault_start=250):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}")
        self.scenario, self.seed, self.steps, self.fault_start = scenario, seed, steps, fault_start
        self.cfg = SCENARIOS[scenario]
        self.nominal_fail = fault_start + self.cfg["duration"] if self.cfg["fault"] else None

    # ------------------------------------------------------------------ lifecycle
    def reset(self):
        r = self.rng = np.random.default_rng(self.seed)
        self.k = dict(temp=r.normal(1, .02), vib=r.normal(1, .02), cur=r.normal(1, .02), rpm=r.normal(1, .001))
        self.t, self.x, self.p = 0, 0.0, 0.0       # time, load random-walk state, fault progress 0..1
        self.reduced = False
        self.done = self.failed = False
        self.shutdown_t = None
        self.potential = self.actual = 0.0
        self.prev_reading = None
        self.temp_state = None
        self.events = []
        if self.scenario == "glitch":
            for st in np.sort(r.choice(np.arange(40, 540, 70), size=6, replace=False)):
                si, ty = int(r.integers(0, 4)), str(r.choice(["spike", "freeze", "dropout"]))
                dur = {"spike": int(r.integers(1, 3)), "freeze": 30, "dropout": 4}[ty]
                self.events.append(dict(start=int(st), sensor=SENSORS[si], kind=ty, dur=dur))
        self.frozen_value = {}
        return self._observe()

    @property
    def fault_active(self):
        return self.cfg["fault"] and self.t >= self.fault_start

    def fault_active_at(self, t):
        return self.cfg["fault"] and t >= self.fault_start

    def step(self, action):
        """Apply the agent's action, advance one minute. Returns (observation or None, done)."""
        if action == "SHUTDOWN":
            self.done, self.shutdown_t = True, self.t
            return None, True
        self.reduced = (action == "REDUCE_LOAD")
        if self.fault_active:                                           # progressive fault advances
            rate = self.SLOWDOWN if (self.reduced and self.scenario in ("wear", "overload", "cooling")) else 1.0
            self.p += rate / self.cfg["duration"]
            if self.p >= 1.0:
                self.failed = self.done = True
                return None, True
        self.t += 1
        if self.t >= self.steps:
            self.done = True
            return None, True
        return self._observe(), False

    # ------------------------------------------------------------------ physics
    def _observe(self):
        r, t, sc = self.rng, self.t, self.scenario
        self.x = 0.98 * self.x + r.normal(0, 0.02)
        demand = float(np.clip(0.65 + self.x, 0.4, 0.9))
        amb = 28 + 12 * np.sin(np.pi * t / self.steps)
        if sc == "heatwave" and t >= 200:
            amb += 9 * min(1.0, (t - 200) / 50)
            demand = 0.95 + r.uniform(0, 0.05)
        applied = demand * (self.REDUCED_LOAD_FACTOR if self.reduced else 1.0)
        self.potential += demand
        self.actual += applied

        s = min(1.0, self.p) if self.fault_active else 0.0
        on = 1.0 if self.fault_active else 0.0
        d_temp = d_vib = d_cur = d_rpm = 0.0
        if sc == "wear":       d_temp, d_vib = 12 * s, 5.5 * s ** 1.5
        elif sc == "overload": d_temp, d_cur, d_rpm, d_vib = 20 * s, 9 * s, -60 * s, 1.0 * s
        elif sc == "cooling":  d_temp = 35 * s
        elif sc == "sudden":   d_temp, d_vib, d_cur = 8 * on, 6.5 * on, 1.5 * on

        target = amb + (10 + 30 * applied) * self.k["temp"] + d_temp
        self.temp_state = target if self.temp_state is None else self.temp_state + 0.1 * (target - self.temp_state)
        true = dict(temp=self.temp_state,
                    vib=(1.6 + 0.6 * applied) * self.k["vib"] + d_vib,
                    cur=(6 + 8 * applied) * self.k["cur"] + d_cur,
                    rpm=(1450 - 25 * applied ** 2) * self.k["rpm"] + d_rpm)
        reading = {k: true[k] + r.normal(0, self.NOISE[k]) for k in SENSORS}
        clean = dict(reading)

        for ev in self.events:                                          # sensor glitches (scenario 6)
            if ev["start"] <= t < ev["start"] + ev["dur"]:
                k = ev["sensor"]
                if ev["kind"] == "spike":     reading[k] *= 3
                elif ev["kind"] == "dropout": reading[k] = 0.0
                else:
                    self.frozen_value.setdefault(k, self.prev_reading[k] if self.prev_reading else reading[k])
                    reading[k] = self.frozen_value[k]
            elif ev["kind"] == "freeze" and t == ev["start"] + ev["dur"]:    # release only when this freeze ends
                self.frozen_value.pop(ev["sensor"], None)
        self.prev_reading = dict(clean)
        return dict(t=t, ambient=float(amb + r.normal(0, 0.5)), load=float(applied + r.normal(0, 0.01)), **reading)

    def glitch_at(self, t):
        """Ground truth for scoring: which sensor (if any) is glitching at minute t."""
        return [ev["sensor"] for ev in self.events if ev["start"] <= t < ev["start"] + ev["dur"]]
