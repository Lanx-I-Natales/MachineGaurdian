# ⚙️ Motor Guardian Pro

A hybrid intelligent agent that monitors a flour-mill motor, diagnoses faults, predicts time to failure and
decides what to do, with a Streamlit dashboard. **All motor data is simulated** (or whatever CSV you upload).
This is a teaching prototype, not a safety system.

## Quick start
```bash
pip install -r requirements.txt
streamlit run app.py            # the dashboard
python -m guardian 30           # terminal benchmark, 30 simulated days per scenario
```

## What the agent is
A **hybrid agent**: model-based at its core, plus learning and utility-based layers.

| Layer | What it does | Fixes |
|---|---|---|
| Sensor guard | Detects dead, frozen and spiking sensors; a jump is only believed if it persists and another sensor drifts too | False alarms from bad sensors |
| Healthy model + RLS | Expected readings for the current load and ambient, calibrated online (recursive least squares) | Hand-tuned thresholds, new motors |
| EWMA + CUSUM | Smoothed and cumulative deviation, so slow wear is caught early | Slow wear missed |
| Diagnosis | The pattern across sensors names the fault | Alerts without a cause |
| Prognosis | Extrapolates the trend to the hard limit | No time-to-failure |
| Utility layer | Chooses CONTINUE / REDUCE_LOAD / SHUTDOWN by expected cost (editable PKR costs) | Only two actions |
| Safety envelope | Hard limits and confirmed faults force a shutdown regardless of cost | Economics must not override safety |

**PEAS.** *Performance:* faults caught before failure, warning lead time, false alarms, total cost.
*Environment:* motor with changing load and weather, gradual and sudden faults, noisy or failing sensors
(partially observable, stochastic, sequential, dynamic, continuous, single agent).
*Actuators:* continue, reduce load, shut down. *Sensors:* temperature, vibration, current, speed, plus ambient and load.

The simulator is **closed loop**: REDUCE_LOAD lowers the load and slows progressive faults, SHUTDOWN stops the motor.

## Results (30 simulated days per scenario, seeds 0 to 29)

| Scenario | Agent | Caught in time | Warning delay (min) | False alarms / run | False shutdowns | Avg cost (PKR) |
|---|---|---|---|---|---|---|
| Gradual wear | Guardian Pro | 100% | 31 | 0 | 0% | 27,149 |
| | Threshold | 100% | 145 | 0 | 0% | 24,000 |
| Overload / jam | Guardian Pro | 100% | 7 | 0 | 0% | 25,793 |
| | Threshold | 100% | 25 | 0 | 0% | 36,000 |
| Cooling blocked | Guardian Pro | 100% | 24 | 0 | 0% | 27,751 |
| | Threshold | 100% | 60 | 0 | 0% | 24,000 |
| Sudden fault | Guardian Pro | 100% | 1.4 | 0 | 0% | 36,000 |
| | Threshold | 100% | 0 | 0 | 0% | 36,000 |
| Sensor glitches | Guardian Pro | n/a | n/a | 0 | 0% | 0 |
| | Threshold | n/a | n/a | 1.0 | 90% | 4,050 |
| Heatwave + load | Guardian Pro | n/a | n/a | 0 | 0% | 0 |
| | Threshold | n/a | n/a | 5.0 | 77% | 3,450 |

Read this honestly:
- Guardian warns **3 to 5 times earlier** on slow faults and identifies all injected sensor glitches (100% in a 60-run check).
- It raised **no false alarms** on healthy motors, where the threshold baseline shut down 77 to 90% of glitch and heatwave days.
- It is **not cheaper on every fault**. On slow faults it deliberately runs at reduced load (about 10% output lost) to
  keep risk low, so it costs slightly more than the baseline there. The baseline's stop is cheap here only because its limits happen to trip with enough notice.
- On the sudden fault the baseline reacts about a minute sooner; Guardian waits to confirm the jump is real.
- Diagnosis at shutdown was correct in 30/30 runs for wear, cooling and sudden faults, and 28/30 for overload.

## CSV format
One row per minute with columns `temp, vib, cur, rpm, ambient, load` (`load` = fraction of rated load, 0 to 1).
Blank sensor cells are treated as dead sensors. For a different motor, choose **Learn from scratch** and 120+ calibration minutes.

## Limitations
- Everything is simulated, and the simulator and the agent share assumptions about how a motor behaves, which flatters the results.
- Only the healthy model is learned (linear in load and ambient). Thresholds, cost weights and the effect of reducing load are hand-set assumptions.
- Sensors that fail together (a shared power supply, say) could fool the corroboration logic.
- Not validated on real motors. Do not use it to protect real equipment without proper engineering validation.

## Layout
```
app.py              Streamlit dashboard
guardian/agent.py   the agent (sensor guard, learning, detection, diagnosis, prognosis, utility, safety)
guardian/simulator.py  closed-loop motor simulator, 7 scenarios
guardian/evaluate.py   episode runner, scoring, benchmark
```
