import json, math, platform, time
import numpy as np
import pandas as pd
from numba import njit
from aerocapture import settings as S
from aerocapture.evolved_guidance import closed_command, open_command
from aerocapture.predictor_corrector import solve_bank
from aerocapture.scenarios import nominal_scenario
from aerocapture.simulator import NOMINAL_ATM
from experiments.common import CLOSED_GA, OPEN_GA, PC

BATCHES = 100


@njit
def many_pc(states, lo, hi, nominal, count):
    total = 0.0
    for i in range(count):
        t, r, v, gam, drag = states[i % len(states)]
        total += solve_bank(r, v, gam, 1.0, 1.0, lo, hi, nominal)
    return total


@njit
def many_closed(states, genes, count):
    total = error = rate = 0.0
    for i in range(count):
        t, r, v, gam, drag = states[i % len(states)]
        command, error, rate = closed_command(genes, r, v, gam, drag, error, rate, True)
        total += command
    return total


@njit
def many_open(states, genes, count):
    total = 0.0
    for i in range(count):
        total += open_command(genes, states[i % len(states)][0])
    return total


def measure(function, *args, count):
    function(*args, 1)
    times = []
    for _ in range(BATCHES):
        start = time.perf_counter()
        function(*args, count)
        times.append((time.perf_counter() - start) / count * 1e3)
    return np.mean(times), np.std(times, ddof=1)


def main(run):
    trace = run.fly_trace(PC, nominal_scenario())
    trace = trace[trace[:, 5] > 0.05][::4]
    drag = trace[:, 5] * S.G_EARTH * S.CD / math.hypot(S.CL, S.CD)
    states = np.column_stack([trace[:, 0], trace[:, 1] + S.R_MARS, trace[:, 2], trace[:, 3], drag])
    params = run.pc_params()
    closed, opened = (np.array(run.best_law(name)["genes"]) for name in ("closed", "open"))
    steps = run.size["timing_steps"]
    count = max(1, steps // BATCHES)
    results = {
        PC: measure(many_pc, states, math.radians(params[1]), math.radians(params[2]), NOMINAL_ATM, count=count),
        OPEN_GA: measure(many_open, states, opened, count=count),
        CLOSED_GA: measure(many_closed, states, closed, count=count),
    }
    tuning = json.loads((run.results / "tuning/best_settings.json").read_text())
    preparation = {PC: [tuning], OPEN_GA: run.laws("open"), CLOSED_GA: run.laws("closed")}
    rows = []
    for method, (mean, sd) in results.items():
        seconds = [p.get("train_seconds", p.get("seconds")) for p in preparation[method]]
        rows.append(dict(method=method, ms_per_step=mean, ms_per_step_sd=sd, steps_timed=count * BATCHES,
                         times_faster_than_pc=results[PC][0] / mean,
                         preparation_seconds=np.mean(seconds), preparation_flights=preparation[method][0]["flights"]))
        print(f"{method:20s} {mean:.6f} ms per step (SD {sd:.6f}), prepared in {np.mean(seconds):.0f} s")
    pd.DataFrame(rows).to_csv(run.results / "timing/timing.csv", index=False, float_format="%.6g")
    (run.results / "timing/computer.json").write_text(json.dumps(
        dict(system=platform.platform(), processor=platform.processor(), python=platform.python_version()), indent=1))
