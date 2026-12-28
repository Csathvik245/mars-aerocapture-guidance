import numpy as np
import pandas as pd
from aerocapture import settings as S
from aerocapture.scenarios import (CONDITIONS, TEST_SEEDS, make_scenarios, unsavable,
                                   with_failures, worst_5_percent)
from aerocapture.simulator import CAPTURED
from experiments.common import CLOSED_GA, METHODS, OPEN_GA, PC, SHORT


def file_name(condition, method):
    return f"tests/{condition.replace(' ', '_').replace('-', '_')}__{SHORT[method]}.csv"


def bootstrap(columns, repeats, statistic):
    rng = np.random.default_rng(0)
    n = len(columns[0])
    values = []
    for _ in range(repeats):
        pick = rng.integers(0, n, n)
        values.append(statistic(*[c[pick] for c in columns]))
    return np.percentile(values, [2.5, 97.5])


def summarize(condition, method, flights, hopeless, repeats):
    captured = flights[:, 0] == CAPTURED
    dv = with_failures(flights)
    low, high = bootstrap([dv], repeats, worst_5_percent)
    return {
        "condition": condition, "method": method, "flights": len(flights),
        "capture_rate_pct": 100 * captured.mean(),
        "capture_rate_savable_pct": 100 * captured[~hopeless].mean() if (~hopeless).any() else np.nan,
        "unsavable_pct": 100 * hopeless.mean(),
        "mean_delta_v_captured": flights[captured, 1].mean() if captured.any() else np.nan,
        "worst5_delta_v": worst_5_percent(dv), "worst5_low": low, "worst5_high": high,
        "worst5_delta_v_captured": worst_5_percent(flights[captured, 1]) if captured.any() else np.nan,
        "delta_v_p99": np.percentile(dv, 99),
        "max_heat_W_cm2": flights[:, 4].max(), "max_g": flights[:, 5].max(),
        "max_heat_load_kJ_cm2": flights[:, 6].max(), "mean_roll_deg": flights[:, 7].mean(),
        "meets_capture_goal": 100 * captured.mean() >= S.SUCCESS_CAPTURE_PCT,
        "meets_fuel_goal": np.percentile(dv, 99) <= S.SUCCESS_DELTA_V_P99,
    }


def main(run):
    n, repeats = run.size["test_flights"], run.size["bootstrap"]
    rows, gaps, repeats_rows = [], [], []
    for number, condition in enumerate(CONDITIONS):
        scenarios = make_scenarios(n, TEST_SEEDS + number, condition)
        hopeless = unsavable(scenarios)
        dv = {}
        for method in METHODS:
            flights = run.fly_many(method, scenarios)
            captured = flights[:, 0] == CAPTURED
            pd.DataFrame({
                "scenario": np.arange(n), "status": flights[:, 0].astype(int), "delta_v": flights[:, 1],
                "apoapsis_error_km": np.where(captured, (flights[:, 2] - S.R_APO_TARGET) / 1e3, np.nan),
                "peak_heat_W_cm2": flights[:, 4], "peak_g": flights[:, 5],
                "heat_load_kJ_cm2": flights[:, 6], "roll_deg": flights[:, 7], "unsavable": hopeless.astype(int),
                "entry_angle_deg": np.degrees(scenarios[:, 0]), "density_multiplier": scenarios[:, 1],
            }).to_csv(run.results / file_name(condition, method), index=False, float_format="%.5g")
            dv[method] = with_failures(flights)
            rows.append(summarize(condition, method, flights, hopeless, repeats))
            print(f"{condition:15s} {method:20s} captured {rows[-1]['capture_rate_pct']:6.2f} %   "
                  f"worst-5% {rows[-1]['worst5_delta_v']:8.1f} m/s", flush=True)
        difference = lambda a, b: worst_5_percent(a) - worst_5_percent(b)
        low, high = bootstrap([dv[PC], dv[CLOSED_GA]], repeats, difference)
        gaps.append(dict(condition=condition, advantage=difference(dv[PC], dv[CLOSED_GA]), low=low, high=high))
        for name, method in (("open", OPEN_GA), ("closed", CLOSED_GA)):
            for law in run.laws(name):
                flights = run.fly_many(method, scenarios, law["genes"])
                repeats_rows.append(dict(condition=condition, method=method, run=law["run"],
                                         capture_rate_pct=100 * (flights[:, 0] == CAPTURED).mean(),
                                         worst5_delta_v=worst_5_percent(with_failures(flights))))
    pd.DataFrame(rows).to_csv(run.results / "tests/summary.csv", index=False, float_format="%.5g")
    pd.DataFrame(gaps).to_csv(run.results / "tests/closed_loop_advantage.csv", index=False, float_format="%.5g")
    pd.DataFrame(repeats_rows).to_csv(run.results / "tests/every_training_run.csv", index=False, float_format="%.5g")
