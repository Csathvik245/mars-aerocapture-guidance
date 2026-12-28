import math
import numpy as np
import pandas as pd
from aerocapture import settings as S
from aerocapture.scenarios import nominal_scenario, unsavable
from aerocapture.simulator import CAPTURED
from experiments.common import METHODS

IMPOSSIBLE, FAILED, OFF_TARGET, ON_TARGET = 0, 1, 2, 3
ANGLE_ERRORS = (-1.0, 1.0)
DENSITY = (0.4, 2.4)


def grid(n):
    angles, densities = np.meshgrid(np.linspace(*ANGLE_ERRORS, n), np.linspace(*DENSITY, n))
    s = np.tile(nominal_scenario(), (n * n, 1))
    s[:, 0] = np.radians(S.GAMMA_ENTRY_DEG + angles.ravel())
    s[:, 1] = densities.ravel()
    return s, angles.ravel(), densities.ravel()


def main(run):
    s, angles, densities = grid(run.size["grid"])
    hopeless = unsavable(s)
    table = pd.DataFrame({"entry_angle_error_deg": angles, "density_multiplier": densities})
    rows = []
    for method in METHODS:
        flights = run.fly_many(method, s)
        captured = flights[:, 0] == CAPTURED
        close = captured & (np.abs(flights[:, 2] - S.R_APO_TARGET) <= S.MAP_TOLERANCE_KM * 1e3)
        outcome = np.where(close, ON_TARGET, np.where(captured, OFF_TARGET, np.where(hopeless, IMPOSSIBLE, FAILED)))
        table[method] = outcome
        possible = ~hopeless
        rows.append(dict(method=method, on_target_pct=100 * (outcome == ON_TARGET)[possible].mean(),
                         captured_pct=100 * captured[possible].mean()))
        print(f"{method:20s} on target in {rows[-1]['on_target_pct']:.1f} % of the possible area")
    table.to_csv(run.results / "maps/grid.csv", index=False, float_format="%.5g")
    pd.DataFrame(rows).to_csv(run.results / "maps/area.csv", index=False, float_format="%.5g")
