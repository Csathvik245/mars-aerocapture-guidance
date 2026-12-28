import math
import numpy as np
from numba import njit, prange
from aerocapture import settings as S
from aerocapture.simulator import CAPTURED, CRASHED, ESCAPED, fly_constant_bank

TRAIN_SEEDS, PICK_SEED, TUNE_SEED, ANGLE_SEED, TEST_SEEDS = 1_000_000, 2_000_000, 2_100_000, 2_200_000, 3_000_000

NO_JUMP = (1e9, 1.0)
CONDITIONS = ["training-like", "dust storm", "vehicle errors", "sensor errors", "density jumps", "all combined"]


def make_scenarios(n, seed, condition="training-like"):
    rng = np.random.default_rng(seed)
    s = np.zeros((n, 16))
    s[:, 0] = np.radians(S.GAMMA_ENTRY_DEG + rng.uniform(-1, 1, n) * S.ENTRY_ANGLE_RANGE_DEG)
    s[:, 1] = 1 + S.DENSITY_3SIGMA * np.clip(rng.normal(0, 1/3, n), -1, 1)
    s[:, 2] = 1
    s[:, 3] = rng.uniform(0, S.WAVE_AMPLITUDE, n)
    s[:, 4] = rng.uniform(*S.WAVE_LENGTH_KM, n) * 1e3
    s[:, 5] = rng.uniform(0, 2 * math.pi, n)
    s[:, 6:8] = 1 + rng.uniform(-1, 1, (n, 2)) * S.AERO_RANGE
    s[:, 13] = rng.integers(0, 2**31 - 1, n)
    s[:, 14:16] = NO_JUMP
    if condition not in CONDITIONS:
        raise ValueError(condition)
    everything = condition == "all combined"
    if everything or condition == "dust storm":
        factor = rng.uniform(*S.DUST_FACTOR, n)
        s[:, 2] = 1 / (1 - S.H_SCALE * np.log(factor) / S.DUST_REFERENCE_ALT)
    if everything or condition == "vehicle errors":
        s[:, 6:8] = 1 + rng.choice([-1, 1], (n, 2)) * rng.uniform(*S.AERO_UNSEEN, (n, 2))
    if everything or condition == "sensor errors":
        sizes = [S.NAV_ALTITUDE_3SIGMA, S.NAV_SPEED_3SIGMA, math.radians(S.NAV_ANGLE_3SIGMA_DEG), S.NAV_DRAG_3SIGMA]
        s[:, 8:12] = rng.normal(0, 1/3, (n, 4)) * sizes
        s[:, 12] = S.NAV_JITTER_3SIGMA / 3
    if everything or condition == "density jumps":
        s[:, 14] = rng.uniform(*S.JUMP_TIME, n)
        s[:, 15] = 1 + rng.choice([-1, 1], n) * rng.uniform(*S.JUMP_SIZE, n)
    return s


def nominal_scenario():
    s = np.zeros(16)
    s[0], s[1], s[2], s[4], s[6], s[7] = math.radians(S.GAMMA_ENTRY_DEG), 1, 1, 20e3, 1, 1
    s[14:16] = NO_JUMP
    return s


@njit(cache=True, parallel=True)
def unsavable(scenarios):
    out = np.zeros(len(scenarios), dtype=np.bool_)
    for k in prange(len(scenarios)):
        s = scenarios[k]
        down = fly_constant_bank(S.R_ENTRY, S.V_ENTRY, s[0], math.pi, s[1:6], S.CL*s[6], S.CD*s[7], S.DT, s[14], s[15])[0]
        up = fly_constant_bank(S.R_ENTRY, S.V_ENTRY, s[0], 0.0, s[1:6], S.CL*s[6], S.CD*s[7], S.DT, s[14], s[15])[0]
        out[k] = down == ESCAPED or up == CRASHED
    return out


def with_failures(flights):
    return np.where(flights[:, 0] == CAPTURED, flights[:, 1], S.FAILURE_DELTA_V)


def training_cost(flights):
    return np.where(flights[:, 0] == CAPTURED, flights[:, 1] + S.ROLL_PENALTY * flights[:, 7], S.FAILURE_DELTA_V)


def worst_5_percent(dv):
    k = max(1, math.ceil(0.05 * len(dv)))
    return float(np.partition(dv, len(dv) - k)[-k:].mean())


def score(dv):
    dv = np.atleast_2d(dv)
    k = max(1, math.ceil(0.05 * dv.shape[1]))
    worst = np.sort(dv, axis=1)[:, -k:].mean(axis=1)
    extra = np.maximum(0, (dv >= S.FAILURE_DELTA_V).mean(axis=1) - 0.05)
    return worst + S.FAILURE_DELTA_V * extra
