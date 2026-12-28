import math
import numpy as np
from numba import njit, prange
from aerocapture import settings as S
from aerocapture.simulator import density, rk4, orbit, delta_v, CAPTURED, CRASHED, ESCAPED, HUGE

OPEN, CLOSED = 0, 1
N_KNOTS = 8
SPEED_FAST, SPEED_SLOW = 6300.0, 4700.0
TIME_START, TIME_END = 60.0, 480.0
BANK_MIN, BANK_MAX = 15.0, 165.0
START_G = 0.05
GUIDANCE_PERIOD = 1.0
RATE_SMOOTHING = 0.3
KP_MAX, KD_MAX = 3000.0, 30000.0

LOWER = {OPEN: np.full(N_KNOTS, BANK_MIN), CLOSED: np.append(np.full(N_KNOTS, BANK_MIN), [0.0, 0.0])}
UPPER = {OPEN: np.full(N_KNOTS, BANK_MAX), CLOSED: np.append(np.full(N_KNOTS, BANK_MAX), [KP_MAX, KD_MAX])}


@njit(cache=True)
def schedule(genes, x):
    p = min(max(x, 0.0), 1.0) * (N_KNOTS - 1)
    i = min(int(p), N_KNOTS - 2)
    return genes[i] + (p - i) * (genes[i + 1] - genes[i])


@njit(cache=True)
def remaining_drag_loss(r, v, gam, drag):
    pull_up = v / r - S.MU / (r * r) / v
    if pull_up <= 1e-6:
        return 0.0
    z = gam * math.sqrt(v / (2 * pull_up * S.H_SCALE))
    if z < -5:
        return 0.0
    if z > 10:
        seconds = S.H_SCALE / (v * gam)
    else:
        seconds = math.sqrt(math.pi * S.H_SCALE / (2 * v * pull_up)) * math.exp(z * z) * math.erfc(z)
    return math.exp(-drag * seconds / v)


@njit(cache=True)
def apoapsis_error(r, v, gam, drag):
    v_left = max(v * remaining_drag_loss(r, v, gam, drag), 100.0)
    energy = v_left**2 / 2 - S.MU / r
    h = r * v_left * math.cos(gam)
    e = math.sqrt(max(0.0, 1 + 2 * energy * h * h / S.MU**2))
    one_over_ra = (1 - e) * S.MU / (h * h)
    return min(max(1 - S.R_APO_TARGET * one_over_ra, -1.5), 1.5)


@njit(cache=True)
def closed_command(genes, r, v, gam, drag, old_error, rate, started):
    error = apoapsis_error(r, v, gam, drag)
    if started:
        rate += RATE_SMOOTHING * ((error - old_error) / GUIDANCE_PERIOD - rate)
    cmd = (schedule(genes, (SPEED_FAST - v) / (SPEED_FAST - SPEED_SLOW))
           + genes[N_KNOTS] * error + genes[N_KNOTS + 1] * rate)
    return min(max(cmd, BANK_MIN), BANK_MAX), error, rate


@njit(cache=True)
def open_command(genes, t):
    return schedule(genes, (t - TIME_START) / (TIME_END - TIME_START))


@njit(cache=True)
def fly_evolved(law, genes, s, trace):
    r, v, gam, atm = S.R_ENTRY, S.V_ENTRY, s[0], s[1:6]
    cl, cd = S.CL * s[6], S.CD * s[7]
    np.random.seed(int(s[13]))
    every = int(round(GUIDANCE_PERIOD / S.DT))
    max_step = S.BANK_RATE_LIMIT_DEG * S.DT
    bank = cmd = BANK_MIN
    error = rate = 0.0
    started = False
    qmax = gmax = 0.0
    for i in range(int(S.T_MAX / S.DT)):
        rho = density(r - S.R_MARS, atm)
        qs_m = 0.5 * rho * v * v * S.AREA / S.MASS
        load = qs_m * math.sqrt(cl*cl + cd*cd) / S.G_EARTH
        qmax = max(qmax, S.K_SUTTON_GRAVES * math.sqrt(rho / S.NOSE_RADIUS) * v**3 / 1e4)
        gmax = max(gmax, load)
        if i % every == 0:
            drag = max(qs_m * cd + s[11] + np.random.normal() * s[12], 1e-6)
            if law == OPEN:
                cmd = open_command(genes, i * S.DT)
            elif drag * math.sqrt(1 + (cl / cd)**2) / S.G_EARTH > START_G:
                cmd, error, rate = closed_command(genes, r + s[8], v + s[9], gam + s[10],
                                                  drag, error, rate, started)
                started = True
        bank += min(max(cmd - bank, -max_step), max_step)
        if i < trace.shape[0]:
            trace[i, 0] = i * S.DT; trace[i, 1] = r - S.R_MARS; trace[i, 2] = v
            trace[i, 3] = gam; trace[i, 4] = math.radians(bank); trace[i, 5] = load
        r, v, gam = rk4(r, v, gam, math.radians(bank), atm, cl, cd, S.DT)
        if r <= S.R_MARS:
            return CRASHED, np.nan, 0.0, 0.0, qmax, gmax
        if r >= S.R_ENTRY and gam > 0:
            ra, rp = orbit(r, v, gam)
            if ra >= HUGE:
                return ESCAPED, np.nan, ra, rp, qmax, gmax
            return CAPTURED, delta_v(ra, rp), ra, rp, qmax, gmax
    return CRASHED, np.nan, 0.0, 0.0, qmax, gmax


@njit(cache=True, parallel=True)
def fly_evolved_many(law, genes, scenarios):
    out = np.empty((len(scenarios), 6))
    for k in prange(len(scenarios)):
        a, b, c, d, e, f = fly_evolved(law, genes, scenarios[k], np.zeros((0, 6)))
        out[k, 0], out[k, 1], out[k, 2], out[k, 3], out[k, 4], out[k, 5] = a, b, c, d, e, f
    return out


@njit(cache=True, parallel=True)
def fly_population(law, population, scenarios, failure_dv):
    out = np.empty((len(population), len(scenarios)))
    for c in prange(len(population)):
        for k in range(len(scenarios)):
            res = fly_evolved(law, population[c], scenarios[k], np.zeros((0, 6)))
            out[c, k] = res[1] if res[0] == CAPTURED else failure_dv
    return out
