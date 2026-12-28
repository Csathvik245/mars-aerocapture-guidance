import math
import numpy as np
from numba import njit, prange
from aerocapture import settings as S
from aerocapture.simulator import (density, rk4, roll, orbit, delta_v, fly_constant_bank,
                       NOMINAL_ATM, CAPTURED, CRASHED, ESCAPED, HUGE)

DEFAULT_PARAMS = np.array([1.0, 15.0, 165.0, 0.2, 0.05, 15.0])


@njit(cache=True)
def solve_bank(r, v, gam, k_lift, k_drag, lo, hi, nominal):
    cl, cd = S.CL * k_lift, S.CD * k_drag
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        ra = fly_constant_bank(r, v, gam, mid, nominal, cl, cd, S.DT_PREDICT)[1]
        if ra > S.R_APO_TARGET:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(cache=True)
def fly_pc(s, params, nominal, trace):
    r, v, gam, atm = S.R_ENTRY, S.V_ENTRY, s[0], s[1:6].copy()
    cl, cd = S.CL * s[6], S.CD * s[7]
    np.random.seed(int(s[13]))
    every = max(1, int(round(params[0] / S.DT)))
    per_second = int(round(1 / S.DT))
    lo, hi = math.radians(params[1]), math.radians(params[2])
    max_rate = math.radians(min(params[5], S.BANK_RATE_LIMIT_DEG))
    max_accel = math.radians(S.BANK_ACCEL_LIMIT_DEG)
    bank = cmd = lo
    k_l = k_d = 1.0
    jitter = qmax = gmax = 0.0
    heat = rolled = roll_rate = 0.0
    jumped = False
    for i in range(int(S.T_MAX / S.DT)):
        if not jumped and i * S.DT >= s[14]:
            atm[0] *= s[15]
            jumped = True
        rho = density(r - S.R_MARS, atm)
        qs_m = 0.5 * rho * v * v * S.AREA / S.MASS
        load = qs_m * math.sqrt(cl*cl + cd*cd) / S.G_EARTH
        flux = S.K_SUTTON_GRAVES * math.sqrt(rho / S.NOSE_RADIUS) * v**3 / 1e4
        qmax = max(qmax, flux)
        heat += flux * S.DT / 1e3
        gmax = max(gmax, load)
        if i % per_second == 0:
            jitter = np.random.normal() * s[12]
        if i % every == 0:
            rs, vs, gs = r + s[8], v + s[9], gam + s[10]
            drag = max(qs_m * cd + s[11] + jitter, 1e-6)
            lift = drag * cl / cd
            if math.sqrt(drag**2 + lift**2) / S.G_EARTH > params[4]:
                model = 0.5 * density(rs - S.R_MARS, nominal) * vs * vs * S.AREA / S.MASS
                k_d += params[3] * (drag / (model * S.CD) - k_d)
                k_l += params[3] * (lift / (model * S.CL) - k_l)
                cmd = solve_bank(rs, vs, gs, k_l, k_d, lo, hi, nominal)
        bank, roll_rate = roll(bank, roll_rate, cmd, max_rate, max_accel, S.DT)
        rolled += math.degrees(abs(roll_rate)) * S.DT
        if i < trace.shape[0]:
            trace[i, 0] = i * S.DT; trace[i, 1] = r - S.R_MARS; trace[i, 2] = v
            trace[i, 3] = gam; trace[i, 4] = bank; trace[i, 5] = load
        r, v, gam = rk4(r, v, gam, bank, atm, cl, cd, S.DT)
        if r <= S.R_MARS:
            return CRASHED, np.nan, 0.0, 0.0, qmax, gmax, heat, rolled
        if r >= S.R_ENTRY and gam > 0:
            ra, rp = orbit(r, v, gam)
            if ra >= HUGE:
                return ESCAPED, np.nan, ra, rp, qmax, gmax, heat, rolled
            return CAPTURED, delta_v(ra, rp), ra, rp, qmax, gmax, heat, rolled
    return CRASHED, np.nan, 0.0, 0.0, qmax, gmax, heat, rolled


@njit(cache=True, parallel=True)
def fly_pc_many(params, scenarios, nominal):
    out = np.empty((len(scenarios), 8))
    for k in prange(len(scenarios)):
        a, b, c, d, e, f, g, h = fly_pc(scenarios[k], params, nominal, np.zeros((0, 6)))
        out[k, 0], out[k, 1], out[k, 2], out[k, 3], out[k, 4], out[k, 5], out[k, 6], out[k, 7] = a, b, c, d, e, f, g, h
    return out
