import math
import numpy as np
from numba import njit
from aerocapture import settings as S

CAPTURED, CRASHED, ESCAPED = 1, 2, 3
HUGE = 1e15
NOMINAL_ATM = np.array([1.0, 1.0, 0.0, 20e3, 0.0])


@njit(cache=True)
def density(alt, atm):
    rho = S.RHO0 * atm[0] * math.exp(-alt / (S.H_SCALE * atm[1]))
    return rho * (1.0 + atm[2] * math.sin(2 * math.pi * alt / atm[3] + atm[4]))


@njit(cache=True)
def derivs(r, v, gam, bank, rho, cl, cd):
    g = S.MU / (r * r)
    qs_m = 0.5 * rho * v * v * S.AREA / S.MASS
    return (v * math.sin(gam),
            -qs_m * cd - g * math.sin(gam),
            qs_m * cl * math.cos(bank) / v + (v / r - g / v) * math.cos(gam))


@njit(cache=True)
def rk4(r, v, gam, bank, atm, cl, cd, dt):
    R = S.R_MARS
    a1, b1, c1 = derivs(r, v, gam, bank, density(r - R, atm), cl, cd)
    r2, v2, g2 = r + dt/2*a1, v + dt/2*b1, gam + dt/2*c1
    a2, b2, c2 = derivs(r2, v2, g2, bank, density(r2 - R, atm), cl, cd)
    r3, v3, g3 = r + dt/2*a2, v + dt/2*b2, gam + dt/2*c2
    a3, b3, c3 = derivs(r3, v3, g3, bank, density(r3 - R, atm), cl, cd)
    r4, v4, g4 = r + dt*a3, v + dt*b3, gam + dt*c3
    a4, b4, c4 = derivs(r4, v4, g4, bank, density(r4 - R, atm), cl, cd)
    return (r + dt/6*(a1 + 2*a2 + 2*a3 + a4),
            v + dt/6*(b1 + 2*b2 + 2*b3 + b4),
            gam + dt/6*(c1 + 2*c2 + 2*c3 + c4))


@njit(cache=True)
def roll(bank, rate, command, max_rate, max_accel, dt):
    gap = command - bank
    wanted = min(max_rate, math.sqrt(1.6 * max_accel * abs(gap)), abs(gap) / dt)
    wanted = wanted if gap >= 0 else -wanted
    rate += min(max(wanted - rate, -max_accel * dt), max_accel * dt)
    return bank + rate * dt, rate


@njit(cache=True)
def orbit(r, v, gam):
    energy = v * v / 2 - S.MU / r
    h = r * v * math.cos(gam)
    e = math.sqrt(max(0.0, 1 + 2 * energy * h * h / S.MU ** 2))
    rp = h * h / S.MU / (1 + e)
    if energy >= 0:
        return HUGE, rp
    return h * h / S.MU / max(1 - e, 1e-12), rp


@njit(cache=True)
def delta_v(ra, rp):
    def speed(r, r_other):
        return math.sqrt(2 * S.MU * (1 / r - 1 / (r + r_other)))
    burn1 = abs(speed(ra, S.R_PERI_TARGET) - speed(ra, rp))
    burn2 = abs(speed(S.R_PERI_TARGET, S.R_APO_TARGET) - speed(S.R_PERI_TARGET, ra))
    return burn1 + burn2


@njit(cache=True)
def fly_constant_bank(r, v, gam, bank, atm, cl, cd, dt, jump_time=1e9, jump=1.0):
    qmax = gmax = t = 0.0
    hmin = r
    jumped = False
    while t < S.T_MAX:
        if not jumped and t >= jump_time:
            atm = atm.copy()
            atm[0] *= jump
            jumped = True
        rho = density(r - S.R_MARS, atm)
        qmax = max(qmax, S.K_SUTTON_GRAVES * math.sqrt(rho / S.NOSE_RADIUS) * v**3 / 1e4)
        gmax = max(gmax, 0.5*rho*v*v*S.AREA/S.MASS*math.sqrt(cl*cl + cd*cd)/S.G_EARTH)
        hmin = min(hmin, r)
        r, v, gam = rk4(r, v, gam, bank, atm, cl, cd, dt)
        t += dt
        if r <= S.R_MARS:
            return CRASHED, 0.0, 0.0, qmax, gmax, 0.0, t
        if r >= S.R_ENTRY and gam > 0:
            break
    else:
        return CRASHED, 0.0, 0.0, qmax, gmax, hmin - S.R_MARS, t
    ra, rp = orbit(r, v, gam)
    return (ESCAPED if ra >= HUGE else CAPTURED), ra, rp, qmax, gmax, hmin - S.R_MARS, t
