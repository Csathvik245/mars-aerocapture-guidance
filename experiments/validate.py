import math
import numpy as np
from scipy.integrate import solve_ivp
from aerocapture import settings as S
from aerocapture.simulator import *
from aerocapture.simulator import derivs


def energy_drift():
    r, v, g = S.R_ENTRY, S.V_ENTRY, math.radians(S.GAMMA_ENTRY_DEG)
    e0 = v*v/2 - S.MU/r
    worst = 0
    for _ in range(int(1000 / S.DT)):
        r, v, g = rk4(r, v, g, 0.0, NOMINAL_ATM, 0.0, 0.0, S.DT)
        worst = max(worst, abs((v*v/2 - S.MU/r - e0) / e0))
    return worst


def corridor_edge(bank, atm=NOMINAL_ATM):
    lo, hi = -25.0, -5.0
    for _ in range(50):
        mid = (lo + hi) / 2
        ra = fly_constant_bank(S.R_ENTRY, S.V_ENTRY, math.radians(mid), bank, atm, S.CL, S.CD, S.DT)[1]
        if ra > S.R_APO_TARGET: hi = mid
        else: lo = mid
    return (lo + hi) / 2


def scipy_apoapsis(gamma_deg, bank):
    f = lambda t, y: derivs(y[0], y[1], y[2], bank, density(y[0]-S.R_MARS, NOMINAL_ATM), S.CL, S.CD)
    out = lambda t, y: y[0] - S.R_ENTRY - 1e-3
    out.terminal, out.direction = True, 1
    s = solve_ivp(f, (0, S.T_MAX), [S.R_ENTRY, S.V_ENTRY, math.radians(gamma_deg)],
                  method="DOP853", rtol=1e-11, atol=1e-9, events=out)
    return orbit(*s.y[:, -1])[0]


if __name__ == "__main__":
    print(f"(a) worst relative energy drift, no air: {energy_drift():.1e}")
    print("(b) entry corridor, deg      steep  shallow   width")
    print(f"    NASA paper             {S.PUB_STEEP_DEG:7.2f}  {S.PUB_SHALLOW_DEG:7.2f} {S.PUB_SHALLOW_DEG-S.PUB_STEEP_DEG:7.2f}")
    for name, (rho0, h) in S.ATMOSPHERES.items():
        atm = np.array([rho0 / S.RHO0, h / S.H_SCALE, 0.0, 20e3, 0.0])
        a, b = corridor_edge(0.0, atm), corridor_edge(math.pi, atm)
        print(f"    ours, {name:<16} {a:7.2f}  {b:7.2f} {b-a:7.2f}")
    steep, shallow = corridor_edge(0.0), corridor_edge(math.pi)
    for name, g, b in (("steep", steep, 0.0), ("shallow", shallow, math.pi)):
        _, ra, rp, q, gl, h, t = fly_constant_bank(S.R_ENTRY, S.V_ENTRY, math.radians(g), b, NOMINAL_ATM, S.CL, S.CD, S.DT)
        print(f"    {name} edge: heat {q:.1f} W/cm2, load {gl:.2f} g, lowest altitude {h/1e3:.1f} km")
    gm, b = -12.0, math.radians(70)
    ref = scipy_apoapsis(gm, b)
    print(f"(c) apoapsis altitude, entry {gm:.2f} deg, bank 70: SciPy {(ref-S.R_EQ)/1e3:.2f} km")
    for dt in (1.0, 0.5, 0.25, 0.125):
        ra = fly_constant_bank(S.R_ENTRY, S.V_ENTRY, math.radians(gm), b, NOMINAL_ATM, S.CL, S.CD, dt)[1]
        print(f"    dt = {dt:5.3f} s: difference {(ra-ref)/1e3:+.4f} km")
