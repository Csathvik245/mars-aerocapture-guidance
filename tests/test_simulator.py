import math
import numpy as np
from aerocapture import settings as S
from aerocapture.simulator import *
from experiments.validate import energy_drift, corridor_edge, scipy_apoapsis
from aerocapture.scenarios import make_scenarios, worst_5_percent, nominal_scenario, unsavable, CONDITIONS
from aerocapture.predictor_corrector import fly_pc, DEFAULT_PARAMS


def test_energy_constant_without_air():
    assert energy_drift() < 1e-10

def test_corridor_close_to_nasa():
    assert abs(corridor_edge(0.0) - S.PUB_STEEP_DEG) < 0.2
    assert abs(corridor_edge(math.pi) - S.PUB_SHALLOW_DEG) < 0.2

def test_matches_scipy():
    status, ra = fly_constant_bank(S.R_ENTRY, S.V_ENTRY, math.radians(-12), math.radians(70), NOMINAL_ATM, S.CL, S.CD, S.DT)[:2]
    assert status == CAPTURED
    assert abs(ra - scipy_apoapsis(-12, math.radians(70))) < 1000

def test_circular_orbit():
    r = 4e6
    ra, rp = orbit(r, math.sqrt(S.MU / r), 0.0)
    assert abs(ra - r) < 1 and abs(rp - r) < 1

def test_perfect_orbit_needs_no_fuel():
    assert delta_v(S.R_APO_TARGET, S.R_PERI_TARGET) < 1e-6

def test_too_steep_crashes_and_too_shallow_escapes():
    fly = lambda g, b: fly_constant_bank(S.R_ENTRY, S.V_ENTRY, math.radians(g), b, NOMINAL_ATM, S.CL, S.CD, S.DT)[0]
    assert fly(-20, math.pi) == CRASHED
    assert fly(-8, 0.0) == ESCAPED

def test_same_seed_same_scenarios():
    assert np.array_equal(make_scenarios(5, 3), make_scenarios(5, 3))
    assert not np.array_equal(make_scenarios(5, 3), make_scenarios(5, 4))

def test_worst_5_percent():
    assert worst_5_percent(np.arange(1.0, 101.0)) == 98

def test_every_condition_is_different():
    sets = [make_scenarios(5, 3, c) for c in CONDITIONS]
    for i in range(1, len(sets)):
        assert not np.array_equal(sets[0], sets[i])

def test_dust_raises_density_two_to_three_times_at_40_km():
    for s in make_scenarios(200, 3, "dust storm"):
        clean = s[1:6].copy()
        clean[1] = 1
        assert 1.99 < density(40e3, s[1:6]) / density(40e3, clean) < 3.01

def test_unsavable():
    s = np.array([nominal_scenario()] * 3)
    s[1, 0], s[2, 0] = math.radians(-8), math.radians(-20)
    assert unsavable(s).tolist() == [False, True, True]

def test_baseline_hits_target_in_nominal_air():
    s = nominal_scenario()
    s[0] = math.radians(-11.7)
    status, _, ra = fly_pc(s, DEFAULT_PARAMS, NOMINAL_ATM, np.zeros((0, 6)))[:3]
    assert status == CAPTURED and abs(ra - S.R_APO_TARGET) < 100e3
